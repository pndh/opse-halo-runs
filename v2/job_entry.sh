#!/bin/bash
# HF Jobs entry (image public.ecr.aws/whitecircle/halo:hopper-1.3.0, bucket mounted at /outputs, code in /outputs/code).
# SMOKE=1: 2 tiny rounds (40 problems x 2 samples, 4 steps) to prove setup, frozen teacher, adapter continuation.
# Otherwise: ROUNDS rounds over the full pool (or until the health check stops one), then quick (avg@4) and full (avg@16)
# evals of the last good round AND base. MODEL_REPO picks the base model (default Ministral 3 8B).
set -uo pipefail
export CODE=${CODE:-/outputs/code} OUT=${OUT:-/outputs/${RUN:-run}} HF_HOME=/hfcache W=/work
mkdir -p $OUT $W /venvs; exec > >(tee -a $OUT/job.log) 2>&1
stage(){ echo "=== $* $(date -u +%H:%M:%S)"; }
stage "setup"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# The Halo image sets UV_SYSTEM_PYTHON=1, which makes uv ignore VIRTUAL_ENV and install into the system Python
# (where Halo's torch lives). Name the venv's interpreter explicitly.
( export UV_SYSTEM_PYTHON=0; uv venv -q --python 3.12 /venvs/vllm && uv pip install --python /venvs/vllm/bin/python "vllm==0.34.0" && \
  /venvs/vllm/bin/python -c "import vllm,torch;print('VLLM_OK',vllm.__version__,torch.__version__)" ) > $OUT/setup_vllm.log 2>&1 & PV=$!
( hf download ${MODEL_REPO:-mistralai/Ministral-3-8B-Instruct-2512-BF16} --exclude "*consolidated*" --local-dir /models/ministral > $OUT/setup_model.log 2>&1; echo MODEL_DONE >> $OUT/setup_model.log ) & PM=$!
git clone -q https://github.com/whitecircle/halo.git /halo && cd /halo && git checkout -q $(cat $CODE/halo_base_commit.txt) \
  && git apply $CODE/halo_opse_v2.diff && cd / || { stage "SETUP FAILED (halo)"; exit 1; }
export PYTHONPATH=/halo${PYTHONPATH:+:$PYTHONPATH}; pip show halo 2>/dev/null | grep -E "^(Version|Location|Editable)"; python3 -c "import halo, peft, torch; print('HALO_FILE', halo.__file__); from halo.configs.distillation import SDPGArguments as A; assert 'sdpg_frozen_teacher' in A.__dataclass_fields__; print('HALO_OK', halo.__file__, torch.__version__, peft.__version__)" || { stage "SETUP FAILED (import)"; exit 1; }
# Monitoring (optional): TRACKIO=1 logs per-step and per-round curves to a local Trackio DB in $OUT/trackio (synced to
# the HF repo every 5 min; view with monitor.sh). Without it, round summaries still land in $OUT/rounds.jsonl.
if [ "${TRACKIO:-0}" = 1 ]; then
  export TRACKIO_DIR=$OUT/trackio TRACKIO_PROJECT=${TRACKIO_PROJECT:-opse-$RUN}; mkdir -p $TRACKIO_DIR
  pip install -q "trackio==0.46.0" > $OUT/setup_trackio.log 2>&1 && python3 -c "import trackio" \
    && echo "[monitor] trackio on, DB in $TRACKIO_DIR" || { echo "[monitor] trackio install failed, continuing without it"; export TRACKIO=0; }
fi
wait $PV $PM; grep -q VLLM_OK $OUT/setup_vllm.log && grep -q MODEL_DONE $OUT/setup_model.log || { tail -5 $OUT/setup_*.log; stage "SETUP FAILED (vllm/model)"; exit 1; }
export BASE=/models/ministral
# TAU2=1: τ²-bench base vs round TAU2_ROUND (adapter restored with RESUME=1 RESUME_FROM=<run>), no training.
[ "${TAU2:-0}" = 1 ] && { bash $CODE/tau2_run.sh; exit $?; }
ev(){ ( cd $CODE && _ev "$@" ); }
_ev(){ [ -f $OUT/evals/$1/math.json ] && { echo "[resume] $1 eval exists, skipping"; grep "\[eval\]" $OUT/evals/$1.log; return; }
    mkdir -p $OUT/evals/$1
    /venvs/vllm/bin/python eval_math.py --model $2 --data data/math_all.jsonl --k $3 --seeds 17 --max-tokens 16384 \
        --dump $OUT/evals/$1/math_dump.jsonl --out $OUT/evals/$1/math.json > $OUT/evals/$1.log 2>&1;
      python3 score_math.py $OUT/evals/$1/math_dump.jsonl >> $OUT/evals/$1.log 2>&1; grep "\[eval\]" $OUT/evals/$1.log
    n=$(echo $1 | sed -n 's/^r\([0-9]*\).*/\1/p'); [ "${1#base}" != "$1" ] && n=0   # base = round 0 on the monitor
    [ -n "$n" ] && [ -f $OUT/evals/$1/math.json ] && python3 $CODE/log_round.py eval --round $n --out $OUT --run $RUN --eval $OUT/evals/$1/math.json > /dev/null || true; }
# EVAL_ROUNDS="1 2": eval base and each listed round's adapter (restored by RESUME=1), no training.
# EVAL_K=4 (default, names *_quick) or 16 (names without suffix); EVAL_BASE=0 skips base.
if [ -n "${EVAL_ROUNDS:-}" ]; then
  K=${EVAL_K:-4}; SFX=$([ $K = 4 ] && echo _quick || echo "")
  [ "${EVAL_BASE:-1}" = 1 ] && { stage "eval (avg@$K): base"; ev base$SFX $BASE $K; }
  for r in $EVAL_ROUNDS; do
    [ -f $OUT/adapter_r$r/adapter_model.safetensors ] || { stage "EVAL FAILED (no adapter_r$r)"; exit 1; }
    stage "eval (avg@$K): round $r"; rm -rf /dev/shm/merged
    python3 $CODE/merge_lora.py --base $BASE --ckpt $OUT/adapter_r$r --out /dev/shm/merged > $W/merge_r$r.log 2>&1 \
      || { tail -5 $W/merge_r$r.log; stage "EVAL FAILED (merge r$r)"; exit 1; }
    ev r${r}$SFX /dev/shm/merged $K
  done
  stage "EVAL DONE"; exit 0
fi
# GDPO=1: self-rewarded GDPO rounds starting from an OPSE round (GDPO_FROM run, GDPO_FROM_ROUND adapter, merged), then a
# quick eval of the last good round. GDPO_SMOKE=1: 24 problems x 4 samples, 3 steps, no eval.
if [ "${GDPO:-0}" = 1 ]; then
  SRC=runs/${GDPO_FROM:-v3}/adapter_r${GDPO_FROM_ROUND:-2}
  hf download $REPO --repo-type dataset --include "$SRC/*" --local-dir /init > /dev/null 2>&1
  [ -f /init/$SRC/adapter_model.safetensors ] || { stage "GDPO FAILED (no $SRC)"; exit 1; }
  stage "merge start model ($SRC)"
  python3 $CODE/merge_lora.py --base $BASE --ckpt /init/$SRC --out /models/start > $W/start_merge.log 2>&1 \
    || { tail -5 $W/start_merge.log; stage "GDPO FAILED (start merge)"; exit 1; }
  export START=/models/start
  if [ "${GDPO_SMOKE:-0}" = 1 ]; then
    head -24 $CODE/data/pool.jsonl > $W/pool.jsonl
    ROUNDS=1 N=4 GA=8 MAXSTEPS=3 GEN_MAX=8192 MIN_AGREE=2 POOL=$W/pool.jsonl bash $CODE/gdpo_rounds.sh || exit 1
    stage "GDPO SMOKE DONE"; exit 0
  fi
  ROUNDS=${ROUNDS:-2} N=${OPSE_N:-8} GA=${OPSE_GA:-64} MAXSTEPS=-1 POOL=$CODE/data/pool.jsonl bash $CODE/gdpo_rounds.sh; rc=$?
  [ $rc = 0 ] || [ $rc = 3 ] || exit 1
  R=$(cat $W/last_round)
  [ "$R" -gt 0 ] || { stage "GDPO FAILED (no good round)"; exit 1; }
  stage "quick eval (avg@4)"; ev r${R}_quick /dev/shm/merged 4; stage "QUICK DONE"; exit 0
fi
if [ "${SMOKE:-0}" = 1 ]; then
  head -40 $CODE/data/pool.jsonl > $W/pool.jsonl
  ROUNDS=2 N=2 GA=8 MAXSTEPS=4 POOL=$W/pool.jsonl bash $CODE/opse_rounds.sh || exit 1
  stage "SMOKE DONE"; exit 0
fi
ROUNDS=${ROUNDS:-4} N=${OPSE_N:-4} GA=${OPSE_GA:-32} MAXSTEPS=-1 POOL=$CODE/data/pool.jsonl bash $CODE/opse_rounds.sh; rc=$?
# rc 3 = the health check stopped a later round before training it: evaluate the last good round instead of failing.
[ $rc = 0 ] || [ $rc = 3 ] || exit 1
# Evals are named by the last round, so a later resume to more rounds doesn't reuse a stale result.
R=$(cat $W/last_round)
stage "quick eval (avg@4)"; ev r${R}_quick /dev/shm/merged 4; [ "${EVAL_BASE:-1}" = 1 ] && ev base_quick $BASE 4; stage "QUICK DONE"
[ "${QUICK_ONLY:-0}" = 1 ] && exit 0
stage "full eval (avg@16)"; ev r${R} /dev/shm/merged 16; ev base $BASE 16; stage "ALL DONE"
