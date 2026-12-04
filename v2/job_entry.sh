#!/bin/bash
# HF Jobs entry (image public.ecr.aws/whitecircle/halo:hopper-1.3.0, bucket mounted at /outputs, code in /outputs/code).
# SMOKE=1: 2 tiny rounds (40 problems x 2 samples, 4 steps) to prove setup, frozen teacher, adapter continuation.
# Otherwise: ROUNDS rounds over the full pool, then quick (avg@4) and full (avg@16) evals of trained AND base.
set -uo pipefail
export CODE=${CODE:-/outputs/code} OUT=${OUT:-/outputs/${RUN:-run}} HF_HOME=/hfcache W=/work
mkdir -p $OUT $W /venvs; exec > >(tee -a $OUT/job.log) 2>&1
stage(){ echo "=== $* $(date -u +%H:%M:%S)"; }
stage "setup"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# The Halo image sets UV_SYSTEM_PYTHON=1, which makes uv ignore VIRTUAL_ENV and install into the system Python
# (where Halo's torch lives). Name the venv's interpreter explicitly.
( export UV_SYSTEM_PYTHON=0; uv venv -q --python 3.12 /venvs/vllm && uv pip install --python /venvs/vllm/bin/python "vllm==0.34.0" && \
  /venvs/vllm/bin/python -c "import vllm,torch;print('VLLM_OK',vllm.__version__,torch.__version__)" ) > $OUT/setup_vllm.log 2>&1 & PV=$!
( hf download mistralai/Ministral-3-8B-Instruct-2512-BF16 --exclude "*consolidated*" --local-dir /models/ministral > $OUT/setup_model.log 2>&1; echo MODEL_DONE >> $OUT/setup_model.log ) & PM=$!
git clone -q https://github.com/whitecircle/halo.git /halo && cd /halo && git checkout -q $(cat $CODE/halo_base_commit.txt) \
  && git apply $CODE/halo_opse_v2.diff && cd / || { stage "SETUP FAILED (halo)"; exit 1; }
export PYTHONPATH=/halo${PYTHONPATH:+:$PYTHONPATH}; pip show halo 2>/dev/null | grep -E "^(Version|Location|Editable)"; python3 -c "import halo, peft, torch; print('HALO_FILE', halo.__file__); from halo.configs.distillation import SDPGArguments as A; assert 'sdpg_frozen_teacher' in A.__dataclass_fields__; print('HALO_OK', halo.__file__, torch.__version__, peft.__version__)" || { stage "SETUP FAILED (import)"; exit 1; }
wait $PV $PM; grep -q VLLM_OK $OUT/setup_vllm.log && grep -q MODEL_DONE $OUT/setup_model.log || { tail -5 $OUT/setup_*.log; stage "SETUP FAILED (vllm/model)"; exit 1; }
export BASE=/models/ministral
if [ "${SMOKE:-0}" = 1 ]; then
  head -40 $CODE/data/pool.jsonl > $W/pool.jsonl
  ROUNDS=2 N=2 GA=8 MAXSTEPS=4 POOL=$W/pool.jsonl bash $CODE/opse_rounds.sh || exit 1
  stage "SMOKE DONE"; exit 0
fi
ROUNDS=${ROUNDS:-4} N=${N:-4} GA=${GA:-32} MAXSTEPS=-1 POOL=$CODE/data/pool.jsonl bash $CODE/opse_rounds.sh || exit 1
cd $CODE
ev(){ [ -f $OUT/evals/$1/math.json ] && { echo "[resume] $1 eval exists, skipping"; grep "\[eval\]" $OUT/evals/$1.log; return; }
    /venvs/vllm/bin/python eval_math.py --model $2 --data data/math_all.jsonl --k $3 --seeds 17 --max-tokens 16384 \
        --dump $OUT/evals/$1/math_dump.jsonl --out $OUT/evals/$1/math.json > $OUT/evals/$1.log 2>&1;
      python3 score_math.py $OUT/evals/$1/math_dump.jsonl >> $OUT/evals/$1.log 2>&1; grep "\[eval\]" $OUT/evals/$1.log; }
mkdir -p $OUT/evals/{v2_quick,base_quick,v2,base}
stage "quick eval (avg@4)"; ev v2_quick /dev/shm/merged 4; ev base_quick $BASE 4; stage "QUICK DONE"
stage "full eval (avg@16)"; ev v2 /dev/shm/merged 16; ev base $BASE 16; stage "ALL DONE"
