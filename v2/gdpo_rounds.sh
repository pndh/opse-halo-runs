#!/bin/bash
# Self-rewarded GDPO rounds (label-free), same shape as opse_rounds.sh: per round, N samples per pool problem from the
# current model (vLLM), GDPO rewards (gen_round.py --select gdpo), one Halo offline-GRPO pass that continues one LoRA on
# the START model (HALO_INIT_ADAPTER), merge for the next round's sampler. Exit 1 on error, 3 when the health check
# stops a later round (the rounds before it are kept).
# Env: START (model dir training starts from), W, ROUNDS, N, GA, MAXSTEPS, POOL, CODE, OUT, GEN_MAX (default 8192), RUN, REPO
set -uo pipefail
stage(){ echo "=== $* $(date -u +%H:%M:%S)"; }
fail(){ echo "!!! $*"; stage "ROUNDS FAILED"; exit 1; }
halt(){ echo "!!! $*"; echo $((r-1)) > $W/last_round; stage "ROUNDS STOPPED after round $((r-1))"; exit 3; }
GM=${GEN_MAX:-8192}; ADAPTER=""; SAMPLER=$START; S0=0
for r in $(seq 1 $ROUNDS); do [ -f $OUT/adapter_r$r/adapter_model.safetensors ] && S0=$r || break; done
if [ $S0 -gt 0 ]; then
  ADAPTER=$OUT/adapter_r$S0; stage "RESUME after round $S0"
  rm -rf /dev/shm/merged; python3 $CODE/merge_lora.py --base $START --ckpt $ADAPTER --out /dev/shm/merged > $W/resume_merge.log 2>&1 \
      || { tail -5 $W/resume_merge.log; fail "resume merge"; }
  SAMPLER=/dev/shm/merged
fi
for r in $(seq $((S0+1)) $ROUNDS); do
  R=$W/r$r; mkdir -p $R
  stage "[round $r] rollouts from $SAMPLER"
  /venvs/vllm/bin/python $CODE/gen_round.py --model $SAMPLER --pool $POOL --n $N --seed $((2000+r)) --max-tokens $GM \
      --select gdpo --min-agree ${MIN_AGREE:-3} --out $R/rollouts.jsonl --report $R/gen_report.json || fail "generation r$r"
  cp $R/gen_report.json $OUT/r${r}_gen_report.json
  python3 -c "import json;print('[gdpo]', json.load(open('$R/gen_report.json'))['gdpo'])"
  python3 $CODE/log_round.py health --round $r --out $OUT --run $RUN || { [ $r -gt 1 ] && halt "round $r health check" || fail "round 1 health check"; }
  # trainer input: only the three offline-GRPO columns (the analysis columns stay in rollouts.jsonl)
  python3 -c "
import json,sys
with open('$R/train.jsonl','w') as f:
    for l in open('$R/rollouts.jsonl'):
        d=json.loads(l); f.write(json.dumps({k:d[k] for k in ('prompt','completions','rewards')})+'\n')"
  WARM=$([ $r -eq 1 ] && [ -z "$ADAPTER" ] && echo 3 || echo 0)
  sed -e "s|__MODEL__|$START|" -e "s|__DATA__|$R/train.jsonl|" -e "s|__OUT__|$R/lora|" -e "s|__WARMUP__|$WARM|" \
      -e "s|__MAXSTEPS__|$MAXSTEPS|" -e "s|__SEED__|$r|" -e "s|__GA__|$GA|" -e "s|__GENMAX__|$GM|" $CODE/${TRAIN_CFG:-train_gdpo.yaml} > $R/train.yaml
  stage "[round $r] offline GRPO (GDPO rewards; init adapter: ${ADAPTER:-none})"
  (cd /halo && HALO_INIT_ADAPTER=$ADAPTER PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
     torchrun --standalone --nproc_per_node=1 scripts/training/grpo/offline.py $R/train.yaml) \
     > $R/train.log 2>&1 || { tail -40 $R/train.log; fail "training r$r"; }
  ADAPTER=$(ls -d $R/lora/checkpoint-* | sort -V | tail -1)
  [ -f $ADAPTER/adapter_model.safetensors ] || fail "no adapter r$r"
  stage "[round $r] merge"
  rm -rf /dev/shm/merged; python3 $CODE/merge_lora.py --base $START --ckpt $ADAPTER --out /dev/shm/merged > $R/merge.log 2>&1 \
      || { tail -5 $R/merge.log; fail "merge r$r"; }
  SAMPLER=/dev/shm/merged
  rm -rf $OUT/adapter_r$r; cp -r $ADAPTER $OUT/adapter_r$r
  for f in $R/*.json $R/*.log; do cp $f $OUT/r${r}_$(basename $f); done
  gzip -c $R/rollouts.jsonl > $OUT/r${r}_rollouts.jsonl.gz
  python3 $CODE/log_round.py train --round $r --out $OUT --run $RUN || true
  [ -n "${REPO:-}" ] && { hf upload $REPO $OUT runs/$RUN --repo-type dataset --commit-message "round $r done" > /dev/null 2>&1 \
      && echo "[sync] round $r uploaded" || echo "[sync] round $r upload FAILED"; }
done
echo $ROUNDS > $W/last_round
stage "ROUNDS DONE"
