#!/bin/bash
# OPSE v2 outer loop on one GPU: for each round, fresh rollouts from the current student (vLLM), then one Halo
# distillation pass that CONTINUES the same LoRA on the unchanged base (HALO_INIT_ADAPTER), then merge for the next
# round's sampler. Stops with "ROUNDS FAILED" on any error, a collapse alarm, or a looping greedy sample.
# Env: TRAIN_CFG (default train_v2.yaml), GEN_MAX (rollout token budget, default 8192), GEN_ARGS (extra gen_round.py flags), BASE (model dir), W (work dir), ROUNDS, N (samples/problem), GA, MAXSTEPS (-1 = full epoch), POOL, CODE, OUT
set -uo pipefail
stage(){ echo "=== $* $(date -u +%H:%M:%S)"; }
fail(){ echo "!!! $*"; stage "ROUNDS FAILED"; exit 1; }
ADAPTER=""; SAMPLER=$BASE; START=0
# Resume: skip rounds whose adapter is already in $OUT (restored from the HF repo by hf_job.sh), rebuild the sampler.
for r in $(seq 1 $ROUNDS); do [ -f $OUT/adapter_r$r/adapter_model.safetensors ] && START=$r || break; done
if [ $START -gt 0 ]; then
  ADAPTER=$OUT/adapter_r$START; stage "RESUME after round $START (adapter $ADAPTER)"
  rm -rf /dev/shm/merged; python3 $CODE/merge_lora.py --base $BASE --ckpt $ADAPTER --out /dev/shm/merged > $W/resume_merge.log 2>&1 \
      || { tail -5 $W/resume_merge.log; fail "resume merge"; }
  SAMPLER=/dev/shm/merged
fi
for r in $(seq $((START+1)) $ROUNDS); do
  R=$W/r$r; mkdir -p $R
  stage "[round $r] rollouts from $SAMPLER"
  /venvs/vllm/bin/python $CODE/gen_round.py --model $SAMPLER --pool $POOL --n $N --seed $((1000+r)) \
      --max-tokens ${GEN_MAX:-8192} ${GEN_ARGS:-} --out $R/rollouts.jsonl --report $R/gen_report.json || fail "generation r$r"
  cp $R/gen_report.json $OUT/r${r}_gen_report.json   # keep the report even if the health check stops the run
  python3 - "$R/gen_report.json" <<'PY' || fail "round $r sampler looks collapsed"
import json,sys; r=json.load(open(sys.argv[1]))
loop = r.get("greedy_looping_frac", float(r["max_greedy_repetition"] > 0.5))
print("[health] completion", r["completion_rate"], "mean_tokens", r["mean_tokens"], "greedy_looping", loop,
      "max_rep", r["max_greedy_repetition"])
sys.exit(1 if loop > 0.25 or r["completion_rate"] < 0.3 else 0)
PY
  WARM=$([ $r -eq 1 ] && echo 5 || echo 0)
  sed -e "s|__MODEL__|$BASE|" -e "s|__DATA__|$R/rollouts.jsonl|" -e "s|__OUT__|$R/lora|" -e "s|__WARMUP__|$WARM|" \
      -e "s|__MAXSTEPS__|$MAXSTEPS|" -e "s|__SEED__|$r|" -e "s|__GA__|$GA|" $CODE/${TRAIN_CFG:-train_v2.yaml} > $R/train.yaml
  stage "[round $r] distill (init adapter: ${ADAPTER:-none})"
  (cd /halo && HALO_INIT_ADAPTER=$ADAPTER PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
     torchrun --standalone --nproc_per_node=1 scripts/training/distillation/self_distill.py $R/train.yaml) \
     > $R/train.log 2>&1 || { tail -30 $R/train.log; fail "training r$r"; }
  grep -o "'sft_loss': '[0-9.]*'" $R/train.log | sed -n '1p;$p' | tr '\n' ' '; echo "(first/last sft_loss)"
  ADAPTER=$(ls -d $R/lora/checkpoint-* | sort -V | tail -1)
  [ -f $ADAPTER/adapter_model.safetensors ] || fail "no adapter r$r"
  stage "[round $r] merge"
  rm -rf /dev/shm/merged; python3 $CODE/merge_lora.py --base $BASE --ckpt $ADAPTER --out /dev/shm/merged > $R/merge.log 2>&1 \
      || { tail -5 $R/merge.log; fail "merge r$r"; }
  SAMPLER=/dev/shm/merged
  rm -rf $OUT/adapter_r$r; cp -r $ADAPTER $OUT/adapter_r$r
  for f in $R/*.json $R/*.log; do cp $f $OUT/r${r}_$(basename $f); done
  [ -n "${REPO:-}" ] && { hf upload $REPO $OUT runs/$RUN --repo-type dataset --commit-message "round $r done" > /dev/null 2>&1 \
      && echo "[sync] round $r uploaded" || echo "[sync] round $r upload FAILED (periodic sync will retry)"; }
done
echo $ADAPTER > $W/final_adapter.txt
stage "ROUNDS DONE"
