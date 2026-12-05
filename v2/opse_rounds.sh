#!/bin/bash
# OPSE v2 outer loop on one GPU: for each round, fresh rollouts from the current student (vLLM), then one Halo
# distillation pass that CONTINUES the same LoRA on the unchanged base (HALO_INIT_ADAPTER), then merge for the next
# round's sampler. Stops with "ROUNDS FAILED" (exit 1) on any error or a collapse alarm, and with exit 3 when a later
# round's rollouts fail the health check (the run keeps the rounds before it).
# Monitoring: log_round.py writes $OUT/rounds.jsonl and stops before training on a length runaway (LEN_ALARM,
# CANARY_ALARM); with TRACKIO=1, per-step and per-round curves also go to Trackio (local DB in $OUT/trackio).
# Env: TRAIN_CFG (default train_v2.yaml), GEN_MAX (rollout token budget, default 8192), GEN_ARGS (extra gen_round.py flags), BASE (model dir), W (work dir), ROUNDS, N (samples/problem), GA, MAXSTEPS (-1 = full epoch), POOL, CODE, OUT
set -uo pipefail
stage(){ echo "=== $* $(date -u +%H:%M:%S)"; }
fail(){ echo "!!! $*"; stage "ROUNDS FAILED"; exit 1; }
# Health stop: round r's rollouts look bad, so it is not trained; the last good round (r-1) stays in /dev/shm/merged.
halt(){ echo "!!! $*"; echo $((r-1)) > $W/last_round; stage "ROUNDS STOPPED after round $((r-1))"; exit 3; }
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
  python3 $CODE/log_round.py health --round $r --out $OUT --run $RUN || { [ $r -gt 1 ] && halt "round $r health check (see rounds.jsonl)" || fail "round 1 health check"; }
  WARM=$([ $r -eq 1 ] && echo 5 || echo 0)
  sed -e "s|__MODEL__|$BASE|" -e "s|__DATA__|$R/rollouts.jsonl|" -e "s|__OUT__|$R/lora|" -e "s|__WARMUP__|$WARM|" \
      -e "s|__MAXSTEPS__|$MAXSTEPS|" -e "s|__SEED__|$r|" -e "s|__GA__|$GA|" $CODE/${TRAIN_CFG:-train_v2.yaml} > $R/train.yaml
  if [ "${TRACKIO:-0}" = 1 ]; then   # per-step curves (loss, sft_loss, opd_loss, grad_norm) into the local Trackio DB
    sed -i 's|^report_to:.*|report_to: trackio|' $R/train.yaml
    printf 'project: %s\nrun_name: %s-r%s\n' "${TRACKIO_PROJECT:-opse-$RUN}" "$RUN" "$r" >> $R/train.yaml
  fi
  stage "[round $r] distill (init adapter: ${ADAPTER:-none})"
  (cd /halo && HALO_INIT_ADAPTER=$ADAPTER PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
     torchrun --standalone --nproc_per_node=1 scripts/training/distillation/self_distill.py $R/train.yaml) \
     > $R/train.log 2>&1 || { tail -30 $R/train.log; fail "training r$r"; }
  ADAPTER=$(ls -d $R/lora/checkpoint-* | sort -V | tail -1)
  [ -f $ADAPTER/adapter_model.safetensors ] || fail "no adapter r$r"
  stage "[round $r] merge"
  rm -rf /dev/shm/merged; python3 $CODE/merge_lora.py --base $BASE --ckpt $ADAPTER --out /dev/shm/merged > $R/merge.log 2>&1 \
      || { tail -5 $R/merge.log; fail "merge r$r"; }
  SAMPLER=/dev/shm/merged
  rm -rf $OUT/adapter_r$r; cp -r $ADAPTER $OUT/adapter_r$r
  for f in $R/*.json $R/*.log; do cp $f $OUT/r${r}_$(basename $f); done
  python3 $CODE/log_round.py train --round $r --out $OUT --run $RUN || true
  [ -n "${REPO:-}" ] && { hf upload $REPO $OUT runs/$RUN --repo-type dataset --commit-message "round $r done" > /dev/null 2>&1 \
      && echo "[sync] round $r uploaded" || echo "[sync] round $r upload FAILED (periodic sync will retry)"; }
done
echo $ADAPTER > $W/final_adapter.txt; echo $ROUNDS > $W/last_round
stage "ROUNDS DONE"
