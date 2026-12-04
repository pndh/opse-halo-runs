#!/bin/bash
# HF Jobs wrapper: code comes from the private dataset repo (downloaded by the job command), results go back to
# runs/$RUN in the same repo every 5 minutes and once more at exit (success or failure). Needs HF_TOKEN (secret).
export REPO=pndhpndh/opse-v2 RUN=${RUN:-smoke} CODE=/opse/code OUT=/out/${RUN:-smoke}
mkdir -p $OUT
if [ "${RESUME:-0}" = 1 ]; then   # pull the previous attempt's outputs (adapters, evals, logs) back into $OUT
  hf download $REPO --repo-type dataset --include "runs/${RESUME_FROM:-$RUN}/*" --local-dir /prev > /dev/null 2>&1 && cp -r /prev/runs/${RESUME_FROM:-$RUN}/. $OUT/ \
    && echo "[hf_job] resumed: $(ls $OUT | tr '\n' ' ')" || echo "[hf_job] nothing to resume for $RUN"
fi
sync(){ hf upload $REPO $OUT runs/$RUN --repo-type dataset --commit-message "sync $RUN" > /tmp/sync.log 2>&1 || tail -2 /tmp/sync.log; }
( while sleep 300; do sync; done ) & SYNC=$!
bash $CODE/job_entry.sh; rc=$?
kill $SYNC; echo "exit code $rc" >> $OUT/job.log; sync; echo "[hf_job] final sync done rc=$rc"; exit $rc
