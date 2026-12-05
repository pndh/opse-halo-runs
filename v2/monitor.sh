#!/bin/bash
# Local view of OPSE runs on HF Jobs. Usage: ./monitor.sh RUN [RUN...]
# Pulls each run's rounds.jsonl, job.log tail and Trackio DB (synced from the job every 5 min) from the HF results repo,
# prints the round table, then opens the Trackio dashboard (projects opse-<RUN>). Re-run to refresh.
set -euo pipefail
REPO=${REPO:-pndhpndh/opse-v2}; DIR=${MONITOR_DIR:-$HOME/.cache/opse-monitor}; VENV=$DIR/venv
[ -x $VENV/bin/trackio ] || { python3 -m venv $VENV && $VENV/bin/pip install -q "trackio==0.46.0"; }
mkdir -p $DIR/trackio
for RUN in "$@"; do
  hf download $REPO --repo-type dataset --include "runs/$RUN/rounds.jsonl" "runs/$RUN/job.log" "runs/$RUN/trackio/*" \
    --local-dir $DIR/pull > /dev/null
  P=$DIR/pull/runs/$RUN
  [ -d $P/trackio ] && cp -r $P/trackio/. $DIR/trackio/
  echo "== $RUN: $(grep '^===' $P/job.log 2>/dev/null | tail -1)"
  [ -f $P/rounds.jsonl ] && python3 - $P/rounds.jsonl <<'PY'
import json, sys
for l in open(sys.argv[1]):
    r = json.loads(l); keep = {k.split("/")[-1]: v for k, v in r.items() if k not in ("round", "stage", "alert")}
    short = {k: round(v, 3) if isinstance(v, float) else v for k, v in keep.items() if not k.endswith(("_first", "_mean"))}
    print(f"  r{r['round']} {r['stage']:6}", short, "ALERT: " + r["alert"] if r.get("alert") else "")
PY
done
[ "${NO_DASH:-0}" = 1 ] || TRACKIO_DIR=$DIR/trackio exec $VENV/bin/trackio show
