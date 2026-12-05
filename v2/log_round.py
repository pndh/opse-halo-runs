"""Round-level monitor for OPSE (system python). One summary row per round -> $OUT/rounds.jsonl, plus the same row to
Trackio (project "opse-<RUN>", run "<RUN>-rounds", step = round) when TRACKIO=1 and trackio imports. Trackio runs in local mode
(its SQLite under TRACKIO_DIR, which the job keeps in $OUT so the 5-minute sync ships it; a hosted Gradio Space needs HF
PRO). View with monitor.sh. Never fails
the run: Trackio errors are printed and ignored.

Modes:
  health  --round R : after rollouts, before training. Compares this round's rollouts and greedy canaries with round 1's
                      and exits 1 (stop before training on a bad round) on looping, low completion, or a length runaway.
  train   --round R : after training, adds the train log's loss / grad-norm summary to the row.
  eval    --round R --eval math.json : adds an eval's accuracies.

Length-runaway alarm (the failure that ended v2 and v3 at round 3; rollouts are capped at GEN_MAX, so the mean length
saturates and the completion rate is the signal): stop when completion < LEN_ALARM (default 0.6) x round 1's, or when
the greedy canaries finish less than CANARY_ALARM (default 0.5) x as often as round 1's. Calibration: v3 round 3 had
completion 0.291 vs 0.538 in round 1 (ratio 0.54, would stop); its round 2 had 0.647 (1.20, fine).
"""
import argparse, ast, json, os, re, statistics, sys


def train_summary(path):
    """First/last/mean of the per-step dicts the HF Trainer prints into train.log."""
    steps = []
    for line in open(path, errors="replace"):
        m = re.search(r"\{'loss'.*\}", line)
        if m:
            try:
                steps.append({k: float(v) for k, v in ast.literal_eval(m.group(0)).items() if not k.startswith("parallelism")})
            except (ValueError, SyntaxError):
                pass
    if not steps:
        return {}
    out = {"train/steps": len(steps)}
    for k in ("sft_loss", "opd_loss", "grad_norm"):
        v = [s[k] for s in steps if k in s]
        if v:
            out[f"train/{k}_first"], out[f"train/{k}_last"], out[f"train/{k}_mean"] = v[0], v[-1], statistics.mean(v)
    neg = [s["opd_loss"] for s in steps if "opd_loss" in s]
    if neg:
        out["train/opd_negative_frac"] = sum(x < 0 for x in neg) / len(neg)
    return out


def gen_summary(rep):
    keys = ("completion_rate", "mean_tokens", "mean_tokens_kept", "rows_kept", "greedy_looping_frac",
            "canary_finished_frac", "canary_mean_tokens", "p50_tokens", "p90_tokens")
    return {f"gen/{k}": rep[k] for k in keys if k in rep}


def to_trackio(run, row, step, alert=None):
    if os.environ.get("TRACKIO", "0") != "1":
        return
    try:
        import trackio
        trackio.init(project=os.environ.get("TRACKIO_PROJECT", f"opse-{run}"), name=f"{run}-rounds", resume="allow",
                     auto_log_gpu=False)
        trackio.log({k: v for k, v in row.items() if isinstance(v, (int, float))}, step=step)
        if alert:
            trackio.alert(title=f"{run} round {step} stopped", text=alert, level="error")
        trackio.finish()
    except Exception as e:  # monitoring must never kill a paid run
        print(f"[monitor] trackio failed: {type(e).__name__}: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["health", "train", "eval"])
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--out", default=os.environ.get("OUT", "."))
    ap.add_argument("--run", default=os.environ.get("RUN", "run"))
    ap.add_argument("--eval")
    a = ap.parse_args()
    r, row, alert = a.round, {"round": a.round, "stage": a.mode}, None

    if a.mode == "health":
        rep = json.load(open(f"{a.out}/r{r}_gen_report.json"))
        row.update(gen_summary(rep))
        loop = rep.get("greedy_looping_frac", float(rep["max_greedy_repetition"] > 0.5))
        problems = []
        if loop > 0.25:
            problems.append(f"greedy looping {loop:.2f} > 0.25")
        if rep["completion_rate"] < 0.3:
            problems.append(f"completion {rep['completion_rate']:.2f} < 0.3")
        first = f"{a.out}/r1_gen_report.json"
        if r > 1 and os.path.exists(first):
            r1 = json.load(open(first))
            ratio = rep["completion_rate"] / max(r1["completion_rate"], 1e-6)
            row["gen/completion_vs_r1"] = round(ratio, 3)
            if ratio < float(os.environ.get("LEN_ALARM", 0.6)):
                problems.append(f"length runaway: completion {rep['completion_rate']:.3f} is {ratio:.2f}x round 1's")
            if "canary_finished_frac" in rep and "canary_finished_frac" in r1:
                cr = rep["canary_finished_frac"] / max(r1["canary_finished_frac"], 1e-6)
                row["gen/canary_vs_r1"] = round(cr, 3)
                if cr < float(os.environ.get("CANARY_ALARM", 0.5)):
                    problems.append(f"length runaway: greedy canaries finish {cr:.2f}x as often as round 1")
        if problems:
            alert = "; ".join(problems)
        print(f"[health r{r}]", json.dumps({k: v for k, v in row.items() if k != "stage"}), "->", alert or "ok", flush=True)
    elif a.mode == "train":
        row.update(train_summary(f"{a.out}/r{r}_train.log"))
        print(f"[train r{r}]", json.dumps(row), flush=True)
    else:
        acc = json.load(open(a.eval))["by_seed"]
        for seed, d in acc.items():
            row.update({f"eval/{k}": v for k, v in d.items()})
        print(f"[eval r{r}]", json.dumps(row), flush=True)

    with open(f"{a.out}/rounds.jsonl", "a") as f:
        f.write(json.dumps({**row, "alert": alert}) + "\n")
    to_trackio(a.run, row, r, alert)
    sys.exit(1 if alert else 0)


if __name__ == "__main__":
    main()
