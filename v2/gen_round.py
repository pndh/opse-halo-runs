"""One OPSE round's on-policy rollouts (vLLM venv). For every pool problem, n samples from the CURRENT student
(paper sampling: T=1.0, top-p 0.95, top-k 20), problem-only prompt. Writes Halo self-distillation rows
{messages:[user, assistant], hint, answer:""} for completed rollouts, plus a health report: completion rate,
length percentiles, and 16 greedy canaries at the full budget (repetition score, length, finished, answer).

--select majority_short (v4, label-free "shorter and correct"): per problem, the most common final \\boxed{} answer
among completed rollouts is taken as the pseudo-label when at least --min-agree rollouts and half of the completed ones
give it; only the --keep shortest rollouts with that answer are kept. Problems without such a majority are dropped.

Usage: python gen_round.py --model DIR --pool pool.jsonl --n 4 --seed S --max-tokens 8192 --out round.jsonl --report r.json
"""
import argparse, collections, json, re, statistics


def boxed(text):
    """The content of the last \\boxed{...} (nested braces allowed), or None."""
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth, out = i + 7, 1, []
    while j < len(text):
        ch = text[j]
        depth += (ch == "{") - (ch == "}")
        if depth == 0:
            return "".join(out)
        out.append(ch)
        j += 1
    return None


def norm(ans):
    """Loose canonical form so '27', '27.0', '$27$' and '\\text{27}' vote together."""
    a = re.sub(r"\\(text|mathrm|textbf)\{([^}]*)\}", r"\2", ans)
    a = re.sub(r"[\s$]|\\[,;!]|\\left|\\right", "", a).rstrip(".")
    a = a.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    return re.sub(r"^(-?\d+)\.0+$", r"\1", a)


def majority_short(cands, keep, min_agree):
    """cands: [(n_tokens, text)] of completed rollouts -> the `keep` shortest that agree with a clear majority."""
    votes = collections.Counter(norm(b) for _, t in cands if (b := boxed(t)) is not None)
    if not votes:
        return [], None
    ans, cnt = votes.most_common(1)[0]
    if cnt < min_agree or 2 * cnt < len(cands):
        return [], None
    agree = sorted((c for c in cands if (b := boxed(c[1])) is not None and norm(b) == ans), key=lambda c: c[0])
    return agree[:keep], (ans, cnt)


def repetition(text, n=20):
    """Share of repeated 20-char windows: ~0 for prose/math, -> 1 for loops like '---\\n---\\n'."""
    w = [text[i:i + n] for i in range(0, max(len(text) - n, 0), n)]
    return 0.0 if not w else 1 - len(set(w)) / len(w)


def main():
    ap = argparse.ArgumentParser()
    for a in ("--model", "--pool", "--out", "--report"):
        ap.add_argument(a, required=True)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--select", choices=["all", "majority_short"], default="all")
    ap.add_argument("--keep", type=int, default=2)
    ap.add_argument("--min-agree", type=int, default=3)
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    pool = [json.loads(l) for l in open(a.pool)]
    llm = LLM(model=a.model, tokenizer_mode="hf", config_format="hf", load_format="safetensors",
              max_model_len=a.max_tokens + 2048, gpu_memory_utilization=0.88, limit_mm_per_prompt={"image": 0},
              seed=a.seed)
    msgs = [[{"role": "user", "content": p["prompt"]}] for p in pool]
    sp = SamplingParams(n=a.n, temperature=1.0, top_p=0.95, top_k=20, max_tokens=a.max_tokens, seed=a.seed)
    outs = llm.chat(msgs, sp)
    rows, lens, done, voted, kept_lens = [], [], 0, 0, []
    for p, o in zip(pool, outs):
        cands = []
        for c in o.outputs:
            lens.append(len(c.token_ids))
            if c.finish_reason == "stop":
                done += 1
                cands.append((len(c.token_ids), c.text))
        if a.select == "majority_short":
            cands, maj = majority_short(cands, a.keep, a.min_agree)
            voted += maj is not None
        for n_tok, text in cands:
            kept_lens.append(n_tok)
            rows.append({"messages": [{"role": "user", "content": p["prompt"]},
                                      {"role": "assistant", "content": text}],
                         "hint": p["hint"], "answer": ""})
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    # Greedy canaries: the same 16 problems every round, greedy at the full rollout budget. A looping check (3 was too
    # noisy: one looping greedy sample is common even for the base model) and a fixed-input length probe: unlike the
    # sampled rollouts, a change in their length or finish rate across rounds comes from the model alone.
    greedy = llm.chat(msgs[:16], SamplingParams(temperature=0, max_tokens=a.max_tokens))
    g = [{"head": o.outputs[0].text[:300], "tail": o.outputs[0].text[-300:],
          "repetition": round(repetition(o.outputs[0].text), 3), "tokens": len(o.outputs[0].token_ids),
          "finished": o.outputs[0].finish_reason == "stop", "answer": boxed(o.outputs[0].text)} for o in greedy]
    rep = {"samples": len(lens), "completed": done, "completion_rate": round(done / max(len(lens), 1), 3),
           "mean_tokens": round(statistics.mean(lens), 1), "greedy": g,
           "select": a.select, "rows_kept": len(rows), "problems_with_majority": voted,
           "mean_tokens_kept": round(statistics.mean(kept_lens), 1) if kept_lens else 0,
           "max_greedy_repetition": max(x["repetition"] for x in g),
           "greedy_looping_frac": round(sum(x["repetition"] > 0.5 for x in g) / len(g), 3),
           "canary_finished_frac": round(sum(x["finished"] for x in g) / len(g), 3),
           "canary_mean_tokens": round(statistics.mean(x["tokens"] for x in g), 1),
           "p50_tokens": int(statistics.median(lens)), "p90_tokens": int(sorted(lens)[int(0.9 * (len(lens) - 1))])}
    json.dump(rep, open(a.report, "w"), indent=1)
    print("[gen]", json.dumps({k: v for k, v in rep.items() if k not in ("greedy", "greedy_looping_frac")}), "greedy_rep", rep["max_greedy_repetition"], "looping", rep["greedy_looping_frac"], flush=True)


if __name__ == "__main__":
    main()
