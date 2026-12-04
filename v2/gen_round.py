"""One OPSE round's on-policy rollouts (vLLM venv). For every pool problem, n samples from the CURRENT student
(paper sampling: T=1.0, top-p 0.95, top-k 20), problem-only prompt. Writes Halo self-distillation rows
{messages:[user, assistant], hint, answer:""} for completed rollouts, plus a health report: completion rate,
mean length, and greedy answers to 3 problems with a repetition score (a collapsed model loops).

Usage: python gen_round.py --model DIR --pool pool.jsonl --n 4 --seed S --max-tokens 8192 --out round.jsonl --report r.json
"""
import argparse, json, statistics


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
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    pool = [json.loads(l) for l in open(a.pool)]
    llm = LLM(model=a.model, tokenizer_mode="hf", config_format="hf", load_format="safetensors",
              max_model_len=a.max_tokens + 2048, gpu_memory_utilization=0.88, limit_mm_per_prompt={"image": 0},
              seed=a.seed)
    msgs = [[{"role": "user", "content": p["prompt"]}] for p in pool]
    sp = SamplingParams(n=a.n, temperature=1.0, top_p=0.95, top_k=20, max_tokens=a.max_tokens, seed=a.seed)
    outs = llm.chat(msgs, sp)
    rows, lens, done = [], [], 0
    for p, o in zip(pool, outs):
        for c in o.outputs:
            lens.append(len(c.token_ids))
            if c.finish_reason == "stop":
                done += 1
                rows.append({"messages": [{"role": "user", "content": p["prompt"]},
                                          {"role": "assistant", "content": c.text}],
                             "hint": p["hint"], "answer": ""})
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    greedy = llm.chat(msgs[:3], SamplingParams(temperature=0, max_tokens=2048))
    g = [{"head": o.outputs[0].text[:300], "repetition": round(repetition(o.outputs[0].text), 3)} for o in greedy]
    rep = {"samples": len(lens), "completed": done, "completion_rate": round(done / max(len(lens), 1), 3),
           "mean_tokens": round(statistics.mean(lens), 1), "greedy": g,
           "max_greedy_repetition": max(x["repetition"] for x in g)}
    json.dump(rep, open(a.report, "w"), indent=1)
    print("[gen]", json.dumps({k: v for k, v in rep.items() if k != "greedy"}), "greedy_rep", rep["max_greedy_repetition"], flush=True)


if __name__ == "__main__":
    main()
