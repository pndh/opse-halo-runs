"""avg@k on AMC23 / AIME24 / AIME25, as in the OPSE paper (temp 0.6, top-p 0.95, top-k 20, \\boxed{} answers).

Paper reference for Ministral-3-8B-Instruct-2512 base (avg@16, 3 seeds): AMC23 71.9, AIME24 37.8, AIME25 28.1.
Note: math-ai/amc23 has 40 problems; the paper's AMC23 may differ, so expect AMC23 not to match exactly.

Usage: python eval_math.py --model <path> [--lora <dir>] --data data/math_bench.jsonl --k 8 --seeds 17 --out x.json
"""

import argparse
import collections
import json
import re

STUDENT_SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."


def last_boxed(text):
    i = (text or "").rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = i + len("\\boxed{"), 1
    k = j
    while k < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        k += 1
    return text[j:k - 1] if depth == 0 else None


def norm(a):
    if a is None:
        return None
    a = a.strip().strip("$").replace("\\!", "").replace(",", "").replace(" ", "")
    a = re.sub(r"\\text\{[^}]*\}|\\(left|right)|\^\{?\\circ\}?|\\%|%", "", a)
    a = re.sub(r"\\[dt]?frac\{([^}]*)\}\{([^}]*)\}", r"(\1)/(\2)", a)
    try:
        return str(round(float(eval(a, {"__builtins__": {}}, {})), 6))  # numeric forms incl. fractions
    except Exception:
        return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--data", required=True)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--seeds", default="17")
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dump", default=None, help="jsonl of every completion, scored later by score_math.py")
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    rows = [json.loads(l) for l in open(args.data)]
    kw = dict(model=args.model, tokenizer_mode="hf", config_format="hf", load_format="safetensors",
              max_model_len=args.max_tokens + 2048, gpu_memory_utilization=0.88, limit_mm_per_prompt={"image": 0})
    lora = None
    if args.lora:
        from vllm.lora.request import LoRARequest
        kw.update(enable_lora=True, max_lora_rank=64)
        lora = LoRARequest("opse", 1, args.lora)
    llm = LLM(**kw)

    msgs = [[{"role": "user", "content": r["problem"] + STUDENT_SUFFIX}] for r in rows]
    report = {"model": args.model, "lora": args.lora, "k": args.k, "by_seed": {}}
    for seed in [int(s) for s in args.seeds.split(",")]:
        sp = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=args.max_tokens, n=args.k, seed=seed)
        outs = llm.chat(msgs, sp, lora_request=lora, use_tqdm=True)
        if args.dump:
            with open(args.dump, "a") as f:
                for i, (r, o) in enumerate(zip(rows, outs)):
                    f.write(json.dumps({"seed": seed, "idx": i, "bench": r["bench"], "answer": r["answer"],
                                        "completions": [c.text for c in o.outputs],
                                        "finish": [c.finish_reason for c in o.outputs]}) + "\n")
        acc = collections.defaultdict(list)
        for r, o in zip(rows, outs):
            g = norm(r["answer"])
            acc[r["bench"]].append(sum(norm(last_boxed(c.text)) == g for c in o.outputs) / len(o.outputs))
        res = {b: round(100 * sum(v) / len(v), 1) for b, v in acc.items()}
        res["avg"] = round(sum(res.values()) / len(res), 1)
        report["by_seed"][seed] = res
        print(f"[eval] {'lora' if args.lora else 'base'} seed={seed} avg@{args.k}: {res}")
    if args.out:
        json.dump(report, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
