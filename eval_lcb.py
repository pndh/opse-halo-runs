"""LiveCodeBench code generation, generation side (vLLM env). Prompt format follows lcb_runner's generic chat
prompt. Writes completions; score with score_lcb.py (executes the code).

Usage: python eval_lcb.py --model <path> [--lora <dir>] --data data/lcb/test6.jsonl --n 4 --dump out.jsonl
"""

import argparse
import json

SYSTEM = ("You are an expert Python programmer. You will be given a question (problem specification) and will "
          "generate a correct Python program that matches the specification and passes all tests.")
FMT_STARTER = ("### Format: You will use the following starter code to write the solution to the problem and "
               "enclose your code within delimiters.\n```python\n{starter}\n```\n\n")
FMT_STDIN = ("### Format: Read the inputs from stdin solve the problem and write the answer to stdout (do not "
             "directly test on the sample inputs). Enclose your code within delimiters as follows. Ensure that when "
             "the python program runs, it reads the inputs, runs the algorithm and writes output to STDOUT.\n"
             "```python\n# YOUR CODE HERE\n```\n\n")


def prompt(r):
    fmt = FMT_STARTER.format(starter=r["starter_code"]) if r["starter_code"].strip() else FMT_STDIN
    return f"### Question:\n{r['question_content']}\n\n{fmt}### Answer: (use the provided format with backticks)\n\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--dump", required=True)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    rows = []
    with open(args.data) as f:
        for line in f:
            r = json.loads(line)
            rows.append({k: r[k] for k in ("question_id", "question_content", "starter_code", "difficulty",
                                           "platform", "contest_date")})
            if args.limit and len(rows) >= args.limit:
                break

    kw = dict(model=args.model, tokenizer_mode="hf", config_format="hf", load_format="safetensors",
              max_model_len=args.max_tokens + 4096, gpu_memory_utilization=0.88, limit_mm_per_prompt={"image": 0})
    lora = None
    if args.lora:
        from vllm.lora.request import LoRARequest
        kw.update(enable_lora=True, max_lora_rank=64)
        lora = LoRARequest("opse", 1, args.lora)
    llm = LLM(**kw)
    msgs = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt(r)}] for r in rows]
    sp = [SamplingParams(temperature=args.temperature, top_p=0.95, max_tokens=args.max_tokens, n=args.n,
                         seed=args.seed * 100003 + i) for i in range(len(rows))]
    outs = llm.chat(msgs, sp, lora_request=lora, use_tqdm=True)
    with open(args.dump, "w") as f:
        for r, o in zip(rows, outs):
            f.write(json.dumps({"question_id": r["question_id"], "difficulty": r["difficulty"],
                                "completions": [c.text for c in o.outputs],
                                "finish": [c.finish_reason for c in o.outputs]}) + "\n")
    print(f"[lcb-gen] {len(rows)} problems x {args.n} -> {args.dump}")


if __name__ == "__main__":
    main()
