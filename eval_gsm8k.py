"""Score a model on GSM8K test (greedy or sampled), optionally with a LoRA adapter. Runs in the vLLM env.

Usage: python eval_gsm8k.py --model <path> [--lora <adapter_dir>] --data gsm8k_test.jsonl --n 300 --seeds 0
"""

import argparse
import json
import re

SOLVE_SUFFIX = "\n\nSolve step by step. End with a final line of the form: #### <number>"
NUM_RE = re.compile(r"####\s*\$?\s*(-?[\d,]*\.?\d+)")


def extract(text):
    m = NUM_RE.findall(text or "")
    if not m:
        return None
    try:
        return round(float(m[-1].replace(",", "")), 4)
    except ValueError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    rows = [json.loads(l) for l in open(args.data)][: args.n]
    gold = [round(float(r["answer"].split("####")[-1].strip().replace(",", "")), 4) for r in rows]

    kw = dict(model=args.model, tokenizer_mode="hf", config_format="hf", load_format="safetensors",
              max_model_len=8192, gpu_memory_utilization=0.85, limit_mm_per_prompt={"image": 0})
    lora_req = None
    if args.lora:
        from vllm.lora.request import LoRARequest
        kw.update(enable_lora=True, max_lora_rank=64)
        lora_req = LoRARequest("opse", 1, args.lora)
    llm = LLM(**kw)

    msgs = [[{"role": "user", "content": r["question"] + SOLVE_SUFFIX}] for r in rows]
    results = {}
    for seed in [int(s) for s in args.seeds.split(",")]:
        sp = SamplingParams(temperature=args.temperature, top_p=1.0 if args.temperature == 0 else 0.95,
                            max_tokens=1500, seed=seed)
        outs = llm.chat(msgs, sp, lora_request=lora_req, use_tqdm=True)
        acc = sum(extract(o.outputs[0].text) == g for o, g in zip(outs, gold)) / len(gold)
        results[seed] = acc
        print(f"[eval] model={'lora:' + args.lora if args.lora else 'base'} seed={seed} n={len(gold)} acc={acc:.4f}")
    if args.out:
        json.dump({"lora": args.lora, "n": len(gold), "acc_by_seed": results}, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
