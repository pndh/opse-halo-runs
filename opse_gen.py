"""OPSE round, data side (vLLM env). Follows arXiv:2612.00577 (OPSE), scaled down; see deviations below.

Paper pipeline per round: (1) GRPO-train the synthesizer, (2) sample a problem bank and dedup/filter,
(3) select the ~20% of pairs with the lowest hint-induced KL on 512-token student prefixes,
(4) on-policy self-distillation: unhinted student rollouts, hinted frozen teacher, pure distillation loss.

This script does (2) and (3)-lite and writes student rollouts for (4):
  - synthesizer = the current model, NOT GRPO-trained (paper ablation "synthesizer at initial weights":
    57.6 vs 59.0 full OPSE vs 55.7 base on Qwen3-4B)
  - validity filters from the paper (format, lengths, hint must not state the answer)
  - dedup by word-Jaccard (paper also uses embedding cosine)
  - selection: lowest-KL selection is not implemented yet -> keeps all valid pairs (paper's random-20% ablation
    scored 56.7); --keep-frac with random choice is available
  - student rollouts: n per problem from the CURRENT model, UNHINTED, all kept (no correctness filter, no answers)

Usage: python opse_gen.py --model <path> [--lora <dir>] --out run/round1.jsonl --n-gen 2000 --n-rollouts 8
"""

import argparse
import json
import math
import random
import re

SYNTH_SYSTEM = """You are a mathematics problem setter and tutor. Create ONE new, challenging mathematics problem and a tutor hint for it.

Problem requirements:
- Self-contained, with exactly one final answer that is a number or a short closed-form expression.
- It must need several non-obvious reasoning steps; aim for a difficulty that fewer than 30% of advanced high-school students could solve.
- It may come from any field of mathematics. No proofs, no multi-part questions.

Hint requirements:
- Tutor guidance for a student: the key idea or lemma, a plan, likely traps, or useful intermediate results.
- Do NOT state the final answer, do NOT use \\boxed{}, do NOT write "the answer is" or "final answer". Stop before the last computation.

Output exactly this format and nothing else:
<problem>...</problem>
<hint>...</hint>"""
SYNTH_USER = "Generate one new, challenging mathematical problem and its tutor hint now."

STUDENT_SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."

PROB_RE = re.compile(r"<problem>(.*?)</problem>", re.S)
HINT_RE = re.compile(r"<hint>(.*?)</hint>", re.S)
BANNED_IN_HINT = re.compile(r"\\boxed|the answer is|final answer", re.I)


def parse(text):
    p, h = PROB_RE.search(text or ""), HINT_RE.search(text or "")
    if not p or not h:
        return None
    p, h = p.group(1).strip(), h.group(1).strip()
    if not (80 <= len(p) <= 2000):
        return None
    if BANNED_IN_HINT.search(h) or not (60 <= len(h) <= 6000):
        return None
    if re.search(r"\(a\)|\(b\)|\bpart \(|prove that|show that", p, re.I):
        return None
    return {"problem": p, "hint": h}


def words(s):
    return set(re.findall(r"[a-z0-9]+", s.lower()))


# Teacher context exactly as Halo renders it (sdpg_hint_template appended to the last user turn).
TEACHER_HINT = ("\n\nHere is a reference solution to this problem:\n=== Reference Solution Begin ===\n{hint}\n"
                "=== Reference Solution End ===\nAfter reading the reference solution above, make sure you understand "
                "the reasoning behind each step.")


def _topk_kl(t_top, s_top):
    """Teacher-weighted KL over the union of two top-k logprob dicts, each renormalized over the union.
    A token missing from one side's top-k gets that side's smallest listed logprob minus 1 (an approximation:
    vLLM returns top-k only)."""
    union = set(t_top) | set(s_top)
    t_floor, s_floor = min(t_top.values()) - 1.0, min(s_top.values()) - 1.0
    tl = {v: t_top.get(v, t_floor) for v in union}
    sl = {v: s_top.get(v, s_floor) for v in union}
    tz = math.log(sum(math.exp(x) for x in tl.values()))
    sz = math.log(sum(math.exp(x) for x in sl.values()))
    return sum(math.exp(tl[v] - tz) * ((tl[v] - tz) - (sl[v] - sz)) for v in union)


def select_lowkl(llm, lora, kept, args, k_sel=4, prefix_len=512, top=16):
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    tok = llm.get_tokenizer()
    stu_msgs = [[{"role": "user", "content": p["problem"] + STUDENT_SUFFIX}] for p in kept]
    sp = [SamplingParams(temperature=1.0, top_p=0.95, top_k=20, max_tokens=prefix_len, n=k_sel, logprobs=top,
                         seed=args.seed * 100003 + 90000 + i) for i in range(len(kept))]
    outs = llm.chat(stu_msgs, sp, lora_request=lora, use_tqdm=True)

    t_prompts, owners = [], []
    for i, (p, o) in enumerate(zip(kept, outs)):
        t_ids = tok.apply_chat_template(
            [{"role": "user", "content": p["problem"] + STUDENT_SUFFIX + TEACHER_HINT.format(hint=p["hint"])}],
            add_generation_prompt=True, tokenize=True)
        for c in o.outputs:
            if len(c.token_ids) < 2:
                continue
            t_prompts.append((TokensPrompt(prompt_token_ids=list(t_ids) + list(c.token_ids)), len(t_ids), c))
            owners.append(i)
    t_outs = llm.generate([tp for tp, _, _ in t_prompts], SamplingParams(max_tokens=1, prompt_logprobs=top),
                          lora_request=lora, use_tqdm=True)
    per_prob = [[] for _ in kept]
    for (tp, plen, c), to, i in zip(t_prompts, t_outs, owners):
        deltas = []
        for j, s_lp in enumerate(c.logprobs):
            t_lp = to.prompt_logprobs[plen + j]
            if not t_lp or not s_lp:
                continue
            t_top = {v: lp.logprob for v, lp in t_lp.items()}
            s_top = {v: lp.logprob for v, lp in s_lp.items()}
            deltas.append(_topk_kl(t_top, s_top))
        if deltas:
            per_prob[i].append(sum(deltas) / len(deltas))
    scored = [(sum(d) / len(d), p) for d, p in zip(per_prob, kept) if d]
    scored.sort(key=lambda x: x[0])
    n_keep = max(1, int(len(scored) * args.keep_frac))
    for d, p in scored:
        p["hint_kl"] = d
    if scored:
        print(f"[select] hint-KL over {len(scored)} pairs: min {scored[0][0]:.4f} median "
              f"{scored[len(scored)//2][0]:.4f} max {scored[-1][0]:.4f}; keeping lowest {n_keep}")
    return [p for _, p in scored[:n_keep]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-gen", type=int, default=2000)
    ap.add_argument("--max-problems", type=int, default=400)
    ap.add_argument("--keep-frac", type=float, default=1.0)
    ap.add_argument("--n-rollouts", type=int, default=8)
    ap.add_argument("--max-response-tokens", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--select-lowkl", action="store_true",
                    help="paper step 3: keep the keep-frac of pairs whose hint shifts the model least on 512-token "
                         "unhinted prefixes (top-16 union KL, teacher-weighted)")
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    random.seed(args.seed)
    kw = dict(model=args.model, tokenizer_mode="hf", config_format="hf", load_format="safetensors",
              max_model_len=args.max_response_tokens + 2048, gpu_memory_utilization=0.88,
              limit_mm_per_prompt={"image": 0}, seed=args.seed)
    lora = None
    if args.lora:
        from vllm.lora.request import LoRARequest
        kw.update(enable_lora=True, max_lora_rank=64)
        lora = LoRARequest("cur", 1, args.lora)
    llm = LLM(**kw)

    # (2) problem bank from the synthesizer
    synth_msgs = [[{"role": "system", "content": SYNTH_SYSTEM}, {"role": "user", "content": SYNTH_USER}]] * args.n_gen
    # one seed PER REQUEST: a shared per-request seed makes every identical prompt return the same sample
    sp = [SamplingParams(temperature=1.0, top_p=1.0, max_tokens=3072, seed=args.seed * 100003 + i)
          for i in range(args.n_gen)]
    outs = llm.chat(synth_msgs, sp, lora_request=lora, use_tqdm=True)
    parsed = [parse(o.outputs[0].text) for o in outs]
    with open(args.out.replace(".jsonl", "_synth_raw.jsonl"), "w") as f:
        for o in outs:
            f.write(json.dumps({"text": o.outputs[0].text}) + "\n")
    valid = [p for p in parsed if p]
    print(f"[bank] {len(valid)}/{args.n_gen} valid problem+hint pairs")

    kept, kept_words = [], []
    for p in valid:
        w = words(p["problem"])
        if any(len(w & kw_) / max(1, len(w | kw_)) > 0.7 for kw_ in kept_words):
            continue
        kept.append(p)
        kept_words.append(w)
    print(f"[dedup] {len(kept)} after Jaccard<=0.7 dedup")

    random.shuffle(kept)
    if args.select_lowkl:
        kept = select_lowkl(llm, lora, kept, args)
    else:
        kept = kept[: max(1, int(len(kept) * args.keep_frac))]
    kept = kept[: args.max_problems]
    print(f"[select] {len(kept)} problems used this round ({'low-KL' if args.select_lowkl else 'random'})")

    # (4) on-policy student rollouts, unhinted, all kept
    stu_msgs = [[{"role": "user", "content": p["problem"] + STUDENT_SUFFIX}] for p in kept]
    sp = [SamplingParams(temperature=1.0, top_p=0.95, top_k=20, max_tokens=args.max_response_tokens,
                         n=args.n_rollouts, seed=args.seed * 100003 + 50000 + i) for i in range(len(kept))]
    outs = llm.chat(stu_msgs, sp, lora_request=lora, use_tqdm=True)
    rows, trunc = [], 0
    for p, o in zip(kept, outs):
        for c in o.outputs:
            if c.finish_reason != "stop":
                trunc += 1
                continue  # paper requires completed responses
            rows.append({"messages": [{"role": "user", "content": p["problem"] + STUDENT_SUFFIX},
                                      {"role": "assistant", "content": c.text}],
                         "hint": p["hint"], "answer": ""})
    print(f"[rollouts] {len(rows)} completed student responses ({trunc} truncated, dropped)")

    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(args.out.replace(".jsonl", "_bank.jsonl"), "w") as f:
        for p in kept:
            f.write(json.dumps(p) + "\n")


if __name__ == "__main__":
    main()
