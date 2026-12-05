"""Upload OPSE quick-eval answers (avg@4, seed 17, 16k-token budget) to Docent: one AgentRun per sampled answer.

Usage: python ingest_evals.py DUMP_DIR [--dry]
DUMP_DIR holds runs/<run>/evals/<name>/math_dump.jsonl pulled from the HF repo pndhpndh/opse-v2.
Correctness uses the same math-verify check as score_math.py.
"""
import json, sys
from pathlib import Path

from docent import Docent
from docent.data_models import AgentRun, Transcript
from docent.data_models.chat import check_agent_runs, format_check_report, parse_chat_message
from math_verify import parse, verify

HERE = Path(__file__).resolve().parent
SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
MODELS = {  # model label -> dump path under DUMP_DIR, and the avg@4 / avg@16 we report
    "base": "runs/full/evals/base_quick/math_dump.jsonl",
    "v2_r2": "runs/full/evals/r2_quick/math_dump.jsonl",
    "v3_r2": "runs/v3/evals/r2_quick/math_dump.jsonl",
    "v4_r2": "runs/v4/evals/r2_quick/math_dump.jsonl",
}
DESCRIPTION = {
    "base": "Ministral-3-8B-Instruct-2512, no training",
    "v2_r2": "OPSE v2, 2 rounds (frozen-base teacher with hint)",
    "v3_r2": "OPSE v3, 2 rounds (teacher hint also asks for concise solutions) - best model",
    "v4_r2": "OPSE v4, 2 rounds (rollouts filtered to majority answer, shortest kept)",
}


def last_boxed(text):
    i = (text or "").rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = i + 7, 1
    while j < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        j += 1
    return text[i:j] if depth == 0 else None


def main():
    root, dry = Path(sys.argv[1]), "--dry" in sys.argv
    problems = [json.loads(l) for l in open(HERE.parent / "data/math_all.jsonl")]
    runs, gold = [], {}
    for model, rel in MODELS.items():
        for line in open(root / rel):
            r = json.loads(line)
            prob = problems[r["idx"]]
            assert prob["answer"] == r["answer"] and prob["bench"] == r["bench"], (model, r["idx"])
            g = gold.setdefault(r["answer"], parse("$" + r["answer"] + "$"))
            for k, (text, fin) in enumerate(zip(r["completions"], r["finish"])):
                b = last_boxed(text)
                try:
                    ok = bool(b) and bool(verify(g, parse(b)))
                except Exception:
                    ok = False
                msgs = [parse_chat_message({"role": "user", "content": prob["problem"] + SUFFIX}),
                        parse_chat_message({"role": "assistant", "content": text})]
                runs.append(AgentRun(
                    name=f"{model} {r['bench']}#{r['idx']} s{k}",
                    transcripts=[Transcript(messages=msgs)],
                    metadata={"model": model, "model_description": DESCRIPTION[model], "bench": r["bench"],
                              "problem_idx": r["idx"], "sample": k, "seed": r["seed"], "correct": ok,
                              "truncated": fin != "stop", "finish_reason": fin, "answer_chars": len(text),
                              "gold_answer": r["answer"], "predicted_boxed": b},
                ))
    print(f"converted {len(runs)} answers")
    for m in MODELS:
        sub = [x.metadata for x in runs if x.metadata["model"] == m]
        print(f"  {m}: n={len(sub)} acc={100 * sum(s['correct'] for s in sub) / len(sub):.1f} "
              f"trunc={100 * sum(s['truncated'] for s in sub) / len(sub):.1f}%")
    report = check_agent_runs(runs)
    print(format_check_report(report))
    if dry:
        return
    client = Docent()
    cid = client.create_collection(
        name="OPSE math evals (avg@4)",
        description="Ministral 3 8B before/after OPSE self-evolution. One run per sampled answer: 4 models x 163 "
                    "problems (AMC23, AIME24/25/26, HMMT26) x 4 samples, seed 17, 16k-token budget. "
                    "Metadata: model, bench, correct (math-verify), truncated, answer_chars.")
    print(client.add_agent_runs(cid, runs))
    print(f"https://docent.transluce.org/collection/{cid}")


if __name__ == "__main__":
    main()
