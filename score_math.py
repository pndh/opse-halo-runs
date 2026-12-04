"""Score eval_math.py dumps with math-verify (symbolic equivalence, as in the OPSE paper). Runs in the Halo venv.

Usage: python score_math.py dump_base.jsonl [dump_lora.jsonl ...]   -> per-bench avg@k (mean over seeds), per seed too
"""
import collections
import json
import sys

from math_verify import parse, verify


def last_boxed(text):
    i = (text or "").rfind("\\boxed{")
    if i < 0:
        return None
    j, depth, k = i + 7, 1, i + 7
    while k < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        k += 1
    return text[i:k] if depth == 0 else None


def score(path):
    by = collections.defaultdict(lambda: collections.defaultdict(list))  # bench -> seed -> per-problem acc
    gold_cache = {}
    for line in open(path):
        r = json.loads(line)
        g = gold_cache.setdefault(r["answer"], parse("$" + r["answer"] + "$"))
        ok = []
        for c in r["completions"]:
            b = last_boxed(c)
            try:
                ok.append(bool(b) and verify(g, parse(b)))
            except Exception:
                ok.append(False)
        by[r["bench"]][r["seed"]].append(sum(ok) / max(1, len(ok)))
    res = {}
    for bench, seeds in sorted(by.items()):
        per_seed = {s: 100 * sum(v) / len(v) for s, v in seeds.items()}
        res[bench] = {"mean": round(sum(per_seed.values()) / len(per_seed), 2),
                      "per_seed": {s: round(v, 2) for s, v in per_seed.items()},
                      "n": len(next(iter(seeds.values())))}
    return res


if __name__ == "__main__":
    for p in sys.argv[1:]:
        res = score(p)
        print(p)
        for b, v in res.items():
            print(f"  {b:8s} n={v['n']:3d}  mean={v['mean']:6.2f}  per_seed={v['per_seed']}")
        json.dump(res, open(p.replace(".jsonl", "_scores.json"), "w"), indent=2)
