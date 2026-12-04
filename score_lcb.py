"""Score LiveCodeBench completions by executing them on public + private tests (pass@1 over samples).

Each (problem, sample) runs in its own subprocesses with a per-test timeout and a memory cap. Stops a sample at its
first failing test. Mirrors lcb_runner's checks: stdin problems compare stripped lines (floats with tolerance);
functional (LeetCode) problems call Solution().<func_name>(*args) and compare JSON values.

Usage: python score_lcb.py --data data/lcb/test6.jsonl dump_base.jsonl [dump_lora.jsonl ...] [--workers 16]
"""

import argparse
import base64
import collections
import concurrent.futures as cf
import json
import os
import pickle
import re
import resource
import subprocess
import sys
import tempfile
import zlib

TIMEOUT = 6.0
MEM = 4 << 30

FUNC_HARNESS = r'''
import sys, json
from typing import *
from collections import *
from itertools import *
from functools import *
from heapq import *
from bisect import *
from math import *
import math, string, re, random
sys.setrecursionlimit(1 << 20)
{code}

def _run():
    tests = json.loads(sys.stdin.read())
    sol = Solution()
    fn = getattr(sol, {func!r})
    for inp, out in tests:
        args = [json.loads(x) for x in inp.split("\n") if x.strip() != ""]
        got = fn(*args)
        if isinstance(got, tuple):
            got = list(got)
        if got != json.loads(out):
            print("FAIL"); return
    print("PASS")
_run()
'''


def extract_code(text):
    blocks = re.findall(r"```(?:python|py|Python)?\s*\n(.*?)```", text or "", re.S)
    return blocks[-1] if blocks else None


def load_tests(r):
    pub = json.loads(r["public_test_cases"])
    s = r["private_test_cases"]
    try:
        priv = json.loads(s)
    except Exception:
        priv = json.loads(pickle.loads(zlib.decompress(base64.b64decode(s.encode("utf-8")))))
    return pub + priv


def _limits():
    resource.setrlimit(resource.RLIMIT_AS, (MEM, MEM))
    os.setsid()


def lines_equal(got, exp):
    g = [l.strip() for l in got.strip().splitlines()]
    e = [l.strip() for l in exp.strip().splitlines()]
    if g == e:
        return True
    if len(g) != len(e):
        return False
    for a, b in zip(g, e):
        if a == b:
            continue
        ta, tb = a.split(), b.split()
        if len(ta) != len(tb):
            return False
        for x, y in zip(ta, tb):
            if x == y:
                continue
            try:
                if abs(float(x) - float(y)) > 1e-6 * max(1.0, abs(float(y))):
                    return False
            except ValueError:
                return False
    return True


def run_sample(task):
    code, tests, func = task
    if code is None:
        return False
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "sol.py")
        if func:
            open(path, "w").write(FUNC_HARNESS.format(code=code, func=func))
            payload = json.dumps([[t["input"], t["output"]] for t in tests])
            try:
                p = subprocess.run([sys.executable, path], input=payload, capture_output=True, text=True, cwd=d,
                                   timeout=min(TIMEOUT * len(tests), 60), preexec_fn=_limits)
                return p.stdout.strip().endswith("PASS")
            except subprocess.TimeoutExpired:
                return False
        open(path, "w").write(code)
        for t in tests:
            try:
                p = subprocess.run([sys.executable, path], input=t["input"], capture_output=True, text=True, cwd=d,
                                   timeout=TIMEOUT, preexec_fn=_limits)
            except subprocess.TimeoutExpired:
                return False
            if p.returncode != 0 or not lines_equal(p.stdout, t["output"]):
                return False
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("dumps", nargs="+")
    args = ap.parse_args()

    dumps = {p: [json.loads(l) for l in open(p)] for p in args.dumps}
    need = {r["question_id"] for rows in dumps.values() for r in rows}
    probs = {}
    with open(args.data) as f:
        for line in f:
            r = json.loads(line)
            if r["question_id"] in need:
                meta = json.loads(r["metadata"] or "{}")
                probs[r["question_id"]] = (load_tests(r), meta.get("func_name") if r["starter_code"].strip() else None)

    for p, rows in dumps.items():
        tasks, keys = [], []
        for r in rows:
            tests, func = probs[r["question_id"]]
            for c in r["completions"]:
                tasks.append((extract_code(c), tests, func))
                keys.append((r["question_id"], r["difficulty"]))
        with cf.ProcessPoolExecutor(args.workers) as ex:
            ok = list(ex.map(run_sample, tasks, chunksize=1))
        per_q = collections.defaultdict(list)
        diff = {}
        for (q, dif), o in zip(keys, ok):
            per_q[q].append(o)
            diff[q] = dif
        by = collections.defaultdict(list)
        for q, v in per_q.items():
            by[diff[q]].append(sum(v) / len(v))
            by["all"].append(sum(v) / len(v))
        res = {k: {"pass@1": round(100 * sum(v) / len(v), 2), "n": len(v)} for k, v in sorted(by.items())}
        print(p, json.dumps(res))
        json.dump(res, open(p.replace(".jsonl", "_scores.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
