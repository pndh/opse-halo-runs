p = "pilot.sbatch"; s = open(p).read()
if "SKIP_EVAL" not in s:
    s = s.replace('echo "=== [1/4] baseline eval $(date)"\npython3 eval_math.py',
                  'SKIP_EVAL=${SKIP_EVAL:-0}\necho "=== [1/4] baseline eval $(date)"\n[ "$SKIP_EVAL" = "1" ] || python3 eval_math.py')
    s = s.replace('echo "=== [4/4] eval with adapter $(date)"\nmodule load python/vllm/0.33.0\npython3 eval_math.py',
                  'echo "=== [4/4] eval with adapter $(date)"\n[ "$SKIP_EVAL" = "1" ] && { echo "evals run by eval_all.sbatch"; exit 0; }\nmodule load python/vllm/0.33.0\npython3 eval_math.py')
    open(p, "w").write(s)
print(s.count("SKIP_EVAL"))
