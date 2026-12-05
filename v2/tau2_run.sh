#!/bin/bash
# τ²-bench smoke/eval for base vs an OPSE round (run from job_entry.sh with TAU2=1, after setup).
# Serves each model with vLLM (OpenAI API + Mistral tool parser), checks one tool call, then runs tau2 on
# TAU2_DOMAINS x TAU2_NUM_TASKS tasks. Customer simulator and tau2's judges run on Meta's Model API (Muse Spark,
# OpenAI-compatible; tau2_meta_patch.py repoints the judges), so scores are not comparable to the GPT-4.1 leaderboard. Results -> $OUT/tau2/<model>_<domain>.
# Env: TAU2_ROUND (adapter round to compare, default 2), TAU2_DOMAINS ("retail airline telecom"), TAU2_NUM_TASKS (2),
#      TAU2_USER_LLM (muse-spark-1.3), TAU2_TRIALS (1), TAU2_CONC (4). Needs META_API_KEY.
set -uo pipefail
stage(){ echo "=== $* $(date -u +%H:%M:%S)"; }
[ -n "${META_API_KEY:-}" ] || { stage "TAU2 FAILED (no META_API_KEY)"; exit 1; }
export OPENAI_API_KEY=$META_API_KEY   # litellm openai/* provider key, sent only to api.meta.ai (api_base below)
R=${TAU2_ROUND:-2}; DOMS=${TAU2_DOMAINS:-retail airline telecom}; NT=${TAU2_NUM_TASKS:-2}
stage "tau2 install"
( export UV_SYSTEM_PYTHON=0; git clone -q --depth 1 https://github.com/sierra-research/tau2-bench.git /tau2 \
  && cd /tau2 && git log -1 --format="tau2 commit %h" && uv venv -q --python 3.12 /venvs/tau2 \
  && uv pip install -q --python /venvs/tau2/bin/python -e . ) > $OUT/setup_tau2.log 2>&1 || { tail -5 $OUT/setup_tau2.log; stage "TAU2 FAILED (install)"; exit 1; }
grep "tau2 commit" $OUT/setup_tau2.log
/venvs/tau2/bin/python $CODE/tau2_meta_patch.py /tau2 ${TAU2_USER_LLM:-muse-spark-1.3} || { stage "TAU2 FAILED (patch)"; exit 1; }
MODELS="base:$BASE"
if [ "$R" != 0 ]; then
  [ -f $OUT/adapter_r$R/adapter_model.safetensors ] || { stage "TAU2 FAILED (no adapter_r$R)"; exit 1; }
  python3 $CODE/merge_lora.py --base $BASE --ckpt $OUT/adapter_r$R --out /models/r$R > $OUT/tau2_merge.log 2>&1 \
    || { tail -5 $OUT/tau2_merge.log; stage "TAU2 FAILED (merge)"; exit 1; }
  MODELS="$MODELS r$R:/models/r$R"
fi
for m in $MODELS; do
  name=${m%%:*}; dir=${m#*:}
  stage "tau2 serve $name"
  /venvs/vllm/bin/vllm serve $dir --served-model-name ministral --tokenizer-mode hf --config-format hf \
    --load-format safetensors --limit-mm-per-prompt '{"image":0}' --max-model-len 32768 --gpu-memory-utilization 0.85 \
    --enable-auto-tool-choice --tool-call-parser mistral --port 8000 > $OUT/tau2_vllm_$name.log 2>&1 & SV=$!
  for i in $(seq 1 120); do curl -sf localhost:8000/health > /dev/null && break; kill -0 $SV 2>/dev/null || break; sleep 5; done
  curl -sf localhost:8000/health > /dev/null || { tail -20 $OUT/tau2_vllm_$name.log; stage "TAU2 FAILED (vllm $name)"; exit 1; }
  # one tool call, so a broken parser fails here and not 6 tasks later
  curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"ministral","temperature":0,
    "messages":[{"role":"user","content":"What is the weather in Paris? Use the tool."}],
    "tools":[{"type":"function","function":{"name":"get_weather","description":"Weather for a city",
      "parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]}' > $OUT/tau2_probe_$name.json
  python3 -c "import json,sys;m=json.load(open(sys.argv[1]))['choices'][0]['message'];tc=m.get('tool_calls') or [];print('[probe]',[t['function'] for t in tc] or m.get('content','')[:300]);sys.exit(0 if tc else 1)" $OUT/tau2_probe_$name.json \
    || { stage "TAU2 FAILED (no tool call from $name)"; kill $SV; exit 1; }
  for d in $DOMS; do
    stage "tau2 run $name $d"
    ( cd /tau2 && /venvs/tau2/bin/tau2 run --domain $d --num-tasks $NT --num-trials ${TAU2_TRIALS:-1} \
        --agent-llm hosted_vllm/ministral --agent-llm-args '{"api_base":"http://localhost:8000/v1","temperature":0.0}' \
        --user-llm openai/${TAU2_USER_LLM:-muse-spark-1.3} --user-llm-args '{"api_base":"https://api.meta.ai/v1","reasoning_effort":"low"}' --max-concurrency ${TAU2_CONC:-4} --save-to $OUT/tau2/${name}_$d ) \
      > $OUT/tau2_${name}_$d.log 2>&1; echo "[tau2] $name $d exit $?"; tail -15 $OUT/tau2_${name}_$d.log | grep -i -E "reward|pass|success|average|error" | head -6
  done
  kill $SV; wait $SV 2>/dev/null; sleep 5
done
stage "TAU2 DONE"
