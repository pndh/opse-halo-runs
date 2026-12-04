import sys, json
sys.argv = [sys.argv[0]]
import opse_gen as g
from vllm import LLM, SamplingParams
import glob
m = glob.glob("/u/hpham8/hf/hub/models--mistralai--Ministral-3-8B-Instruct-2512-BF16/snapshots/*/")[0]
llm = LLM(model=m, tokenizer_mode="hf", config_format="hf", load_format="safetensors", max_model_len=8192,
          gpu_memory_utilization=0.85, limit_mm_per_prompt={"image": 0})
msgs = [[{"role": "system", "content": g.SYNTH_SYSTEM}, {"role": "user", "content": g.SYNTH_USER}]] * 16
outs = llm.chat(msgs, SamplingParams(temperature=1.0, max_tokens=3072, seed=1))
with open("/u/hpham8/opse/dbg_synth.jsonl", "w") as f:
    for o in outs:
        t = o.outputs[0].text
        f.write(json.dumps({"text": t, "finish": o.outputs[0].finish_reason, "parsed": g.parse(t) is not None}) + "\n")
print("done")
