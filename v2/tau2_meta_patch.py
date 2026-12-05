"""Point τ²-bench's built-in LLM judges at Meta's Model API (OpenAI-compatible) instead of OpenAI.
Patches src/tau2/config.py in place: NL-assertion judge, semantic communication judge, env interface agent.
Usage: python tau2_meta_patch.py /path/to/tau2-bench [model]   (reads META_API_KEY at tau2 run time)"""
import re, sys
from pathlib import Path

root, model = Path(sys.argv[1]), (sys.argv[2] if len(sys.argv) > 2 else "muse-spark-1.3")
p = root / "src/tau2/config.py"
s = p.read_text()
args = ('{"api_base": "https://api.meta.ai/v1", "api_key": __import__("os").environ.get("META_API_KEY", ""), '
        '"reasoning_effort": "low"}')
subs = {
    "DEFAULT_LLM_NL_ASSERTIONS": f'"openai/{model}"', "DEFAULT_LLM_NL_ASSERTIONS_ARGS": args,
    "DEFAULT_SEMANTIC_COMMUNICATE_MODEL": f'"openai/{model}"', "DEFAULT_SEMANTIC_COMMUNICATE_MODEL_ARGS": args,
    "DEFAULT_LLM_ENV_INTERFACE": f'"openai/{model}"',
    "DEFAULT_LLM_ENV_INTERFACE_ARGS": args.replace('"reasoning_effort": "low"', '"temperature": 0.0'),
}
for k, v in subs.items():
    s, n = re.subn(rf"^{k} = .*$", f"{k} = {v}", s, count=1, flags=re.M)
    assert n == 1, k
p.write_text(s)
print(f"[tau2 patch] judges -> openai/{model} @ api.meta.ai")
