#!/bin/bash
# OPSE on a RunPod GPU (x86). Logs: /root/setup_*.log
export PATH=/root/.local/bin:$PATH UV_LINK_MODE=hardlink HF_HOME=/root/hf
mkdir -p /root/opse/{data/lcb,runs,logs,evals} /root/venvs
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH=/root/.local/bin:$PATH

# model (no consolidated duplicate) — background
( uvx --from "huggingface_hub[cli]>=1.0" hf download mistralai/Ministral-3-8B-Instruct-2512-BF16 --exclude "*consolidated*" > /root/setup_model.log 2>&1; echo MODEL_DONE >> /root/setup_model.log ) &

# vLLM env — background
( uv venv -q --python 3.12 /root/venvs/vllm && source /root/venvs/vllm/bin/activate && uv pip install vllm pandas pyarrow > /root/setup_vllm.log 2>&1; python -c "import vllm,torch;print('VLLM_OK',vllm.__version__,torch.__version__)" >> /root/setup_vllm.log 2>&1 ) &

# Halo env
cd /root && git clone -q --branch competition https://github.com/whitecircle/halo.git && cd halo && git checkout -q -b opse-sft-coef && python3 /root/opse/patch_sft_coef.py
uv venv -q --python 3.12 /root/venvs/halo && source /root/venvs/halo/bin/activate
uv pip install -e . "math-verify[antlr4_13_2]" > /root/setup_halo.log 2>&1 || {
  echo "full install failed; retrying without causal-conv1d" >> /root/setup_halo.log
  uv pip compile pyproject.toml -o /root/halo_deps.txt >> /root/setup_halo.log 2>&1
  grep -viE "causal-conv1d" /root/halo_deps.txt > /root/halo_deps2.txt
  uv pip install -r /root/halo_deps2.txt "math-verify[antlr4_13_2]" >> /root/setup_halo.log 2>&1 && uv pip install -e . --no-deps >> /root/setup_halo.log 2>&1; }
python -c "import torch,transformers,trl,peft,halo;print('HALO_OK',torch.__version__,torch.version.cuda,transformers.__version__,trl.__version__,peft.__version__)" >> /root/setup_halo.log 2>&1
wait
echo ALL_SETUP_DONE
