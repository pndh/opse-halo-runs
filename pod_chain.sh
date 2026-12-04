#!/bin/bash
# OPSE round 1 on one GPU: generate -> Halo distill -> eval r1 -> eval base. Log: /root/opse/logs/chain.log
export PATH=/root/.local/bin:$PATH HF_HOME=/root/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd /root/opse
MODEL=$(ls -d $HF_HOME/hub/models--mistralai--Ministral-3-8B-Instruct-2512-BF16/snapshots/*/ | head -1)
RUN=/root/opse/runs/r1; mkdir -p $RUN evals
K=${K:-16}; SEEDS=${SEEDS:-17,42,1234}
stage(){ echo "=== $* $(date -u +%H:%M:%S)"; }

eval_model(){  # $1 tag, $2 model dir, $3 optional lora
  local T=$1 M=$2 L=${3:-}; local O=evals/$T; mkdir -p $O
  source /root/venvs/vllm/bin/activate
  stage "eval $T math"; python eval_math.py --model $M ${L:+--lora $L} --data data/math_all.jsonl --k $K --seeds $SEEDS \
      --max-tokens 16384 --dump $O/math_dump.jsonl --out $O/math_quick.json
  stage "eval $T lcb"; python eval_lcb.py --model $M ${L:+--lora $L} --data data/lcb/test6.jsonl --n 4 --dump $O/lcb_dump.jsonl
  deactivate; source /root/venvs/halo/bin/activate
  stage "score $T"; python score_math.py $O/math_dump.jsonl; python score_lcb.py --data data/lcb/test6.jsonl --workers 48 $O/lcb_dump.jsonl
  deactivate
}

if [ ! -s $RUN/round1.jsonl ]; then
  stage "[1] problem bank + student rollouts"
  source /root/venvs/vllm/bin/activate
  python opse_gen.py --model $MODEL --out $RUN/round1.jsonl --n-gen 2000 --max-problems 160 --n-rollouts 8 --max-response-tokens 8192
  deactivate
fi

stage "[2] wait for Halo env"; until grep -q HALO_OK /root/setup_halo.log 2>/dev/null; do sleep 30; done
if [ ! -d "$(ls -d $RUN/lora/checkpoint-* 2>/dev/null | head -1)" ]; then
  stage "[2] Halo OPSE distillation"
  source /root/venvs/halo/bin/activate
  sed -e "s|DATA_PATH_PLACEHOLDER|$RUN/round1.jsonl|" -e "s|OUT_PLACEHOLDER|$RUN/lora|" \
      -e "s|mistralai/Ministral-3-8B-Instruct-2512-BF16|$MODEL|" opse-ministral3-8b-lora.yaml > $RUN/train.yaml
  (cd /root/halo && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True torchrun --standalone --nproc_per_node=1 \
      scripts/training/distillation/self_distill.py $RUN/train.yaml)
  deactivate
fi
CKPT=$(ls -d $RUN/lora/checkpoint-* 2>/dev/null | sort -V | tail -1)
if [ -n "$CKPT" ]; then
  stage "[3] merge $CKPT"
  source /root/venvs/halo/bin/activate
  if python merge_lora.py --base $MODEL --ckpt $CKPT --out /dev/shm/merged_r1; then deactivate; eval_model r1 /dev/shm/merged_r1
  else deactivate; echo "merge failed; evaluating with vLLM LoRA"; eval_model r1 $MODEL $CKPT; fi
else
  echo "!!! no checkpoint; skipping r1 eval"
fi
stage "[4] base eval"; eval_model base $MODEL
stage "CHAIN DONE"
