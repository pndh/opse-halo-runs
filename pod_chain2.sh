#!/bin/bash
# OPSE round 1: (gen already running) -> Halo distill -> QUICK eval r1+base (avg@4, 1 seed) -> FULL eval r1+base
export PATH=/root/.local/bin:$PATH HF_HOME=/root/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd /root/opse
MODEL=$(ls -d $HF_HOME/hub/models--mistralai--Ministral-3-8B-Instruct-2512-BF16/snapshots/*/ | head -1)
RUN=/root/opse/runs/r1; mkdir -p $RUN evals
stage(){ echo "=== $* $(date -u +%H:%M:%S)"; }

math_eval(){  # tag model k seeds lora
  local O=evals/$1; mkdir -p $O
  source /root/venvs/vllm/bin/activate
  stage "eval $1 math (k=$3 seeds=$4)"
  python eval_math.py --model $2 ${5:+--lora $5} --data data/math_all.jsonl --k $3 --seeds $4 --max-tokens 16384 \
      --dump $O/math_dump.jsonl --out $O/math_quick.json
  deactivate; source /root/venvs/halo/bin/activate; python score_math.py $O/math_dump.jsonl; deactivate
}
lcb_eval(){  # tag model lora
  local O=evals/$1; mkdir -p $O
  source /root/venvs/vllm/bin/activate; stage "eval $1 lcb"
  python eval_lcb.py --model $2 ${3:+--lora $3} --data data/lcb/test6.jsonl --n 4 --dump $O/lcb_dump.jsonl
  deactivate; source /root/venvs/halo/bin/activate
  python score_lcb.py --data data/lcb/test6.jsonl --workers 48 $O/lcb_dump.jsonl; deactivate
}

stage "[1] waiting for generation"
while pgrep -f opse_gen.py >/dev/null; do sleep 20; done
[ -s $RUN/round1.jsonl ] || { echo "!!! generation produced nothing"; stage "CHAIN FAILED"; exit 1; }
wc -l $RUN/round1.jsonl $RUN/round1_bank.jsonl

stage "[2] wait for Halo env"; until grep -q HALO_OK /root/setup_halo.log 2>/dev/null; do sleep 30; done
source /root/venvs/halo/bin/activate
sed -e "s|DATA_PATH_PLACEHOLDER|$RUN/round1.jsonl|" -e "s|OUT_PLACEHOLDER|$RUN/lora|" \
    -e "s|mistralai/Ministral-3-8B-Instruct-2512-BF16|$MODEL|" opse-ministral3-8b-lora.yaml > $RUN/train.yaml
stage "[2] Halo OPSE distillation"
(cd /root/halo && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True torchrun --standalone --nproc_per_node=1 \
    scripts/training/distillation/self_distill.py $RUN/train.yaml)
deactivate
CKPT=$(ls -d $RUN/lora/checkpoint-* 2>/dev/null | sort -V | tail -1)
R1=""; R1L=""
if [ -n "$CKPT" ]; then
  stage "[3] merge $CKPT"
  source /root/venvs/halo/bin/activate
  if python merge_lora.py --base $MODEL --ckpt $CKPT --out /dev/shm/merged_r1; then R1=/dev/shm/merged_r1; else R1=$MODEL; R1L=$CKPT; fi
  deactivate
else echo "!!! no checkpoint"; fi

stage "[4] QUICK eval"
[ -n "$R1" ] && math_eval r1_quick $R1 4 17 $R1L
math_eval base_quick $MODEL 4 17
stage "QUICK DONE"

stage "[5] FULL eval"
[ -n "$R1" ] && { math_eval r1 $R1 16 17,42,1234 $R1L; lcb_eval r1 $R1 $R1L; }
math_eval base $MODEL 16 17,42,1234; lcb_eval base $MODEL
stage "CHAIN DONE"
