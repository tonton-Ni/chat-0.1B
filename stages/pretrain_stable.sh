#!/usr/bin/env bash
# Stage: WSD Stable Pretraining (8B -> 20B) with TPU Pallas FlashAttention
set -euo pipefail
source "$(dirname "$0")/_common.sh"
stage_init

ensure_commonsense_bins
MIX="$(build_mix_string 0.27 0.03 0.45 0.25)"

INIT_CKPT="checkpoints/pretrain_tpu/latest.pt"
ensure_hf_file "$HF_MODEL_REPO" "latest.pt" "$INIT_CKPT" model 100000000 || true
if [ ! -s "$INIT_CKPT" ]; then
  INIT_CKPT="checkpoints/pretrain_tpu/step_15000.pt"
  ensure_hf_file "$HF_MODEL_REPO" "step_15000/step_15000.pt" "$INIT_CKPT" model 100000000
fi

python3 -u train_pretrain_tpu.py \
  --data-mix "$MIX" \
  --init-from "$INIT_CKPT" \
  --out-dir checkpoints/pretrain_tpu \
  --phase stable \
  --max-seq-len 1024 \
  --micro-batch-size "${TPU_MICRO_BATCH:-16}" \
  --grad-accum-steps "${TPU_GRAD_ACCUM:-32}" \
  --max-steps "${STABLE_MAX_STEPS:-38000}" \
  --rewarmup-steps 200 \
  --lr "${STABLE_LR:-6e-4}" \
  --log-interval 10 \
  --save-interval "${SAVE_INTERVAL:-300}" \
  --milestone-interval 2000 \
  --hf-repo "$HF_MODEL_REPO" \
  --use-tpu-flash-attn

chain_next_stage
