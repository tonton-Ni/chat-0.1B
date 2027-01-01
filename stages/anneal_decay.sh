#!/usr/bin/env bash
# Stage: WSD 10% Decay Annealing on highest-quality commonsense mix
set -euo pipefail
source "$(dirname "$0")/_common.sh"
stage_init

OUT_DIR="checkpoints/${ANNEAL_HF_SUBDIR:-anneal_20b}"
mkdir -p "$OUT_DIR"

ensure_commonsense_bins
MIX="$(build_mix_string 0.40 0.05 0.25 0.30)"

INIT_CKPT="checkpoints/pretrain_tpu/latest.pt"
if [ ! -s "$INIT_CKPT" ]; then
  INIT_CKPT="$OUT_DIR/init_base.pt"
  ensure_hf_file "$HF_MODEL_REPO" "${ANNEAL_INIT_HF:-latest.pt}" "$INIT_CKPT" model 100000000
fi

python3 -u train_pretrain_tpu.py \
  --data-mix "$MIX" \
  --init-from "$INIT_CKPT" \
  --out-dir "$OUT_DIR" \
  --phase decay \
  --max-seq-len 1024 \
  --micro-batch-size "${TPU_MICRO_BATCH:-16}" \
  --grad-accum-steps "${TPU_GRAD_ACCUM:-32}" \
  --max-steps "${ANNEAL_STEPS:-3800}" \
  --rewarmup-steps 50 \
  --lr "${ANNEAL_LR:-6e-4}" \
  --min-lr "${ANNEAL_MIN_LR:-0.0}" \
  --log-interval 10 \
  --save-interval "${SAVE_INTERVAL:-300}" \
  --milestone-interval "${ANNEAL_STEPS:-3800}" \
  --hf-repo "" \
  --use-tpu-flash-attn

upload_hf_file "$OUT_DIR/latest.pt" "${ANNEAL_HF_SUBDIR:-anneal_20b}/latest.pt"
upload_hf_file "checkpoints/tokenizer.json" "${ANNEAL_HF_SUBDIR:-anneal_20b}/tokenizer.json"

if [ "${AUTO_CHAIN_SFT:-0}" = "1" ] && [ -f "$(dirname "$0")/sft_tpu.sh" ]; then
  echo "[stage:anneal_decay] AUTO_CHAIN_SFT=1 -> launching stages/sft_tpu.sh (dunto v3) ..."
  bash "$(dirname "$0")/sft_tpu.sh"
fi
