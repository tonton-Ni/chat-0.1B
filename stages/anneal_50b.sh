#!/usr/bin/env bash
# Stage: WSD Decay Annealing after 50B (NO stories.bin — pure CCI3/Edu-v2 + Zhihu + SkyPile!)
set -euo pipefail
source "$(dirname "$0")/_common.sh"
stage_init

# Pull high-quality decay shards fast from private HF dataset cache (~2 min)
ensure_hf_file "$HF_DATA_REPO" zhihu.bin      data/zhihu.bin      dataset 100000000 &
ensure_hf_file "$HF_DATA_REPO" c1_edu_v2.bin  data/c1_edu_v2.bin  dataset 6000000000 &
ensure_hf_file "$HF_DATA_REPO" c1_skypile.bin data/c1_skypile.bin dataset 8000000000 &
wait || true

MIX="data/zhihu.bin:0.35,data/c1_edu_v2.bin:0.35,data/c1_skypile.bin:0.30"
INIT_CKPT="checkpoints/pretrain_tpu/latest.pt"
ensure_hf_file "$HF_MODEL_REPO" "0.1B/latest.pt" "$INIT_CKPT" model 100000000 || true

ANNEAL_OUT="checkpoints/anneal_50b"
mkdir -p "$ANNEAL_OUT"

echo "[stage:anneal_50b] Starting 2000-step WSD decay (1.05B tok, zero stories.bin) | mix=${MIX}"
python3 -u train_pretrain_tpu.py \
  --data-mix "$MIX" \
  --init-from "$INIT_CKPT" \
  --out-dir "$ANNEAL_OUT" \
  --phase decay \
  --max-seq-len 1024 \
  --micro-batch-size "${TPU_MICRO_BATCH:-16}" \
  --grad-accum-steps "${TPU_GRAD_ACCUM:-32}" \
  --max-steps "${ANNEAL_50B_STEPS:-2000}" \
  --rewarmup-steps 50 \
  --lr "${ANNEAL_LR:-6e-4}" \
  --min-lr "${ANNEAL_MIN_LR:-0.0}" \
  --log-interval 10 \
  --save-interval 500 \
  --milestone-interval "${ANNEAL_50B_STEPS:-2000}" \
  --hf-repo "" \
  --use-tpu-flash-attn

upload_hf_file "${ANNEAL_OUT}/latest.pt" "0.1B/anneal_50b/latest.pt" "$HF_MODEL_REPO" model || true
upload_hf_file "checkpoints/tokenizer.json" "0.1B/anneal_50b/tokenizer.json" "$HF_MODEL_REPO" model || true
echo "[stage:anneal_50b] DONE! Archived to 0.1B/anneal_50b/latest.pt"

# Free large decay bins after upload
rm -f data/c1_edu_v2.bin data/c1_skypile.bin

# Auto-chain into SFT v4 (50B)
if [ "${AUTO_CHAIN_SFT_50B:-1}" = "1" ] && [ -f "$(dirname "$0")/sft_50b.sh" ]; then
  bash "$(dirname "$0")/sft_50b.sh"
fi
