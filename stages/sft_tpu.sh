#!/usr/bin/env bash
# Stage: FP32-master Distilled SFT + Probe Evaluation + HF Archival
set -euo pipefail
source "$(dirname "$0")/_common.sh"
stage_init

OUT_DIR="checkpoints/${SFT_HF_SUBDIR:-dunto_v3_sft}"
mkdir -p "$OUT_DIR"

DATA_REMOTE="${SFT_DATA_HF:-data/sft_dunto_v3_30k.jsonl}"
DATA_LOCAL="data/$(basename "$DATA_REMOTE")"
ensure_hf_file "$HF_MODEL_REPO" "$DATA_REMOTE" "$DATA_LOCAL" model 10000
INIT_CKPT="checkpoints/${SFT_INIT_HF:-anneal_20b/latest.pt}"
ensure_hf_file "$HF_MODEL_REPO" "${SFT_INIT_HF:-anneal_20b/latest.pt}" "$INIT_CKPT" model 100000000

python3 -u train_sft_tpu.py \
  --data-jsonl "$DATA_LOCAL" \
  --tokenizer checkpoints/tokenizer.json \
  --init-ckpt "$INIT_CKPT" \
  --out-dir "$OUT_DIR" \
  --epochs "${SFT_EPOCHS:-3}" \
  --lr "${SFT_LR:-5e-5}"

python3 -u eval_probe.py \
  --ckpt "$OUT_DIR/latest.pt" \
  --tokenizer checkpoints/tokenizer.json \
  --probes data/probes.json \
  --temperature 0.7 --top-p 0.9 --rep-penalty 1.12 --max-new-tokens 80 \
  > "$OUT_DIR/eval_probe.txt"

upload_hf_file "$OUT_DIR/latest.pt" "${SFT_HF_SUBDIR:-dunto_v3_sft}/latest.pt"
upload_hf_file "$OUT_DIR/eval_probe.txt" "${SFT_HF_SUBDIR:-dunto_v3_sft}/eval_probe.txt"
