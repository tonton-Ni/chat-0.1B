#!/usr/bin/env bash
# Stage: dunto v4 SFT (from 50B annealed base + 30k Qwen3.5-9B multi-turn SFT) + Eval + HF done flag
set -euo pipefail
source "$(dirname "$0")/_common.sh"
stage_init

INIT_CKPT="checkpoints/anneal_50b/latest.pt"
ensure_hf_file "$HF_MODEL_REPO" "0.1B/anneal_50b/latest.pt" "$INIT_CKPT" model 100000000 || true

SFT_DATA="data/sft_dunto_v3_30k.jsonl"
ensure_hf_file "$HF_MODEL_REPO" "data/sft_dunto_v3_30k.jsonl" "$SFT_DATA" model 1000000

OUT_DIR="checkpoints/dunto_v4_sft"
mkdir -p "$OUT_DIR"

echo "[stage:sft_50b] Running 3-epoch FP32-master multi-turn SFT on 50B annealed base ..."
python3 -u train_sft_tpu.py \
  --init-ckpt "$INIT_CKPT" \
  --data-jsonl "$SFT_DATA" \
  --tokenizer checkpoints/tokenizer.json \
  --out-dir "$OUT_DIR" \
  --epochs "${SFT_EPOCHS:-3}" \
  --lr "${SFT_LR:-5e-5}"

echo "[stage:sft_50b] Running 20-probe evaluation ..."
python3 -u eval_probe.py \
  --ckpt "${OUT_DIR}/latest.pt" \
  --tokenizer checkpoints/tokenizer.json \
  --probes data/probes.json \
  --temperature 0.7 --top-p 0.9 --rep-penalty 1.12 --max-new-tokens 80 \
  > "${OUT_DIR}/eval_probe.txt" || true

echo "[stage:sft_50b] Uploading dunto v4 artifacts to HF ..."
upload_hf_file "${OUT_DIR}/latest.pt" "0.1B/dunto_v4_sft/latest.pt" "$HF_MODEL_REPO" model || true
upload_hf_file "${OUT_DIR}/eval_probe.txt" "0.1B/dunto_v4_sft/eval_probe.txt" "$HF_MODEL_REPO" model || true

# Write completion sentinel to HF so dunto-watchdog can safely auto-stop the Spot TPU and save credits!
DONE_TXT="${OUT_DIR}/ALL_50B_DONE.txt"
cat > "$DONE_TXT" <<EOF
dunto 0.1B 50B full pipeline COMPLETE!
Finished UTC: $(date -u '+%Y-%m-%d %H:%M:%S UTC')
Artifacts uploaded:
  - 0.1B/latest.pt (50B stable)
  - 0.1B/anneal_50b/latest.pt (50B WSD decay, zero stories.bin)
  - 0.1B/dunto_v4_sft/latest.pt (50B + 30k Qwen3.5-9B multi-turn SFT)
  - 0.1B/dunto_v4_sft/eval_probe.txt
EOF
upload_hf_file "$DONE_TXT" "0.1B/ALL_50B_DONE.txt" "$HF_MODEL_REPO" model || true
echo "[stage:sft_50b] ALL_50B_DONE uploaded! Ready for auto-stop."
