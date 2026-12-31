#!/usr/bin/env bash
set -euo pipefail

cd ~/chat-0.1B
[ -f ~/.hf_env ] && source ~/.hf_env
set -a
[ -f stage.env ] && source stage.env
set +a

OUT_DIR="checkpoints/${SFT_HF_SUBDIR:-dunto_v3_sft}"
mkdir -p data "$OUT_DIR"

DATA_PATH="data/sft_dunto_distill.jsonl"
if [ ! -s "$DATA_PATH" ]; then
  curl -sSL "https://huggingface.co/stanton-Ni/chat-0.1B-base/resolve/main/${SFT_DATA_HF:-data/sft_dunto_distill.jsonl}" -o "$DATA_PATH"
fi

INIT_CKPT="checkpoints/${SFT_INIT_HF:-anneal_20b/latest.pt}"
mkdir -p "$(dirname "$INIT_CKPT")"
if [ ! -s "$INIT_CKPT" ]; then
  curl -sSL "https://huggingface.co/stanton-Ni/chat-0.1B-base/resolve/main/${SFT_INIT_HF:-anneal_20b/latest.pt}" -o "$INIT_CKPT"
fi

echo "[stage:sft_tpu] === Running FP32-master SFT on TPU ==="
python3 -u train_sft_tpu.py \
  --data-jsonl "$DATA_PATH" \
  --tokenizer checkpoints/tokenizer.json \
  --init-ckpt "$INIT_CKPT" \
  --out-dir "$OUT_DIR" \
  --epochs "${SFT_EPOCHS:-3}" \
  --lr "${SFT_LR:-5e-5}"

echo "[stage:sft_tpu] === Running eval_probe.py ==="
python3 -u eval_probe.py \
  --ckpt "$OUT_DIR/latest.pt" \
  --tokenizer checkpoints/tokenizer.json \
  --probes data/probes.json \
  --temperature 0.7 --top-p 0.9 --rep-penalty 1.12 --max-new-tokens 80 \
  > "$OUT_DIR/eval_probe.txt"

if [ -n "${HF_TOKEN:-}" ]; then
  python3 - <<PY
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
subdir = os.environ.get("SFT_HF_SUBDIR", "dunto_v3_sft")
api.upload_file(path_or_fileobj=f"checkpoints/{subdir}/latest.pt", path_in_repo=f"{subdir}/latest.pt", repo_id="stanton-Ni/chat-0.1B-base", repo_type="model")
api.upload_file(path_or_fileobj=f"checkpoints/{subdir}/eval_probe.txt", path_in_repo=f"{subdir}/eval_probe.txt", repo_id="stanton-Ni/chat-0.1B-base", repo_type="model")
print("[stage:sft_tpu] Uploaded SFT checkpoint + eval report to HF!")
PY
fi
echo "[stage:sft_tpu] DONE!"
