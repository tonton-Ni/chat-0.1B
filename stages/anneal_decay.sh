#!/usr/bin/env bash
set -euo pipefail

cd ~/chat-0.1B
[ -f ~/.hf_env ] && source ~/.hf_env
set -a
[ -f stage.env ] && source stage.env
set +a

OUT_DIR="checkpoints/${ANNEAL_HF_SUBDIR:-anneal_20b}"
mkdir -p data "$OUT_DIR"

# Try fast HF dataset cache if local .bin files are missing
HF_DATA_REPO="stanton-Ni/chat-0.1B-commonsense-bins"
if [ -n "${HF_TOKEN:-}" ]; then
  for fname in zhihu.bin stories.bin skypile.bin edu_p2.bin; do
    if [ ! -s "data/$fname" ]; then
      curl -fsSL -H "Authorization: Bearer $HF_TOKEN" \
        "https://huggingface.co/datasets/$HF_DATA_REPO/resolve/main/$fname" \
        -o "data/$fname.tmp" && mv "data/$fname.tmp" "data/$fname" || rm -f "data/$fname.tmp" &
    fi
  done
  wait || true
fi

# High-quality commonsense mix for WSD Decay (higher weight on Zhihu everyday Q&A + clean edu)
MIX=""
[ -s data/zhihu.bin ]   && MIX="${MIX}data/zhihu.bin:0.40,"
[ -s data/edu_p2.bin ]  && MIX="${MIX}data/edu_p2.bin:0.30,"
[ -s data/skypile.bin ] && MIX="${MIX}data/skypile.bin:0.25,"
[ -s data/stories.bin ] && MIX="${MIX}data/stories.bin:0.05,"
MIX="${MIX%,}"

if [ -z "$MIX" ]; then
  echo "[stage:anneal_decay] No .bin shards found locally, packing zhihu + edu_p2 first ..."
  python3 -u prepare_commonsense_tpu.py --source zhihu  --target-tokens 800000000 > pack_zhihu.log 2>&1 &
  P1=$!
  python3 -u prepare_commonsense_tpu.py --source edu_p2 --target-tokens 1500000000 --skip-docs 3000000 > pack_edu_p2.log 2>&1 &
  P2=$!
  wait $P1 || true
  wait $P2 || true
  MIX="data/zhihu.bin:0.50,data/edu_p2.bin:0.50"
fi

INIT_CKPT="checkpoints/pretrain_tpu/latest.pt"
if [ ! -s "$INIT_CKPT" ] || [ "$(stat -c%s "$INIT_CKPT" 2>/dev/null || echo 0)" -lt 100000000 ]; then
  INIT_CKPT="$OUT_DIR/init_base.pt"
  echo "[stage:anneal_decay] Fetching ${ANNEAL_INIT_HF:-latest.pt} from HF ..."
  curl -sSL "https://huggingface.co/stanton-Ni/chat-0.1B-base/resolve/main/${ANNEAL_INIT_HF:-latest.pt}" -o "$INIT_CKPT"
fi

echo "[stage:anneal_decay] === Starting WSD Decay (${ANNEAL_STEPS:-3800} steps, lr ${ANNEAL_LR:-6e-4} -> ${ANNEAL_MIN_LR:-0.0}) ==="
python3 -u train_pretrain_tpu.py \
  --data-mix "${MIX}" \
  --init-from "${INIT_CKPT}" \
  --out-dir "$OUT_DIR" \
  --phase decay \
  --max-seq-len 1024 \
  --micro-batch-size 16 \
  --grad-accum-steps 32 \
  --max-steps "${ANNEAL_STEPS:-3800}" \
  --rewarmup-steps 50 \
  --lr "${ANNEAL_LR:-6e-4}" \
  --min-lr "${ANNEAL_MIN_LR:-0.0}" \
  --log-interval 10 \
  --save-interval 300 \
  --milestone-interval "${ANNEAL_STEPS:-3800}" \
  --hf-repo "" \
  --use-tpu-flash-attn

if [ -n "${HF_TOKEN:-}" ]; then
  echo "[stage:anneal_decay] Uploading annealed checkpoint to HF ${ANNEAL_HF_SUBDIR:-anneal_20b}/ ..."
  python3 - <<PY
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
subdir = os.environ.get("ANNEAL_HF_SUBDIR", "anneal_20b")
api.upload_file(path_or_fileobj=f"checkpoints/{subdir}/latest.pt", path_in_repo=f"{subdir}/latest.pt", repo_id="stanton-Ni/chat-0.1B-base", repo_type="model")
if os.path.exists("checkpoints/tokenizer.json"):
    api.upload_file(path_or_fileobj="checkpoints/tokenizer.json", path_in_repo=f"{subdir}/tokenizer.json", repo_id="stanton-Ni/chat-0.1B-base", repo_type="model")
print("[stage:anneal_decay] Uploaded to HF successfully!")
PY
fi
echo "[stage:anneal_decay] DONE!"
