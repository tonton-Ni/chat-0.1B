#!/usr/bin/env bash
set -euo pipefail

cd ~/chat-0.1B
[ -f ~/.hf_env ] && source ~/.hf_env
set -a
[ -f stage.env ] && source stage.env
set +a

mkdir -p data checkpoints/pretrain_tpu

echo "[stage:pretrain_stable] === Step 1: Ensure commonsense .bin shards exist ==="
PIDS=()
if [ ! -s data/zhihu.bin ] || [ "$(stat -c%s data/zhihu.bin 2>/dev/null || echo 0)" -lt 10000000 ]; then
  python3 -u prepare_commonsense_tpu.py --source zhihu   --target-tokens 800000000  > pack_zhihu.log   2>&1 &
  PIDS+=($!)
fi
if [ ! -s data/stories.bin ] || [ "$(stat -c%s data/stories.bin 2>/dev/null || echo 0)" -lt 10000000 ]; then
  python3 -u prepare_commonsense_tpu.py --source stories --target-tokens 500000000  > pack_stories.log 2>&1 &
  PIDS+=($!)
fi
if [ ! -s data/skypile.bin ] || [ "$(stat -c%s data/skypile.bin 2>/dev/null || echo 0)" -lt 100000000 ]; then
  python3 -u prepare_commonsense_tpu.py --source skypile --target-tokens 3000000000 > pack_skypile.log 2>&1 &
  PIDS+=($!)
fi
if [ ! -s data/edu_p2.bin ] || [ "$(stat -c%s data/edu_p2.bin 2>/dev/null || echo 0)" -lt 100000000 ]; then
  python3 -u prepare_commonsense_tpu.py --source edu_p2  --target-tokens 2000000000 --skip-docs 3000000 > pack_edu_p2.log 2>&1 &
  PIDS+=($!)
fi
for pid in "${PIDS[@]:-}"; do
  [ -n "$pid" ] && wait "$pid" || echo "[warn] packer pid $pid exited nonzero"
done

MIX=""
[ -s data/zhihu.bin ]   && MIX="${MIX}data/zhihu.bin:0.27,"
[ -s data/stories.bin ] && MIX="${MIX}data/stories.bin:0.03,"
[ -s data/skypile.bin ] && MIX="${MIX}data/skypile.bin:0.45,"
[ -s data/edu_p2.bin ]  && MIX="${MIX}data/edu_p2.bin:0.25,"
MIX="${MIX%,}"

INIT_CKPT="checkpoints/pretrain_tpu/latest.pt"
if [ ! -s "$INIT_CKPT" ] || [ "$(stat -c%s "$INIT_CKPT" 2>/dev/null || echo 0)" -lt 100000000 ]; then
  echo "[stage:pretrain_stable] Fetching latest.pt from HF ..."
  curl -sSL "https://huggingface.co/stanton-Ni/chat-0.1B-base/resolve/main/latest.pt" -o "$INIT_CKPT" || true
fi
if [ ! -s "$INIT_CKPT" ] || [ "$(stat -c%s "$INIT_CKPT" 2>/dev/null || echo 0)" -lt 100000000 ]; then
  INIT_CKPT="checkpoints/pretrain_tpu/step_15000.pt"
  [ -s "$INIT_CKPT" ] || curl -sSL "https://huggingface.co/stanton-Ni/chat-0.1B-base/resolve/main/step_15000/step_15000.pt" -o "$INIT_CKPT"
fi

echo "[stage:pretrain_stable] === Step 2: Training -> ${STABLE_MAX_STEPS:-38000} steps ==="
python3 -u train_pretrain_tpu.py \
  --data-mix "${MIX}" \
  --init-from "${INIT_CKPT}" \
  --out-dir checkpoints/pretrain_tpu \
  --phase stable \
  --max-seq-len 1024 \
  --micro-batch-size 32 \
  --grad-accum-steps 16 \
  --max-steps "${STABLE_MAX_STEPS:-38000}" \
  --rewarmup-steps 200 \
  --lr "${STABLE_LR:-6e-4}" \
  --log-interval 10 \
  --save-interval 500 \
  --milestone-interval 2000 \
  --hf-repo stanton-Ni/chat-0.1B-base

if [ -n "${AUTO_NEXT_STAGE:-}" ] && [ -f "stages/${AUTO_NEXT_STAGE}.sh" ]; then
  echo "[stage:pretrain_stable] Chaining AUTO_NEXT_STAGE=${AUTO_NEXT_STAGE} ..."
  bash "stages/${AUTO_NEXT_STAGE}.sh"
fi
