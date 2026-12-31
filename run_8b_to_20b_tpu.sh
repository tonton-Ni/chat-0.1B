#!/usr/bin/env bash
set -euo pipefail

cd ~/chat-0.1B
if [ -f ~/.hf_env ]; then
  source ~/.hf_env
fi

mkdir -p data checkpoints/pretrain_tpu

echo "[pipeline] === Step 1: Parallel anti-encyclopedia everyday commonsense packing (skip existing) ==="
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

echo "[pipeline] === Packing ready! Files: ==="
ls -lh data/*.bin

MIX=""
[ -s data/zhihu.bin ]   && MIX="${MIX}data/zhihu.bin:0.27,"
[ -s data/stories.bin ] && MIX="${MIX}data/stories.bin:0.03,"
[ -s data/skypile.bin ] && MIX="${MIX}data/skypile.bin:0.45,"
[ -s data/edu_p2.bin ]  && MIX="${MIX}data/edu_p2.bin:0.25,"
MIX="${MIX%,}"

# Pick latest checkpoint: prefer local latest.pt -> HF latest.pt -> step_15000.pt
INIT_CKPT="checkpoints/pretrain_tpu/latest.pt"
if [ ! -s "$INIT_CKPT" ]; then
  echo "[pipeline] local latest.pt not found, fetching latest.pt from HF ..."
  curl -sSL "https://huggingface.co/stanton-Ni/chat-0.1B-base/resolve/main/latest.pt" -o "$INIT_CKPT" || true
fi
if [ ! -s "$INIT_CKPT" ] || [ "$(stat -c%s "$INIT_CKPT" 2>/dev/null || echo 0)" -lt 100000000 ]; then
  INIT_CKPT="checkpoints/pretrain_tpu/step_15000.pt"
  if [ ! -s "$INIT_CKPT" ]; then
    echo "[pipeline] fetching step_15000/step_15000.pt from HF ..."
    curl -sSL "https://huggingface.co/stanton-Ni/chat-0.1B-base/resolve/main/step_15000/step_15000.pt" -o "$INIT_CKPT"
  fi
fi

echo "[pipeline] === Step 2: Launching WSD Stable 8B -> 20B on TPU v5e-1 ==="
echo "[pipeline] init-from: ${INIT_CKPT} | data-mix: ${MIX}"

python3 -u train_pretrain_tpu.py \
  --data-mix "${MIX}" \
  --init-from "${INIT_CKPT}" \
  --out-dir checkpoints/pretrain_tpu \
  --phase stable \
  --max-seq-len 1024 \
  --micro-batch-size 16 \
  --grad-accum-steps 32 \
  --max-steps 38000 \
  --rewarmup-steps 200 \
  --lr 6e-4 \
  --log-interval 10 \
  --save-interval 300 \
  --milestone-interval 2000 \
  --hf-repo stanton-Ni/chat-0.1B-base \
  --use-tpu-flash-attn
