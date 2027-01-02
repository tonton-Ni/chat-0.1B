#!/usr/bin/env bash
# Stage: Rolling 3 x 10B-token WSD Stable Pretraining (20B -> 30B -> 40B -> 50B)
# Deletes each completed 10B chunk (~20 GB) before packing the next to stay well under 100 GB disk.
set -euo pipefail
source "$(dirname "$0")/_common.sh"
stage_init

# Target cumulative steps at 524,288 tok/step (mb=16, ga=32, seq=1024):
#   20B = 38,000 | 30B = 57,074 | 40B = 76,148 | 50B = 95,222
declare -A CHUNK_MAX_STEPS=(
  [1]=57074
  [2]=76148
  [3]=95222
)

INIT_CKPT="checkpoints/pretrain_tpu/latest.pt"
ensure_hf_file "$HF_MODEL_REPO" "0.1B/latest.pt" "$INIT_CKPT" model 100000000 || true

for C in 1 2 3; do
  DONE_FLAG="checkpoints/pretrain_tpu/chunk_${C}.done"
  TARGET_STEPS="${CHUNK_MAX_STEPS[$C]}"
  if [ -f "$DONE_FLAG" ]; then
    echo "[stage:pretrain_50b] Chunk ${C} already completed, skipping."
    continue
  fi

  # Free disk: remove old stories.bin and previous chunk shards
  rm -f data/stories.bin
  if [ "$C" -gt 1 ]; then
    PREV=$((C - 1))
    rm -f "data/c${PREV}_skypile.bin" "data/c${PREV}_edu_v2.bin" "data/c${PREV}_edu.bin"
  fi

  echo "[stage:pretrain_50b] === Ensuring Chunk ${C}/3 (10B fresh tokens: 45% SkyPile / 35% Edu-v2 / 20% Edu) ==="
  ensure_hf_file "$HF_DATA_REPO" "c${C}_skypile.bin" "data/c${C}_skypile.bin" dataset 8000000000 &
  ensure_hf_file "$HF_DATA_REPO" "c${C}_edu_v2.bin"  "data/c${C}_edu_v2.bin"  dataset 6000000000 &
  ensure_hf_file "$HF_DATA_REPO" "c${C}_edu.bin"     "data/c${C}_edu.bin"     dataset 3500000000 &
  wait || true

  pids=()
  [ -s "data/c${C}_skypile.bin" ] || { python3 -u prepare_50b_chunk.py --chunk "$C" --source skypile > "pack_c${C}_skypile.log" 2>&1 & pids+=($!); }
  [ -s "data/c${C}_edu_v2.bin" ]  || { python3 -u prepare_50b_chunk.py --chunk "$C" --source edu_v2  > "pack_c${C}_edu_v2.log"  2>&1 & pids+=($!); }
  [ -s "data/c${C}_edu.bin" ]     || { python3 -u prepare_50b_chunk.py --chunk "$C" --source edu     > "pack_c${C}_edu.log"     2>&1 & pids+=($!); }
  for p in "${pids[@]:-}"; do
    [ -n "$p" ] && wait "$p"
  done

  echo "[stage:pretrain_50b] Uploading Chunk ${C}/3 bins to HF dataset ${HF_DATA_REPO} (for fast cross-zone failover) ..."
  upload_hf_file "data/c${C}_skypile.bin" "c${C}_skypile.bin" "$HF_DATA_REPO" dataset &
  upload_hf_file "data/c${C}_edu_v2.bin"  "c${C}_edu_v2.bin"  "$HF_DATA_REPO" dataset &
  upload_hf_file "data/c${C}_edu.bin"     "c${C}_edu.bin"     "$HF_DATA_REPO" dataset &
  wait || echo "[warn] one or more HF bin uploads failed; continuing training"

  MIX="data/c${C}_skypile.bin:0.45,data/c${C}_edu_v2.bin:0.35,data/c${C}_edu.bin:0.20"
  echo "[stage:pretrain_50b] === Training Chunk ${C}/3 -> step ${TARGET_STEPS} | mix=${MIX} ==="

  python3 -u train_pretrain_tpu.py \
    --data-mix "$MIX" \
    --init-from "$INIT_CKPT" \
    --out-dir checkpoints/pretrain_tpu \
    --phase stable \
    --max-seq-len 1024 \
    --micro-batch-size "${TPU_MICRO_BATCH:-16}" \
    --grad-accum-steps "${TPU_GRAD_ACCUM:-32}" \
    --max-steps "$TARGET_STEPS" \
    --rewarmup-steps 200 \
    --lr "${STABLE_LR:-6e-4}" \
    --log-interval 10 \
    --save-interval "${SAVE_INTERVAL:-300}" \
    --milestone-interval 2000 \
    --hf-repo "$HF_MODEL_REPO" \
    --use-tpu-flash-attn

  # Archive milestone checkpoint cleanly under 0.1B/ and mark chunk done
  upload_hf_file "$INIT_CKPT" "0.1B/latest.pt" "$HF_MODEL_REPO" model || true
  touch "$DONE_FLAG"
  echo "[stage:pretrain_50b] Chunk ${C}/3 DONE! Deleting local chunk bins to reclaim disk..."
  rm -f "data/c${C}_skypile.bin" "data/c${C}_edu_v2.bin" "data/c${C}_edu.bin"
done

echo "[stage:pretrain_50b] ALL 3x10B CHUNKS (20B -> 50B) COMPLETE!"
chain_next_stage
