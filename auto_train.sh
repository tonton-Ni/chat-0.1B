#!/usr/bin/env bash
set -e
cd ~/chat-0.1b
echo "[auto_train] $(date) boot check..." >> auto_train.log
nvidia-smi >> auto_train.log 2>&1
if [ -f data/pretrain.bin ] && [ -f tokenizer.json ]; then
  if ! pgrep -f train_pretrain.py >/dev/null; then
    nohup python3 train_pretrain.py --data-bin data/pretrain.bin --out-dir checkpoints/pretrain --phase stable --max-steps 4000 --save-interval 500 > pretrain.log 2>&1 < /dev/null &
    echo "[auto_train] $(date) started train_pretrain.py PID=$!" >> auto_train.log
  fi
fi
