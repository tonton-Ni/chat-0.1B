#!/usr/bin/env bash
set -e
cd ~/chat-0.1b
echo "[auto_resume] $(date) boot check..." >> auto_resume.log
nvidia-smi >> auto_resume.log 2>&1
if [ -f data/edu.bin ] && [ -f checkpoints/pretrain_edu/latest.pt ]; then
  if ! pgrep -f train_pretrain.py >/dev/null; then
    nohup python3 -u train_pretrain.py --data-bin data/edu.bin --init-from checkpoints/pretrain_edu/latest.pt --out-dir checkpoints/pretrain_edu --phase stable --max-steps 23000 --warmup-steps 1000 --lr 6e-4 --save-interval 500 --log-interval 10 > pretrain_edu.log 2>&1 < /dev/null &
    echo "[auto_resume] $(date) resumed train_pretrain.py PID=$!" >> auto_resume.log
  fi
fi
