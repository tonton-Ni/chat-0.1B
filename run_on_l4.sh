#!/usr/bin/env bash
set -euo pipefail

echo "=== [1/4] 检查 GPU ==="
nvidia-smi

echo "=== [2/4] 安装依赖 ==="
pip install --upgrade pip
pip install torch numpy tokenizers datasets

echo "=== [3/4] 冒烟测试 ==="
python3 smoke_test.py

echo "=== [4/4] 环境已就绪，请确认 data/pretrain.bin 与 tokenizer.json 已上传后运行: ==="
echo "  python3 train_pretrain.py --data-bin data/pretrain.bin --out-dir checkpoints/pretrain --phase stable"
echo "  python3 train_pretrain.py --data-bin data/anneal.bin --init-from checkpoints/pretrain/latest.pt --out-dir checkpoints/anneal --phase decay --warmup-steps 0 --max-steps 800"
echo "  python3 train_sft.py --data-jsonl data/sft.jsonl --init-ckpt checkpoints/anneal/latest.pt --out-dir checkpoints/sft"
echo "  python3 train_simpo.py --data-jsonl data/simpo.jsonl --init-ckpt checkpoints/sft/latest.pt --out-dir checkpoints/simpo"
