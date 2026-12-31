#!/usr/bin/env bash
# TPU VM 开机自启脚本（被 Spot 回收重建时自动执行，实现 100% 无人值守续训）
# 数据流向：
#   代码   <- GitHub (https://github.com/tonton-Ni/chat-0.1B.git)
#   权重   <- Hugging Face (stanton-Ni/chat-0.1B-base)
#   续训   -> 每 500 步自动保存 latest.pt（可按需配 HF_TOKEN 回传）

set -euo pipefail
LOG="$HOME/startup_tpu.log"
exec >> "$LOG" 2>&1

echo "[startup_tpu] $(date '+%Y-%m-%d %H:%M:%S') === TPU 开机自启开始 ==="

# 1. 拉取/更新最新训练代码（GitHub）
if [ ! -d "$HOME/chat-0.1B/.git" ]; then
  git clone https://github.com/tonton-Ni/chat-0.1B.git "$HOME/chat-0.1B"
else
  git -C "$HOME/chat-0.1B" pull --ff-only || true
fi
cd "$HOME/chat-0.1B"
mkdir -p data checkpoints/pretrain_edu

# 2. 安装基础依赖
pip3 install -q numpy tokenizers datasets huggingface_hub

# 3. 从 Hugging Face 秒拉最新权重与词表
python3 - <<'PY'
import os
from huggingface_hub import hf_hub_download

repo_id = "stanton-Ni/chat-0.1B-base"
if not os.path.exists("tokenizer.json"):
    hf_hub_download(repo_id=repo_id, filename="tokenizer.json", local_dir=".")
if not os.path.exists("checkpoints/pretrain_edu/latest.pt"):
    hf_hub_download(repo_id=repo_id, filename="latest.pt", local_dir="checkpoints/pretrain_edu")
print("[startup_tpu] HF 权重与词表拉取完成")
PY

echo "[startup_tpu] $(date '+%Y-%m-%d %H:%M:%S') === 环境与权重已就绪 ==="
# 在此挂载你的 PyTorch/XLA 或 JAX 训练命令（支持 --init-from checkpoints/pretrain_edu/latest.pt 续训）
# nohup python3 -u train_tpu.py --init-from checkpoints/pretrain_edu/latest.pt > train_tpu.log 2>&1 < /dev/null &
