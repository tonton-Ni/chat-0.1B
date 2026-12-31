#!/usr/bin/env bash
# TPU VM 开机/复活自启脚本（由 spot_watchdog.sh 远程触发，实现 100% 无人值守续训）
# 数据流向：
#   代码   <- GitHub (https://github.com/tonton-Ni/chat-0.1B.git)
#   权重   <- Hugging Face (stanton-Ni/chat-0.1B-base/latest.pt)
#   Token  <- spot_watchdog.sh 安全注入到 ~/.hf_env（不入库）
#   续训   -> 每 500 步自动保存并异步推 HF latest.pt，每 2000 步归档 milestone

set -euo pipefail
LOG="$HOME/startup_tpu.log"
exec >> "$LOG" 2>&1

echo "[startup_tpu] $(date '+%Y-%m-%d %H:%M:%S') === TPU 开机/复活自启开始 ==="

# 0. 防重入：如果打包或预训练已在运行，直接退出
if pgrep -f "train_pretrain_tpu.py|prepare_commonsense_tpu.py|run_8b_to_20b_tpu.sh" >/dev/null 2>&1; then
  echo "[startup_tpu] 训练/打包任务已在运行中，跳过重复启动"
  exit 0
fi

# 1. 拉取/更新最新训练代码（GitHub）
if [ ! -d "$HOME/chat-0.1B/.git" ]; then
  git clone https://github.com/tonton-Ni/chat-0.1B.git "$HOME/chat-0.1B"
else
  git -C "$HOME/chat-0.1B" fetch origin main || true
  git -C "$HOME/chat-0.1B" reset --hard origin/main || true
fi
cd "$HOME/chat-0.1B"
mkdir -p data checkpoints/pretrain_tpu

# 2. 确保 torch_xla (TPU v5e) 与基础依赖已安装
if ! python3 -c "import torch_xla" >/dev/null 2>&1; then
  echo "[startup_tpu] 安装 torch==2.5.1 + torch_xla[tpu]==2.5.1 ..."
  pip3 install -q torch==2.5.1 "torch_xla[tpu]==2.5.1" -f https://storage.googleapis.com/libtpu-releases/index.html
fi
pip3 install -q numpy tokenizers datasets huggingface_hub

# 3. 拉取词表（若缺失）
if [ ! -s "checkpoints/tokenizer.json" ]; then
  curl -sSL "https://huggingface.co/stanton-Ni/chat-0.1B-base/resolve/main/tokenizer.json" -o "checkpoints/tokenizer.json"
fi

# 4. 从 HF 同步最新 latest.pt（确保跨区新建或重启都能无缝续训）
if [ ! -s "checkpoints/pretrain_tpu/latest.pt" ]; then
  echo "[startup_tpu] 从 HF 拉取 latest.pt ..."
  curl -sSL "https://huggingface.co/stanton-Ni/chat-0.1B-base/resolve/main/latest.pt" -o "checkpoints/pretrain_tpu/latest.pt" || true
fi

chmod +x run_8b_to_20b_tpu.sh
echo "[startup_tpu] $(date '+%Y-%m-%d %H:%M:%S') === 启动 run_8b_to_20b_tpu.sh ==="
setsid nohup bash run_8b_to_20b_tpu.sh > pretrain_8b_20b.log 2>&1 < /dev/null &
echo "[startup_tpu] 已在后台拉起续训流水线"
