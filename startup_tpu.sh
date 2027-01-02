#!/usr/bin/env bash
# TPU VM 统一开机/复活分发器（由 spot_watchdog.sh 或手动触发）
# 切换阶段只需修改仓库根目录 stage.env 并 git push，无需再动 watchdog 或本脚本！

set -euo pipefail
LOG="$HOME/startup_tpu.log"
exec >> "$LOG" 2>&1

echo "[startup_tpu] $(date '+%Y-%m-%d %H:%M:%S') === TPU 统一分发器启动 ==="

# 0. 防重入：如果已有训练/打包任务在运行，直接退出
if pgrep -f "train_pretrain_tpu.py|train_sft_tpu.py|prepare_commonsense_tpu.py|stages/" >/dev/null 2>&1; then
  echo "[startup_tpu] 已有训练/打包任务在运行中，跳过重复启动"
  exit 0
fi

# 1. 拉取最新代码与 stage.env
if [ ! -d "$HOME/chat-0.1B/.git" ]; then
  git clone https://github.com/tonton-Ni/dunto-zh-scaling.git "$HOME/chat-0.1B"
else
  git -C "$HOME/chat-0.1B" fetch origin main || true
  git -C "$HOME/chat-0.1B" reset --hard origin/main || true
fi
cd "$HOME/chat-0.1B"
mkdir -p data checkpoints/pretrain_tpu

# 2. 确保 torch_xla (TPU v5e) + 配套 jax==0.4.33 (解锁 Pallas FlashAttention) 与基础依赖已安装
if ! python3 -c "import torch_xla" >/dev/null 2>&1; then
  echo "[startup_tpu] 安装 torch==2.5.1 + torch_xla[tpu]==2.5.1 ..."
  pip3 install -q torch==2.5.1 "torch_xla[tpu]==2.5.1" -f https://storage.googleapis.com/libtpu-releases/index.html
fi
if ! python3 -c "import jax; assert jax.__version__ == '0.4.33'" >/dev/null 2>&1; then
  echo "[startup_tpu] 对齐 jax==0.4.33 jaxlib==0.4.33 以启用 TPU Pallas FlashAttention ..."
  pip3 install -q "jax==0.4.33" "jaxlib==0.4.33"
fi
pip3 install -q numpy tokenizers datasets huggingface_hub

# 3. 确保词表就绪
if [ ! -s "checkpoints/tokenizer.json" ]; then
  curl -sSL "https://huggingface.co/stanton-Ni/dunto-zh-scaling/resolve/main/tokenizer.json" -o "checkpoints/tokenizer.json"
fi

# 4. 读取声明式配置 stage.env 并分发对应阶段
sed -i 's/\r$//' stage.env stages/*.sh 2>/dev/null || true
source stage.env
STAGE="${STAGE:-pretrain_stable}"
SCRIPT="stages/${STAGE}.sh"

if [ ! -f "$SCRIPT" ]; then
  echo "[startup_tpu] 错误：未找到阶段脚本 $SCRIPT"
  exit 1
fi

chmod +x stages/*.sh
echo "[startup_tpu] $(date '+%Y-%m-%d %H:%M:%S') === 分发阶段: STAGE=${STAGE} (AUTO_NEXT=${AUTO_NEXT_STAGE:-none}) ==="
setsid nohup bash "$SCRIPT" > "stage_${STAGE}.log" 2>&1 < /dev/null &
echo "[startup_tpu] 已在后台启动 $SCRIPT -> stage_${STAGE}.log"
