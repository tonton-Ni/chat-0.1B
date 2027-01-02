# chat-0.1B (墩桶 / dunto)

Minimal PyTorch & PyTorch/XLA codebase for training, aligning, and running **100.7M-parameter (0.1B) Chinese conversational LLM (`dunto`)** from scratch — complete with a **$0-watchdog dual-zone Spot TPU Autopilot**.

一个从零预训练、蒸馏对齐 **1 亿参数（0.1B）纯中文闲聊大模型「墩桶 / dunto」** 的极简 PyTorch / TPU 代码库，内置 **$0 免费守夜机驱动的双区错峰 Spot TPU 全自动无人值守训练框架**。

---

## Highlights / 核心亮点

- **Model (`model.py`)**: 100.7M Decoder-only Transformer (`d_model=768`, `ffn_hidden=2048` SwiGLU, `n_layers=14`, GQA `12:4`, RoPE, RMSNorm, Weight Tying, `max_seq_len=1024`, custom `16,384` Chinese BPE vocab).
- **Completed 20B + Anneal + `dunto v3` Pipeline (2027-01-02)**:
  - **8B → 20B Commonsense Pretraining** (`Zhihu-KOL + filtered SkyPile + fineweb-edu + stories`, domain-shifted loss **`4.67 → 2.45`**) on Spot Cloud TPU `v5e-1` at **`~97,000 tok/s` (2.23× L4 GPU)**.
  - **WSD Decay (`anneal_20b/`)**: `2,000` steps (`~1.05B` tokens), lowest loss **`2.4503`**.
  - **`dunto_v3_sft/`**: **`29,962`** curated `Qwen3.5-9B` distilled pairs (`26,465` single-turn + `3,497` multi-turn, `<think>` stripped, 5% opener-frequency cap) trained with **FP32 master weights + `autocast(bf16)`** and full multi-turn loss masking.
- **Open-Source TPU Spot Autopilot ([SPOT_AUTOPILOT.md](SPOT_AUTOPILOT.md) / [tpu-spot-autopilot](https://github.com/tonton-Ni/tpu-spot-autopilot))**:
  - `$0/mo` Always-Free `e2-micro` dual-zone off-peak watchdog (`europe-west4-b` ↔ `us-west1-c`, in-place restart priority, double-alive breaker, 15-min global billing audit)
  - GitHub-driven declarative `stage.env` dispatcher with live-verified ~10-min EU → US failover and full `Stable -> Anneal -> SFT -> Eval -> HF Upload` overnight auto-chaining.

---

## Repo Layout / 仓库完整文件注释

> 为保证正在运行的 TPU 流水线路径稳定，所有脚本保留在根目录；下面按用途完整分组标注（`✅ 当前主力` / `🗂️ 早期或 L4 留档`）。

```text
# ── 1. 核心模型与配置 / Core Model & Config (✅) ─────────────────────────────
config.py                   模型 / 预训练 / SFT / SimPO 统一超参契约
model.py                    100.7M Decoder-only Transformer（支持 CUDA SDPA + TPU Pallas FA）
tokenizer_train.py          自训 16,384 中文 BPE 分词器脚本
smoke_test.py               本地/云端前向与反向冒烟测试

# ── 2. 当前 TPU 20B 主力训练链路 / Active TPU Pipeline (✅) ──────────────────
stage.env                   【最常改】声明式阶段配置（20B 续训 → 退火 → dunto v3 SFT 全自动串联）
startup_tpu.sh              TPU 开机/复活幂等分发器（拉 GitHub + 装 Pallas FA + 读 stage.env）
spot_watchdog.sh            $0 免费 e2-micro 双区错峰守夜狗（优先原地重启 + 双在线熔断器）
stages/_common.sh           阶段公共函数库（读密钥、HF 四路秒拉 .bin、上传权重、自动接力）
stages/_template.sh         新增自定义阶段的 15 行标准模板
stages/pretrain_stable.sh   ✅ 阶段 1：8B → 20B 恒定学习率预训练（每 300 步异步备份 HF）
stages/anneal_decay.sh      ✅ 阶段 2：WSD 2,000 步高质量生活常识退火（归档至 anneal_20b/）
stages/sft_tpu.sh           ✅ 阶段 3：dunto v3 多轮蒸馏 SFT + 探针评测 + 上传 HF
stages/idle.sh              安全待机阶段（不启动任何训练）
prepare_commonsense_tpu.py  反百科腔 4 源生活常识流式打包（Zhihu / SkyPile / Edu / Stories）
train_pretrain_tpu.py       TPU v5e FP32 主权重 + autocast(bf16) + Pallas FA + 异步预取预训练
train_sft_tpu.py            TPU v5e 固定 shape FP32 主权重多轮 SFT（seq_len=384）
run_8b_to_20b_tpu.sh        早期单脚本版 8B→20B 入口（现已被 stage.env + stages/ 取代）

# ── 3. 蒸馏、对齐与评测 / Distillation, Alignment & Eval (✅) ────────────────
distill_dunto_v3_a100.ipynb ✅ Colab A100 30k 精选多轮防口头禅蒸馏笔记本（Qwen3.5-9B）
train_simpo.py              无参考模型 SimPO 偏好对齐 + 0.1×SFT 正则
eval_probe.py               20 道固定中文闲聊探针评测脚本
data/probes.json            20 道固定中文对话探针题库
test_reward.py              internlm2-1_8b-reward 自动打分裁判测试脚本
test_prompt.py              单条 prompt 快速推理调试脚本
quick_probe.py              预训练中间 checkpoint 快速续写抽测

# ── 4. 文档与协议 / Docs & License ───────────────────────────────────────────
README.md                   仓库总览与全文件中文注释（本文件）
SPOT_AUTOPILOT.md           双区 Spot TPU 自动化专题双语说明（独立通用仓见 tpu-spot-autopilot）
autopilot.env.example       守夜机外部私有配置模板（实际密钥放本地，绝不入库）
PLAN.md                     项目初始训练路线与阶段规划
RESOURCES.md                算力预算与硬件方案笔记
hf_model_card.md            Hugging Face 模型仓库卡片源文件
LICENSE                     MIT 协议
.gitignore                  忽略本地权重、数据、日志与敏感配置

# ── 5. 早期 / GPU L4 阶段留档 / Legacy & L4 Scripts (🗂️) ─────────────────────
prepare_data.py             早期单源清洗去重打包脚本（含 AI 客服腔过滤正则）
prepare_20b.py              早期多源 20B 流式打包脚本（L4 阶段使用）
prepare_prompts.py          v2 蒸馏 15k BelleGroup 提问筛选脚本
train_pretrain.py           CUDA / L4 版 WSD 预训练脚本（前 8B 使用）
train_sft.py                CUDA / L4 版多轮 SFT 脚本（dunto v1 使用）
run_sft_dunto.py            dunto v1 一键数据准备与 SFT 脚本
run_sft_v2_and_simpo.py     dunto v1 强清洗 SFT + On-policy SimPO 流水线脚本
distill_dunto.py            早期 TPU transformers.generate 蒸馏尝试（已改用 Colab vLLM）
distill_static_xla.py       早期 TPU 静态 shape 蒸馏尝试（已改用 Colab vLLM）
pipeline_bg.py              早期 L4 后台打包+训练串联脚本
run_on_l4.sh                早期 L4 一键启动脚本
auto_train.sh               早期 L4 自动续训脚本
```

---

## Quick Start / 快速开始

### 1. Local / GPU Quick Start

```bash
# Smoke test
python3 smoke_test.py

# Pretrain with online weighted mixing
python3 train_pretrain.py --data-mix edu:0.6,dialogue:0.25,stories:0.15 --out-dir checkpoints/pretrain --phase stable

# SFT & SimPO
python3 train_sft.py --data-jsonl data/sft.jsonl --init-ckpt checkpoints/anneal/latest.pt --out-dir checkpoints/sft
python3 train_simpo.py --data-jsonl data/simpo.jsonl --init-ckpt checkpoints/sft/latest.pt --out-dir checkpoints/simpo
```

### 2. Hands-Free Spot TPU Autopilot / 无人值守 Spot TPU 自动化

See **[SPOT_AUTOPILOT.md](SPOT_AUTOPILOT.md)** for the full English & Chinese setup guide!  
To switch training stages at any time, edit 1 line in `stage.env` and push:

```bash
# stage.env
STAGE=anneal_decay          # pretrain_stable | anneal_decay | sft_tpu | idle
```

---

## Checkpoints / 开源权重

- Hugging Face: [`stanton-Ni/chat-0.1B-base`](https://huggingface.co/stanton-Ni/chat-0.1B-base)

## License

MIT. See [LICENSE](LICENSE).
