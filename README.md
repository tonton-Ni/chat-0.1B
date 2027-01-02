# dunto-zh-scaling (`chat-0.1B` / 墩桶)

Minimal PyTorch & PyTorch/XLA codebase for training, aligning, and evaluating a **pure Chinese sub-1B scaling matrix (`0.1B / 0.3B / 0.5B × 5B / 10B / 20B / 50B`)** from scratch — complete with a **$0-watchdog dual-zone Spot TPU Autopilot**.

一个从零预训练、蒸馏对齐并系统探索 **纯中文小模型缩放规律（`0.1B / 0.3B / 0.5B × 5B / 10B / 20B / 50B`）** 的极简 PyTorch / TPU 代码库（当前首个开源模型：**墩桶 / dunto 0.1B**），内置 **$0 免费守夜机驱动的双区错峰 Spot TPU 全自动无人值守训练框架**。

---

## Scaling Matrix Status / 实验矩阵进度

| Model Size | 5B | 10B | 20B | 50B | Post-Training |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`0.1B` (`100.7M`)** | ✅ Archived | ✅ Archived | ✅ `anneal_20b` (`loss 2.4503`) | 🔜 Next | ✅ `v3` 30k SFT + **`v3.1` SimPO** |
| **`0.3B` (planned)** | ⏳ TRC | ⏳ TRC | ⏳ TRC | ⏳ TRC | Scaffolded in [`experiments/0.3B/`](experiments/0.3B/README.md) |
| **`0.5B` (planned)** | ⏳ TRC | ⏳ TRC | ⏳ TRC | ⏳ TRC | Scaffolded in [`experiments/0.5B/`](experiments/0.5B/README.md) |

---

## Highlights / 核心亮点

- **Model (`model.py`)**: 100.7M Decoder-only Transformer (`d_model=768`, `ffn_hidden=2048` SwiGLU, `n_layers=14`, GQA `12:4`, RoPE, RMSNorm, Weight Tying, `max_seq_len=1024`, custom `16,384` Chinese BPE vocab).
- **Completed 20B + Anneal + `dunto v3.1` Pipeline (2027-01-02)**:
  - **8B → 20B Commonsense Pretraining** (`Zhihu-KOL + filtered SkyPile + fineweb-edu + stories`, domain-shifted loss **`4.67 → 2.45`**) on Spot Cloud TPU `v5e-1` at **`~97,000 tok/s` (`2.23×` L4 GPU)**.
  - **WSD Decay (`anneal_20b/`)**: `2,000` steps (`~1.05B` tokens), lowest loss **`2.4503`**.
  - **`dunto_v3_sft/`**: **`29,962`** curated `Qwen3.5-9B` distilled pairs (`26,465` single-turn + `3,497` multi-turn, `<think>` stripped, 5% opener-frequency cap) trained with **FP32 master weights + `autocast(bf16)`** and full multi-turn loss masking.
  - **`dunto_v3_1_simpo/`**: Fast fixed-shape TPU SimPO negative-preference patch eliminating TinyStories (`"蒂姆和莉莉"`) greeting hallucinations (**`0/10` bad hits** on regression suite).
- **Open-Source TPU Spot Autopilot ([docs/SPOT_AUTOPILOT.md](docs/SPOT_AUTOPILOT.md) / [tpu-spot-autopilot](https://github.com/tonton-Ni/tpu-spot-autopilot))**:
  - `$0/mo` Always-Free `e2-micro` dual-zone off-peak watchdog (`europe-west4-b` ↔ `us-west1-c`, in-place restart priority, double-alive breaker, 15-min global billing audit).
  - Declarative `stage.env` dispatcher with live-verified ~10-min EU → US failover and overnight auto-chaining.

---

## Repository Structure / 仓库结构

> Root holds only active TPU runtime entrypoints (so `startup_tpu.sh` and `stages/*.sh` stay zero-friction during Spot failovers). Everything else is grouped into clean directories.

```text
├── README.md                  # 总览与实验矩阵
├── LICENSE / .gitignore
├── stage.env                  # 声明式阶段配置（改 1~2 行 + git push 切阶段）
├── autopilot.env.example      # 守夜机外部配置模板（真实密钥仅放本机/远端，不入库）
├── startup_tpu.sh             # TPU 开机/复活幂等分发器
├── spot_watchdog.sh           # $0 e2-micro 双区错峰守夜狗
├── config.py / model.py       # 模型契约与 Decoder-only Transformer（支持 Pallas FA）
├── tokenizer.json             # 自训 16,384 中文 BPE 词表
├── prepare_commonsense_tpu.py # 反百科腔 4 源生活常识流式打包
├── train_pretrain_tpu.py      # TPU v5e FP32 主权重 + Pallas FA + 异步预取预训练
├── train_sft_tpu.py           # TPU v5e 固定 shape FP32 主权重多轮 SFT
├── simpo_patch_v31.py         # TPU 固定 shape SimPO 负偏好补丁（去莉莉幻觉）
├── eval_probe.py              # 20 道固定中文闲聊探针评测
├── chat_dunto.py              # 简易 Web / 终端聊天界面
├── stages/                    # 声明式阶段脚本（pretrain_stable / anneal_decay / sft_tpu / idle）
├── experiments/               # 缩放矩阵占位与记录（0.1B ✅ / 0.3B ⏳ / 0.5B ⏳）
├── notebooks/                 # Colab A100 30k Qwen3.5-9B 蒸馏笔记本
├── docs/                      # PLAN.md / RESOURCES.md / SPOT_AUTOPILOT.md / hf_model_card.md
└── scripts/
    ├── hf/                    # Hugging Face 批量/里程碑上传工具
    ├── data/                  # 早期分词器训练与数据准备脚本
    └── legacy/                # 早期 L4 GPU / 单次实验脚本（保留可复现性）
```

---

## Quick Start / 快速开始

```bash
# Run Web chat UI locally or on CPU
python3 chat_dunto.py --ckpt checkpoints/dunto_v3_1_simpo/latest.pt --tokenizer tokenizer.json --port 7860

# Switch active TPU training stage via stage.env
STAGE=pretrain_stable          # pretrain_stable | anneal_decay | sft_tpu | idle
```

See **[docs/SPOT_AUTOPILOT.md](docs/SPOT_AUTOPILOT.md)** for full Spot TPU automation instructions.

## Checkpoints / 开源权重

- Hugging Face: [`stanton-Ni/chat-0.1B-base`](https://huggingface.co/stanton-Ni/chat-0.1B-base) *(upcoming umbrella rename: `stanton-Ni/dunto-zh-scaling`)*

## License

MIT. See [LICENSE](LICENSE).
