# chat-0.1B (墩桶 / dunto)

Minimal PyTorch & PyTorch/XLA codebase for training, aligning, and running **100.7M-parameter (0.1B) Chinese conversational LLM (`dunto`)** from scratch — complete with a **$0-watchdog dual-zone Spot TPU Autopilot**.

一个从零预训练、蒸馏对齐 **1 亿参数（0.1B）纯中文闲聊大模型「墩桶 / dunto」** 的极简 PyTorch / TPU 代码库，内置 **$0 免费守夜机驱动的双区错峰 Spot TPU 全自动无人值守训练框架**。

---

## Highlights / 核心亮点

- **Model (`model.py`)**: 100.7M Decoder-only Transformer (`d_model=768`, `ffn_hidden=2048` SwiGLU, `n_layers=14`, GQA `12:4`, RoPE, RMSNorm, Weight Tying, `max_seq_len=1024`, custom `16,384` Chinese BPE vocab).
- **TPU v5e Turbo (`~97,000 tok/s`, 2.23× L4 GPU)**: FP32 master weights + FP32 AdamW + `torch.autocast("xla", bfloat16)` + native **TPU Pallas FlashAttention** + threaded `BatchPrefetcher`.
- **Open-Source TPU Spot Autopilot ([SPOT_AUTOPILOT.md](SPOT_AUTOPILOT.md))**:
  - `$0/mo` Always-Free `e2-micro` dual-zone off-peak watchdog (`spot_watchdog.sh`: EU ↔ US-West, never double-provisions)
  - GitHub-driven declarative stage switching (`stage.env` + `startup_tpu.sh` + 15-line `stages/*.sh` templates)
  - Private Hugging Face `.bin` fast-cache (zero repacking even on cross-zone rebuilds) + async checkpoint uploads + automatic `Stable -> Anneal` chaining
- **Post-Training**: Persona baked directly into weights (no `system_prompt`), 15k distilled everyday Chinese pairs (`sft_dunto_distill.jsonl`), and reference-free on-policy SimPO.

---

## Repo Layout / 仓库结构

```text
# Core Model & Training / 模型与训练核心
config.py                   Model / Pretrain / SFT / SimPO configs
model.py                    100.7M Decoder-only Transformer (CUDA SDPA + TPU Pallas FlashAttention)
tokenizer_train.py          16,384 Chinese BPE tokenizer training
prepare_data.py             Text cleaning, dedup, uint16 .bin packing
prepare_commonsense_tpu.py  Anti-encyclopedia everyday commonsense streaming packer
train_pretrain.py           CUDA WSD pretrain / annealing (supports --data-mix)
train_pretrain_tpu.py       TPU v5e FP32-master WSD pretrain + async HF backup + prefetcher
train_sft.py                CUDA multi-turn SFT (assistant-only loss masking)
train_sft_tpu.py            TPU v5e fixed-shape FP32-master SFT
train_simpo.py              Reference-free SimPO + SFT regularization
eval_probe.py               20-probe Chinese chat evaluation (data/probes.json)

# TPU Spot Autopilot (Open-Source MLOps) / 双区 Spot TPU 全自动无人值守框架
SPOT_AUTOPILOT.md           English + Chinese full guide / 中英双语完整文档
autopilot.env.example       Watchdog config template (copy to ~/autopilot.env, never commit)
spot_watchdog.sh            Dual-zone off-peak Spot TPU watchdog + SSH bootstrap
startup_tpu.sh              GitHub-pulling idempotent TPU bootstrap & stage dispatcher
stage.env                   Declarative stage manifest (edit 1-2 lines & git push to switch!)
stages/_common.sh           Shared HF cache / checkpoint / chaining helper library
stages/_template.sh         15-line template for adding any new custom stage
stages/pretrain_stable.sh   WSD Stable pretraining stage (auto-chains into anneal)
stages/anneal_decay.sh      WSD 10% Decay annealing stage
stages/sft_tpu.sh           Distilled SFT + probe eval + HF archival stage
stages/idle.sh              Standby mode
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
