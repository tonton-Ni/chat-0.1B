---
language:
- zh
license: mit
tags:
- chinese
- llm
- from-scratch
- pytorch
- tpu
- pytorch-xla
- pallas-flash-attention
- wsd
- distillation
- simpo
---

# dunto-zh-scaling (`墩桶 / dunto`, 0.1B published · 0.3B / 0.5B planned)

A pure Chinese sub-1B scaling workspace trained from scratch in pure PyTorch / PyTorch-XLA — zero customer-service tone, natural short Chinese replies, **no `system_prompt`** (persona baked directly into weights).

- **Codebase (MIT):** [github.com/tonton-Ni/dunto-zh-scaling](https://github.com/tonton-Ni/dunto-zh-scaling)
- **Spot TPU Autopilot (MITNC-1.0):** [github.com/tonton-Ni/tpu-spot-autopilot](https://github.com/tonton-Ni/tpu-spot-autopilot)

## Scaling Matrix Status

| Model Size | 5B | 10B | 20B | 50B | Post-Training |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`0.1B` (`100.69M`)** | ✅ Done | ✅ Done | ✅ `anneal_20b` | 🔜 Next | ✅ `v3` SFT + **`v3.1` SimPO** |
| **`0.3B` (planned)** | ⏳ TRC | ⏳ TRC | ⏳ TRC | ⏳ TRC | Scaffolded (`0.3B/`) |
| **`0.5B` (planned)** | ⏳ TRC | ⏳ TRC | ⏳ TRC | ⏳ TRC | Scaffolded (`0.5B/`) |

## 0.1B Architecture

- Decoder-only Transformer (`~100.69M` params with weight tying)
- `d_model=768`, `ffn_hidden=2048` (SwiGLU), `n_layers=14`, GQA `12:4`, RoPE, RMSNorm, `max_seq_len=1024`
- Custom `16,384` Chinese BPE tokenizer (`tokenizer.json`)

## 0.1B Training Summary

1. **Pretraining (`0 → 20B` unique tokens, WSD Stable):**
   - `0 → 8B`: `opencsg/chinese-fineweb-edu` on NVIDIA L4 (`~43.5k tok/s`, loss `7.80 → 2.28`).
   - `8B → 20B`: Anti-encyclopedia everyday-commonsense mix (`Zhihu-KOL 27%`, filtered `SkyPile 45%`, `chinese-fineweb-edu 25%`, stories `3%`) on a single Spot Cloud TPU **`v5e-1`** with FP32 master weights + `autocast(bf16)` + **TPU Pallas FlashAttention** (**`~97,000 tok/s`, `2.23× L4`**, domain-shifted loss **`4.67 → 2.45`**).
2. **WSD Decay (`anneal_20b/`):**
   - `2,000` steps (`~1.05B` tokens, `lr 6e-4 → 0`) on high-purity commonsense mix, reaching lowest loss **`2.4503`**.
3. **Post-Training (`dunto_v3_sft/` + `dunto_v3_1_simpo/`):**
   - Distilled **`29,962`** curated Chinese conversations (`26,465` single-turn + `3,497` multi-turn) from **`Qwen/Qwen3.5-9B`** via `vLLM` (Colab A100, `~2,800 tok/s`, `<think>` stripped, **5% opener-frequency cap** reducing `"哎呀"` to `0.8%`).
   - Fine-tuned for 3 epochs on TPU `v5e-1` with **FP32 master weights + `autocast(bf16)`** and full multi-turn assistant-only loss masking (`seq_len=384`, loss **`1.62–1.88`**).
   - Applied **`dunto_v3_1_simpo`** negative-preference SimPO patch (`2 epochs`, `margin 8.24 → 10.60`, `0/10` TinyStories hallucinations on short-greeting regression suite).

## Checkpoints in This Repo

| Path | Stage | Description |
| :--- | :--- | :--- |
| **`0.1B/dunto_v3_1_simpo/latest.pt`** | **SimPO v3.1 (Latest)** | v3 + negative-preference patch eliminating TinyStories greeting leaks |
| `0.1B/dunto_v3_sft/latest.pt` | SFT v3 | 20B + WSD anneal + 30k `Qwen3.5-9B` multi-turn distillation |
| `0.1B/dunto_v3_sft/eval_probe.txt` | Eval v3 | Fixed 20-probe Chinese multi-turn evaluation log |
| `0.1B/anneal_20b/latest.pt` | WSD Decay (20B) | Annealed 20B base checkpoint (`+tokenizer.json`) |
| `0.1B/latest.pt` | Stable (20B) | Final 20B stable-phase base checkpoint (`step 38,000`) |
| `0.1B/step_18000/` – `0.1B/step_36000/` | Milestones | Pure FP32 model weight snapshots (`432 MB` each) |
| `0.1B/step_5000/` – `0.1B/step_15000/` | Milestones (L4) | Early 8B `edu`-only snapshots (incl. AdamW optimizer) |
| `0.1B/dunto_v2_sft/epoch_3.pt` | SFT v2 | 8B + 15k `Qwen2.5-7B` distillation |
| `0.1B/dunto_v1_chat/` | Chat v1 | 8B + SFT + On-policy SimPO |
| `data/sft_dunto_v3_30k.jsonl` | Dataset | 29,962 curated single- & multi-turn distilled dialogs |
| `data/sft_dunto_distill.jsonl` | Dataset | 14,959 v2 distilled pairs |

## Key Engineering Notes

- **PyTorch/XLA Precision Pitfall:** Never set `XLA_USE_BF16=1` during low-LR SFT (`<= 5e-5`) — it casts FP32 master weights & AdamW states to BF16 and rounds small updates to zero. Use FP32 master weights + `torch.autocast("xla", dtype=torch.bfloat16)`.
- **TPU Pallas FlashAttention:** Pin `jax==0.4.33` to match `torch_xla 2.5.1` `libtpu`, pass explicit `sm_scale = 1/sqrt(head_dim)`, and pad `head_dim=64 -> 128` (`65k -> 97k tok/s` on `v5e-1`).
