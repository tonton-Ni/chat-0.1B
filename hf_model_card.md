---
language:
- zh
license: mit
tags:
- pytorch
- llm
- pretraining
- chinese
- causal-lm
- small-language-model
pipeline_tag: text-generation
---

# chat-0.1B-base

A **100.7M-parameter (0.1B)** Chinese Decoder-only base language model trained from scratch in pure PyTorch on a single NVIDIA L4 GPU.

> **Work in progress:** This repository currently holds an intermediate pretraining checkpoint (`step_4500.pt`, ~2.36B tokens seen out of a 12B-token `chinese-fineweb-edu` run). It is a **base model** (not yet annealed, SFT-tuned, or SimPO-aligned).

- **Code repository:** [github.com/tonton-Ni/chat-0.1B](https://github.com/tonton-Ni/chat-0.1B)
- **Author:** Stanton Ni (independent middle school student developer)

## Architecture

| Item | Value |
| :--- | :--- |
| Parameters | `100.69M` (weight tying enabled) |
| Vocab size | `16,384` (custom Chinese BPE, `tokenizer.json`) |
| `d_model` / `ffn_hidden` | `768` / `2048` (SwiGLU) |
| Layers | `14` |
| Attention | GQA `12:4` (12 Q heads, 4 KV heads) + RoPE |
| Norm | RMSNorm |
| Context length | `1024` |

## Training Details

- **Dataset:** `opencsg/chinese-fineweb-edu` packed to `data/edu.bin` (`12.00B` tokens, deduplicated `uint16`)
- **Schedule:** WSD (Warmup-Stable-Decay), `lr=6e-4`, `warmup_steps=1000`, `global_batch_size=524,288 tokens/step`
- **Precision & Hardware:** `bfloat16` + `torch.compile` on 1× NVIDIA L4 (`~43.5k tok/s`)
- **Loss progress:** `7.80` (step 50) → `5.38` (step 140) → `2.50` (step 2960) → **`2.41`** (step 4400)

## Sample Outputs (`step_4500.pt`, ~2.36B tokens)

| Prompt | Base Continuation |
| :--- | :--- |
| `深度学习其实并没有想象中那么难，只要` | `不懈努力,你真的会去获取成功吗? "在人工智能方面 我的看法是,我们的发展需要重视人的素质和能力的培养."` |
| `刘慈欣是` | `新疆大学的"小老师",在2017年上半年获得国家励志奖学金.` |

*(Grammar and entity-intro patterns are already emerging; factual accuracy and chat style will be addressed in upcoming dialogue annealing, SFT, and on-policy SimPO stages.)*

## Files

- `latest.pt` — PyTorch checkpoint (`model`, `optimizer`, `step`, `model_config`)
- `tokenizer.json` — Custom 16,384-token BPE tokenizer
- `config.py` — Architecture and training configuration

## Next Steps

1. Finish 12B `edu.bin` pretraining run
2. Dialogue annealing (WSD decay phase)
3. Multi-turn SFT (assistant-only loss masking)
4. On-policy SimPO to reduce repetition and stiff/encyclopedic tone

## License

MIT
