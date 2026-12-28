# chat-0.1B

Minimal PyTorch codebase for training and aligning a **100.7M-parameter (0.1B) Chinese conversational LLM** from scratch.

## Architecture

- Decoder-only Transformer (`model.py`)
- **Params:** `~100.7M` (with weight tying)
- **Vocab:** `16,384` custom Chinese BPE (`tokenizer_train.py`)
- **Config:** `d_model=768`, `ffn_hidden=2048` (SwiGLU), `n_layers=14`, GQA `12:4`, RoPE, RMSNorm, `max_seq_len=1024`
- **Schedule:** Warmup-Stable-Decay (WSD) with online multi-source `.bin` mixing

## Planned Experiments

1. **Data mix for grammar vs. chat feel:** Comparing `chinese-fineweb-edu` vs. `LCCC` vs. Chinese TinyStories ratios (e.g., 40% / 60% / 80% edu) over 20B+ tokens.
2. **WSD annealing style shift:** Reusing one stable-phase checkpoint to test different decay mixes in the final 10% tokens before SFT.
3. **On-policy SimPO against repetition:** Sampling failure cases (repetitions, dry replies) from the SFT model as `rejected` pairs for reference-free SimPO.

## Repo Layout

```text
config.py           Model & training configs
model.py            100.7M Decoder-only model
tokenizer_train.py  16,384 BPE tokenizer training
prepare_data.py     Cleaning, dedup, single-source packing & SFT filtering
prepare_20b.py      Streaming multi-source 20B .bin packer
train_pretrain.py   WSD pretrain / annealing (supports --data-mix)
train_sft.py        Multi-turn SFT (assistant-only loss masking)
train_simpo.py      Reference-free SimPO + SFT regularization
eval_probe.py       Fixed probe evaluation script
smoke_test.py       Local/cloud smoke test
data/probes.json    20 fixed Chinese chat evaluation probes
```

## Quick Start

```bash
# Smoke test
python3 smoke_test.py

# Pack individual sources (example: 12B edu, 5B dialogue, 3B stories)
python3 prepare_20b.py --source edu --target-tokens 12000000000 --drop-ai-tone
python3 prepare_20b.py --source dialogue --target-tokens 5000000000 --drop-ai-tone
python3 prepare_20b.py --source stories --target-tokens 3000000000 --drop-ai-tone

# Pretrain with online weighted mixing
python3 train_pretrain.py --data-mix edu:0.6,dialogue:0.25,stories:0.15 --out-dir checkpoints/pretrain --phase stable

# SFT & SimPO
python3 train_sft.py --data-jsonl data/sft.jsonl --init-ckpt checkpoints/anneal/latest.pt --out-dir checkpoints/sft
python3 train_simpo.py --data-jsonl data/simpo.jsonl --init-ckpt checkpoints/sft/latest.pt --out-dir checkpoints/simpo
```

## License

MIT. See [LICENSE](LICENSE).
