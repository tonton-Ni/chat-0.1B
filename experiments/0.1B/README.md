# 0.1B (`dunto`, 100.69M)

- **Status:** ✅ `20B` pretraining + `anneal_20b` + `v3` multi-turn SFT + `v3.1` SimPO **completed** (`50B` continuation next)
- **Architecture:** `d_model=768`, `ffn_hidden=2048` (SwiGLU), `n_layers=14`, GQA `12:4`, RoPE, RMSNorm, Weight Tying, `max_seq_len=1024`, `vocab=16,384`
- **Throughput:** `~97,000 tok/s` on a single Spot Cloud TPU `v5e-1` (FP32 master + `autocast(bf16)` + TPU Pallas FlashAttention)
- **Checkpoints (Hugging Face):** `dunto_v3_1_simpo/latest.pt`, `dunto_v3_sft/latest.pt`, `anneal_20b/latest.pt`, `latest.pt` (`step 38,000`), `step_18000/`–`step_36000/`
