# 0.5B (Planned — Scaling Matrix Placeholder)

- **Status:** ⏳ **Scaffolded placeholder** awaiting compute budget / Google TRC quota
- **Token Budgets (Iso-token Matrix):** `5B` / `10B` / `20B` / `50B` unique Chinese tokens
- **Shared Setup:** Same `16,384` Chinese BPE tokenizer, same WSD schedule (`stable -> anneal`), same anti-encyclopedia commonsense corpus mix, and identical 20-probe evaluation protocol as `0.1B`.
- **Target Architecture (draft):** Decoder-only Transformer (`~500M` params, SwiGLU, GQA, RoPE, RMSNorm, Weight Tying). Exact dimensions locked right before launch.
