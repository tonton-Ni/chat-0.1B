#!/usr/bin/env bash
# Copy this template to stages/<your_stage>.sh, then set STAGE=<your_stage> in stage.env!
set -euo pipefail
source "$(dirname "$0")/_common.sh"
stage_init

# 1. Fetch base checkpoint / data from HF (auto-skips if already present locally)
ensure_hf_file "$HF_MODEL_REPO" "latest.pt" "checkpoints/custom/init.pt" model 100000000

# 2. Run your training / eval command
# python3 -u your_script.py --init-from checkpoints/custom/init.pt --out-dir checkpoints/custom

# 3. Upload artifact to HF (uses ~/.hf_env automatically)
# upload_hf_file "checkpoints/custom/latest.pt" "custom/latest.pt"

# 4. Optionally chain into AUTO_NEXT_STAGE
chain_next_stage
