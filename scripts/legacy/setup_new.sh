#!/usr/bin/env bash
set -e
set -x
cd ~/chat-0.1b
sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-pip nvidia-driver-550-server
pip3 install --upgrade pip
pip3 install torch numpy tokenizers datasets huggingface_hub
python3 - <<'PY'
from huggingface_hub import hf_hub_download
hf_hub_download(repo_id="stanton-Ni/chat-0.1B-base", filename="tokenizer.json", local_dir=".")
hf_hub_download(repo_id="stanton-Ni/chat-0.1B-base", filename="latest.pt", local_dir="checkpoints/pretrain_edu")
print("HF_DOWNLOAD_DONE")
PY
nohup python3 -u prepare_20b.py --source edu --target-tokens 12000000000 --drop-ai-tone > prep_edu.log 2>&1 < /dev/null &
echo "SETUP_AND_EDU_STARTED"
