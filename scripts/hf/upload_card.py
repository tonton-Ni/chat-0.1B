import os
from huggingface_hub import HfApi

HfApi(token=os.environ["HF_TOKEN"]).upload_file(
    path_or_fileobj="/home/Super_Skye/chat-0.1b/hf_model_card.md",
    path_in_repo="README.md",
    repo_id="stanton-Ni/chat-0.1B-base",
    repo_type="model",
)
print("CARD_UPLOADED")
