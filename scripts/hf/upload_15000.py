import os
from huggingface_hub import HfApi

api = HfApi(token=os.environ["HF_TOKEN"])
repo_id = "stanton-Ni/chat-0.1B-base"
path = "/home/Super_Skye/chat-0.1b/checkpoints/pretrain_edu/step_15000.pt"
api.upload_file(path_or_fileobj=path, path_in_repo="step_15000/step_15000.pt", repo_id=repo_id, repo_type="model")
api.upload_file(path_or_fileobj="/home/Super_Skye/chat-0.1b/tokenizer.json", path_in_repo="step_15000/tokenizer.json", repo_id=repo_id, repo_type="model")
api.upload_file(path_or_fileobj=path, path_in_repo="latest.pt", repo_id=repo_id, repo_type="model")
print("UPLOAD_DONE: step_15000", flush=True)
