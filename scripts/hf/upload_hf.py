import os
from huggingface_hub import HfApi

token = os.environ["HF_TOKEN"]
api = HfApi(token=token)
user = api.whoami()["name"]
repo_id = f"{user}/chat-0.1B-base"
print("REPO:", repo_id, flush=True)
api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)

files = [
    ("/home/Super_Skye/chat-0.1b/checkpoints/pretrain_edu/latest.pt", "latest.pt"),
    ("/home/Super_Skye/chat-0.1b/tokenizer.json", "tokenizer.json"),
    ("/home/Super_Skye/chat-0.1b/config.py", "config.py"),
    ("/home/Super_Skye/chat-0.1b/README.md", "README.md"),
]
for local, remote in files:
    if os.path.exists(local):
        print(f"Uploading {remote}...", flush=True)
        api.upload_file(path_or_fileobj=local, path_in_repo=remote, repo_id=repo_id, repo_type="model")
print("UPLOAD_DONE:", f"https://huggingface.co/{repo_id}", flush=True)
