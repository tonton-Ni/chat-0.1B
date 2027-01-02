import os
from huggingface_hub import HfApi

api = HfApi(token=os.environ["HF_TOKEN"])
repo_id = "stanton-Ni/chat-0.1B-base"
for step in ["5000", "8000"]:
    local = f"/home/Super_Skye/chat-0.1b/checkpoints/pretrain_edu/step_{step}.pt"
    if os.path.exists(local):
        print(f"Uploading {step}/step_{step}.pt ...", flush=True)
        api.upload_file(
            path_or_fileobj=local,
            path_in_repo=f"step_{step}/step_{step}.pt",
            repo_id=repo_id,
            repo_type="model",
        )
        api.upload_file(
            path_or_fileobj="/home/Super_Skye/chat-0.1b/tokenizer.json",
            path_in_repo=f"step_{step}/tokenizer.json",
            repo_id=repo_id,
            repo_type="model",
        )
print("MILESTONES_DONE", flush=True)
