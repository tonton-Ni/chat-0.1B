import os
from huggingface_hub import HfApi

api = HfApi(token=os.environ["HF_TOKEN"])
repo_id = "stanton-Ni/chat-0.1B-base"
ckpt_dir = "/home/Super_Skye/chat-0.1b/checkpoints/pretrain_edu"
steps = sorted(
    [int(f.split("_")[1].split(".")[0]) for f in os.listdir(ckpt_dir) if f.startswith("step_") and f.endswith(".pt")]
)
latest_step = steps[-1]
latest_path = os.path.join(ckpt_dir, f"step_{latest_step}.pt")
print(f"Latest milestone: step_{latest_step}.pt", flush=True)

api.upload_file(path_or_fileobj=latest_path, path_in_repo=f"step_{latest_step}/step_{latest_step}.pt", repo_id=repo_id, repo_type="model")
api.upload_file(path_or_fileobj="/home/Super_Skye/chat-0.1b/tokenizer.json", path_in_repo=f"step_{latest_step}/tokenizer.json", repo_id=repo_id, repo_type="model")
api.upload_file(path_or_fileobj=latest_path, path_in_repo="latest.pt", repo_id=repo_id, repo_type="model")
print(f"UPLOAD_DONE: step_{latest_step}", flush=True)
