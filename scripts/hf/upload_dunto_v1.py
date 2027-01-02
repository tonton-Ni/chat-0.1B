import os
from huggingface_hub import HfApi

api = HfApi(token=os.environ["HF_TOKEN"])
repo_id = "stanton-Ni/chat-0.1B-base"
files = [
    ("/home/Super_Skye/chat-0.1b/checkpoints/simpo_dunto/latest.pt", "dunto_v1_chat/simpo_dunto.pt"),
    ("/home/Super_Skye/chat-0.1b/checkpoints/sft_dunto_v2/latest.pt", "dunto_v1_chat/sft_dunto_v2.pt"),
    ("/home/Super_Skye/chat-0.1b/dunto_final_eval.txt", "dunto_v1_chat/dunto_final_eval.txt"),
    ("/home/Super_Skye/chat-0.1b/tokenizer.json", "dunto_v1_chat/tokenizer.json"),
]
for local, remote in files:
    if os.path.exists(local):
        print(f"Uploading {remote} ...", flush=True)
        api.upload_file(path_or_fileobj=local, path_in_repo=remote, repo_id=repo_id, repo_type="model")
print("DUNTO_V1_SYNCED", flush=True)
