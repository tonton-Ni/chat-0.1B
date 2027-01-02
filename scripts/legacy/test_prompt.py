import torch
from tokenizers import Tokenizer
from config import ModelConfig
from model import ChatLLM

t = Tokenizer.from_file("tokenizer.json")
c = torch.load("checkpoints/pretrain_edu/latest.pt", map_location="cpu", weights_only=False)
m = ChatLLM(ModelConfig(**c["model_config"])).eval()
m.load_state_dict(c["model"])
prompt = "刘慈欣是"
inp = torch.tensor([t.encode(prompt).ids])
out = m.generate(inp, max_new_tokens=60, temperature=0.7, top_p=0.9, repetition_penalty=1.12)
print(prompt + t.decode(out[0, inp.size(1):].tolist(), skip_special_tokens=True))
