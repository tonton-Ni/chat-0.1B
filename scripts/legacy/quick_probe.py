import torch
from tokenizers import Tokenizer
from config import ModelConfig
from model import ChatLLM

tok = Tokenizer.from_file("tokenizer.json")
ckpt = torch.load("checkpoints/pretrain_edu/step_2500.pt", map_location="cpu", weights_only=False)
mcfg = ModelConfig(**ckpt["model_config"])
m = ChatLLM(mcfg).eval()
m.load_state_dict(ckpt["model"])

prompts = [
    "今天天气真不错，我和朋友一起去公园",
    "深度学习其实并没有想象中那么难，只要",
    "哈喽，你最近在忙什么呢？",
    "如果一个人每天坚持早睡早起，那么他的身体",
]
for p in prompts:
    inp = torch.tensor([tok.encode(p).ids], dtype=torch.long)
    out = m.generate(inp, max_new_tokens=50, temperature=0.8, top_p=0.9, repetition_penalty=1.12)
    print(f"\n[提示] {p}")
    print(f"[续写] {tok.decode(out[0, inp.size(1):].tolist(), skip_special_tokens=True)}")
