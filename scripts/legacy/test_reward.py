import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

model_id = "internlm/internlm2-1_8b-reward"
print(f"[rm] loading {model_id} on CPU ...", flush=True)
tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
cfg.rope_scaling = None
rm = AutoModel.from_pretrained(
    model_id,
    config=cfg,
    torch_dtype=torch.float32,
    trust_remote_code=True,
).eval()

cases = [
    ("好闲聊(共情)", "今天考试考砸了，好难过啊", "抱抱你呀，考砸了心里肯定不好受，今晚先别想成绩啦，吃点好吃的缓一缓，想吐槽随时跟我说！"),
    ("烂闲聊(冷场)", "今天考试考砸了，好难过啊", "哦。"),
    ("烂闲聊(AI客服腔)", "今天考试考砸了，好难过啊", "作为一个人工智能助手，我很高兴为您服务。建议您制定合理的学习计划，希望这对您有所帮助。"),
    ("烂闲聊(复读机)", "今天考试考砸了，好难过啊", "好难过好难过好难过好难过好难过好难过"),
    ("烂闲聊(百科腔)", "哈喽，你最近在忙什么呢？", "1998年，钱穆先生发明了宇宙连续主义，职业教育是国家教育体系的重要组成部分。"),
]

print("\n=== 打分测试 ===")
for tag, q, a in cases:
    chat = [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    score = rm.get_score(tok, chat)
    print(f"{tag:14s} | score = {score:+.4f} | {a[:36]}")
