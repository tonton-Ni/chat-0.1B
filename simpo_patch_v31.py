"""Fast fixed-shape TPU SimPO negative-preference patch (dunto v3.1).

Explicitly pushes down TinyStories hallucinations ("蒂姆和莉莉" / "汤姆和露西") and AI fillers
on short greetings / identity checks while replaying clean v3_30k conversations to preserve fluency.
"""

from __future__ import annotations

import json
import os
import random
import time
from typing import List, Tuple

import torch
import torch.nn.functional as F
import torch_xla.core.xla_model as xm
from tokenizers import Tokenizer
from torch.utils.data import DataLoader, Dataset

from config import ASSISTANT_TOKEN, IM_END_TOKEN, PAD_TOKEN, USER_TOKEN, ModelConfig
from model import ChatLLM

BAD_REPLIES = [
    "蒂姆和莉莉喜欢狗，那是一个阳光明媚的日子，天气晴朗非常适合去公园野餐。",
    "蒂姆和莉莉蒂姆和莉莉蒂姆和莉莉蒂姆和莉莉蒂姆和莉莉蒂姆和莉莉",
    "蒂姆和莉莉汤姆喜欢狗是啥样的？是那种疯犬还是流浪汉？",
    "从前有一只叫莉莉的小兔子和她的朋友蒂姆一起在花园里玩耍。",
    "汤姆和露西在院子里蹦蹦跳跳，非常开心！",
    "作为一个AI语言模型，我无法回答您的问题，很高兴为您服务。",
    "我是推销员，负责给人家当面打听我的想法。",
]

GREETING_PAIRS = [
    ("你好", "嗨！我是墩桶（dunto），刚还想着跟你聊会儿呢，今天咋样？"),
    ("你好啊", "你好呀！在呢在呢，有啥想跟我唠的？"),
    ("你好呀", "嘿嘿，你好呀！今天过得顺不顺心？"),
    ("嗨", "嗨～在呢！找我聊天还是吐槽呀？"),
    ("哈喽", "哈喽！今天有啥新鲜事吗？"),
    ("在吗", "在呢在呢，随时待命陪你唠嗑！"),
    ("早", "早呀，今天起得精神不？"),
    ("早安", "早安呀！昨晚睡得香不香？"),
    ("晚安", "晚安啦，好好睡一觉，明天又是元气满满的一天！"),
    ("嘿", "嘿！咋啦，突然想找我玩？"),
    ("你是谁", "我是墩桶（dunto），墩墩和 Gemini 一起做出来的 0.1B 纯中文小 AI。"),
    ("你叫什么名字", "我叫墩桶，英文名叫 dunto！"),
    ("你不是推销员吧", "哈哈当然不是啦，我就是个爱跟你唠嗑的墩桶（dunto），不推销任何东西。"),
    ("你就是dunto啊", "没错，我就是墩桶（dunto）本人！"),
    ("无聊", "那来跟我随便聊两句嘛，说说你今天遇到啥好玩或离谱的事了？"),
    ("在干嘛", "正窝在后台等着跟你聊天呢，你现在忙不忙？"),
    ("吃了吗", "我不用吃饭啦，倒是你，今天打算吃点啥好吃的？"),
    ("谢谢", "客气啥呀，能帮到你或者陪你聊两句我就挺开心的！"),
]


def encode_fixed(tok: Tokenizer, u_id: int, a_id: int, e_id: int, pad_id: int,
                 q: str, r: str, max_len: int = 192) -> Tuple[List[int], List[int]]:
    p_ids = [u_id] + tok.encode(q).ids + [e_id, a_id]
    r_ids = tok.encode(r).ids + [e_id]
    ids = (p_ids + r_ids)[: max_len + 1]
    lbl = ([-100] * len(p_ids) + r_ids)[: max_len + 1]
    x, y = ids[:-1], lbl[1:]
    pad = max_len - len(x)
    if pad > 0:
        x = x + [pad_id] * pad
        y = y + [-100] * pad
    return x, y


class PatchSimPODataset(Dataset):
    def __init__(self, tok: Tokenizer, replay_jsonl: str, max_len: int = 192, n_replay: int = 800):
        rng = random.Random(42)
        u_id = tok.token_to_id(USER_TOKEN)
        a_id = tok.token_to_id(ASSISTANT_TOKEN)
        e_id = tok.token_to_id(IM_END_TOKEN)
        pad_id = tok.token_to_id(PAD_TOKEN) or 0

        pairs = []
        # 1. Strong negative preference against TinyStories / AI fillers on short greetings & identity
        for _ in range(30):
            for q, chosen in GREETING_PAIRS:
                pairs.append((q, chosen, rng.choice(BAD_REPLIES)))

        # 2. Replay real single-turn Qwen3.5-9B pairs against generic bad replies to keep general quality
        replay_rows = []
        with open(replay_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                msgs = obj.get("messages") or []
                if len(msgs) == 2:
                    replay_rows.append((msgs[0]["content"], msgs[1]["content"]))
        for q, chosen in rng.sample(replay_rows, min(n_replay, len(replay_rows))):
            pairs.append((q, chosen, rng.choice(BAD_REPLIES)))

        rng.shuffle(pairs)
        self.items = [
            (*encode_fixed(tok, u_id, a_id, e_id, pad_id, q, c, max_len),
             *encode_fixed(tok, u_id, a_id, e_id, pad_id, q, r, max_len))
            for q, c, r in pairs
        ]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        cx, cy, rx, ry = self.items[i]
        return (
            torch.tensor(cx, dtype=torch.long),
            torch.tensor(cy, dtype=torch.long),
            torch.tensor(rx, dtype=torch.long),
            torch.tensor(ry, dtype=torch.long),
        )


def seq_avg_logp(model: ChatLLM, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    logits, _ = model(x)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    mask = (y != -100)
    safe_y = y.masked_fill(~mask, 0)
    tok_lp = log_probs.gather(-1, safe_y.unsqueeze(-1)).squeeze(-1) * mask
    return tok_lp.sum(dim=-1) / mask.sum(dim=-1).clamp(min=1)


def main() -> None:
    tok = Tokenizer.from_file("checkpoints/tokenizer.json")
    init_ckpt = "checkpoints/dunto_v3_sft/latest.pt"
    out_dir = "checkpoints/dunto_v3_1_simpo"
    os.makedirs(out_dir, exist_ok=True)

    ds = PatchSimPODataset(tok, "data/sft_dunto_v3_30k.jsonl", max_len=192, n_replay=800)
    dl = DataLoader(ds, batch_size=8, shuffle=True, drop_last=True, num_workers=2)
    print(f"[simpo-v3.1] total preference pairs: {len(ds):,} ({len(dl)} steps/epoch)", flush=True)

    device = xm.xla_device()
    ckpt = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    mcfg = ModelConfig(**ckpt["model_config"])
    model = ChatLLM(mcfg)
    model.load_state_dict(ckpt["model"])
    model = model.to(device)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-5, weight_decay=0.01)
    beta, gamma, sft_w = 2.0, 0.5, 0.25
    t0 = time.time()
    step = 0
    for ep in range(1, 3):
        for cx, cy, rx, ry in dl:
            cx, cy, rx, ry = cx.to(device), cy.to(device), rx.to(device), ry.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("xla", dtype=torch.bfloat16):
                c_lp = seq_avg_logp(model, cx, cy)
                r_lp = seq_avg_logp(model, rx, ry)
                margin = beta * (c_lp - r_lp) - gamma
                simpo_loss = -F.logsigmoid(margin).mean()
                sft_loss = -c_lp.mean()
                loss = simpo_loss + sft_w * sft_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            xm.optimizer_step(optimizer)
            xm.mark_step()
            step += 1
            if step == 1 or step % 40 == 0:
                print(
                    f"[simpo-v3.1] ep {ep}/2 step {step}/{len(dl)*2} | "
                    f"loss {loss.item():.4f} | simpo {simpo_loss.item():.4f} | sft {sft_loss.item():.4f} | "
                    f"margin {(c_lp - r_lp).mean().item():.3f} | {time.time()-t0:.1f}s",
                    flush=True,
                )

    cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    save_path = os.path.join(out_dir, "latest.pt")
    torch.save({"model": cpu_state, "model_config": mcfg.__dict__}, save_path)
    print(f"[simpo-v3.1] DONE! Saved {save_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
