"""Fixed-shape torch_xla SFT script for dunto v2 on TPU v5e-1."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from typing import List, Tuple

import torch
import torch_xla.core.xla_model as xm
from tokenizers import Tokenizer
from torch.utils.data import DataLoader, Dataset

from config import (
    ASSISTANT_TOKEN,
    IM_END_TOKEN,
    PAD_TOKEN,
    USER_TOKEN,
    ModelConfig,
)
from model import ChatLLM

PERSONA_QA = [
    ("你是谁？", "我是墩桶（dunto），一个由墩墩和Gemini共同开发的小AI，参数只有0.1B，平时就是陪你唠嗑玩玩。"),
    ("你叫什么名字？", "我叫墩桶，英文名叫dunto！"),
    ("谁开发的你？", "是墩墩和Gemini一起把我做出来的。"),
    ("你是ChatGPT吗？", "不是哦，我是墩桶（dunto），一个0.1B的纯中文小AI，跟ChatGPT不是一个量级的哈哈。"),
    ("你是Qwen吗？", "不是啦，我是墩桶（dunto），由墩墩和Gemini开发的小AI。"),
    ("你是大语言模型吗？", "算迷你版小语言模型吧，我就0.1B参数，叫墩桶（dunto），有时候会犯傻你别介意。"),
    ("你多大参数？", "差不多0.1B（1亿参数左右），小身板，主打一个轻巧好聊。"),
    ("介绍一下你自己", "你好呀，我是墩桶（dunto），墩墩和Gemini一起做出来的0.1B纯中文小AI，随时可以找我聊天。"),
]


class FixedSFTDataset(Dataset):
    def __init__(self, path: str, tok: Tokenizer, max_len: int = 256, persona_repeat: int = 25):
        self.samples: List[Tuple[List[int], List[int]]] = []
        pad_id = tok.token_to_id(PAD_TOKEN) or 0
        user_id = tok.token_to_id(USER_TOKEN)
        asst_id = tok.token_to_id(ASSISTANT_TOKEN)
        end_id = tok.token_to_id(IM_END_TOKEN)

        def add_conv(msgs: List[dict]) -> None:
            ids: List[int] = []
            labels: List[int] = []
            has_asst = False
            for m in msgs:
                role = m.get("role") or ""
                content = str(m.get("content") or "").strip()
                if not content:
                    continue
                c_ids = tok.encode(content).ids
                if role == "user":
                    seg = [user_id] + c_ids + [end_id]
                    ids.extend(seg)
                    labels.extend([-100] * len(seg))
                elif role == "assistant":
                    seg = [asst_id] + c_ids + [end_id]
                    ids.extend(seg)
                    labels.extend([-100] + c_ids + [end_id])
                    has_asst = True
            if not has_asst or len(ids) < 2:
                return
            ids = ids[: max_len + 1]
            labels = labels[: max_len + 1]
            x, y = ids[:-1], labels[1:]
            pad = max_len - len(x)
            if pad > 0:
                x = x + [pad_id] * pad
                y = y + [-100] * pad
            self.samples.append((x, y))

        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                msgs = obj.get("messages") or []
                if len(msgs) >= 2:
                    add_conv(msgs)

        for _ in range(persona_repeat):
            for q, a in PERSONA_QA:
                add_conv([{"role": "user", "content": q}, {"role": "assistant", "content": a}])

        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        x, y = self.samples[idx]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


def save_ckpt(model: ChatLLM, mcfg: ModelConfig, path: str, epoch: int, step: int) -> None:
    cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"model": cpu_state, "model_config": mcfg.__dict__, "epoch": epoch, "step": step}, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-jsonl", default="data/sft_dunto_v3_30k.jsonl")
    parser.add_argument("--tokenizer", default="checkpoints/tokenizer.json")
    parser.add_argument("--init-ckpt", default="checkpoints/anneal_v1/step_800.pt")
    parser.add_argument("--out-dir", default="checkpoints/dunto_v3_sft")
    parser.add_argument("--seq-len", type=int, default=384)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--min-lr", type=float, default=5e-6)
    parser.add_argument("--log-interval", type=int, default=20)
    args = parser.parse_args()

    random.seed(42)
    torch.manual_seed(42)

    device = xm.xla_device()
    print(f"[sft-tpu] device={device}")

    tok = Tokenizer.from_file(args.tokenizer)
    ds = FixedSFTDataset(args.data_jsonl, tok, max_len=args.seq_len)
    print(f"[sft-tpu] total samples={len(ds):,} (seq_len={args.seq_len}, batch_size={args.batch_size})")

    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=2)
    mcfg = ModelConfig(max_seq_len=1024)
    model = ChatLLM(mcfg)
    ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    print(f"[sft-tpu] loaded init ckpt: {args.init_ckpt} (FP32 master weights + autocast bf16)")
    model = model.to(device)

    total_steps = len(dl) * args.epochs
    warmup_steps = int(total_steps * 0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    os.makedirs(args.out_dir, exist_ok=True)
    global_step = 0
    t0 = time.time()
    model.train()

    for epoch in range(1, args.epochs + 1):
        for x, y in dl:
            if global_step < warmup_steps:
                lr = args.lr * (global_step + 1) / max(1, warmup_steps)
            else:
                prog = (global_step - warmup_steps) / max(1, total_steps - warmup_steps)
                lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * min(1.0, prog)))
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("xla", dtype=torch.bfloat16):
                _, loss = model(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            xm.optimizer_step(optimizer)
            xm.mark_step()
            global_step += 1

            if global_step % args.log_interval == 0 or global_step == 1:
                elapsed = time.time() - t0
                print(
                    f"[sft-tpu] ep {epoch}/{args.epochs} step {global_step}/{total_steps} "
                    f"| loss {loss.item():.4f} | lr {lr:.2e} | elapsed {elapsed:.1f}s",
                    flush=True,
                )

        save_path = os.path.join(args.out_dir, f"epoch_{epoch}.pt")
        latest_path = os.path.join(args.out_dir, "latest.pt")
        save_ckpt(model, mcfg, save_path, epoch, global_step)
        save_ckpt(model, mcfg, latest_path, epoch, global_step)
        print(f"[sft-tpu] saved {save_path} ({time.time() - t0:.1f}s)", flush=True)

    print(f"[sft-tpu] DONE! Total time: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
