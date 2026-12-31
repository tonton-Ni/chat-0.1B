"""多轮对话 SFT 微调脚本: 严格仅对 Assistant 回复与 <|im_end|> 计算 Loss."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from contextlib import nullcontext
from typing import List, Tuple

import torch
from tokenizers import Tokenizer
from torch.utils.data import DataLoader, Dataset

from config import (
    ASSISTANT_TOKEN,
    IM_END_TOKEN,
    PAD_TOKEN,
    SYSTEM_TOKEN,
    USER_TOKEN,
    ModelConfig,
    SFTConfig,
)
from model import ChatLLM


class SFTDataset(Dataset):
    def __init__(self, path: str, tok: Tokenizer, max_len: int, system_prompt: str):
        self.samples: List[Tuple[List[int], List[int]]] = []
        pad_id = tok.token_to_id(PAD_TOKEN) or 0
        sys_id = tok.token_to_id(SYSTEM_TOKEN)
        user_id = tok.token_to_id(USER_TOKEN)
        asst_id = tok.token_to_id(ASSISTANT_TOKEN)
        end_id = tok.token_to_id(IM_END_TOKEN)

        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                msgs = obj.get("messages") or obj.get("conversations") or []
                if not msgs:
                    continue
                if system_prompt:
                    ids: List[int] = [sys_id] + tok.encode(system_prompt).ids + [end_id]
                    labels: List[int] = [-100] * len(ids)
                else:
                    ids = []
                    labels = []

                for m in msgs:
                    role = m.get("role") or m.get("from") or ""
                    content = m.get("content") or m.get("value") or ""
                    c_ids = tok.encode(content).ids
                    if role in ("user", "human"):
                        seg = [user_id] + c_ids + [end_id]
                        ids.extend(seg)
                        labels.extend([-100] * len(seg))
                    elif role in ("assistant", "gpt"):
                        seg = [asst_id] + c_ids + [end_id]
                        ids.extend(seg)
                        # 仅对 Assistant 内容和 <|im_end|> 计算 loss
                        labels.extend([-100] + c_ids + [end_id])

                if len(ids) < 2:
                    continue
                ids = ids[: max_len + 1]
                labels = labels[: max_len + 1]
                # 右移对齐
                self.samples.append((ids[:-1], labels[1:]))

        self.pad_id = pad_id
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[List[int], List[int]]:
        return self.samples[idx]


def collate_fn(batch, pad_id: int):
    max_len = max(len(x[0]) for x in batch)
    xs, ys = [], []
    for inp, lbl in batch:
        pad = max_len - len(inp)
        xs.append(inp + [pad_id] * pad)
        ys.append(lbl + [-100] * pad)
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-jsonl", default=SFTConfig.data_jsonl)
    parser.add_argument("--tokenizer", default=SFTConfig.tokenizer_path)
    parser.add_argument("--init-ckpt", default=SFTConfig.init_ckpt)
    parser.add_argument("--out-dir", default=SFTConfig.out_dir)
    parser.add_argument("--epochs", type=int, default=SFTConfig.epochs)
    parser.add_argument("--micro-batch-size", type=int, default=SFTConfig.micro_batch_size)
    parser.add_argument("--grad-accum-steps", type=int, default=SFTConfig.grad_accum_steps)
    parser.add_argument("--lr", type=float, default=SFTConfig.learning_rate)
    args = parser.parse_args()

    cfg = SFTConfig(
        data_jsonl=args.data_jsonl,
        tokenizer_path=args.tokenizer,
        init_ckpt=args.init_ckpt,
        out_dir=args.out_dir,
        epochs=args.epochs,
        micro_batch_size=args.micro_batch_size,
        grad_accum_steps=args.grad_accum_steps,
        learning_rate=args.lr,
    )
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    ctx = torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16) if use_bf16 else nullcontext()

    tok = Tokenizer.from_file(cfg.tokenizer_path)
    ds = SFTDataset(cfg.data_jsonl, tok, cfg.max_seq_len, cfg.system_prompt)
    print(f"[sft] 加载对话样本数: {len(ds):,}")
    dl = DataLoader(
        ds,
        batch_size=cfg.micro_batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, ds.pad_id),
    )

    mcfg = ModelConfig(max_seq_len=cfg.max_seq_len)
    model = ChatLLM(mcfg).to(device)
    if os.path.exists(cfg.init_ckpt):
        ckpt = torch.load(cfg.init_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        print(f"[sft] 已加载权重: {cfg.init_ckpt}")

    total_steps = max(1, (len(dl) * cfg.epochs) // cfg.grad_accum_steps)
    warmup_steps = int(total_steps * cfg.warmup_ratio)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)

    os.makedirs(cfg.out_dir, exist_ok=True)
    global_step = 0
    model.train()
    for epoch in range(cfg.epochs):
        optimizer.zero_grad(set_to_none=True)
        for i, (x, y) in enumerate(dl):
            x, y = x.to(device), y.to(device)
            with ctx:
                _, loss = model(x, y)
                loss = loss / cfg.grad_accum_steps
            loss.backward()

            if (i + 1) % cfg.grad_accum_steps == 0:
                if global_step < warmup_steps:
                    lr = cfg.learning_rate * (global_step + 1) / max(1, warmup_steps)
                else:
                    prog = (global_step - warmup_steps) / max(1, total_steps - warmup_steps)
                    lr = cfg.min_lr + 0.5 * (cfg.learning_rate - cfg.min_lr) * (1 + math.cos(math.pi * min(1.0, prog)))
                for pg in optimizer.param_groups:
                    pg["lr"] = lr
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % cfg.log_interval == 0:
                    print(f"[sft] ep {epoch+1} step {global_step}/{total_steps} | loss {loss.item()*cfg.grad_accum_steps:.4f} | lr {lr:.2e}")

        save_path = os.path.join(cfg.out_dir, f"epoch_{epoch+1}.pt")
        latest = os.path.join(cfg.out_dir, "latest.pt")
        torch.save({"model": model.state_dict(), "model_config": mcfg.__dict__, "epoch": epoch + 1}, save_path)
        torch.save({"model": model.state_dict(), "model_config": mcfg.__dict__, "epoch": epoch + 1}, latest)
        print(f"[sft] 已保存 {save_path}")


if __name__ == "__main__":
    main()
