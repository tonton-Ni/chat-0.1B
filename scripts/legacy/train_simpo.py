"""SimPO 偏好对齐脚本: 无需 Reference 模型，自带长度归一化 + SFT 正则."""

from __future__ import annotations

import argparse
import json
import os
from contextlib import nullcontext
from typing import List, Tuple

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from torch.utils.data import DataLoader, Dataset

from config import ASSISTANT_TOKEN, IM_END_TOKEN, PAD_TOKEN, USER_TOKEN, ModelConfig, SimPOConfig
from model import ChatLLM


def encode_pair(tok: Tokenizer, prompt: str, response: str, max_len: int) -> Tuple[List[int], List[int]]:
    u_id = tok.token_to_id(USER_TOKEN)
    a_id = tok.token_to_id(ASSISTANT_TOKEN)
    e_id = tok.token_to_id(IM_END_TOKEN)
    p_ids = [u_id] + tok.encode(prompt).ids + [e_id, a_id]
    r_ids = tok.encode(response).ids + [e_id]
    ids = (p_ids + r_ids)[: max_len + 1]
    labels = ([-100] * len(p_ids) + r_ids)[: max_len + 1]
    return ids[:-1], labels[1:]


class SimPODataset(Dataset):
    def __init__(self, path: str, tok: Tokenizer, max_len: int):
        self.items = []
        self.pad_id = tok.token_to_id(PAD_TOKEN) or 0
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                c_inp, c_lbl = encode_pair(tok, obj["prompt"], obj["chosen"], max_len)
                r_inp, r_lbl = encode_pair(tok, obj["prompt"], obj["rejected"], max_len)
                self.items.append((c_inp, c_lbl, r_inp, r_lbl))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        return self.items[idx]


def seq_avg_logp(model: ChatLLM, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    logits, _ = model(input_ids)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    mask = (labels != -100)
    safe_labels = labels.masked_fill(~mask, 0)
    tok_logp = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1) * mask
    lengths = mask.sum(dim=-1).clamp(min=1)
    return tok_logp.sum(dim=-1) / lengths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-jsonl", default=SimPOConfig.data_jsonl)
    parser.add_argument("--tokenizer", default=SimPOConfig.tokenizer_path)
    parser.add_argument("--init-ckpt", default=SimPOConfig.init_ckpt)
    parser.add_argument("--out-dir", default=SimPOConfig.out_dir)
    parser.add_argument("--epochs", type=int, default=SimPOConfig.epochs)
    parser.add_argument("--lr", type=float, default=SimPOConfig.learning_rate)
    args = parser.parse_args()

    cfg = SimPOConfig(
        data_jsonl=args.data_jsonl,
        tokenizer_path=args.tokenizer,
        init_ckpt=args.init_ckpt,
        out_dir=args.out_dir,
        epochs=args.epochs,
        learning_rate=args.lr,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    ctx = torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16) if use_bf16 else nullcontext()

    tok = Tokenizer.from_file(cfg.tokenizer_path)
    ds = SimPODataset(cfg.data_jsonl, tok, cfg.max_seq_len)
    print(f"[simpo] 加载偏好对数量: {len(ds):,}")

    def _collate(batch):
        def _pad(seqs, val):
            m = max(len(s) for s in seqs)
            return torch.tensor([s + [val] * (m - len(s)) for s in seqs], dtype=torch.long)

        return (
            _pad([b[0] for b in batch], ds.pad_id),
            _pad([b[1] for b in batch], -100),
            _pad([b[2] for b in batch], ds.pad_id),
            _pad([b[3] for b in batch], -100),
        )

    dl = DataLoader(ds, batch_size=cfg.micro_batch_size, shuffle=True, collate_fn=_collate)
    mcfg = ModelConfig(max_seq_len=cfg.max_seq_len)
    model = ChatLLM(mcfg).to(device)
    if os.path.exists(cfg.init_ckpt):
        ckpt = torch.load(cfg.init_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    os.makedirs(cfg.out_dir, exist_ok=True)
    step = 0
    model.train()
    for epoch in range(cfg.epochs):
        optimizer.zero_grad(set_to_none=True)
        for i, (cx, cy, rx, ry) in enumerate(dl):
            cx, cy, rx, ry = cx.to(device), cy.to(device), rx.to(device), ry.to(device)
            with ctx:
                c_logp = seq_avg_logp(model, cx, cy)
                r_logp = seq_avg_logp(model, rx, ry)
                simpo_loss = -F.logsigmoid(cfg.beta * (c_logp - r_logp) - cfg.gamma).mean()
                sft_loss = -c_logp.mean()
                loss = (simpo_loss + cfg.sft_weight * sft_loss) / cfg.grad_accum_steps
            loss.backward()
            if (i + 1) % cfg.grad_accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % cfg.log_interval == 0:
                    print(f"[simpo] ep {epoch+1} step {step} | simpo {simpo_loss.item():.4f} | sft {sft_loss.item():.4f}")

    latest = os.path.join(cfg.out_dir, "latest.pt")
    torch.save({"model": model.state_dict(), "model_config": mcfg.__dict__}, latest)
    print(f"[simpo] 训练完成，已保存 {latest}")


if __name__ == "__main__":
    main()
