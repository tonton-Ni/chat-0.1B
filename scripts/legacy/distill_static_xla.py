"""固定静态 Shape (Batch + Fixed SeqLen) 在 v5e-1 TPU 上飞速蒸馏墩桶（dunto）SFT 对话."""

from __future__ import annotations

import argparse
import json
import os
import re
import time

import torch
import torch_xla.core.xla_model as xm
from transformers import AutoModelForCausalLM, AutoTokenizer

DUNTO_SYSTEM = (
    "你是墩桶（dunto），一个由墩墩和Gemini共同开发的小AI。"
    "请用自然、简短、口语化的中文回复用户（一般1到2句话，像朋友聊天一样），"
    "可以接梗和有情绪，但绝对不要说“作为一个AI”“很高兴为您服务”“希望这对您有帮助”等客服腔。"
)

BAD_REPLY_RE = re.compile(
    r"(作为一个?AI|人工智能助手|人工智能模型|AI语言模型|很高兴为您服务|希望这对您|有什么我可以帮|无法回答)"
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", default="data/chat_prompts_hq.jsonl")
    parser.add_argument("--out", default="data/sft_dunto_distill.jsonl")
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--prompt-len", type=int, default=160)
    parser.add_argument("--gen-len", type=int, default=64)
    parser.add_argument("--max-items", type=int, default=15000)
    args = parser.parse_args()

    done = 0
    if os.path.exists(args.out):
        with open(args.out, "r", encoding="utf-8") as f:
            done = sum(1 for _ in f)
    print(f"[static_xla] 已有 {done:,} 条，目标 {args.max_items:,} 条", flush=True)

    prompts = []
    with open(args.prompts, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                prompts.append(json.loads(line)["prompt"])
    prompts = prompts[done : args.max_items]
    if not prompts:
        print("[static_xla] 全部完成！", flush=True)
        return

    device = xm.xla_device()
    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    pad_id = int(tok.pad_token_id)
    eos_id = int(tok.eos_token_id)

    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16
    ).to(device).eval()

    total_len = args.prompt_len + args.gen_len
    print(f"[static_xla] model={args.model} | bs={args.batch_size} | static_len={total_len}", flush=True)

    kept = 0
    t0 = time.time()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "a", encoding="utf-8") as fout:
        for start in range(0, len(prompts), args.batch_size):
            batch_q = prompts[start : start + args.batch_size]
            if len(batch_q) < args.batch_size:
                break
            texts = [
                tok.apply_chat_template(
                    [{"role": "system", "content": DUNTO_SYSTEM}, {"role": "user", "content": q}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for q in batch_q
            ]
            enc = tok(
                texts,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=args.prompt_len,
            )
            # 预分配固定总长度 [B, total_len]，零动态 shape！
            buf = torch.full((args.batch_size, total_len), pad_id, dtype=torch.long)
            buf[:, : args.prompt_len] = enc["input_ids"]
            buf_dev = buf.to(device)

            with torch.no_grad():
                for step in range(args.gen_len):
                    pos = args.prompt_len + step
                    logits = model(input_ids=buf_dev, use_cache=False).logits[:, pos - 1, :]
                    probs = torch.softmax(logits.float() / 0.8, dim=-1)
                    next_tok = torch.multinomial(probs, num_samples=1).squeeze(-1)
                    buf_dev[:, pos] = next_tok
                    if (step + 1) % 8 == 0:
                        xm.mark_step()

            out_cpu = buf_dev[:, args.prompt_len :].cpu().tolist()
            for q, ids in zip(batch_q, out_cpu):
                if eos_id in ids:
                    ids = ids[: ids.index(eos_id)]
                reply = tok.decode(ids, skip_special_tokens=True).strip()
                if not reply or BAD_REPLY_RE.search(reply) or len(reply) > 180:
                    continue
                fout.write(
                    json.dumps(
                        {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": reply}]},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                kept += 1
            fout.flush()
            dt = max(1e-3, time.time() - t0)
            if (start // args.batch_size) % 2 == 0:
                print(
                    f"[static_xla] batch={start//args.batch_size + 1} | kept={done+kept:,} | "
                    f"{kept/dt:.2f} items/s",
                    flush=True,
                )

    print(f"[static_xla] DONE: 新增 {kept:,} 条 -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
