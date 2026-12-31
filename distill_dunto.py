"""在 v5e-1 TPU (torch_xla) 或 GPU 上用 Qwen2.5-7B-Instruct 批量蒸馏墩桶（dunto）SFT 对话."""

from __future__ import annotations

import argparse
import json
import os
import re
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import transformers.generation.stopping_criteria as _sc

# 绕开 torch_xla 在 v5e-1 上的 torch.isin() 16MB VMEM bug
_sc.isin_mps_friendly = lambda elements, test_elements: (elements.unsqueeze(-1) == test_elements.to(elements.device)).any(dim=-1)

try:
    import torch_xla.core.xla_model as xm
    HAS_XLA = True
except Exception:
    HAS_XLA = False

DUNTO_SYSTEM = (
    "你是墩桶（dunto），一个由墩墩和Gemini共同开发的小AI。"
    "请用自然、简短、口语化的中文回复用户（一般1到3句话，像朋友聊天一样），"
    "可以接梗和有情绪，但绝对不要说“作为一个AI”“很高兴为您服务”“希望这对您有帮助”等客服腔，"
    "也不要长篇大论写1/2/3列表。"
)

BAD_REPLY_RE = re.compile(
    r"(作为一个?AI|人工智能助手|人工智能模型|AI语言模型|很高兴为您服务|希望这对您|有什么我可以帮|无法回答)"
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", default="data/chat_prompts_hq.jsonl")
    parser.add_argument("--out", default="data/sft_dunto_distill.jsonl")
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--max-items", type=int, default=15000)
    args = parser.parse_args()

    done = 0
    if os.path.exists(args.out):
        with open(args.out, "r", encoding="utf-8") as f:
            done = sum(1 for _ in f)
    print(f"[distill] 已有 {done:,} 条，继续生成至 {args.max_items:,} 条", flush=True)

    prompts = []
    with open(args.prompts, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            prompts.append(json.loads(line)["prompt"])
    prompts = prompts[done : args.max_items]
    if not prompts:
        print("[distill] 全部完成！", flush=True)
        return

    if HAS_XLA:
        device = xm.xla_device()
        print(f"[distill] 使用 TPU XLA 设备: {device}", flush=True)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[distill] 使用 CUDA 设备: {device}", flush=True)
    else:
        device = torch.device("cpu")
        print("[distill] 使用 CPU 设备", flush=True)

    print(f"[distill] loading {args.model} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
    ).to(device).eval()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    t0 = time.time()
    kept = 0
    with open(args.out, "a", encoding="utf-8") as fout:
        for idx, q in enumerate(prompts, 1):
            msgs = [{"role": "system", "content": DUNTO_SYSTEM}, {"role": "user", "content": q}]
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = tok([text], return_tensors="pt").to(device)
            eos_id = int(tok.eos_token_id)
            gen_tokens = []
            with torch.no_grad():
                out = model(input_ids=inp["input_ids"], use_cache=True)
                past = out.past_key_values
                next_logits = out.logits[:, -1, :].float()
                for _ in range(96):
                    probs = torch.softmax(next_logits / 0.8, dim=-1)
                    next_tok = torch.multinomial(probs, num_samples=1)
                    if HAS_XLA:
                        xm.mark_step()
                    tid = int(next_tok.item())
                    if tid == eos_id:
                        break
                    gen_tokens.append(tid)
                    out = model(input_ids=next_tok, past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    next_logits = out.logits[:, -1, :].float()
            reply = tok.decode(gen_tokens, skip_special_tokens=True).strip()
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
            if kept % 20 == 0:
                fout.flush()
                dt = max(1e-3, time.time() - t0)
                print(f"[distill] kept={done+kept:,} | {kept/dt:.2f} items/s | {q[:14]} -> {reply[:26]}", flush=True)

    print(f"[distill] DONE: 新增 {kept:,} 条 -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
