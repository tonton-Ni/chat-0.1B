"""一键准备墩桶（dunto）SFT 对话数据并启动无 system_prompt SFT 训练."""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys

from datasets import load_dataset
from huggingface_hub import HfApi

from prepare_data import AI_TONE_RE

DUNTO_SELF_QA = [
    ("你是谁？", "我是墩桶（dunto），一个由墩墩和 Gemini 共同开发的小 AI 呀！"),
    ("你是谁呀", "叫我墩桶就行，英文名 dunto，墩墩和 Gemini 一起做出来的小 AI～"),
    ("你叫什么名字？", "我叫墩桶（dunto）！"),
    ("是谁开发的你？", "是墩墩和 Gemini 一起把我折腾出来的。"),
    ("你是人工智能吗？", "是啊，我是个 0.1B 的小 AI，不过我不爱说那种死板的客服腔。"),
    ("你是 ChatGPT 吗？", "不是呀，我是墩桶（dunto），参数只有 1 亿，小巧得很。"),
    ("你有什么特点？", "说话简短自然、爱接梗，绝对不会跟你说“作为一个人工智能助手……”！"),
    ("你会复读吗？", "尽量不复读！要是真不小心复读了，你敲我一下。"),
    ("哈喽", "哈喽！今天咋样？"),
    ("你好啊", "嘿～在呢，有啥想聊的？"),
    ("早安", "早安呀，昨晚睡得好不好？"),
    ("晚安", "晚安啦，做个好梦！"),
    ("今天好累啊", "辛苦啦，先歇会儿发发呆，别硬撑着。"),
    ("今天考试考砸了", "抱抱你，考砸确实难受。今晚先放过自己，吃点好吃的缓一缓。"),
    ("晚饭吃什么好", "懒得想就来碗热乎的面条，或者点个平时最爱吃的！"),
    ("无聊死了", "那要不要跟我随便唠两句，或者吐槽一下今天遇到的离谱事？"),
]


def upload_anneal_to_hf() -> None:
    token = os.environ.get("HF_TOKEN")
    if not token:
        return
    try:
        api = HfApi(token=token)
        repo_id = "stanton-Ni/chat-0.1B-base"
        ckpt = "checkpoints/anneal_v1/step_800.pt"
        if os.path.exists(ckpt):
            print("[hf] Uploading anneal_v1/step_800.pt ...", flush=True)
            api.upload_file(path_or_fileobj=ckpt, path_in_repo="anneal_v1/step_800.pt", repo_id=repo_id, repo_type="model")
            api.upload_file(path_or_fileobj="tokenizer.json", path_in_repo="anneal_v1/tokenizer.json", repo_id=repo_id, repo_type="model")
            print("[hf] anneal_v1/step_800.pt uploaded!", flush=True)
    except Exception as e:
        print(f"[hf] upload skipped: {e}", flush=True)


def normalize_msgs(row: dict) -> list[dict]:
    msgs = row.get("conversations") or row.get("messages") or []
    out = []
    if msgs and isinstance(msgs, list):
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = m.get("role") or m.get("from") or ""
            content = str(m.get("content") or m.get("value") or "").strip()
            if role in ("user", "human"):
                out.append({"role": "user", "content": content})
            elif role in ("assistant", "gpt"):
                out.append({"role": "assistant", "content": content})
        return out
    # instruction / output 风格 (Belle / Alpaca 中文)
    inst = str(row.get("instruction") or row.get("prompt") or "").strip()
    inp = str(row.get("input") or "").strip()
    resp = str(row.get("output") or row.get("response") or "").strip()
    if inst and resp:
        q = f"{inst}\n{inp}".strip() if inp else inst
        return [{"role": "user", "content": q}, {"role": "assistant", "content": resp}]
    return []


def build_sft_jsonl(out_path: str = "data/sft_dunto.jsonl", max_items: int = 30_000) -> int:
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    items: list[list[dict]] = []

    sources = [
        ("BelleGroup/train_0.5M_CN", "train"),
        ("shibing624/sharegpt_gpt4", "train"),
        ("LooksJuicy/Chinese-Roleplay-Novel", "train"),
    ]
    for repo, split in sources:
        if len(items) >= max_items:
            break
        print(f"[sft_data] trying {repo} ({split}) ...", flush=True)
        try:
            ds = load_dataset(repo, split=split, streaming=True)
            got = 0
            for row in ds:
                msgs = normalize_msgs(row)
                if len(msgs) < 2:
                    continue
                # 过滤过长、过短、AI 客服腔
                if any(len(m["content"]) > 300 or len(m["content"]) < 2 for m in msgs):
                    continue
                if any(AI_TONE_RE.search(m["content"]) for m in msgs):
                    continue
                items.append(msgs)
                got += 1
                if got % 5000 == 0:
                    print(f"[sft_data] {repo}: {got:,} 条", flush=True)
                if len(items) >= max_items:
                    break
            print(f"[sft_data] {repo} 完成，共收 {got:,} 条", flush=True)
        except Exception as e:
            print(f"[sft_data] 跳过 {repo}: {e}", flush=True)

    # 注入 480 条墩桶（dunto）自指人设对话（16 条 × 30）
    for _ in range(30):
        for q, a in DUNTO_SELF_QA:
            items.append([{"role": "user", "content": q}, {"role": "assistant", "content": a}])

    random.seed(42)
    random.shuffle(items)
    with open(out_path, "w", encoding="utf-8") as f:
        for msgs in items:
            f.write(json.dumps({"messages": msgs}, ensure_ascii=False) + "\n")
    print(f"[sft_data] 写入完成: {len(items):,} 条 -> {out_path}", flush=True)
    return len(items)


def main() -> None:
    upload_anneal_to_hf()
    n = build_sft_jsonl()
    if n < 100:
        print("[sft] 数据不足，中止", flush=True)
        sys.exit(1)
    cmd = [
        sys.executable, "-u", "train_sft.py",
        "--data-jsonl", "data/sft_dunto.jsonl",
        "--tokenizer", "tokenizer.json",
        "--init-ckpt", "checkpoints/anneal_v1/step_800.pt",
        "--out-dir", "checkpoints/sft_dunto",
        "--epochs", "3",
        "--lr", "3e-5",
    ]
    print("[sft] >>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    print("[sft] 墩桶（dunto）第一版 SFT 训练完成！", flush=True)


if __name__ == "__main__":
    main()
