"""云端全自动后台流水线：
1. 拉取并清洗中文短故事与闲聊数据（streaming，无需占满磁盘）
2. 训练 16,384 词表 BPE tokenizer.json
3. 离线分词打包 data/pretrain.bin 与 data/anneal.bin
4. 依次运行 Pretrain (Stable) -> Annealing (Decay) -> SFT
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

from datasets import load_dataset
from tokenizers import Tokenizer

from prepare_data import AI_TONE_RE, clean_text, dedup_texts, pack_to_bin


def run(cmd: list[str]) -> None:
    print(f"\n[pipeline] >>> {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def fetch_pretrain_data(out_jsonl: str, max_docs: int = 300_000) -> None:
    if os.path.exists(out_jsonl) and os.path.getsize(out_jsonl) > 10 * 1024 * 1024:
        print(f"[pipeline] 已存在 {out_jsonl}，跳过下载", flush=True)
        return
    os.makedirs(os.path.dirname(out_jsonl) or ".", exist_ok=True)
    sources = [
        ("RobinChen2001/TinyStories-Zh-1M", "train", "text"),
        ("52AI/TinyStoriesZh", "train", "text"),
        ("jingyaogong/minimind_dataset", "train", "text"),
    ]
    count = 0
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for repo, split, field in sources:
            if count >= max_docs:
                break
            try:
                print(f"[pipeline] 尝试流式拉取 {repo} ({split})...", flush=True)
                ds = load_dataset(repo, split=split, streaming=True)
                for row in ds:
                    val = row.get(field) or ""
                    if not isinstance(val, str):
                        continue
                    t = clean_text(val, drop_ai_tone=True)
                    if not t:
                        continue
                    f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
                    count += 1
                    if count % 20000 == 0:
                        print(f"[pipeline] 已收集 {count:,} 条文档", flush=True)
                    if count >= max_docs:
                        break
            except Exception as e:
                print(f"[pipeline] 跳过 {repo}: {e}", flush=True)
    print(f"[pipeline] 预训练语料收集完成: {count:,} 条 -> {out_jsonl}", flush=True)


def fetch_sft_data(out_jsonl: str, max_items: int = 50_000) -> None:
    if os.path.exists(out_jsonl) and os.path.getsize(out_jsonl) > 1 * 1024 * 1024:
        print(f"[pipeline] 已存在 {out_jsonl}，跳过下载", flush=True)
        return
    os.makedirs(os.path.dirname(out_jsonl) or ".", exist_ok=True)
    count = 0
    with open(out_jsonl, "w", encoding="utf-8") as f:
        try:
            print("[pipeline] 流式拉取 jingyaogong/minimind_dataset (sft)...", flush=True)
            ds = load_dataset("jingyaogong/minimind_dataset", data_files="sft_512.jsonl", split="train", streaming=True)
            for row in ds:
                msgs = row.get("conversations") or row.get("messages") or []
                if not msgs:
                    continue
                if any(AI_TONE_RE.search(str(m.get("content") or m.get("value") or "")) for m in msgs):
                    continue
                f.write(json.dumps({"messages": msgs}, ensure_ascii=False) + "\n")
                count += 1
                if count >= max_items:
                    break
        except Exception as e:
            print(f"[pipeline] SFT 数据拉取失败: {e}", flush=True)
    print(f"[pipeline] SFT 语料收集完成: {count:,} 条 -> {out_jsonl}", flush=True)


def main() -> None:
    os.makedirs("data", exist_ok=True)
    raw_pretrain = "data/raw_pretrain.jsonl"
    sft_jsonl = "data/sft.jsonl"
    tok_path = "tokenizer.json"
    pretrain_bin = "data/pretrain.bin"
    anneal_bin = "data/anneal.bin"

    fetch_pretrain_data(raw_pretrain)
    fetch_sft_data(sft_jsonl)

    if not os.path.exists(tok_path):
        run([sys.executable, "tokenizer_train.py", "--inputs", raw_pretrain, "--vocab-size", "16384", "--max-mb", "256", "--out", tok_path])

    if not os.path.exists(pretrain_bin):
        run([sys.executable, "prepare_data.py", "--mode", "pack", "--input", raw_pretrain, "--tokenizer", tok_path, "--out", pretrain_bin, "--drop-ai-tone"])

    if not os.path.exists(anneal_bin):
        # 复用前 50M tokens 作为退火精炼验证（后续可替换为纯对话语料）
        run([sys.executable, "prepare_data.py", "--mode", "pack", "--input", raw_pretrain, "--tokenizer", tok_path, "--out", anneal_bin, "--max-tokens", "50000000", "--drop-ai-tone"])

    # 1. 主预训练 (Stable)
    run([sys.executable, "train_pretrain.py", "--data-bin", pretrain_bin, "--out-dir", "checkpoints/pretrain", "--phase", "stable", "--max-steps", "4000", "--save-interval", "500"])
    # 2. 退火精炼 (Decay)
    run([sys.executable, "train_pretrain.py", "--data-bin", anneal_bin, "--init-from", "checkpoints/pretrain/latest.pt", "--out-dir", "checkpoints/anneal", "--phase", "decay", "--warmup-steps", "0", "--max-steps", "500", "--save-interval", "250"])
    # 3. 指令微调 (SFT)
    if os.path.exists(sft_jsonl) and os.path.getsize(sft_jsonl) > 1024:
        run([sys.executable, "train_sft.py", "--data-jsonl", sft_jsonl, "--tokenizer", tok_path, "--init-ckpt", "checkpoints/anneal/latest.pt", "--out-dir", "checkpoints/sft"])
    print("\n[pipeline] 全部训练阶段完成!", flush=True)


if __name__ == "__main__":
    main()
