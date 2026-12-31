"""从开源中文对话数据集中筛选高质量、多样化、适合日常闲聊的 user 提问种子（给本地/TPU 蒸馏用）."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re

from datasets import load_dataset

# 过滤非闲聊/低质/做题/翻译/长代码/广告噪声提问
BAD_PROMPT_RE = re.compile(
    r"(翻译成|英译中|中译英|写一段代码|python|java|sql|正则表达式|计算下列|解方程|求导|证明|"
    r"选择题|填空题|简答题|请根据以下|阅读下文|文章主旨|论文摘要|润色|扩写|缩写|"
    r"http://|https://|www\.|微信|加群|公众号|点击链接|返利|优惠券|彩票|代考|"
    r"作为一个?AI|人工智能助手|系统提示)"
)


def is_good_chat_prompt(q: str) -> bool:
    q = q.strip()
    if not (5 <= len(q) <= 80):
        return False
    if BAD_PROMPT_RE.search(q):
        return False
    # 至少包含 3 个汉字，防止纯英文/数字/符号噪声
    zh_chars = len(re.findall(r"[\u4e00-\u9fff]", q))
    if zh_chars < 3:
        return False
    # 剔除换行太多的长指令
    if q.count("\n") >= 2:
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=15000, help="目标高质量提问数量")
    parser.add_argument("--out", default="data/chat_prompts_hq.jsonl")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    seen = set()
    kept = 0

    sources = [
        ("BelleGroup/train_0.5M_CN", "train"),
        ("shibing624/sharegpt_gpt4", "train"),
    ]
    with open(args.out, "w", encoding="utf-8") as fout:
        for repo, split in sources:
            if kept >= args.target:
                break
            print(f"[prompts] scanning {repo} ...", flush=True)
            try:
                ds = load_dataset(repo, split=split, streaming=True)
                for row in ds:
                    q = str(row.get("instruction") or row.get("prompt") or "").strip()
                    if not q:
                        msgs = row.get("conversations") or row.get("messages") or []
                        for m in msgs:
                            if isinstance(m, dict) and (m.get("role") or m.get("from")) in ("user", "human"):
                                q = str(m.get("content") or m.get("value") or "").strip()
                                break
                    if not is_good_chat_prompt(q):
                        continue
                    h = hashlib.md5(q.encode("utf-8")).digest()
                    if h in seen:
                        continue
                    seen.add(h)
                    fout.write(json.dumps({"prompt": q}, ensure_ascii=False) + "\n")
                    kept += 1
                    if kept % 2000 == 0:
                        print(f"[prompts] collected {kept:,} / {args.target:,}", flush=True)
                    if kept >= args.target:
                        break
            except Exception as e:
                print(f"[prompts] skip {repo}: {e}", flush=True)

    print(f"[prompts] DONE: {kept:,} high-quality chat prompts -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
