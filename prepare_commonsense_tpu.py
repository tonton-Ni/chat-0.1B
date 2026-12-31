"""Anti-encyclopedia, everyday-commonsense Chinese pretraining corpus packer for TPU (8B -> 20B).

Filters out dry encyclopedia biographies, news wires, financial reports, and bureaucratic boilerplate,
prioritizing grounded everyday common sense (physical world, daily life, causal reasoning, natural dialogue).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import time
from typing import Iterable, List, Tuple

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer

from config import EOT_TOKEN
from prepare_data import clean_text

# Strictly filter out encyclopedia trivia, official news wires, stock/financial reports, and SEO boilerplate
ENCYC_NEWS_RE = re.compile(
    r"(出生于\d{4}|生于\d{4}年|卒于\d{4}年|人物履历|人物生平|主要成就|人物评价|"
    r"百度百科|维基百科|百科名片|词条|行政区划|下辖.{1,10}(?:村|社区|镇)|占地面积\d+|"
    r"现任.{1,12}(?:局长|市长|书记|主任|总裁|董事长)|历任.{1,12}(?:局长|书记|主任)|"
    r"本报.{0,8}讯|新华社.{0,8}电|中新网.{0,8}电|人民网.{0,8}电|央视网消息|"
    r"记者\s*[\u4e00-\u9fff]{2,4}|通讯员\s*[\u4e00-\u9fff]{2,4}|"
    r"股票代码|证券代码|同比增长\d|环比增长\d|净利润\d|营业收入\d|招股说明书|公告编号|"
    r"参考文献|引用日期|外部链接|ISBN\s*\d|中图分类号)"
)


def clean_everyday_text(raw: str) -> str:
    t = clean_text(raw, drop_ai_tone=True)
    if not t or len(t) < 40:
        return ""
    if ENCYC_NEWS_RE.search(t):
        return ""
    # Skip overly digit-heavy statistical/table/year-list articles
    digits = sum(c.isdigit() for c in t)
    if digits / max(1, len(t)) > 0.12:
        return ""
    return t


def iter_zhihu() -> Iterable[str]:
    print("[pack] streaming wangrui6/Zhihu-KOL ...", flush=True)
    ds = load_dataset("wangrui6/Zhihu-KOL", split="train", streaming=True)
    for row in ds:
        q = str(row.get("INSTRUCTION") or "").strip()
        a = str(row.get("RESPONSE") or "").strip()
        if not q or not a or len(a) < 30:
            continue
        text = f"问：{q}\n答：{a}"
        t = clean_everyday_text(text)
        if t:
            yield t


def iter_stories() -> Iterable[str]:
    # Mix a modest slice of TinyStories-Zh (physical/causal common sense) with rich Roleplay-Novel dialogue
    sources = [
        ("RobinChen2001/TinyStories-Zh-1M", "train", 150_000),
        ("LooksJuicy/Chinese-Roleplay-Novel", "train", 1_000_000),
    ]
    for repo, split, max_docs in sources:
        print(f"[pack] streaming {repo} (max_docs={max_docs:,}) ...", flush=True)
        try:
            ds = load_dataset(repo, split=split, streaming=True)
        except Exception as e:
            print(f"[pack] skip {repo}: {e}", flush=True)
            continue
        got = 0
        for row in ds:
            parts = []
            if "text" in row and isinstance(row["text"], str):
                parts.append(row["text"])
            elif "conversations" in row and isinstance(row["conversations"], list):
                for m in row["conversations"]:
                    if isinstance(m, dict):
                        c = str(m.get("value") or m.get("content") or "").strip()
                        if c:
                            parts.append(c)
            else:
                for v in row.values():
                    if isinstance(v, str) and len(v) > 30:
                        parts.append(v)
                        break
            raw = "\n".join(parts)
            t = clean_everyday_text(raw)
            if t:
                yield t
                got += 1
                if got >= max_docs:
                    break


def iter_skypile() -> Iterable[str]:
    print("[pack] streaming Skywork/SkyPile-150B (filtered for everyday prose) ...", flush=True)
    ds = load_dataset("Skywork/SkyPile-150B", split="train", streaming=True)
    for row in ds:
        raw = str(row.get("text") or "")
        t = clean_everyday_text(raw)
        if t:
            yield t


def iter_edu_p2(skip_docs: int = 3_000_000) -> Iterable[str]:
    print(f"[pack] streaming opencsg/chinese-fineweb-edu (skipping first {skip_docs:,} docs) ...", flush=True)
    ds = load_dataset("opencsg/chinese-fineweb-edu", split="train", streaming=True)
    if skip_docs > 0:
        ds = ds.skip(skip_docs)
    for row in ds:
        raw = str(row.get("text") or "")
        t = clean_everyday_text(raw)
        if t:
            yield t


def pack_stream(name: str, stream: Iterable[str], tok: Tokenizer, eot_id: int, out_bin: str, target_tokens: int) -> int:
    os.makedirs(os.path.dirname(out_bin) or ".", exist_ok=True)
    t0 = time.time()
    total = 0
    seen = set()
    buf: List[str] = []
    batch_size = 4000

    with open(out_bin, "wb") as fout:
        for text in stream:
            h = hashlib.md5(text.encode("utf-8", errors="ignore")).digest()
            if h in seen:
                continue
            seen.add(h)
            if len(seen) > 3_000_000:
                seen.clear()
            buf.append(text)
            if len(buf) < batch_size:
                continue
            encs = tok.encode_batch(buf)
            ids: List[int] = []
            for e in encs:
                ids.extend(e.ids)
                ids.append(eot_id)
            arr = np.asarray(ids, dtype=np.uint16)
            arr.tofile(fout)
            total += arr.size
            buf.clear()

            elapsed = max(1e-3, time.time() - t0)
            print(
                f"[pack:{name}] {total/1e9:.3f}B / {target_tokens/1e9:.3f}B tok "
                f"({total*2/1024**3:.2f} GB, {total/elapsed:,.0f} tok/s)",
                flush=True,
            )
            if total >= target_tokens:
                break

        if buf and total < target_tokens:
            encs = tok.encode_batch(buf)
            ids = []
            for e in encs:
                ids.extend(e.ids)
                ids.append(eot_id)
            arr = np.asarray(ids, dtype=np.uint16)
            arr.tofile(fout)
            total += arr.size

    print(f"[pack:{name}] DONE -> {out_bin} | {total:,} tokens ({total*2/1024**3:.2f} GB)", flush=True)
    return total


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["zhihu", "stories", "skypile", "edu_p2"], required=True)
    parser.add_argument("--tokenizer", default="checkpoints/tokenizer.json")
    parser.add_argument("--out", default="")
    parser.add_argument("--target-tokens", type=int, required=True)
    parser.add_argument("--skip-docs", type=int, default=3_000_000)
    args = parser.parse_args()

    tok = Tokenizer.from_file(args.tokenizer)
    eot_id = tok.token_to_id(EOT_TOKEN)
    assert eot_id is not None

    out_bin = args.out or os.path.join("data", f"{args.source}.bin")
    if args.source == "zhihu":
        stream = iter_zhihu()
    elif args.source == "stories":
        stream = iter_stories()
    elif args.source == "skypile":
        stream = iter_skypile()
    else:
        stream = iter_edu_p2(args.skip_docs)

    pack_stream(args.source, stream, tok, eot_id, out_bin, args.target_tokens)


if __name__ == "__main__":
    main()
