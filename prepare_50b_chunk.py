"""Rolling 10B-token Chinese pretraining corpus packer for dunto 0.1B (20B -> 50B).

Packs ONE 10B-token chunk at a time (~20 GB raw uint16) so a 100 GB TPU boot disk never fills up:
  - 45% Skywork/SkyPile-150B         (4.5B tok/chunk, everyday web/forum prose)
  - 35% opencsg/chinese-fineweb-edu-v2 (3.5B tok/chunk, high-quality score>=2.0)
  - 20% opencsg/chinese-fineweb-edu    (2.0B tok/chunk, fresh offset past 0->20B)
  -  0% stories.bin                    (dropped to prevent TinyStories memorization)

Usage:
  python3 -u prepare_50b_chunk.py --chunk 1 --source all
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import time
from typing import Iterable, List

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer

from config import EOT_TOKEN

ENCYC_NEWS_RE = re.compile(
    r"(出生于\d{4}|生于\d{4}年|卒于\d{4}年|人物履历|人物生平|主要成就|人物评价|"
    r"百度百科|维基百科|百科名片|词条|行政区划|下辖.{1,10}(?:村|社区|镇)|占地面积\d+|"
    r"现任.{1,12}(?:局长|市长|书记|主任|总裁|董事长)|历任.{1,12}(?:局长|书记|主任)|"
    r"本报.{0,8}讯|新华社.{0,8}电|中新网.{0,8}电|人民网.{0,8}电|央视网消息|"
    r"记者\s*[\u4e00-\u9fff]{2,4}|通讯员\s*[\u4e00-\u9fff]{2,4}|"
    r"股票代码|证券代码|同比增长\d|环比增长\d|净利润\d|营业收入\d|招股说明书|公告编号|"
    r"参考文献|引用日期|外部链接|ISBN\s*\d|中图分类号)"
)

AI_TONE_RE = re.compile(
    r"(作为一个AI语言模型|作为一名AI助手|我是一个人工智能|很高兴为您服务|"
    r"如果您还有其他问题，请随时|希望以上回答对您有所帮助)"
)

# Disjoint document offsets for each 10B rolling chunk so no document is repeated across 20B->50B
CHUNK_PLAN = {
    1: {
        "skypile": (4_500_000_000, 3_000_000),
        "edu_v2":  (3_500_000_000, 0),
        "edu":     (2_000_000_000, 8_000_000),
    },
    2: {
        "skypile": (4_500_000_000, 9_000_000),
        "edu_v2":  (3_500_000_000, 5_000_000),
        "edu":     (2_000_000_000, 12_000_000),
    },
    3: {
        "skypile": (4_500_000_000, 15_000_000),
        "edu_v2":  (3_500_000_000, 10_000_000),
        "edu":     (2_000_000_000, 16_000_000),
    },
}


def clean_everyday_text(raw: str) -> str:
    t = raw.replace("\r\n", "\n").replace("\r", "\n").strip()
    if len(t) < 60:
        return ""
    if ENCYC_NEWS_RE.search(t) or AI_TONE_RE.search(t):
        return ""
    digits = sum(c.isdigit() for c in t)
    if digits / max(1, len(t)) > 0.12:
        return ""
    return t


def iter_skypile(skip_docs: int) -> Iterable[str]:
    print(f"[50b] streaming Skywork/SkyPile-150B (skip={skip_docs:,})", flush=True)
    ds = load_dataset("Skywork/SkyPile-150B", split="train", streaming=True)
    if skip_docs > 0:
        ds = ds.skip(skip_docs)
    for row in ds:
        t = clean_everyday_text(str(row.get("text") or ""))
        if t:
            yield t


def iter_edu_v2(skip_docs: int, min_score: float = 0.65) -> Iterable[str]:
    print(f"[50b] streaming opencsg/chinese-fineweb-edu-v2 (skip={skip_docs:,}, min_score={min_score})", flush=True)
    ds = load_dataset("opencsg/chinese-fineweb-edu-v2", split="train", streaming=True)
    if skip_docs > 0:
        ds = ds.skip(skip_docs)
    for row in ds:
        score = row.get("score")
        if score is not None:
            try:
                if float(score) < min_score:
                    continue
            except (TypeError, ValueError):
                pass
        t = clean_everyday_text(str(row.get("text") or ""))
        if t:
            yield t


def iter_edu(skip_docs: int) -> Iterable[str]:
    print(f"[50b] streaming opencsg/chinese-fineweb-edu (skip={skip_docs:,})", flush=True)
    ds = load_dataset("opencsg/chinese-fineweb-edu", split="train", streaming=True)
    if skip_docs > 0:
        ds = ds.skip(skip_docs)
    for row in ds:
        t = clean_everyday_text(str(row.get("text") or ""))
        if t:
            yield t


def pack_stream(name: str, stream: Iterable[str], tok: Tokenizer, eot_id: int, out_bin: str, target_tokens: int) -> int:
    os.makedirs(os.path.dirname(out_bin) or ".", exist_ok=True)
    tmp_bin = out_bin + ".tmp"
    t0 = time.time()
    total = 0
    seen = set()
    buf: List[str] = []
    batch_size = 4000

    with open(tmp_bin, "wb") as fout:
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

            if (total // batch_size) % 25 == 0 or total >= target_tokens:
                elapsed = max(1e-3, time.time() - t0)
                print(
                    f"[50b:{name}] {total/1e9:.3f}B / {target_tokens/1e9:.3f}B tok "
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

    os.replace(tmp_bin, out_bin)
    print(f"[50b:{name}] DONE -> {out_bin} | {total:,} tokens ({total*2/1024**3:.2f} GB)", flush=True)
    return total


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk", type=int, choices=[1, 2, 3], required=True)
    parser.add_argument("--source", choices=["skypile", "edu_v2", "edu"], required=True)
    parser.add_argument("--tokenizer", default="checkpoints/tokenizer.json")
    parser.add_argument("--out-dir", default="data")
    parser.add_argument("--min-score", type=float, default=0.65)
    args = parser.parse_args()

    tok = Tokenizer.from_file(args.tokenizer)
    eot_id = tok.token_to_id(EOT_TOKEN)
    assert eot_id is not None

    target_tokens, skip_docs = CHUNK_PLAN[args.chunk][args.source]
    out_bin = os.path.join(args.out_dir, f"c{args.chunk}_{args.source}.bin")
    if os.path.exists(out_bin) and os.path.getsize(out_bin) >= int(target_tokens * 1.9):
        print(f"[50b:{args.source}] already ready: {out_bin} ({os.path.getsize(out_bin)/1024**3:.2f} GB), skipping", flush=True)
        return

    if args.source == "skypile":
        stream = iter_skypile(skip_docs)
    elif args.source == "edu_v2":
        stream = iter_edu_v2(skip_docs, min_score=args.min_score)
    else:
        stream = iter_edu(skip_docs)

    pack_stream(f"c{args.chunk}_{args.source}", stream, tok, eot_id, out_bin, target_tokens)


if __name__ == "__main__":
    main()
