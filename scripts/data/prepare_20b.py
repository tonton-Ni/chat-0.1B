"""分源流式拉取、清洗、去重、离线分词并打包为独立 uint16 .bin（面向 20B 语料工程）."""

from __future__ import annotations

import argparse
import hashlib
import os
import time
from typing import Dict, Iterable, List, Tuple

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer

from config import EOT_TOKEN
from prepare_data import clean_text

# 预置数据源映射: name -> list of (hf_repo, split, text_field)
SOURCE_MAP: Dict[str, List[Tuple[str, str, str]]] = {
    "edu": [
        ("opencsg/chinese-fineweb-edu", "train", "text"),
    ],
    "skypile": [
        ("Skywork/SkyPile-150B", "train", "text"),
    ],
    "dialogue": [
        ("thu-coai/lccc", "train", "dialog"),
        ("LooksJuicy/Chinese-Roleplay-Novel", "train", "text"),
    ],
    "stories": [
        ("RobinChen2001/TinyStories-Zh-1M", "train", "text"),
        ("52AI/TinyStoriesZh", "train", "text"),
    ],
}


def extract_text(row: dict, field: str) -> str:
    val = row.get(field)
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        return "\n".join(str(x).strip() for x in val if x)
    for k in ("text", "content", "dialog"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            return v
        if isinstance(v, list) and v:
            return "\n".join(str(x).strip() for x in v if x)
    return ""


def iter_source(name: str, drop_ai_tone: bool) -> Iterable[str]:
    repos = SOURCE_MAP[name]
    seen_hashes = set()
    for repo, split, field in repos:
        print(f"[prepare_20b] 正在流式拉取 {name}: {repo} ({split}) ...", flush=True)
        try:
            ds = load_dataset(repo, split=split, streaming=True)
        except Exception as e:
            print(f"[prepare_20b] 跳过 {repo}: {e}", flush=True)
            continue
        for row in ds:
            raw = extract_text(row, field)
            if not raw:
                continue
            t = clean_text(raw, drop_ai_tone=drop_ai_tone)
            if not t:
                continue
            h = hashlib.md5(t.encode("utf-8", errors="ignore")).digest()
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            yield t
            # 防止单机内存无限膨胀，超过 500 万条去重指纹时重置窗口
            if len(seen_hashes) > 5_000_000:
                seen_hashes.clear()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=sorted(SOURCE_MAP.keys()), required=True)
    parser.add_argument("--tokenizer", default="tokenizer.json")
    parser.add_argument("--out", default="", help="默认 data/<source>.bin")
    parser.add_argument("--target-tokens", type=int, required=True, help="目标打包 token 数（如 12000000000）")
    parser.add_argument("--batch-size", type=int, default=4000)
    parser.add_argument("--drop-ai-tone", action="store_true")
    args = parser.parse_args()

    out_bin = args.out or os.path.join("data", f"{args.source}.bin")
    os.makedirs(os.path.dirname(out_bin) or ".", exist_ok=True)
    tok = Tokenizer.from_file(args.tokenizer)
    eot_id = tok.token_to_id(EOT_TOKEN)
    assert eot_id is not None, f"分词器缺少 {EOT_TOKEN}"

    t0 = time.time()
    total = 0
    buf: List[str] = []
    with open(out_bin, "wb") as fout:
        for text in iter_source(args.source, drop_ai_tone=args.drop_ai_tone):
            buf.append(text)
            if len(buf) < args.batch_size:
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
            if total % (args.batch_size * 25) < arr.size:
                print(
                    f"[prepare_20b] {args.source}: {total/1e9:.3f}B / {args.target_tokens/1e9:.3f}B tokens "
                    f"({total*2/1024**3:.2f} GB, {total/elapsed:,.0f} tok/s)",
                    flush=True,
                )
            if total >= args.target_tokens:
                break

        if buf and total < args.target_tokens:
            encs = tok.encode_batch(buf)
            ids = []
            for e in encs:
                ids.extend(e.ids)
                ids.append(eot_id)
            arr = np.asarray(ids, dtype=np.uint16)
            arr.tofile(fout)
            total += arr.size

    print(
        f"[prepare_20b] 完成 {args.source} -> {out_bin} | "
        f"{total:,} tokens ({total*2/1024**3:.2f} GB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
