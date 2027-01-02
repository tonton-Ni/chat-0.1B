"""流式拉取、清洗、去重、离线分词并打包 uint16 .bin（对应 RESOURCES.md）."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from typing import Iterable, List

import numpy as np
from tokenizers import Tokenizer

from config import EOT_TOKEN

# 网文套话与 AI 客服腔过滤正则
NOISE_RE = re.compile(
    r"(求月票|求收藏|求推荐票|求打赏|求订阅|作者的话|本章完|未完待续|上一章|下一章|PS[：:]|本书首发|返回搜狐|查看更多|责任编辑|#字数[：:]\d+|打赏\d+元)"
)
AI_TONE_RE = re.compile(
    r"(作为一个人工智能|作为AI|我是人工智能助手|很高兴为您服务|有什么我可以帮您的|希望这对您有所帮助)"
)
MULTI_NL_RE = re.compile(r"\n{3,}")


def clean_text(text: str, drop_ai_tone: bool = False) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return ""
    if NOISE_RE.search(text):
        # 删除含网文套话的行
        lines = [ln for ln in text.split("\n") if not NOISE_RE.search(ln)]
        text = "\n".join(lines).strip()
    if drop_ai_tone and AI_TONE_RE.search(text):
        return ""
    text = MULTI_NL_RE.sub("\n\n", text)
    return text if len(text) >= 8 else ""


def dedup_texts(texts: Iterable[str]) -> Iterable[str]:
    seen = set()
    for t in texts:
        h = hashlib.md5(t.encode("utf-8", errors="ignore")).digest()
        if h in seen:
            continue
        seen.add(h)
        yield t


def pack_to_bin(
    texts: Iterable[str],
    tokenizer: Tokenizer,
    out_bin: str,
    max_tokens: int,
    chunk_size: int = 2000,
) -> int:
    eot_id = tokenizer.token_to_id(EOT_TOKEN)
    assert eot_id is not None, f"分词器中缺少 {EOT_TOKEN}"
    os.makedirs(os.path.dirname(out_bin) or ".", exist_ok=True)

    total = 0
    buf: List[str] = []
    with open(out_bin, "wb") as fout:
        for text in texts:
            buf.append(text)
            if len(buf) >= chunk_size:
                encs = tokenizer.encode_batch(buf)
                arr_list = []
                for e in encs:
                    arr_list.extend(e.ids)
                    arr_list.append(eot_id)
                arr = np.asarray(arr_list, dtype=np.uint16)
                arr.tofile(fout)
                total += arr.size
                buf.clear()
                if max_tokens > 0 and total >= max_tokens:
                    print(f"[pack] 已达到目标 token 上限: {total:,}")
                    return total
        if buf:
            encs = tokenizer.encode_batch(buf)
            arr_list = []
            for e in encs:
                arr_list.extend(e.ids)
                arr_list.append(eot_id)
            arr = np.asarray(arr_list, dtype=np.uint16)
            arr.tofile(fout)
            total += arr.size
    print(f"[pack] 写入完成: {out_bin} ({total:,} tokens, {total * 2 / (1024**2):.1f} MB)")
    return total


def iter_jsonl_field(path: str, field: str = "text") -> Iterable[str]:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if field in obj and isinstance(obj[field], str):
                yield obj[field]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["pack", "clean-sft"], required=True)
    parser.add_argument("--input", required=True, help="输入 jsonl 文件路径")
    parser.add_argument("--field", default="text", help="pack 模式下读取的 JSON 字段名")
    parser.add_argument("--tokenizer", default="tokenizer.json")
    parser.add_argument("--out", required=True, help="输出 .bin 或 .jsonl 路径")
    parser.add_argument("--max-tokens", type=int, default=0, help="最多打包多少 tokens（0 为不限）")
    parser.add_argument("--drop-ai-tone", action="store_true")
    args = parser.parse_args()

    if args.mode == "pack":
        tok = Tokenizer.from_file(args.tokenizer)
        cleaned = (clean_text(t, drop_ai_tone=args.drop_ai_tone) for t in iter_jsonl_field(args.input, args.field))
        non_empty = (t for t in cleaned if t)
        pack_to_bin(dedup_texts(non_empty), tok, args.out, args.max_tokens)
    else:
        kept = 0
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.input, "r", encoding="utf-8", errors="ignore") as fin, open(
            args.out, "w", encoding="utf-8"
        ) as fout:
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                msgs = obj.get("conversations") or obj.get("messages") or []
                if not msgs:
                    continue
                bad = False
                for m in msgs:
                    content = m.get("content") or m.get("value") or ""
                    if AI_TONE_RE.search(content):
                        bad = True
                        break
                if bad:
                    continue
                fout.write(json.dumps({"messages": msgs}, ensure_ascii=False) + "\n")
                kept += 1
        print(f"[clean-sft] 完成，保留 {kept:,} 条对话 -> {args.out}")


if __name__ == "__main__":
    main()
