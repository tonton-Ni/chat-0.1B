"""训练 16,384 词表的中文闲聊 BPE 分词器（基于 HuggingFace tokenizers）."""

import argparse
import os
from typing import Iterator

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from config import SPECIAL_TOKENS


def iter_texts(input_files: list[str], max_chars: int) -> Iterator[str]:
    total = 0
    for path in input_files:
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                yield line
                total += len(line)
                if max_chars > 0 and total >= max_chars:
                    return


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True, help="用于训练词表的纯文本或 jsonl 文件")
    parser.add_argument("--vocab-size", type=int, default=16384)
    parser.add_argument("--max-mb", type=int, default=512, help="最多读取多少 MB 字符用于训练词表")
    parser.add_argument("--out", type=str, default="tokenizer.json")
    args = parser.parse_args()

    tokenizer = Tokenizer(models.BPE(unk_token=None))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )

    max_chars = args.max_mb * 1024 * 1024
    print(f"[tokenizer] 开始训练 BPE 词表: vocab_size={args.vocab_size}, inputs={args.inputs}")
    tokenizer.train_from_iterator(iter_texts(args.inputs, max_chars), trainer=trainer)
    tokenizer.save(args.out)

    # 验证特殊 token 与中文压缩率
    samples = [
        "哈喽，今天上班被老板骂了一顿，好烦啊！",
        "我宣布今天开始正式躺平，谁劝都不好使。",
    ]
    print(f"[tokenizer] 已保存至 {args.out}，实际词表大小: {tokenizer.get_vocab_size()}")
    for s in samples:
        ids = tokenizer.encode(s).ids
        print(f"  示例({len(s)}字 -> {len(ids)} tokens, 压缩率 {len(s)/len(ids):.2f}): {s}")


if __name__ == "__main__":
    main()
