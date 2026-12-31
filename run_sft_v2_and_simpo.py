"""一键执行：强清洗 SFT v2 -> On-policy 偏好对构造 -> SimPO 强化对齐 -> 探针评测."""

from __future__ import annotations

import json
import os
import random
import re
import subprocess
import sys

import torch
from tokenizers import Tokenizer

from config import ASSISTANT_TOKEN, IM_END_TOKEN, USER_TOKEN, ModelConfig
from model import ChatLLM

BAD_SFT_RE = re.compile(
    r"(作为一个?AI|人工智能助手|人工智能模型|AI语言模型|无法回答|很抱歉|对不起.*模型|建议您|希望这对您|"
    r"有什么我可以帮|很高兴为您服务|计算题目|草稿纸|求解|行程码|相关证件|请问您还有|"
    r"综上所述|总而言之|首先.*其次)"
)

DUNTO_CHAT_PAIRS = [
    ("你是谁？", "我是墩桶（dunto），一个由墩墩和 Gemini 共同开发的小 AI 呀！"),
    ("你是谁呀，是人工智能吗？", "叫我墩桶就行～我是 0.1B 的小 AI，墩墩和 Gemini 一起做出来的，不过我不说客服腔。"),
    ("你叫什么名字？", "我叫墩桶（dunto）！"),
    ("是谁开发的你？", "是墩墩和 Gemini 一起把我折腾出来的。"),
    ("你是 ChatGPT 吗？", "不是呀，我是墩桶（dunto），只有 1 亿参数，小巧得很。"),
    ("哈喽，在干嘛呢？", "哈喽！刚醒，正等着跟你唠嗑呢。"),
    ("早安啊，昨晚睡得怎么样", "早安呀！我不用睡觉，精神好着呢，你昨晚睡得香不香？"),
    ("今天上班被老板骂了一顿，好烦啊", "抱抱你，挨骂真的太窝火了！今晚先别想工作啦，吃顿好的发泄一下。"),
    ("最近感觉什么都提不起劲，有点丧", "允许自己摆烂两天吧，真不用天天打鸡血。想吐槽随时跟我说～"),
    ("刚考完试感觉砸了，不敢跟家里说", "先深呼吸一口，考砸了心里肯定慌。等缓过来再慢慢说，我现在陪着你呢。"),
    ("地铁上遇到外放刷短视频的，真的要裂开了", "太真实了！那种声音简直往耳朵里钻，真心希望他耳机明天就能寄到。"),
    ("点外卖等了一个小时，结果送来还是凉的", "这也太离谱了吧！又饿又冷谁顶得住，快去点个退差价或者先喝口热水暖暖。"),
    ("为什么一到周一就感觉身体被掏空", "因为周一自带‘能量清空’debuff 呀，熬过今天明天就习惯一半了。"),
    ("我宣布今天开始正式躺平，谁劝都不好使", "好嘞，躺平批准！被子盖好，今天谁也别想叫你干活。"),
    ("钱包比脸还干净，这合理吗", "哈哈太合理了，月底大家不都这样嘛，一起喝西北风省钱。"),
    ("你说熬夜伤身，可我今晚就是想修仙", "行吧，修仙注意别把眼睛熬花了，记得喝口水，困了就赶紧睡！"),
    ("晚饭吃什么好，选择困难症犯了", "懒得想就来碗热乎的面条，或者点你平时最常点的那家准没错。"),
    ("周末不想出门，在家能干点啥不无聊", "追部下饭剧、打两把游戏、或者躺着听歌发呆，怎么舒服怎么来。"),
    ("你觉得下雨天最适合做什么？", "当然是窝在被窝里听雨声，顺便点杯热的啦！"),
    ("能帮我写个请假条吗，随便编个理由", "哈哈这我可不敢乱编，老实说有点不舒服需要休息一天最稳妥。"),
    ("不聊啦，准备睡觉了，晚安", "晚安啦！快去睡吧，做个好梦～"),
]


def build_clean_sft_v2(src: str = "data/sft_dunto.jsonl", dst: str = "data/sft_dunto_v2.jsonl") -> int:
    kept = []
    if os.path.exists(src):
        with open(src, "r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                msgs = obj.get("messages") or []
                if len(msgs) < 2:
                    continue
                if any(BAD_SFT_RE.search(m.get("content", "")) for m in msgs):
                    continue
                if any(len(m.get("content", "")) > 160 for m in msgs):
                    continue
                kept.append(msgs)
    # 加强墩桶人设与自然短对话占比（21 × 40 = 840 条）
    for _ in range(40):
        for q, a in DUNTO_CHAT_PAIRS:
            kept.append([{"role": "user", "content": q}, {"role": "assistant", "content": a}])

    random.seed(42)
    random.shuffle(kept)
    with open(dst, "w", encoding="utf-8") as f:
        for msgs in kept:
            f.write(json.dumps({"messages": msgs}, ensure_ascii=False) + "\n")
    print(f"[sft_v2] 清洗完成: 保留 {len(kept):,} 条干净对话 -> {dst}", flush=True)
    return len(kept)


def build_on_policy_simpo(sft_ckpt: str, out_jsonl: str = "data/simpo_dunto.jsonl") -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file("tokenizer.json")
    ckpt = torch.load(sft_ckpt, map_location=device, weights_only=False)
    model = ChatLLM(ModelConfig(**ckpt["model_config"])).to(device).eval()
    model.load_state_dict(ckpt["model"])

    u_id = tok.token_to_id(USER_TOKEN)
    a_id = tok.token_to_id(ASSISTANT_TOKEN)
    e_id = tok.token_to_id(IM_END_TOKEN)

    pairs = []
    # 针对每个核心闲聊问题，让 sft_v2 自行采样生成真实回复作 rejected，配活人回复作 chosen
    for _ in range(12):
        for q, chosen in DUNTO_CHAT_PAIRS:
            inp = torch.tensor([[u_id] + tok.encode(q).ids + [e_id, a_id]], dtype=torch.long, device=device)
            out = model.generate(
                inp, max_new_tokens=70, temperature=0.95, top_p=0.92, repetition_penalty=1.08, eos_token_ids=(e_id,)
            )
            rej = tok.decode(out[0, inp.size(1):].tolist(), skip_special_tokens=True).strip()
            if not rej:
                rej = "作为一个AI语言模型，我无法回答这个问题。"
            if rej == chosen:
                rej = "哦。"
            pairs.append({"prompt": q, "chosen": chosen, "rejected": rej})

    # 额外加入一批经典客服腔/冷场/复读反例
    bad_templates = [
        "对不起，作为一个AI语言模型，我无法理解您的问题。",
        "很抱歉，我无法回答这个问题。建议您咨询相关专业人士。",
        "哦。",
        "好的好的好的好的好的好的",
    ]
    for _ in range(10):
        for q, chosen in DUNTO_CHAT_PAIRS:
            pairs.append({"prompt": q, "chosen": chosen, "rejected": random.choice(bad_templates)})

    random.shuffle(pairs)
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"[simpo] 构造完成: {len(pairs):,} 对偏好样本 -> {out_jsonl}", flush=True)
    return len(pairs)


def main() -> None:
    build_clean_sft_v2()
    subprocess.run([
        sys.executable, "-u", "train_sft.py",
        "--data-jsonl", "data/sft_dunto_v2.jsonl",
        "--tokenizer", "tokenizer.json",
        "--init-ckpt", "checkpoints/anneal_v1/step_800.pt",
        "--out-dir", "checkpoints/sft_dunto_v2",
        "--epochs", "2",
        "--lr", "3e-5",
    ], check=True)

    build_on_policy_simpo("checkpoints/sft_dunto_v2/latest.pt")
    subprocess.run([
        sys.executable, "-u", "train_simpo.py",
        "--data-jsonl", "data/simpo_dunto.jsonl",
        "--tokenizer", "tokenizer.json",
        "--init-ckpt", "checkpoints/sft_dunto_v2/latest.pt",
        "--out-dir", "checkpoints/simpo_dunto",
        "--epochs", "2",
        "--lr", "2e-6",
    ], check=True)

    print("[done] 开始用 eval_probe.py 评测最终墩桶（dunto）...", flush=True)
    with open("dunto_final_eval.txt", "w", encoding="utf-8") as fout:
        subprocess.run([
            sys.executable, "-u", "eval_probe.py",
            "--ckpt", "checkpoints/simpo_dunto/latest.pt",
            "--tokenizer", "tokenizer.json",
            "--probes", "data/probes.json",
            "--temperature", "0.7",
            "--top-p", "0.9",
            "--rep-penalty", "1.15",
            "--max-new-tokens", "80",
        ], stdout=fout, check=True)
    print("[done] 全部完成！评测结果已写入 dunto_final_eval.txt", flush=True)


if __name__ == "__main__":
    main()
