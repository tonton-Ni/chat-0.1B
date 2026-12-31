"""固定探针题自动推理与采样参数评测."""

from __future__ import annotations

import argparse
import json

import torch
from tokenizers import Tokenizer

from config import ASSISTANT_TOKEN, IM_END_TOKEN, SYSTEM_TOKEN, USER_TOKEN, ModelConfig, SFTConfig
from model import ChatLLM


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--tokenizer", default="tokenizer.json")
    parser.add_argument("--probes", default="data/probes.json")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--rep-penalty", type=float, default=1.12)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(args.tokenizer)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    mcfg = ModelConfig(**ckpt.get("model_config", {}))
    model = ChatLLM(mcfg).to(device).eval()
    model.load_state_dict(ckpt["model"])

    sys_id = tok.token_to_id(SYSTEM_TOKEN)
    u_id = tok.token_to_id(USER_TOKEN)
    a_id = tok.token_to_id(ASSISTANT_TOKEN)
    e_id = tok.token_to_id(IM_END_TOKEN)

    with open(args.probes, "r", encoding="utf-8") as f:
        probes = json.load(f)

    for i, item in enumerate(probes, 1):
        if SFTConfig.system_prompt:
            hist = [sys_id] + tok.encode(SFTConfig.system_prompt).ids + [e_id]
        else:
            hist = []
        print(f"\n--- [{i}] {item['category']} ---")
        for turn in item["turns"]:
            hist.extend([u_id] + tok.encode(turn).ids + [e_id, a_id])
            inp = torch.tensor([hist], dtype=torch.long, device=device)
            out = model.generate(
                inp,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                repetition_penalty=args.rep_penalty,
                eos_token_ids=(e_id,),
            )
            new_ids = out[0, inp.size(1) :].tolist()
            reply = tok.decode(new_ids, skip_special_tokens=True).strip()
            print(f"用户: {turn}")
            print(f"助手: {reply}")
            hist.extend(new_ids)


if __name__ == "__main__":
    main()
