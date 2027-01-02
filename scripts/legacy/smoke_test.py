"""本地 CPU 冒烟测试: 验证模型参数量、前向/反向、显存/算子与 Checkpoint 保存."""

import os
import tempfile

import torch

from config import ModelConfig
from model import ChatLLM


def main() -> None:
    torch.manual_seed(42)
    mcfg = ModelConfig(max_seq_len=128)
    model = ChatLLM(mcfg)
    params_m = model.count_params() / 1e6
    print(f"[smoke] 模型参数量: {params_m:.2f}M (目标 ~100.6M)")

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randint(0, mcfg.vocab_size, (2, 64))
    y = torch.randint(0, mcfg.vocab_size, (2, 64))
    y[:, :16] = -100  # 测试 Loss Masking

    for step in range(3):
        opt.zero_grad()
        _, loss = model(x, y)
        loss.backward()
        opt.step()
        print(f"[smoke] step {step+1}/3 | loss={loss.item():.4f}")

    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "test.pt")
        torch.save({"model": model.state_dict(), "model_config": mcfg.__dict__}, p)
        ckpt = torch.load(p, map_location="cpu", weights_only=False)
        assert "model" in ckpt
        print("[smoke] Checkpoint 保存/加载验证通过")

    print("[smoke] 全部冒烟测试通过!")


if __name__ == "__main__":
    main()
