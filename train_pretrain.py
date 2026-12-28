"""预训练 / 退火精炼脚本: WSD 调度 + np.memmap .bin + 原生 BF16 + torch.compile + fused AdamW."""

from __future__ import annotations

import argparse
import math
import os
import time
from contextlib import nullcontext

import numpy as np
import torch

from config import ModelConfig, PretrainConfig
from model import ChatLLM


def get_lr(step: int, cfg: PretrainConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.learning_rate * (step + 1) / max(1, cfg.warmup_steps)
    if cfg.phase == "stable":
        return cfg.learning_rate
    # decay: 线性退火至 min_lr
    progress = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    progress = min(1.0, max(0.0, progress))
    return cfg.learning_rate + (cfg.min_lr - cfg.learning_rate) * progress


def sample_batch(data: np.memmap, batch_size: int, seq_len: int, device: torch.device):
    max_start = len(data) - seq_len - 1
    assert max_start > 0, f"数据长度不足 seq_len+1: len={len(data)}, seq_len={seq_len}"
    ix = torch.randint(0, max_start, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i : i + seq_len].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + seq_len].astype(np.int64)) for i in ix])
    if device.type == "cuda":
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)


def parse_data_mix(data_mix: str):
    """解析 'path1:0.6,path2:0.25,path3:0.15' 为 [(memmap, weight), ...]."""
    datasets = []
    weights = []
    for item in data_mix.split(","):
        item = item.strip()
        if not item:
            continue
        path, w_str = item.rsplit(":", 1)
        path = path.strip()
        if not os.path.exists(path) and os.path.exists(os.path.join("data", f"{path}.bin")):
            path = os.path.join("data", f"{path}.bin")
        mm = np.memmap(path, dtype=np.uint16, mode="r")
        datasets.append((path, mm))
        weights.append(float(w_str))
    total_w = sum(weights)
    assert datasets and total_w > 0, f"无效的 --data-mix: {data_mix}"
    probs = [w / total_w for w in weights]
    return datasets, probs


def sample_mixed_batch(datasets, probs, batch_size: int, seq_len: int, device: torch.device):
    xs, ys = [], []
    chosen = np.random.choice(len(datasets), size=batch_size, p=probs)
    for idx in chosen:
        _, mm = datasets[idx]
        max_start = len(mm) - seq_len - 1
        start = np.random.randint(0, max_start)
        xs.append(torch.from_numpy(mm[start : start + seq_len].astype(np.int64)))
        ys.append(torch.from_numpy(mm[start + 1 : start + 1 + seq_len].astype(np.int64)))
    x = torch.stack(xs)
    y = torch.stack(ys)
    if device.type == "cuda":
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)


def save_ckpt(model: ChatLLM, optimizer: torch.optim.Optimizer, step: int, mcfg: ModelConfig, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    raw = model._orig_mod if hasattr(model, "_orig_mod") else model
    ckpt = {
        "model": raw.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "model_config": mcfg.__dict__,
    }
    path = os.path.join(out_dir, f"step_{step}.pt")
    latest = os.path.join(out_dir, "latest.pt")
    torch.save(ckpt, path)
    torch.save(ckpt, latest)
    print(f"[ckpt] 已保存 {path} 与 latest.pt")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-bin", default=PretrainConfig.data_bin)
    parser.add_argument("--data-mix", default="", help="多源加权混合，如 edu:0.6,dialogue:0.25,stories:0.15")
    parser.add_argument("--out-dir", default=PretrainConfig.out_dir)
    parser.add_argument("--init-from", default=PretrainConfig.init_from)
    parser.add_argument("--phase", choices=["stable", "decay"], default=PretrainConfig.phase)
    parser.add_argument("--max-seq-len", type=int, default=PretrainConfig.max_seq_len)
    parser.add_argument("--micro-batch-size", type=int, default=PretrainConfig.micro_batch_size)
    parser.add_argument("--grad-accum-steps", type=int, default=PretrainConfig.grad_accum_steps)
    parser.add_argument("--max-steps", type=int, default=PretrainConfig.max_steps)
    parser.add_argument("--warmup-steps", type=int, default=PretrainConfig.warmup_steps)
    parser.add_argument("--lr", type=float, default=PretrainConfig.learning_rate)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--save-interval", type=int, default=PretrainConfig.save_interval)
    parser.add_argument("--log-interval", type=int, default=PretrainConfig.log_interval)
    args = parser.parse_args()

    cfg = PretrainConfig(
        data_bin=args.data_bin,
        out_dir=args.out_dir,
        init_from=args.init_from,
        phase=args.phase,
        max_seq_len=args.max_seq_len,
        micro_batch_size=args.micro_batch_size,
        grad_accum_steps=args.grad_accum_steps,
        max_steps=args.max_steps,
        warmup_steps=args.warmup_steps,
        learning_rate=args.lr,
        compile_model=not args.no_compile,
        save_interval=args.save_interval,
        log_interval=args.log_interval,
    )

    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    pt_dtype = torch.bfloat16 if use_bf16 else torch.float32
    ctx = torch.amp.autocast(device_type=device.type, dtype=pt_dtype) if device.type == "cuda" else nullcontext()

    mcfg = ModelConfig(max_seq_len=cfg.max_seq_len)
    model = ChatLLM(mcfg).to(device)
    start_step = 0

    if cfg.init_from != "scratch" and os.path.exists(cfg.init_from):
        ckpt = torch.load(cfg.init_from, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        if cfg.phase == "stable":
            start_step = int(ckpt.get("step", 0))
        print(f"[init] 已加载 {cfg.init_from} (start_step={start_step})")

    print(f"[model] 参数量: {model.count_params() / 1e6:.2f}M | device={device} | dtype={pt_dtype}")
    if cfg.compile_model and device.type == "cuda":
        model = torch.compile(model)
        print("[model] 已开启 torch.compile")

    decay_params = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    nodecay_params = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    fused = device.type == "cuda"
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": cfg.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=cfg.learning_rate,
        betas=(cfg.beta1, cfg.beta2),
        fused=fused,
    )

    tokens_per_step = cfg.micro_batch_size * cfg.grad_accum_steps * cfg.max_seq_len
    if args.data_mix:
        mix_datasets, mix_probs = parse_data_mix(args.data_mix)
        desc = ", ".join(f"{p}:{w:.2f}({len(m)/1e6:.1f}M)" for (p, m), w in zip(mix_datasets, mix_probs))
        print(f"[data-mix] {desc} | {tokens_per_step:,} tokens/step", flush=True)
        data = None
    else:
        data = np.memmap(cfg.data_bin, dtype=np.uint16, mode="r")
        print(f"[data] {cfg.data_bin}: {len(data):,} tokens | {tokens_per_step:,} tokens/step", flush=True)
        mix_datasets, mix_probs = None, None

    t0 = time.time()
    model.train()
    for step in range(start_step, cfg.max_steps):
        lr = get_lr(step, cfg)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0
        for _ in range(cfg.grad_accum_steps):
            if mix_datasets is not None:
                x, y = sample_mixed_batch(mix_datasets, mix_probs, cfg.micro_batch_size, cfg.max_seq_len, device)
            else:
                x, y = sample_batch(data, cfg.micro_batch_size, cfg.max_seq_len, device)
            with ctx:
                _, loss = model(x, y)
                loss = loss / cfg.grad_accum_steps
            loss.backward()
            loss_accum += loss.item()

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item()
        optimizer.step()

        if (step + 1) % cfg.log_interval == 0 or step == start_step:
            dt = time.time() - t0
            steps_done = (step + 1 - start_step) if step > start_step else 1
            tok_per_s = (tokens_per_step * cfg.log_interval / dt) if step > start_step else 0.0
            print(
                f"step {step+1}/{cfg.max_steps} | loss {loss_accum:.4f} | "
                f"lr {lr:.2e} | gnorm {grad_norm:.2f} | {tok_per_s:,.0f} tok/s"
            )
            t0 = time.time()

        if (step + 1) % cfg.save_interval == 0 or (step + 1) == cfg.max_steps:
            save_ckpt(model, optimizer, step + 1, mcfg, cfg.out_dir)


if __name__ == "__main__":
    main()
