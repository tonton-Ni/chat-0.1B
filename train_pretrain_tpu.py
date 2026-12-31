"""Fixed-shape torch_xla pretraining / WSD continuation script for TPU v5e-1.

Key design choices:
- FP32 master weights + FP32 AdamW + torch.autocast('xla', bfloat16) (NEVER XLA_USE_BF16=1).
- xm.mark_step() per micro-batch so XLA compiles a single small fixed-shape graph once.
- Multi-source weighted --data-mix over uint16 np.memmap .bin files.
- Non-blocking background Hugging Face upload of latest.pt / milestones for Spot safety.
"""

from __future__ import annotations

import argparse
import os
import queue
import threading
import time
from typing import List, Tuple

import numpy as np
import torch
import torch_xla.core.xla_model as xm

from config import ModelConfig
from model import ChatLLM


def get_lr(step: int, start_step: int, lr: float, min_lr: float, rewarmup: int, max_steps: int, phase: str) -> float:
    rel = step - start_step
    if rel < rewarmup:
        return lr * (rel + 1) / max(1, rewarmup)
    if phase == "stable":
        return lr
    prog = (rel - rewarmup) / max(1, (max_steps - start_step) - rewarmup)
    prog = min(1.0, max(0.0, prog))
    return lr + (min_lr - lr) * prog


def parse_data_mix(data_mix: str) -> Tuple[List[Tuple[str, np.memmap]], List[float]]:
    datasets: List[Tuple[str, np.memmap]] = []
    weights: List[float] = []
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
    assert datasets and total_w > 0, f"Invalid --data-mix: {data_mix}"
    probs = [w / total_w for w in weights]
    return datasets, probs


def sample_mixed_batch(
    datasets: List[Tuple[str, np.memmap]],
    probs: List[float],
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
) -> Tuple[torch.Tensor, torch.Tensor]:
    xs = np.empty((batch_size, seq_len), dtype=np.int64)
    ys = np.empty((batch_size, seq_len), dtype=np.int64)
    chosen = rng.choice(len(datasets), size=batch_size, p=probs)
    for row_i, ds_i in enumerate(chosen):
        _, mm = datasets[ds_i]
        max_start = len(mm) - seq_len - 1
        start = int(rng.integers(0, max_start))
        chunk = mm[start : start + seq_len + 1]
        xs[row_i] = chunk[:-1]
        ys[row_i] = chunk[1:]
    return torch.from_numpy(xs), torch.from_numpy(ys)


class BatchPrefetcher:
    """Overlaps CPU np.memmap sampling with TPU execution via a background thread."""

    def __init__(self, datasets, probs, batch_size: int, seq_len: int, seed: int, buf_size: int = 32):
        self._q: queue.Queue = queue.Queue(maxsize=buf_size)
        self._stop = threading.Event()
        self._rng = np.random.default_rng(seed)
        self._args = (datasets, probs, batch_size, seq_len)
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self) -> None:
        datasets, probs, batch_size, seq_len = self._args
        while not self._stop.is_set():
            batch = sample_mixed_batch(datasets, probs, batch_size, seq_len, self._rng)
            self._q.put(batch)

    def next_batch(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._q.get()

    def stop(self) -> None:
        self._stop.set()


def async_upload_hf(local_path: str, path_in_repo: str, repo_id: str, token: str) -> None:
    def _worker():
        try:
            from huggingface_hub import HfApi
            api = HfApi(token=token)
            api.upload_file(
                path_or_fileobj=local_path,
                path_in_repo=path_in_repo,
                repo_id=repo_id,
                repo_type="model",
            )
            print(f"[hf-bg] uploaded {path_in_repo} -> {repo_id}", flush=True)
        except Exception as e:
            print(f"[hf-bg] upload failed ({path_in_repo}): {e}", flush=True)

    t = threading.Thread(target=_worker, daemon=True)
    t.start()


def save_ckpt(
    model: ChatLLM,
    step: int,
    mcfg: ModelConfig,
    out_dir: str,
    hf_repo: str,
    hf_token: str,
    milestone_every: int,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    ckpt = {
        "model": cpu_state,
        "step": step,
        "model_config": mcfg.__dict__,
    }
    latest = os.path.join(out_dir, "latest.pt")
    torch.save(ckpt, latest)
    print(f"[ckpt] saved {latest} (step={step})", flush=True)

    is_milestone = (milestone_every > 0 and step % milestone_every == 0)
    if is_milestone:
        ms_path = os.path.join(out_dir, f"step_{step}.pt")
        torch.save(ckpt, ms_path)
        print(f"[ckpt] saved milestone {ms_path}", flush=True)

    if hf_repo and hf_token:
        async_upload_hf(latest, "latest.pt", hf_repo, hf_token)
        if is_milestone:
            async_upload_hf(os.path.join(out_dir, f"step_{step}.pt"), f"step_{step}/step_{step}.pt", hf_repo, hf_token)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-mix", required=True, help="e.g. data/commonsense.bin:0.6,data/edu_p2.bin:0.4")
    parser.add_argument("--init-from", default="checkpoints/pretrain_tpu/step_15000.pt")
    parser.add_argument("--out-dir", default="checkpoints/pretrain_tpu")
    parser.add_argument("--phase", choices=["stable", "decay"], default="stable")
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--micro-batch-size", type=int, default=32)
    parser.add_argument("--grad-accum-steps", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=38000)
    parser.add_argument("--rewarmup-steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--min-lr", type=float, default=0.0)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--save-interval", type=int, default=500)
    parser.add_argument("--milestone-interval", type=int, default=2000)
    parser.add_argument("--hf-repo", default="stanton-Ni/chat-0.1B-base")
    parser.add_argument("--use-tpu-flash-attn", action="store_true", help="Enable TPU Pallas FlashAttention")
    parser.add_argument("--grad-checkpoint", action="store_true", help="Enable activation checkpointing")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    device = xm.xla_device()
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    print(f"[pretrain-tpu] device={device} | hf_auto_upload={bool(hf_token)}", flush=True)

    mcfg = ModelConfig(max_seq_len=args.max_seq_len)
    model = ChatLLM(mcfg)
    if args.use_tpu_flash_attn:
        model.enable_tpu_flash_attn(True)
    if args.grad_checkpoint:
        model.grad_checkpoint = True
    start_step = 0
    if args.init_from and args.init_from != "scratch" and os.path.exists(args.init_from):
        ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        if args.phase == "stable":
            start_step = int(ckpt.get("step", 0))
        print(f"[pretrain-tpu] loaded {args.init_from} (start_step={start_step})", flush=True)

    model = model.to(device)
    print(
        f"[pretrain-tpu] params={model.count_params()/1e6:.2f}M "
        f"(FP32 master + autocast bf16 | tpu_fa={args.use_tpu_flash_attn} | gc={args.grad_checkpoint})",
        flush=True,
    )

    decay_params = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    nodecay_params = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
    )

    datasets, probs = parse_data_mix(args.data_mix)
    tokens_per_step = args.micro_batch_size * args.grad_accum_steps * args.max_seq_len
    desc = ", ".join(f"{os.path.basename(p)}:{w:.2f}({len(m)/1e9:.2f}B)" for (p, m), w in zip(datasets, probs))
    print(f"[data-mix] {desc} | {tokens_per_step:,} tok/step", flush=True)

    prefetcher = BatchPrefetcher(datasets, probs, args.micro_batch_size, args.max_seq_len, args.seed)
    t0 = time.time()
    model.train()
    for step in range(start_step, args.max_steps):
        lr = get_lr(step, start_step, args.lr, args.min_lr, args.rewarmup_steps, args.max_steps, args.phase)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        loss_accum = torch.zeros((), device=device)

        for _ in range(args.grad_accum_steps):
            x_cpu, y_cpu = prefetcher.next_batch()
            x = x_cpu.to(device)
            y = y_cpu.to(device)
            with torch.autocast("xla", dtype=torch.bfloat16):
                _, loss = model(x, y)
                loss = loss / args.grad_accum_steps
            loss.backward()
            loss_accum = loss_accum + loss.detach()
            xm.mark_step()

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        xm.optimizer_step(optimizer)
        xm.mark_step()

        done_step = step + 1
        if done_step % args.log_interval == 0 or step == start_step:
            dt = max(1e-3, time.time() - t0)
            tok_s = (tokens_per_step * args.log_interval / dt) if step > start_step else 0.0
            total_b = (done_step * tokens_per_step) / 1e9
            print(
                f"[pretrain-tpu] step {done_step}/{args.max_steps} ({total_b:.3f}B tok) | "
                f"loss {loss_accum.item():.4f} | lr {lr:.2e} | gnorm {grad_norm.item():.2f} | "
                f"{tok_s:,.0f} tok/s",
                flush=True,
            )
            t0 = time.time()

        if done_step % args.save_interval == 0 or done_step == args.max_steps:
            save_ckpt(model, done_step, mcfg, args.out_dir, args.hf_repo, hf_token, args.milestone_interval)

    print("[pretrain-tpu] DONE!", flush=True)


if __name__ == "__main__":
    main()
