"""0.1B 纯中文闲聊大模型统一配置契约（对应 PLAN.md & RESOURCES.md）."""

from dataclasses import dataclass, field
from typing import List


# 特殊 Token 契约（必须与 tokenizer_train.py 严格一致）
PAD_TOKEN = "<|pad|>"
EOT_TOKEN = "<|endoftext|>"
SYSTEM_TOKEN = "<|system|>"
USER_TOKEN = "<|user|>"
ASSISTANT_TOKEN = "<|assistant|>"
IM_END_TOKEN = "<|im_end|>"

SPECIAL_TOKENS: List[str] = [
    PAD_TOKEN,
    EOT_TOKEN,
    SYSTEM_TOKEN,
    USER_TOKEN,
    ASSISTANT_TOKEN,
    IM_END_TOKEN,
]


@dataclass
class ModelConfig:
    vocab_size: int = 16384          # 64 的倍数，自训中文闲聊 BPE
    d_model: int = 768
    ffn_hidden: int = 2048           # SwiGLU (~8/3 * d_model)
    n_layers: int = 14
    n_heads: int = 12                # Q heads
    n_kv_heads: int = 4              # KV heads (GQA 12:4)
    max_seq_len: int = 1024
    norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    dropout: float = 0.0
    weight_tying: bool = True

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads


@dataclass
class PretrainConfig:
    # 数据与输出路径
    data_bin: str = "data/pretrain.bin"
    val_bin: str = ""                # 可选验证集 .bin
    tokenizer_path: str = "tokenizer.json"
    out_dir: str = "checkpoints/pretrain"
    probe_file: str = "data/probes.json"
    init_from: str = "scratch"       # "scratch" 或 checkpoint 路径（用于 anneal/resume）

    # WSD 调度: "stable"（恒定 Peak LR）或 "decay"（线性退火到 0）
    phase: str = "stable"
    max_seq_len: int = 1024
    micro_batch_size: int = 32
    grad_accum_steps: int = 16       # 32 * 16 * 1024 = 524,288 (~0.5M tokens/step)
    max_steps: int = 6000            # ~3.1B tokens
    warmup_steps: int = 1000

    # 优化器
    learning_rate: float = 8e-4
    min_lr: float = 0.0
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0

    # 工程与日志
    dtype: str = "bfloat16"          # "bfloat16" | "float16" | "float32"
    compile_model: bool = True
    log_interval: int = 10
    save_interval: int = 500
    eval_probe_interval: int = 500
    seed: int = 42


@dataclass
class SFTConfig:
    data_jsonl: str = "data/sft.jsonl"
    tokenizer_path: str = "tokenizer.json"
    init_ckpt: str = "checkpoints/anneal/latest.pt"
    out_dir: str = "checkpoints/sft"
    probe_file: str = "data/probes.json"

    max_seq_len: int = 1024
    micro_batch_size: int = 16
    grad_accum_steps: int = 4        # 有效 batch = 64 条
    epochs: int = 3
    learning_rate: float = 3e-5
    min_lr: float = 3e-6
    warmup_ratio: float = 0.05
    weight_decay: float = 0.05
    grad_clip: float = 1.0

    dtype: str = "bfloat16"
    compile_model: bool = False
    log_interval: int = 10
    save_interval: int = 500
    seed: int = 42
    system_prompt: str = ""  # 不使用 system prompt，直接将墩桶（dunto）人设内化进 SFT 对话数据


@dataclass
class SimPOConfig:
    data_jsonl: str = "data/simpo.jsonl"  # 每行 {"prompt": ..., "chosen": ..., "rejected": ...}
    tokenizer_path: str = "tokenizer.json"
    init_ckpt: str = "checkpoints/sft/latest.pt"
    out_dir: str = "checkpoints/simpo"

    max_seq_len: int = 1024
    micro_batch_size: int = 8
    grad_accum_steps: int = 8        # 有效 batch = 64 对
    epochs: int = 2
    learning_rate: float = 2e-6
    beta: float = 2.0                # SimPO 温度缩放
    gamma: float = 0.5               # SimPO 目标 margin (gamma_beta_ratio = gamma/beta)
    sft_weight: float = 0.1          # 叠加 0.1 * SFT_loss 正则
    grad_clip: float = 1.0

    dtype: str = "bfloat16"
    log_interval: int = 10
    save_interval: int = 200
    seed: int = 42
