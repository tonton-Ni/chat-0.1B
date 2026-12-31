# TPU Spot Autopilot (English / 中文)

> **Zero-touch, dual-zone off-peak Spot TPU watchdog + GitHub-driven declarative stage dispatcher (`stage.env` + `stages/`) + Hugging Face async checkpoint & dataset fast-cache.**
>
> **零值守、双区错峰 Spot TPU 自动守夜狗 + GitHub 声明式阶段分发器（`stage.env` + `stages/`）+ Hugging Face 异步断点与语料秒拉缓存。**

---

## English Guide

### Why This Exists

Spot Cloud TPUs (`v5litepod-1` / `v5litepod-4` / TRC grants) offer massive compute per dollar (or $0 under Google TRC), but can be preempted at any time. Manually reprovisioning TPUs, re-cloning code, re-packing corpora, and editing launch scripts for every training phase (Pretrain → Anneal → SFT) quickly becomes a full-time job.

**TPU Spot Autopilot** turns Spot TPU training into a hands-free, Git-driven pipeline running on a **$0/month Always Free `e2-micro` watchdog**:

```text
+-------------------------------------------------------------------+
|  Always-Free e2-micro Watchdog ($0/mo) : spot_watchdog.sh         |
|  - Polls EU (europe-west4-b) & US-West (us-west1-c) every 60s     |
|  - Never double-provisions if either zone is READY/CREATING       |
|  - UTC off-peak routing:                                          |
|      UTC 00-11 -> prefers US-West (nighttime in US)               |
|      UTC 12-23 -> prefers EU (nighttime in Europe)                |
+---------------------------------+---------------------------------+
                                  | On preemption / recovery:
                                  | 1) scp ~/.hf_env (chmod 600, never in Git)
                                  | 2) ssh: curl startup_tpu.sh | bash
                                  v
+-------------------------------------------------------------------+
|  Spot Cloud TPU VM : startup_tpu.sh                               |
|  - Re-entry guard (pgrep) prevents double launch                  |
|  - git clone / reset --hard origin/main (always latest GitHub)    |
|  - Auto-installs torch_xla==2.5.1 + jax==0.4.33 (Pallas FA)       |
|  - Reads stage.env -> dispatches stages/${STAGE}.sh               |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|  Standardized Stage (stages/*.sh + stages/_common.sh)             |
|  - Same-zone start: skips existing data/*.bin in 0s               |
|  - Cross-zone new VM: parallel-pulls .bin cache from private HF   |
|  - Resumes from HF latest.pt; async-uploads every ~27 min         |
|  - Chains AUTO_NEXT_STAGE automatically (e.g. Stable -> Anneal)   |
+-------------------------------------------------------------------+
```

### Key Features

1. **Zero-Config Stage Switching (`stage.env`)**: Switch between `pretrain_stable`, `anneal_decay`, `sft_tpu`, `idle`, or your own custom stage by editing **1–2 lines in `stage.env`** and pushing to GitHub. Never touch the watchdog or bootstrap script again.
2. **15-Line Stage Template (`stages/_common.sh` & `stages/_template.sh`)**: All boilerplate (loading env/tokens, HF `.bin` fast-cache, checkpoint download/upload, stage chaining) is factored into `stages/_common.sh`.
3. **Dual-Zone Off-Peak Spot Watchdog (`spot_watchdog.sh`)**: Separates EU and US-West by ~9 timezones so when one region peaks, the other is in the middle of the night. Strictly guarantees at most 1 active TPU at any time.
4. **Zero-Repack Recovery**:
   - **Same-zone preemption (`PREEMPTED -> start`)**: Boot disk persists; training resumes in seconds.
   - **Cross-zone rebuild (`create`)**: Parallel-downloads pre-packed `.bin` shards from a private Hugging Face dataset repo (~2 min for 11 GB) instead of re-streaming & tokenizing.
5. **Battle-Tested PyTorch/XLA Fixes**:
   - Keeps **FP32 master weights + FP32 AdamW + `torch.autocast("xla", bfloat16)`** (avoids the silent weight-freeze bug of `XLA_USE_BF16=1` at small SFT learning rates).
   - Enables **TPU Pallas FlashAttention** (`jax==0.4.33` + `head_dim` padding to 128) + threaded `BatchPrefetcher`, hitting **~97,000 tok/s** on a single `v5e-1` (**2.23× L4 GPU**).

### Quick Start (3 Steps)

1. **Fork & configure `stage.env`** in your GitHub repo (`HF_MODEL_REPO`, `HF_DATA_REPO`, `STAGE`, `AUTO_NEXT_STAGE`).
2. **Launch a $0 Always-Free `e2-micro` VM** (in `us-west1` / `us-central1` / `us-east1`, `30 GB pd-standard`) with Cloud TPU permissions, then configure:
   ```bash
   cp autopilot.env.example ~/autopilot.env   # set your GCP PROJECT, zones, STARTUP_URL
   umask 077 && echo 'export HF_TOKEN=hf_xxx' > ~/.hf_env
   chmod 600 ~/autopilot.env ~/.hf_env
   ```
3. **Start the watchdog**:
   ```bash
   setsid nohup bash ~/spot_watchdog.sh > ~/spot_watchdog.log 2>&1 < /dev/null &
   ```
   *(Tip: run one manual `gcloud compute tpus tpu-vm ssh <name> --zone=<zone> --command="echo ok"` from the watchdog VM first so `gcloud` generates its passphrase-free SSH key.)*

### Switching Stages Later

```bash
# Edit stage.env: e.g. STAGE=anneal_decay
git add stage.env && git commit -m "chore: switch to anneal_decay" && git push
```
Any future Spot recovery picks up the new stage automatically; on an already-running TPU, simply run `bash startup_tpu.sh` after the previous stage finishes.

---

## 中文使用指南

### 设计初衷

Cloud TPU Spot（`v5e-1` / `v5e-4` / Google TRC 免费额度）性价比极高，但随时可能被抢占回收。如果每次回收都要手动抢机、拉代码、重新清洗打包数据，或者每切换一个训练阶段（预训练 → 退火 → SFT → SimPO）都要重写启动脚本，非常消耗精力。

**TPU Spot Autopilot** 依托一台 **$0/月 的 GCP 永久免费 `e2-micro`**，把整套 Spot TPU 训练变成 **Git 驱动、全无人值守、跨区免重打** 的自动化产线。

### 核心特性

1. **极简声明式换阶段（`stage.env`）**：
   - 把“基础守夜设施”与“具体训练阶段”彻底解耦；
   - 以后从 **预训练** 切到 **退火**、**SFT** 或 **待机**，只需修改仓库根目录 [stage.env](stage.env) 中的 **1–2 行** 并 `git push`，**永远不用再动守夜狗和引导脚本**；
   - 支持 `AUTO_NEXT_STAGE=anneal_decay`，跑满目标步数后自动无缝接力下一阶段。
2. **格式化阶段模板（`stages/_common.sh` + `stages/_template.sh`）**：
   - 所有重复逻辑（读配置与私有 Token、HF 语料秒拉、拉取断点、上传成品、接力下一阶段）全部抽进 `stages/_common.sh`；
   - 新增任意自定义阶段只需复制 `stages/_template.sh`，写 **~15 行** 核心命令即可接入全套 Spot 自动化。
3. **双区错峰守夜狗（`spot_watchdog.sh`）**：
   - 每 60 秒同时巡检主区（如 `europe-west4-b` 欧洲）与备区（如 `us-west1-c` 美西，相差 ~9 时区）；
   - 任意一区在线即休眠，**严格保证绝不双开**；
   - 双区掉线时按 UTC 时间自动先抢正处深夜的空闲区；拉起后自动安全注入 `~/.hf_env` 并通过 SSH 触发 GitHub 最新 `startup_tpu.sh`。
4. **同区 0 秒续训 + 跨区 2 分钟免重打**：
   - **同区原地复活（`PREEMPTED -> start`）**：磁盘保留，自动跳过打包，秒级从 `latest.pt` 续训；
   - **跨区新建（`create`）**：四路并发从私有 Hugging Face 数据集仓高速回源已打包 `.bin`（11 GB 约 2 分钟），彻底省掉重新清洗分词；
   - 训练中后台异步线程每 300 步上传 `latest.pt` 到 HF，不阻塞算力且单次回收平均回滚损耗极低。
5. **PyTorch/XLA 避坑与满血加速**：
   - 全程 **FP32 主权重 + FP32 AdamW + `torch.autocast("xla", bfloat16)`**（彻底避开 `XLA_USE_BF16=1` 在 SFT 小学习率下四舍五入冻死权重的巨坑）；
   - 自动对齐 `jax==0.4.33` 解锁 **TPU 原生 Pallas FlashAttention** + 后台线程 `BatchPrefetcher`，单卡 `v5e-1` 稳态实测 **`97,000 tok/s`（约 L4 GPU 的 2.23×）**。

### 三步快速部署

1. **Fork 本仓库并修改 [stage.env](stage.env)**：填入你的 `HF_MODEL_REPO`、`HF_DATA_REPO` 和目标 `STAGE`。
2. **在 GCP 免费层开一台 `e2-micro`**（`us-west1` / `us-central1` / `us-east1`，`30 GB pd-standard`），配置私有环境变量（绝不入库）：
   ```bash
   cp autopilot.env.example ~/autopilot.env   # 填入你的 GCP PROJECT、区域、GitHub startup_tpu.sh 地址
   umask 077 && echo 'export HF_TOKEN=hf_你的写权限Token' > ~/.hf_env
   chmod 600 ~/autopilot.env ~/.hf_env
   ```
   *（首次部署建议在 `e2-micro` 上手动执行一次 `gcloud compute tpus tpu-vm ssh ... --command="echo ok"`，让 gcloud 自动生成无密码 SSH 密钥。）*
3. **后台启动守夜狗**：
   ```bash
   setsid nohup bash ~/spot_watchdog.sh > ~/spot_watchdog.log 2>&1 < /dev/null &
   ```

### 安全与省钱提示（FinOps）

- **绝不把 Token 提交到 Git**：`~/.hf_env` 与 `~/autopilot.env` 仅以 `600` 权限保存在守夜机和运行中 TPU 本地。
- **注意公网出网流量**：GCP 向公网（如 Hugging Face）上传会按 `~$0.08–$0.12/GB` 计费；0.1B 模型权重仅 433 MB 费用极低，若未来训练更大模型（单档 >2 GB），建议将高频断点改为**同区域 GCS Bucket（内网 $0）**，仅里程碑推送 HF。
- **清理旧历史**：长期覆盖上传 `latest.pt` 后，可在 HF 仓库 Settings 中一键 `Super-squash` 释放 Git LFS 历史空间。
