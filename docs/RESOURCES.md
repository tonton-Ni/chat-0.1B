# 0.1B 中文闲聊模型：代码与数据资源清单

> 创建日期：2026-12-28
> 用途：配合 `PLAN.md` 使用。所有代码准备、数据流式拉取、清洗去重、16K 词表训练与离线 `.bin` 打包均在本地 CPU 阶段完成，避免空占云端 L4 GPU 租期。

---

## 1. 代码底座来源（二选一）

| 方案 | 来源参考 | 优点 | 适用建议 |
| :--- | :--- | :--- | :--- |
| **A. 极简自建（推荐）** | 参考 `karpathy/nanoGPT` + `jingyaogong/minimind` 写法，手写 ~600 行纯 PyTorch | 原生对接 **16K 词表 + `np.memmap` `.bin` + WSD + SimPO + `torch.compile`**，零冗余、易排错 | **最契合 `PLAN.md`**（MiniMind 后期改读 `jsonl`，直接跑吞吐会明显下降） |
| **B. 魔改 MiniMind** | GitHub: `jingyaogong/minimind` | 自带完整 `tokenizer / pretrain / sft / dpo / eval` 脚本结构 | 可参考其模型定义与评测脚本，但仍需改造数据读取管线与 WSD/SimPO |

---

## 2. 数据集来源（对应 `PLAN.md` 配方）

国内下载优先走 **ModelScope（魔搭）**，或设置镜像 `HF_ENDPOINT=https://hf-mirror.com` 拉取 HuggingFace；大型语料务必开启 `datasets(..., streaming=True)` 按需抽样，避免拉全量。

| 计划模块 | 目标体量 | 推荐开源数据集（HF / ModelScope ID） | 获取与清洗要点 |
| :--- | :--- | :--- | :--- |
| **预训练 50%**<br>强对话感 / 叙事口语 | ~1.75B Tokens<br>(约 5~6 GB 文本) | • `AI-ModelScope/SkyPile-150B`（流式抽样）<br>• `opencsg/chinese-fineweb-edu`（流式抽样）<br>• `LooksJuicy/Chinese-Roleplay-Novel` | 按**引号占比、句长、口语词**过滤，优先保留对话密集与叙事通顺段落；正则清掉网文“求月票/求收藏/PS/本章完”等高频套话。 |
| **预训练 30%**<br>日常多轮闲聊 | ~1.05B Tokens<br>(约 3~4 GB 文本) | • `thu-coai/lccc`（LCCC-large，千万级中文社交媒体短对话）<br>• `AI-ModelScope/COIG-CQIA`（取 `douban` / `zhihu` / `xiaohongshu` 子集）<br>• `jingyaogong/minimind_dataset`（取 `pretrain_hq.jsonl`） | **LCCC** 是纯活人短句闲聊核心来源，无 AI 客服腔；COIG 社区子集用于补足现代口语和接梗感。 |
| **预训练 20%**<br>极简常识与短故事 | ~0.7B Tokens<br>(约 2 GB 文本) | • `RobinChen2001/TinyStories-Zh-1M`<br>• `52AI/TinyStoriesZh` | 约 100 万条中文短故事，用于筑底 0.1B 的基础因果逻辑与叙事连贯性，清洗成本低。 |
| **退火 + SFT**<br>高纯度人设对话 | 15万~20万条多轮 | • 开源底子：`thu-coai/lccc` 精选多轮 + `Johnson8187/role-play-chinese` + `jingyaogong/minimind_dataset` 的 `sft_512.jsonl`（强洗去客服腔）<br>• **API 合成补强（推荐）**：用低价 API 按固定人设 Prompt 批量合成 2~3 万条高质多轮闲聊 | 0.1B 极度依赖 SFT 风格一致性；合成 2~3 万条统一口吻的“活人”对话性价比远高于直接混用杂乱开源 SFT。 |
| **SimPO 对齐**<br>治复读/冷场/AI味 | 1.5万~2万对 | • 冷启动参考：`jingyaogong/minimind_dataset` 的 `dpo.jsonl`<br>• **主力（On-policy）**：SFT 训完后让 0.1B 自行采样生成 `rejected` | L4 跑完 SFT 后花 ~10 分钟批量推理出 0.1B 真实出现的复读、冷场、答非所问作为负样本，配高质量活人回复作为正样本。 |

---

## 3. 本地 CPU 预处理流水线（拉起 L4 前完成）

最终产出打包给 L4 的 `uint16` `.bin` 文件总计约 **7 GB**，流程如下：

1. **流式拉取与清洗：** 使用 Python `datasets`（`streaming=True`）+ 多进程正则清洗、文档级 Hash / MinHash 去重，落盘为干净的中间 `jsonl`。
2. **训练 16K BPE 词表：** 使用 HuggingFace `tokenizers` 库（Rust 后端，CPU 多核极快），从清洗后的混合语料抽取 500MB~1GB 文本，数分钟内训出 `vocab_size=16384` 的 `tokenizer.json`（预留 `<|endoftext|>`、`<|user|>`、`<|assistant|>`、`<|im_end|>` 等特殊 Token）。
3. **离线分词与打包 `.bin`：** 多进程分词并拼接为连续 `uint16` 二进制文件：
   * `data/pretrain.bin`（约 6.5 GB）
   * `data/anneal.bin`（约 0.8 GB）
   * `data/sft.jsonl`（保留轮次结构以便做 Assistant Loss Masking）
   * `data/probes.json`（20~30 句固定“活体探针”闲聊测试题）
4. **上传云端存储：** 将代码、词表与预处理数据上传至云存储 / HuggingFace 私有仓库 / 算力平台网盘，拉起 L4 后快速拉取直接开训。

---

## 4. 拉起 L4 前就绪检查表

- [ ] `tokenizer.json`（16,384 词表）已训完并在中文口语测试集上验证压缩率
- [ ] `pretrain.bin` 与 `anneal.bin` 已完成清洗、去重与 `uint16` 打包
- [ ] `sft.jsonl` 已去客服腔并统一目标人设口吻
- [ ] `probes.json`（20~30 句探针题）已准备完毕
- [ ] 训练脚本在本地 CPU / 小显存环境完成 10 步冒烟测试（确认前向、反向、Loss Masking、Checkpoint 保存无报错）
