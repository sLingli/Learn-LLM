# Thymi-100M-v1 · 从零手搓 100M 中文大模型（一代满血对照组）

> **模型家族**：**Thymi**（初代完赛版 **`Thymi-100M-v1`**）  
> **目录说明**：本目录保留 `FirstLLM_100M_Colab/` 路径以兼容 Colab 与历史提交；原本地 31.79M 基准 [`../FirstLLM/`](../FirstLLM/) 保持一字未动。

![Thymi-100M-v1 全维度训练观测看板](results/training_dashboard.png)

---

## 1. 完赛实测成绩单（2026-12-14 ~ 12-16）

本版本**刻意保留一代原生手写架构与数据管线一字未改**（无 FlashAttention、无 `torch.compile`、无 Sample Packing、无 QK-Norm/DPO），按 **Chinchilla 1:20 缩放定律**在 Google Colab 上完整吃满 **20 亿 Tokens**，用于真实暴露系统瓶颈并作为二代 **`Thymi-v2`**（见 [`../二代模型升级蓝图.md`](../二代模型升级蓝图.md)）的硬核对照组。

| 维度 | 实测结果 |
|---|---|
| **精确参数量** | **`100,390,656`（100.39M）**（`dim=768, layers=14, 12Q/4KV GQA, hidden=2048, vocab=16000, ctx=512`，词表权重共享） |
| **预训练语料** | **`1.995B Tokens`**（`5,094,433` 条：80% `Fineweb-Edu-Chinese-V2.1 (4_5)` + 20% 中文维基，隔离 2,000 条验证集） |
| **算力接力与总耗时** | Colab **NVIDIA L4** (`16×16=256`, `19.70h`, step 0→8400) + **A100-40GB** (`32×8=256`, `6.84h`, step 8400→19900) = **`26.54 小时`** |
| **预训练终局收敛** | Train Loss = **`2.9970`** (`ppl=20.0`) · Val Loss = **`3.0051`** (`ppl=20.19`) · 零过拟合、A100 段 `clip=0%` |
| **SFT 微调终局** | `shibing624/alpaca-zh`（5 万条，2 Epochs，1,500 步，`lr=2e-5`）· A100 用时 **`9.9 分钟`** · Loss `2.9432 → 2.0792` (`ppl 18.98 → 8.00`) |
| **吞吐与系统画像** | L4 **`11.9k tok/s` (`MFU 5.9%`, 峰值 `11.7GB`)** → A100 **`47.1k tok/s` (`MFU 9.1%`, 峰值 `21.6GB`)** · **`pad 23.2%`** · `data 0.17%` |

---

## 2. 原始完赛档案（[`results/`](results/)）

本仓库完整归档了本次 19,900 步预训练 + 1,500 步 SFT 的一手原始遥测数据，可直接用 [`tools/plot_metrics.py`](tools/plot_metrics.py) 复现全套看板图：

- [`results/training_dashboard.png`](results/training_dashboard.png)：6 面板高分辨率训练观测看板
- [`results/metrics.jsonl`](results/metrics.jsonl)：预训练全维度结构化遥测（Loss / PPL / LR / GradNorm / `tok/s` / MFU / `data%` / `pad%` / VRAM / Val Loss）
- [`results/sft_metrics.jsonl`](results/sft_metrics.jsonl)：SFT 微调全过程指标
- [`results/train_pretrain.log`](results/train_pretrain.log) & [`results/train_sft.log`](results/train_sft.log)：完整终端原始日志
- [`results/eval_chat.txt`](results/eval_chat.txt)：SFT 完赛对话抽测实录
- [`results/MODEL_CARD_HF.md`](results/MODEL_CARD_HF.md)：可直接用于 Hugging Face / 魔搭（ModelScope）发布的标准模型卡片

---

## 3. 严格控制变量说明（与一代 `FirstLLM` 的关系）

- **100% 原版保留**：`model/llama.py`、`data/dataset.py`、`tokenizer/tokenizer.json`（与初代 31M `FirstLLM` 字节级一致，保证初始理论 Loss 同为 $\ln(16000) \approx 9.68$）。
- **仅做的三项必要工程补齐**：
  1. `config/llm_config.py`：新增精确 `100m` 预设；
  2. `data/download_corpus.py`：流式拉取 20 亿 Tokens 高纯度中文混合语料并切分独立验证集；
  3. `train_pretrain.py` & `colab_train.ipynb`：补齐真断点续训（原子写 `pretrain_last.pt` + 确定性 `ResumableRandomSampler` 精确跳过已读样本）、Google Drive 语料冷备秒拷、全维度遥测与 5 分钟空闲自动释放 GPU 熔断器。

## 4. 复现与可视化

```bash
# 重新生成 6 面板观测看板
python tools/plot_metrics.py \
  --pretrain-log results/metrics.jsonl \
  --sft-log results/sft_metrics.jsonl \
  --out results/training_dashboard.png
```

云端训练流程详见 [`colab_train.ipynb`](colab_train.ipynb) 与 [`../FirstLLM_100M改动与Colab实战说明.md`](../FirstLLM_100M改动与Colab实战说明.md)。
