---
language:
  - zh
license: mit
library_name: pytorch
tags:
  - llama
  - from-scratch
  - chinese
  - pretrain
  - educational
  - baseline
  - thymi
datasets:
  - opencsg/Fineweb-Edu-Chinese-V2.1
  - wikimedia/wikipedia
  - shibing624/alpaca-zh
---

# Thymi-100M-v1

**Thymi-100M-v1** 是一个**完全从零手写 PyTorch 实现（不依赖 `transformers` 模型黑盒）**的 **100.39M 参数**中文自回归语言模型，定位为个人从零构建大语言模型系列（**Thymi**）的**第一代纯手写对照组（Gen-1 Baseline）**。

本模型从纯随机初始化起步，在 Google Colab（NVIDIA L4 → A100-40GB 真断点接力）上按 **Chinchilla 1:20 缩放定律**完整预训练 **1.995B Tokens**，并进行了基础 2 轮 SFT 指令微调。它**刻意保留**了标准手写 Attention、逐行动态 Padding 与裸 Eager 执行，以获取真实硬件遥测基线，用于和后续二代工程与对齐升级版（`Thymi-v2`）做严格消融对比。

> **开源代码与完整原始训练日志**：[GitHub · sLingli/Thymi-LLM](https://github.com/sLingli/Thymi-LLM)

![Thymi-100M-v1 Training Dashboard](training_dashboard.png)

---

## 1. 仓库文件清单

上传到 Hugging Face / 魔搭（ModelScope）时建议包含以下文件：

| 文件名 | 大小 | 说明 |
|---|---:|---|
| `pretrain_best.pth` | ~383 MB | 预训练验证集最优纯权重（`step 19,900`, `val_loss = 3.0051`, `val_ppl = 20.19`） |
| `pretrain_final.pth` | ~383 MB | 预训练终局纯权重（`1.995B Tokens`） |
| `sft_final.pth` | ~383 MB | SFT 监督微调对话权重（2 Epochs, `loss = 2.0792`, `ppl = 8.00`） |
| `tokenizer.json` | ~1.2 MB | 16,000 词表中文 BPE 分词器 |
| `llama.py` & `llm_config.py` | ~25 KB | 纯 PyTorch 模型定义与 100M 配置（零第三方模型库依赖） |
| `training_dashboard.png` | ~760 KB | 6 面板全维度训练观测看板图 |

---

## 2. 模型架构与精确参数拆解

标准 LLaMA 风格 Decoder-only 架构（Pre-Norm + RMSNorm + RoPE + GQA + SwiGLU + 词表权重共享，全线性层无 bias）：

| 参数项 | 数值 | 精确参数占比 |
|---|---|---|
| `dim` / `hidden_dim` | `768` / `2048` | — |
| `n_layers` | `14` | — |
| `n_heads` / `n_kv_heads` (GQA) | `12` / `4` (`head_dim = 64`) | — |
| `vocab_size` / `max_seq_len` | `16,000` / `512` (`rope_theta = 10000`) | — |
| Embedding（与 LM Head 共享） | `12,288,000` (12.29M) | `12.2%` |
| 14 层 GQA 自注意力 | `22,020,096` (22.02M) | `21.9%` |
| 14 层 SwiGLU FFN | `66,060,288` (66.06M) | `65.8%` |
| 29 个 RMSNorm | `22,272` (0.02M) | `0.02%` |
| **总参数量** | **`100,390,656`（100.39M）** | **100%** |

---

## 3. 训练配方与真实硬件遥测

### 预训练（Pretraining）
- **语料配方**：80% `opencsg/Fineweb-Edu-Chinese-V2.1`（`4_5` 最高教育评分分片）+ 20% `wikimedia/wikipedia (20231101.zh)`，共 `5,094,433` 条样本（`1,994.89M` 有效 Tokens），物理隔离 `2,000` 条验证集 `val.jsonl`。
- **优化配置**：BF16 混合精度（FP32 主权重）、`AdamW`（`lr=3e-4` 线性 Warmup 3% + Cosine 退火至 `3e-5`，`weight_decay=0.01`，`grad_clip=1.0`），等效 `batch_size = 256`（共 `19,900` 优化步）。
- **跨卡实测表现**：
  - **NVIDIA L4 (22GB)**（step `0 → 8,400`，`bs=16×16`，用时 `19.70h`）：`11.9k tok/s` · `MFU 5.93%` · `pad 22.5%` · `data 0.09%` · 峰值显存 `11.7 GB`（`bs=32` 在反向 `1000 MiB` FP32 Logits 梯度处 OOM）。
  - **NVIDIA A100-SXM4-40GB**（step `8,400 → 19,900`，`bs=32×8`，用时 `6.84h`）：`47.1k tok/s`（**提速 4.0×**）· `MFU 9.09%` · `pad 23.2%` · `data 0.17%` · 峰值显存 `21.6 GB` · 全程 `clip = 0%`。
- **最终收敛**：`step 0` 开局 `val_loss = 9.8347`（理论 $\ln(16000) \approx 9.68$）$\to$ `step 19,900` 终局 **`train_loss = 2.9970 (ppl = 20.0)` / `val_loss = 3.0051 (val_ppl = 20.19)`**，零过拟合。

### 指令微调（SFT）
- **语料**：`shibing624/alpaca-zh`（约 5 万条中文单轮问答），仅在 `<|im_start|>assistant\n ... <|im_end|>` 回答区间计算 Loss。
- **配置与成绩**：`lr = 2e-5`、`batch = 16×4 = 64`、2 Epochs（1,500 步），A100 耗时 **`9.9 分钟`**，Loss 从 `2.9432`（PPL `18.98`）降至 **`2.0792`（PPL `8.00`）**。

---

## 4. 快速推理示例（纯 PyTorch，无需 `transformers`）

```python
import torch
from tokenizers import Tokenizer
from llm_config import ModelConfig
from llama import MiniLLaMA

device = "cuda" if torch.cuda.is_available() else "cpu"
model = MiniLLaMA(ModelConfig()).to(device)
model.load_state_dict(torch.load("sft_final.pth", map_location=device), strict=False)
model.eval()
tokenizer = Tokenizer.from_file("tokenizer.json")

prompt = "<|im_start|>user\n请用通俗的语言解释一下什么是人工智能？<|im_end|>\n<|im_start|>assistant\n"
ids = torch.tensor([tokenizer.encode(prompt).ids], device=device)

with torch.no_grad():
    out = model.generate(ids, max_new_tokens=160, temperature=0.7, top_k=15, repetition_penalty=1.15)

text = tokenizer.decode(out[0].tolist(), skip_special_tokens=False)
print(text.split("<|im_start|>assistant")[-1].split("<|im_end|>")[0].strip())
```

---

## 5. 实测输出案例与诚实局限性（Limitations）

### SFT 前后真实对比
- **纯底座（`pretrain_best.pth`）**：具备流畅的现代汉语续写与议论文组织能力，但面对直接提问会按教育网页分布续写成教案/习题集；
- **微调后（`sft_final.pth`）**：能正确切入问答模式并在结尾准时输出 `<|im_end|>` 停止。例如回答“什么是人工智能？”时，能自主分点归纳“自主性、自适应性”并举出“医疗诊断中分析基因组信息预测疾病风险”的合理示例。

### 已知局限（也是 `Thymi-v2` 的重点攻关靶心）
1. **0.1B 物理容量与事实幻觉**：受限于 100M 参数量（约 `2 bits/参数` 知识容量上限）与 2B 喂食量，模型在精确百科事实（如瑞利散射原理、历史人物生平）与字符级计数（如五言绝句严格字数）上会出现流利幻觉；**切勿用于任何生产或事实核查场景**。
2. **一代后训练较朴素**：仅使用了早期翻译版 `alpaca-zh` 单轮 SFT，尚未引入多轮对话 Mask、高质量自我认知清洗或 DPO/SimPO 偏好对齐，偶尔会出现“没有能力处理任何信息”类早期拒答模板。
3. **一代工程未做算子融合**：原版手写 Attention 与动态 Padding 导致 A100 上 `MFU` 仅 `9.1%`、`pad` 浪费 `23.2%`，这些问题将在下一代 **`Thymi-v2`** 中通过 FlashAttention (SDPA)、`torch.compile`、Sample Packing、`QK-Norm`、`Muon` 与 DPO/GRPO 系统性解决。
