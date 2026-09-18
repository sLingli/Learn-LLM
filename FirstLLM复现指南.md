# FirstLLM 从零复现指南

> 这份指南记录了一个完整的中文小语言模型是怎么从零做出来的。
>
> **时间跨度**：2026-09-05 ~ 2026-09-18（14 天）
> **最终成果**：一个 3179 万参数的模型，能理解中文指令并给出回答
> **硬件环境**：RTX 3050 Laptop（4GB 显存）+ i5-11400H
>
> 照着这份文档走一遍，你就能自己复现整个流程。

---

## 目录

- [第一章 项目全景](#第一章-项目全景)
- [第二章 文件地图](#第二章-文件地图)
- [第三章 环境准备](#第三章-环境准备)
- [第四章 七个步骤详解](#第四章-七个步骤详解)
- [第五章 踩坑记录](#第五章-踩坑记录)
- [第六章 参数速查表](#第六章-参数速查表)
- [第七章 想升级怎么办](#第七章-想升级怎么办)

---

# 第一章 项目全景

## 1.1 这是什么

**一个大语言模型（LLM）的完整训练流程**，从零手写，不依赖任何现成的模型框架（不用 HuggingFace Transformers）。

**规模定位**：玩具级。目的是**理解流程**，不是做出 GPT-4。

## 1.2 七个步骤

```
① 模型架构     用 PyTorch 手写一个 LLaMA 风格的模型
      ↓
② 数据准备     下载中文语料，处理成训练能用的格式
      ↓
③ 分词器       训练一个 BPE 分词器（文本 ↔ 数字 的翻译官）
      ↓
④ 预训练       让模型学会「说中文」
      ↓
⑤ SFT          监督微调，让模型学会「回答问题」
      ↓
⑥ DPO          偏好对齐，让模型学会「什么回答更好」（可选）
      ↓
⑦ 推理对话     加载模型，和它聊天
```

## 1.3 整体数据流

```
中文维基百科                     alpaca-zh 数据集
    ↓                                ↓
pretrain.jsonl                   sft.jsonl
（连续文本）                     （问答对）
    ↓                                ↓
    └────── 训练分词器 ←──────────────┘
              ↓
        tokenizer.json
        （文本 → 数字）
              ↓
    ┌─────────┼─────────┐
    ↓         ↓         ↓
 预训练 → SFT → DPO → 推理对话
    ↓         ↓         ↓
pretrain_  sft_      dpo_
final.pth  final.pth final.pth
（会续写）  （会问答）  （学歪了）
```

**关键理解**：右边每一步的**输入**，都是上一步的**输出权重**。

---

# 第二章 文件地图

## 2.1 目录结构

```
FirstLLM/
├── config/              配置（所有超参数）
├── model/               模型本体（核心！）
├── data/                数据处理（下载 / 分词器 / 数据集）
├── tools/               各种实用小工具
├── tests/               单元测试
├── exercises/           练习题
├── ckpt/                模型权重（训练产物）
├── tokenizer/           分词器文件
├── logs/                训练日志
│
├── train_pretrain.py    ④ 预训练脚本
├── train_sft.py         ⑤ SFT 脚本
├── train_dpo.py         ⑥ DPO 脚本
├── train_overfit_test.py   链路验证（30 句小测试）
└── generate.py          ⑦ 推理对话
```

## 2.2 每个文件干什么的

### 🔧 config/ —— 配置

| 文件 | 作用 | 关键内容 |
|---|---|---|
| `config/llm_config.py` | **所有超参数集中在这** | 模型结构、训练参数、断点续训开关 |

**改配置不用翻代码** —— 想试"8 层还是 12 层好"，只改这里一个数字。

### 🧠 model/ —— 模型本体（最重要）

| 文件 | 作用 |
|---|---|
| `model/llama.py` | **整个模型就是这一个文件**，包含 8 个模块 |

`llama.py` 里的 8 个模块（从上到下）：

| 模块 | 作用 |
|---|---|
| `RMSNorm` | 归一化（比 LayerNorm 更省，LLaMA 用的） |
| `precompute_freqs_cis` | 预计算 RoPE 的旋转角度表 |
| `apply_rotary_emb` | 给 Q/K 加上位置信息（旋转） |
| `repeat_kv` | GQA：把 4 个 KV 头复制成 8 个，跟 Q 头数对齐 |
| `Attention` | 多头注意力（含 GQA + RoPE + 因果掩码） |
| `FeedForward` | SwiGLU 前馈网络（参数量占 55%） |
| `DecoderLayer` | 一层 = 注意力 + 前馈（都是 Pre-Norm 结构） |
| `MiniLLaMA` | 顶层：Embedding → N 层 → RMSNorm → 输出 |
| `generate` | 推理时逐 token 生成（支持温度/top-k/重复惩罚）|

### 📦 data/ —— 数据处理

| 文件 | 作用 | 何时用 |
|---|---|---|
| `data/download_corpus.py` | 下载中文维基语料（走 hf-mirror 镜像）| 步骤② |
| `data/download_sft.py` | 下载 alpaca-zh 指令数据集并转格式 | 步骤⑤ 之前 |
| `data/train_tokenizer.py` | **训练 BPE 分词器** | 步骤③ |
| `data/dataset.py` | 数据集类 + 数据拼接函数 | 训练时被调用 |
| `data/build_dpo_data.py` | 造 DPO 偏好数据（人类答案 vs 模型答案）| 步骤⑥ |
| `data/prepare_data.py` | 早期版本的数据处理（**已被替代，可忽略**）| — |

**`data/dataset.py` 里有三个关键东西**：

| 名字 | 作用 |
|---|---|
| `PretrainDataset` | 预训练用：读 jsonl，返回 (X, Y, loss_mask) |
| `SFTDataset` | SFT 用：拼对话模板 + **只在回答处算 loss** |
| `collate_fn` | 组 batch 时按「本批最长」补齐（省算力）|

### 🛠 tools/ —— 实用工具

| 文件 | 作用 |
|---|---|
| `tools/watch_training.py` | **训练监视器**：实时显示 loss/ppl 曲线 |
| `tools/chat_sft.py` | **跟 SFT/DPO 模型对话**（问答模式）|
| `tools/chat.py` | 跟预训练模型对话（续写模式）|
| `tools/quick_test.py` | 一次性跑几个 prompt 看效果 |

### 🧪 tests/ 和 exercises/ —— 测试与练习

| 文件 | 作用 |
|---|---|
| `tests/test_rmsnorm.py` | 测试归一化对不对 |
| `tests/test_rope.py` | 测试位置编码对不对 |
| `tests/test_attention.py` | 测试注意力机制 |
| `tests/test_gqa.py` | 测试 GQA 分组 |
| `tests/test_model.py` | 测试整个模型（前向形状、参数量）|
| `exercises/ex1_layernorm.py` | 练习：自己实现 LayerNorm |
| `exercises/ex2_find_bugs.py` | 练习：在代码里找 5 个 bug |

### 🚀 顶层训练脚本

| 文件 | 作用 | 耗时 |
|---|---|---|
| `train_overfit_test.py` | **链路验证**：30 句话测试代码通不通 | 1 分钟 |
| `train_pretrain.py` | **预训练** | 25 分钟 / 轮 |
| `train_sft.py` | **SFT 监督微调** | 1.5 小时 |
| `train_dpo.py` | **DPO 偏好对齐** | 几分钟 |
| `generate.py` | **推理对话** | — |

### 📁 产物目录（训练后才有）

| 目录 | 内容 | 大小 |
|---|---|---|
| `ckpt/` | 模型权重 `.pth` | 每个 121 MB |
| `tokenizer/` | `tokenizer.json`（词表 + 合并规则）| 1.2 MB |
| `data/processed/` | 训练数据 jsonl | 见下 |
| `logs/` | 训练日志 | — |

**`data/processed/` 里的文件**：

| 文件 | 内容 | 大小 |
|---|---|---|
| `pretrain.jsonl` | 维基语料（字段 `text`）| 336 MB |
| `sft.jsonl` | 指令数据（字段 `conversations`）| 36 MB |
| `dpo.jsonl` | 偏好对（`prompt`/`chosen`/`rejected`）| 219 KB |
| `1.jsonl` | 额外下载的大规模语料（字段 `Content`）| 1.07 GB |

## 2.3 文件之间的衔接关系

```
llm_config.py  ←── 被所有训练脚本读取
     ↓
llama.py（模型）
     ↓
dataset.py（数据）  ←── 被 train_*.py 使用
     ↓
train_pretrain.py → ckpt/pretrain_final.pth
     ↓
train_sft.py（读上面那个权重）→ ckpt/sft_final.pth
     ↓
train_dpo.py（读上面那个权重）→ ckpt/dpo_final.pth
     ↓
chat_sft.py（读其中一个权重）→ 和你对话
```

**记住这条链**：**每一步的输出权重，是下一步的输入**。

---

# 第三章 环境准备

## 3.1 Python 环境

本项目用**独立的虚拟环境**：

```
C:\Users\DELL\.workbuddy\binaries\python\envs\llm
```

**所有命令都用这个路径下的 python**：

```powershell
C:\Users\DELL\.workbuddy\binaries\python\envs\llm\Scripts\python.exe 你的脚本.py
```

## 3.2 依赖包

| 包 | 用途 | 备注 |
|---|---|---|
| `torch` | 深度学习框架 | 需 CUDA 版本 |
| `tokenizers` | BPE 分词器 | **不在 datasets 的依赖里，要单独装** |
| `datasets` | 下载 HuggingFace 数据集 | |
| `tqdm` | 进度条 | |
| `numpy` | 数值计算 | |

**安装命令**：

```powershell
C:\Users\DELL\.workbuddy\binaries\python\envs\llm\Scripts\python.exe -m pip install `
    torch tokenizers datasets tqdm numpy `
    -i https://pypi.tuna.tsinghua.edu.cn/simple
```

## 3.3 检查环境

```powershell
cd C:\Users\DELL\Desktop\LLM\FirstLLM
C:\Users\DELL\.workbuddy\binaries\python\envs\llm\Scripts\python.exe -c "import torch; print('CUDA:', torch.cuda.is_available()); print('显卡:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

**期望输出**：

```
CUDA: True
显卡: NVIDIA GeForce RTX 3050 Laptop GPU
```

---

# 第四章 七个步骤详解

## 步骤 ① 模型代码（已完成，理解即可）

**目的**：用 PyTorch 手写一个 LLaMA 风格的模型。

**核心文件**：`model/llama.py`、`config/llm_config.py`

**验证代码对不对**：

```powershell
# 跑单元测试
C:\Users\DELL\.workbuddy\binaries\python\envs\llm\Scripts\python.exe -m pytest tests/ -v
```

**期望**：5 个测试文件全过。

**看看模型多大**：

```powershell
C:\Users\DELL\.workbuddy\binaries\python\envs\llm\Scripts\python.exe config\llm_config.py
```

**期望输出**：

```
tiny   dim=256   层数=4   参数量≈7.0M   显存≈0.08GB
small  dim=512   层数=8   参数量≈31.8M  显存≈0.38GB   ← 我们用这个
base   dim=768   层数=12  参数量≈90.2M  显存≈1.08GB
large  dim=1024  层数=16  参数量≈202.0M 显存≈2.42GB
```

---

## 步骤 ② 准备语料

### ②-1 下载维基语料

**文件**：`data/download_corpus.py`

**配置**（文件顶部）：

```python
NUM_ARTICLES = 10000      # 取多少篇（越多越好，也越慢）
OUTPUT = "data/processed/pretrain.jsonl"
```

**运行**：

```powershell
cd C:\Users\DELL\Desktop\LLM\FirstLLM
C:\Users\DELL\.workbuddy\binaries\python\envs\llm\Scripts\python.exe data\download_corpus.py
```

**耗时**：10000 篇约 10 分钟

**期望输出**：

```
完成！
  文章数:   10000 篇
  数据块数: 72986 条
  文本量:   35.1 MB（注：脚本里说的 MB 其实是「M 字符」）
```

**⚠️ 注意**：如果要更多数据，把 `NUM_ARTICLES` 改大（比如 50000）。
**数据量建议**：模型的 20 倍 token 数是理想值（Chinchilla 定律）。

### ②-2 验证数据格式

```powershell
C:\Users\DELL\.workbuddy\binaries\python\envs\llm\Scripts\python.exe -c "import json; f=open('data/processed/pretrain.jsonl',encoding='utf-8'); print(json.loads(f.readline()))"
```

**期望**：看到 `{'text': '维基百科的正文内容...'}`

**字段名必须是 `text`** —— 因为 `PretrainDataset` 读的是这个键。

---

## 步骤 ③ 训练分词器

**目的**：训练一个 BPE 分词器，把文本翻译成数字。

**文件**：`data/train_tokenizer.py`

**配置**：

```python
VOCAB_SIZE = 16000       # 词表大小，中文建议 16000 以上
```

**运行**：

```powershell
C:\Users\DELL\.workbuddy\binaries\python\envs\llm\Scripts\python.exe data\train_tokenizer.py
```

**耗时**：35 MB 语料约 5 分钟

**期望输出**：

```
完成！分词器在 tokenizer/tokenizer.json
```

### ⚠️ 这一节有个大坑：切分结果看起来像乱码

**你会看到这样的输出，别慌**：

```
切分：['çĶŁçī©', 'ä¿¡æ¯', 'åŃ¦', 'æĺ¯', 'çłĶç©¶', ...]
还原：生物信息学是研究生物数据的交叉学科
```

**`çĶŁçī©` 不是乱码，是 ByteLevel 编码的正常表现形式。**

**验证方法**：只要 `decode(encode(text)) == text`（还原正确），就没问题。

**实际切分粒度是合理的**：`生物 | 信息 | 学 | 是 | 研究 | 生物 | 数据 | 的 | 交叉 | 学科`

### 验证分词器

```powershell
C:\Users\DELL\.workbuddy\binaries\python\envs\llm\Scripts\python.exe -c "
from tokenizers import Tokenizer
tok = Tokenizer.from_file('tokenizer/tokenizer.json')
print('词表大小:', tok.get_vocab_size())
print('压缩比测试:', len('生物信息学是研究生物数据的交叉学科'), '字 ->', len(tok.encode('生物信息学是研究生物数据的交叉学科').ids), 'token')
"
```

**期望**：

```
词表大小: 16000
压缩比测试: 18 字 -> 10 token
```

---

## 步骤 ④ 预训练

**目的**：让模型学会「说中文」（预测下一个词）。

### ④-0 先做过拟合测试（强烈建议）

**为什么**：先用 30 句话验证整条链路通不通，1 分钟就能跑完。
**如果预处理、模型、loss 计算有 bug，这一步会立刻暴露。**

```powershell
C:\Users\DELL\.workbuddy\binaries\python\envs\llm\Scripts\python.exe train_overfit_test.py
```

**期望**：loss 从 9.68 快速降到接近 0，模型能原样复现那 30 句。

### ④-1 配置检查

打开 `config/llm_config.py`，确认：

```python
vocab_size: int = 16000     # 必须跟分词器一致！
max_seq_len: int = 512
save_interval: int = 200    # 每多少步存一次（防止中途丢失）
num_workers: int = 4
epochs: int = 1
```

### ④-2 启动训练

```powershell
cd C:\Users\DELL\Desktop\LLM\FirstLLM
C:\Users\DELL\.workbuddy\binaries\python\envs\llm\Scripts\python.exe train_pretrain.py
```

**耗时**：2400 万 token 约 25~35 分钟

**期望输出**：

```
用设备：cuda
显卡：NVIDIA GeForce RTX 3050 Laptop GPU
参数量：31.79 M
检测到已有模型，加载后继续训练：...   ← 第一次跑不会显示这行
数据集：72,986 条

每个 epoch：9,124 个 batch → 570 步
总步数：570     预热步数：17
等效 batch：8 × 16 = 128
初始 loss 预期：ln(16000) ≈ 9.68
----------------------------------------------------------
step   20/570   loss=8.9xxx   ppl=7xxx   lr=...
...
完成！模型已保存：ckpt/pretrain_final.pth
```

**关键观察点**：

| 数值 | 说明 |
|---|---|
| 初始 loss ≈ **9.68** | `ln(16000)`，**不对就是代码有问题** |
| loss 稳步下降 | 正常 |
| 最终 loss **4.5 左右** | 我们的实际结果 |

### ④-3 看训练进度（另开一个窗口）

```powershell
C:\Users\DELL\.workbuddy\binaries\python\envs\llm\Scripts\python.exe tools\watch_training.py
```

---

## 步骤 ⑤ SFT（监督微调）

**目的**：教模型「看到问题要回答」，而不是继续续写。

### ⑤-1 下载指令数据

```powershell
C:\Users\DELL\.workbuddy\binaries\python\envs\llm\Scripts\python.exe data\download_sft.py
```

**期望**：

```
完成！
  有效条数: 48,607
  文件大小: 36.0 MB
```

### ⑤-2 理解 SFT 的特殊之处

**SFT 跟预训练有三个不同**：

| | 预训练 | **SFT** |
|---|---|---|
| 数据 | 连续文本 | **问答对** |
| loss 范围 | 全部位置 | **只在「回答」处** |
| 学习率 | 3e-4 | **2e-5（小 15 倍）** |

**⚠️ 学习率为什么必须小**：模型已经"会说话"了，动作要轻。
**用大学习率会发生「灾难性遗忘」** —— 把预训练学的语言能力冲掉。

**`loss_mask` 是 SFT 的灵魂**：

```
<|im_start|>user            ← mask=0（不学）
保持健康的三个提示。<|im_end|>  ← mask=0（不学）
<|im_start|>assistant       ← mask=0（不学）
\n以下是保持健康的三个提示:…    ← mask=1（✅ 学这里）
```

### ⑤-3 启动训练

```powershell
C:\Users\DELL\.workbuddy\binaries\python\envs\llm\Scripts\python.exe train_sft.py --ckpt ckpt/pretrain_final.pth --epochs 1
```

**耗时**：约 1.5~2 小时

**期望输出**：

```
检测到 SFT 断点，继续训练：...    ← 第二次跑会显示
从预训练权重开始：ckpt/pretrain_final.pth
数据集：48,607 条
总步数：759    学习率：2e-05
----------------------------------------------------------
Epoch 1: 1%| | 35/3038 [01:15<1:11:41, 1.43s/it, step=5, loss=4.9316, ppl=138.6, lr=3.64e-06]
...
完成！模型已存到 ckpt/sft_final.pth
```

**关键观察点**：

| 数值 | 说明 |
|---|---|
| 起始 loss ≈ **4.7** | 跟预训练结束时接近 → **说明权重加载成功** |
| 如果起始 loss 是 9.x | ❌ 权重没加载上，检查 `--ckpt` 路径 |
| 最终 loss ≈ **3.6** | 我们的实际结果 |

**断点续训**：中途断电/中断，**再跑同一条命令**就会自动从断点继续。

---

## 步骤 ⑥ DPO（偏好对齐，可选）

**目的**：让模型学会「什么样的回答更好」。

**⚠️ 先说结论**：我们这次做**没做好**（模型反而学歪了）。
但流程走通了，值得记录。**详见第五章的坑**。

### ⑥-1 造偏好数据

```powershell
C:\Users\DELL\.workbuddy\binaries\python\envs\llm\Scripts\python.exe data\build_dpo_data.py --num 500
```

**原理**：
- `chosen` = alpaca-zh 里**人类写的**答案
- `rejected` = **让模型自己回答**（质量差）

**耗时**：约 2.4 秒/条，500 条约 20 分钟

### ⑥-2 启动训练

```powershell
C:\Users\DELL\.workbuddy\binaries\python\envs\llm\Scripts\python.exe train_dpo.py
```

**期望输出**：

```
DPO 偏好对齐
beta: 0.1    学习率: 5e-07
加载模型...
参数量: 31.8M × 2 个模型         ← 注意：两个模型！
偏好对: 500 条
总步数: 250
----------------------------------------------------------
step    5/250   loss=0.6931   偏好准确率=0.50
...
```

**关键观察点**：

| 数值 | 说明 |
|---|---|
| 初始 loss ≈ **0.693** | `ln(2)`，**这是理论值，不对就是实现有问题** |
| 偏好准确率从 0.5 起 | 0.5 = 完全分不清好坏 |

**为什么初始 loss 是 ln(2)**：训练开始时 policy 和 reference 是**同一份权重**，
偏好差为 0，`loss = -logsigmoid(0) = -log(0.5) = 0.693`。

**⚠️ 建议**：这一步**可以跳过**。我们的实验证明，数据量不足时 DPO 会让模型变差。

---

## 步骤 ⑦ 推理对话

### ⑦-1 跟 SFT 模型对话（推荐）

```powershell
cd C:\Users\DELL\Desktop\LLM\FirstLLM
C:\Users\DELL\.workbuddy\binaries\python\envs\llm\Scripts\python.exe tools\chat_sft.py
```

**会先跑 5 个内置问题，然后进入交互模式。**

**可用参数**：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--ckpt` | `ckpt/sft_final.pth` | 换模型（比如指向 dpo_final.pth）|
| `--temp` | 0.7 | 温度 |
| `--topk` | 10 | top-k |
| `--rep` | 1.15 | 重复惩罚 |
| `--len` | 256 | 最多生成多少 token |

### ⑦-2 跟预训练模型对话（续写模式）

```powershell
C:\Users\DELL\.workbuddy\binaries\python\envs\llm\Scripts\python.exe tools\chat.py
```

**注意**：预训练模型**只会续写，不会回答问题**。

### ⑦-3 ⚠️ 怎么"正确使用"模型

**这个模型是指令模型，不是聊天机器人。**

| ❌ 别这样问 | ✅ 要这样问 |
|---|---|
| "你好" | "什么是机器学习？" |
| "在吗" | "保持健康的三个提示。" |
| "你是谁" | "解释什么是光合作用" |

**原因**：训练数据里 99.99% 都是任务型指令，寒暄类只有 0.01%。
**它没学过怎么应对寒暄。**

---

# 第五章 踩坑记录

**这些都是我们真实踩过的坑，按时间顺序排列。**

## 坑 1：分词器切分结果看起来像乱码

**现象**：

```
切分：['çĶŁçī©', 'ä¿¡æ¯', 'åŃ¦', ...]
```

**真相**：**不是乱码**，是 ByteLevel 编码的正常表现形式。

**判断方法**：`tokenizer.decode(tokenizer.encode(text).ids) == text` 就对。

**原因**：ByteLevel 的词表里存的是**字节映射**，不是 Unicode 字符。

---

## 坑 2：ByteLevel 下 `token_to_id('生物')` 返回 None

**现象**：

```python
tok.token_to_id('生物')   →   None      ← 查不到
tok.encode('生物').ids    →   [1675]    ← 这样才对
```

**原因**：词表里存的不是"生物"这个字符串，而是字节映射后的形式。

**记住**：**查中文必须用 `encode()`，不能用 `token_to_id()`。**

---

## 坑 3：训练慢得离谱（1.2 it/s）

**现象**：预训练跑起来只有 1.2 it/s，一个 epoch 要 2 小时。

**两个原因**：

1. `config` 里写着 `dtype="bfloat16"`，但**代码里根本没用上 autocast**
2. `num_workers=2` 偏少，数据加载成瓶颈

**修复**：

```python
# train_pretrain.py：包上 autocast
with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
    logits, loss = model(X, Y, loss_mask)

# config：num_workers 2 → 4
```

**效果**：1.2 → 4.5 it/s，**快了近 4 倍**。

**⭐ 经验：训练慢先查两件事 —— ① 有没有开混合精度 ② num_workers 够不够。**

---

## 坑 4：训练日志看不到实时输出

**现象**：用 `| head` 之类的管道时，看不到实时输出。

**原因**：Windows 下 Python 输出到管道时是**全缓冲**的。

**解决**：

```powershell
# 加 -u（无缓冲）+ 重定向到文件
python -u train_pretrain.py > logs/train.log 2>&1
```

**查看日志**：

```powershell
# 注意 tr 用来处理 tqdm 的 \r
tr '\r' '\n' < logs/train.log | grep -a "loss" | tail
```

---

## 坑 5：`tokenizers` 不在 `datasets` 的依赖里

**现象**：装了 `datasets`，但 `import tokenizers` 报错。

**原因**：`tokenizers` 是独立包，不会作为 `datasets` 的依赖自动安装。

**解决**：

```powershell
pip install tokenizers -i https://pypi.tuna.tsinghua.edu.cn/simple
```

---

## 坑 6：SFT 日志看不到 loss

**现象**：跑起来只有进度条，没有 loss。

**原因**：`if step % 20 == 0` 才打印，而 **`step` 每 4 个 batch 才 +1**
→ **step 20 = 80 个 batch ≈ 2.6 分钟**。

**解决**：改成 `step % 5 == 0`（约 35 秒）。

**记住**：进度条上的两个数字含义不同：
- `35/3038` = **batch** 进度
- `step=5` = **优化步数**（每 4 个 batch 算 1 步）

---

## 坑 7：断电导致训练白跑

**现象**：宿舍 11:30 断电，训练跑到一半全丢了。

**解决：断点续训 + 原子写入**

```python
# 每 100 步存一次
tmp = "ckpt/sft_latest.tmp"
torch.save({"model": model.state_dict(), "step": step}, tmp)
os.replace(tmp, "ckpt/sft_latest.pth")   # 原子改名
```

**为什么要先写临时文件再改名**：

> 如果直接写目标文件，写到一半断电 → **文件损坏，断点也没了**。
> 先写临时文件、再原子改名，**旧文件始终完整**。

**这是服务器上存 checkpoint 的标准做法。**

---

## 坑 8：SFT 比预训练慢 7 倍

**现象**：预训练 0.22 秒/batch，SFT 要 1.5 秒/batch。

**排查**：数据加载实测很快（0.5 ms/条），**不是数据问题**。

**可能原因**：

| 因素 | 预训练 | SFT |
|---|---|---|
| batch_size | 8 | **16** |
| 序列长度分布 | 集中 | **跨度大（22~373）** → padding 浪费 |
| `clip_grad_norm_` 频率 | 每 16 batch | **每 4 batch** |

**优化方向**（未实施）：减小 batch_size、加大梯度累积。

---

## 坑 9：⚠️ DPO 让模型变差了（reward hacking）

**现象**：

```
DPO loss 从 0.693 降到 0.578（看起来在学）
但模型输出变差了：

问：三原色是什么？
答：四川美味,香蕉。          ← 完全跑偏
```

**根本原因**：小模型学到的**不是「内容更好」，而是「表面特征更好」**：

```
好答案的特征：更长、更正式、更结构化
坏答案的特征：更短、更乱

模型容量有限 → 学习的捷径是「回答要长要正式」
             而不是「回答要正确」
```

**这就是经典的 reward hacking（钻奖励的空子）。**

**⭐ 最重要的教训**：

> **"训练 loss 在降" ≠ "模型变好了"。**

**DPO 需要什么条件**：

| 条件 | 我们 | 需要 |
|---|---|---|
| 偏好数据 | 199 条 | **5000+ 条** |
| 模型规模 | 32M | **1B+** |
| 判断来源 | 自产自销 | **人类标注** |

**结论**：**用 `sft_final.pth`，别用 `dpo_final.pth`。**

---

# 第六章 参数速查表

## 6.1 模型结构参数（`config/llm_config.py`）

| 参数 | 当前值 | 含义 |
|---|---|---|
| `dim` | 512 | 模型宽度（每个 token 用多少数字表示）|
| `n_layers` | 8 | 叠几层 Decoder Layer |
| `n_heads` | 8 | 查询头（Q）数量 |
| `n_kv_heads` | 4 | 键值头（KV）数量 → **GQA，2 个 Q 头共用 1 套 KV** |
| `vocab_size` | 16000 | 词表大小（**必须跟分词器一致**）|
| `max_seq_len` | 512 | 最长处理多少 token |
| `dropout` | 0.0 | 丢弃率（小模型设 0）|
| `multiple_of` | 64 | FFN 宽度补齐到 64 的倍数（GPU 更快）|

**约束条件**：
- `dim` 必须能被 `n_heads` 整除
- `n_heads` 必须能被 `n_kv_heads` 整除
（文件里有自动检查，写错会立刻报错）

## 6.2 训练参数

| 参数 | 预训练 | SFT | **DPO** |
|---|---|---|---|
| 学习率 | 3e-4 | 2e-5 | **5e-7** |
| batch_size | 8 | 16 | 2 |
| 梯度累积 | 16 | 4 | 无 |
| epochs | 1 | 1 | 1 |
| 数据量 | 2400 万 token | 4.8 万条 | 199 条 |
| 耗时 | 25 分钟 | 1.5 小时 | 几分钟 |
| **初始 loss** | **9.68 = ln(16000)** | 接近预训练末尾 | **0.693 = ln(2)** |

**注意**：`lr` 一级比一级小 —— 越到后面动作越轻。

## 6.3 三个 loss 的对比

| | 预训练 | SFT | **DPO** |
|---|---|---|---|
| **类型** | 交叉熵 | 交叉熵（带 mask）| **偏好损失** |
| **优化什么** | 预测下一个词 | 复现标准答案 | **拉大好坏的差距** |
| **数据** | 纯文本 | (问题, 答案) | **(问题, 好, 坏)** |
| **理论初始值** | ln(词表) | — | **ln(2)** |

**⚠️ 三个数字不能横向比较** —— 它们的"零点"不同。

## 6.4 生成参数

| 参数 | 含义 | 建议 |
|---|---|---|
| `temperature` | 随机性 | 0.1~0.4 保守 / 0.7~0.9 平衡 / 1.0+ 放飞 |
| `top_k` | 只在前 k 个候选里挑 | 中文小模型推荐 5~20 |
| `repetition_penalty` | 压低已出现的词 | **1.15**（实测最佳）|

**为什么需要 `repetition_penalty`**：小模型很容易陷入重复循环。
实测：`rep=1.0` 时"计算机"在 35 个 token 里出现 8 次；`rep=1.15` 降到 3 次。

## 6.5 PPL（困惑度）

```
PPL = e^loss
```

**含义**：模型平均在几个候选词之间犹豫。

| 阶段 | loss | PPL |
|---|---|---|
| 随机初始化 | 9.68 | **16000**（= 词表大小）|
| 预训练完 | 4.53 | 93 |
| **SFT 完** | **3.60** | **37** |

**⚠️ 不同分词器的 PPL 不可比。**

---

# 第七章 想升级怎么办

## 7.1 想换更大的模型

**改三个数字就行**（`config/llm_config.py`）：

```python
# 从 small 升到 base
dim: int = 768          # 512 → 768
n_layers: int = 12      # 8 → 12
n_heads: int = 12       # 8 → 12
n_kv_heads: int = 4     # 保持 4（GQA 3:1）
```

**⚠️ 必须从头训练** —— 参数量变了，旧权重形状对不上。

**显存估算**：

| 档位 | 参数量 | 静态显存 | 4GB 能跑吗 |
|---|---|---|---|
| small | 31.8M | 0.38 GB | ✅ 实测可以 |
| base | 90.2M | 1.08 GB | ⚠️ 有风险，要实测 |
| large | 202.0M | 2.42 GB | ❌ 大概不行 |

## 7.2 想加更多数据

**改一个数字**：

```python
# data/download_corpus.py
NUM_ARTICLES = 10000  →  50000
```

**数据量参考（Chinchilla 定律）**：

```
理想 token 数 = 参数量 × 20

31.8M 参数 → 需要 6.4 亿 token ≈ 3 GB 中文文本
```

**我们目前**：2400 万 token（**只到理想的 4%**）→ **这是效果差的最主要原因**。

## 7.3 什么改动需要重新训练

| 改动 | 要重训吗 | 原因 |
|---|---|---|
| **多喂数据** | ❌ **不用** | 结构没变，加载权重接着训（continue pre-training）|
| **多训几轮** | ❌ **不用** | 同上 |
| 加层数 / 加宽度 | ✅ **必须** | 权重形状变了 |
| 换词表（vocab_size）| ✅ **必须** | embedding 行数变了 |
| 改 max_seq_len | ⚠️ 看情况 | 权重可复用，但需长文本数据重训 |

## 7.4 继续提升效果的方向

| 方向 | 做法 | 预期收益 |
|---|---|---|
| **加预训练数据** | 用那 10 GB 语料 | ⭐⭐⭐ 最根本 |
| **换更大的模型** | 上 base 或 large | ⭐⭐ |
| **数据清洗** | 去重、质量过滤 | ⭐⭐ |
| **专业领域微调** | 用生信问答做 SFT | ⭐⭐ 最有个人特色 |
| 更多 DPO 数据 | 5000+ 条偏好对 | ⭐ 需要大模型才划算 |

## 7.5 还没做的工程环节

| 方向 | 具体内容 |
|---|---|
| **推理优化** | **KV Cache**（生成快 10 倍）、量化（INT8/INT4）|
| **评估** | 标准测试集（C-Eval / CMMLU）|
| **部署** | Gradio Web 界面、API 服务 |
| 训练工程 | Flash Attention、梯度检查点、分布式 |

---

# 附录：完整命令清单

**按顺序执行，就是一次完整复现。**

```powershell
# ========== 0. 环境 ==========
cd C:\Users\DELL\Desktop\LLM\FirstLLM
$PY = "C:\Users\DELL\.workbuddy\binaries\python\envs\llm\Scripts\python.exe"

# ========== 1. 验证模型代码 ==========
& $PY -m pytest tests/ -v
& $PY config\llm_config.py

# ========== 2. 准备语料 ==========
& $PY data\download_corpus.py

# ========== 3. 训练分词器 ==========
& $PY data\train_tokenizer.py

# ========== 4. 预训练 ==========
& $PY train_overfit_test.py          # 先做链路验证（1 分钟）
& $PY train_pretrain.py              # 正式训练（25 分钟）

# ========== 5. SFT ==========
& $PY data\download_sft.py           # 下载指令数据
& $PY train_sft.py --ckpt ckpt/pretrain_final.pth --epochs 1    # 1.5 小时

# ========== 6. DPO（可选，建议跳过）==========
& $PY data\build_dpo_data.py --num 500
& $PY train_dpo.py

# ========== 7. 对话 ==========
& $PY tools\chat_sft.py              # 推荐
```

**总耗时**：约 2.5 小时（不含数据下载）

---

**文档结束。**

> 这份指南基于 2026-09-05 ~ 2026-09-18 的真实项目经历整理。
> 所有数字都是实测值，所有坑都是真踩过的。
