# FirstLLM —— 从零造一个会说话的小模型

目标：**跑通「准备数据 → 预训练 → SFT → 对话」完整链路**，得到一个自己训出来的中文小模型。

---

## 目录结构

```
FirstLLM/
├── config/
│   └── llm_config.py          全部超参数，改配置只动这个文件
├── model/
│   └── llama.py               模型本体（RMSNorm / RoPE / GQA / SwiGLU）
├── data/
│   ├── prepare_data.py        原始语料 → pretrain.jsonl
│   ├── train_tokenizer.py     训 BPE 分词器
│   ├── dataset.py             文本 → (X, Y)，预训练与 SFT 两套
│   ├── raw/                   下载的原始语料放这
│   └── processed/             处理好的 jsonl 放这
├── train_pretrain.py          预训练
├── train_sft.py               SFT 微调
├── generate.py                加载模型对话
├── ckpt/                      训练出的权重
├── logs/                      训练日志
└── requirements.txt
```

## 六个文件，一句话说清

| 文件 | 干什么 |
|---|---|
| `config/llm_config.py` | 存所有超参数，改模型大小只动这里 |
| `model/llama.py` | 模型结构，五个模块你已经全学过 |
| `data/prepare_data.py` | 把 txt 切成 512 字一块的 jsonl |
| `data/train_tokenizer.py` | 训一个 6400 词表的 BPE 分词器 |
| `data/dataset.py` | 把 token 错位一位，切出 X 和 Y |
| `train_pretrain.py` / `train_sft.py` | 训练循环，五步走 |
| `generate.py` | 加载权重，聊天 |

## 开工顺序（建议照这个来）

```bash
# 0. 装依赖
pip install tokenizers tqdm numpy -i https://pypi.tuna.tsinghua.edu.cn/simple

# 1. 先确认模型和参数量（不用数据，秒回）
python config/llm_config.py

# 2. 把语料丢进 data/raw/，然后处理
python data/prepare_data.py          # → data/processed/pretrain.jsonl

# 3. 训分词器
python data/train_tokenizer.py       # → tokenizer/tokenizer.json

# 4. 实现 model/llama.py 里的 TODO，然后试跑一次前向
#    （先别训练，确认模型能算、形状对、loss 能算出来）

# 5. 预训练
python train_pretrain.py             # → ckpt/pretrain_*.pth

# 6. SFT
python train_sft.py --ckpt ckpt/pretrain_final.pth

# 7. 聊天！
python generate.py --ckpt ckpt/sft_final.pth
```

## ⚠️ 怎么跑代码（重要，先看这个）

**别直接用 `python` 命令**——那会调到系统自带的 Python 3.14，里面没有 torch。

必须用装好 torch 的那个环境：

```powershell
cd C:\Users\DELL\Desktop\LLM\FirstLLM
C:\Users\DELL\.workbuddy\binaries\python\envs\llm\Scripts\python.exe tests\test_attention.py
```

### 更省事的办法：一键脚本

```powershell
cd C:\Users\DELL\Desktop\LLM\FirstLLM
.\run_test.bat              # 跑全部测试
.\run_test.bat attention    # 只跑某一个
```

可选名字：`rmsnorm` / `rope` / `gqa` / `attention`

### 想直接用 `python` 命令？先激活环境

```powershell
cd C:\Users\DELL\Desktop\LLM\FirstLLM
& "C:\Users\DELL\.workbuddy\binaries\python\envs\llm\Scripts\Activate.ps1"
python tests\test_attention.py
```

激活成功后命令行前面会出现 `(llm)` 字样。之后这个窗口里 `python` 就指向正确的环境了。

> 如果提示「禁止运行脚本」，先执行一次：
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

## 推荐配置（你的 RTX 3050 4GB）

| 档位 | dim | 层数 | 参数量 | 静态显存 | 用途 |
|---|---|---|---|---|---|
| tiny | 256 | 4 | ~8M | 0.1 GB | 几分钟跑通，验证流程 |
| **small** | **512** | **8** | **~27M** | **0.3 GB** | **推荐起步** |
| base | 768 | 12 | ~83M | 1.0 GB | 能看出效果 |
| large | 1024 | 16 | ~160M | 2.0 GB | 4GB 极限 |

改档位：`ModelConfig(**SCALE_PRESETS["small"])` 或直接改 `llm_config.py` 里的默认值。

配套训练参数：`batch_size=8`、`accumulation_steps=16`（等效 batch 128）、`dtype=bfloat16`。

## 关键概念速查

| 概念 | 一句话 |
|---|---|
| **X 和 Y 怎么来** | `X = tokens[:-1]`，`Y = tokens[1:]`，错位一位 |
| **预训练在学什么** | 给前面的字，预测下一个字 |
| **SFT 在学什么** | 给问题，输出答案（只在答案处算 loss） |
| **loss 初始值** | 约 `ln(词表大小)`，6400 词表 ≈ 8.76 |
| **loss 降到多少算好** | 预训练 4.0 以下，SFT 2.5 以下 |
| **训练五步** | 前向 → 算 loss → 反向 → 更新 → **清零梯度** |

## 常见坑

| 症状 | 原因 |
|---|---|
| `CUDA out of memory` | batch_size 调小，或降档位 |
| loss 变成 nan | 学习率太大，或梯度爆炸，调小 lr |
| loss 一直不降 | 学习率太小，或数据格式错了 |
| 生成一直重复 | temperature 太低，或 top_k 太小 |
| 词表大小报错 | `ModelConfig.vocab_size` 要跟分词器训的一致 |

## 语料从哪来

- **最省事**：手头任何中文 txt 丢进 `data/raw/`，100~300MB 就够
- **中文维基**：`datasets` 库加载 `wikimedia/wikipedia`（记得设 `HF_ENDPOINT=https://hf-mirror.com`）
- **别下全量**：seq-monkey 10GB+，你 C 盘只剩 37GB

---

*边写边学，遇到不懂的随时问。*
