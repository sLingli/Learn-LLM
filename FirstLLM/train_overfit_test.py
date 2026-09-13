r"""
过拟合测试 —— 3 分钟验证「模型真的会学」
========================================

这是训练前的标准体检。为什么要做？
    正式训练要几小时，如果代码有 bug，等几小时才发现就亏大了。
    所以先用 30 句话训 300 步 —— 几分钟出结果。

    如果模型能把这 30 句一字不差背下来（loss → 0.0x），
    说明整条链路是通的：
        数据 → 模型 → loss → 反向传播 → 参数更新 → 生成

    背不下来，说明某处有 bug，这时候换大数据集也是白训。

怎么跑（在项目根目录）：
    C:\Users\DELL\.workbuddy\binaries\python\envs\llm\Scripts\python.exe train_overfit_test.py

想玩的话，改下面这两个数字看效果：
    LR    = 1e-3   → 改成 1.0 试试，看 loss 怎么炸成 nan
    STEPS = 300    → 改成 30 试试，看背不下来是什么样
"""

import math
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config.llm_config import ModelConfig
from model.llama import MiniLLaMA


# ============================================================
# 训练素材：30 句短中文，一共才 300 多字
# 故意选了跟项目和专业相关的内容
# ============================================================
TEXTS = [
    "今天天气很好。",
    "我喜欢学习编程。",
    "人工智能正在改变世界。",
    "生物信息学是交叉学科。",
    "基因是遗传物质。",
    "蛋白质由氨基酸组成。",
    "基因编辑技术发展很快。",
    "我在学习 Python。",
    "大语言模型可以写文章。",
    "机器学习需要大量数据。",
    "这个模型是我自己训练的。",
    "训练模型需要耐心。",
    "损失函数越小越好。",
    "梯度下降是优化方法。",
    "神经网络有很多层。",
    "注意力机制很重要。",
    "Transformer 是基础架构。",
    "我每天都会写代码。",
    "学习需要坚持。",
    "不要害怕犯错。",
    "错误是最好的老师。",
    "多动手才能学会。",
    "看代码不如写代码。",
    "读源码能学到很多。",
    "温度参数控制随机性。",
    "采样让输出更多样。",
    "预训练需要很多算力。",
    "微调可以让模型听话。",
    "数据质量决定效果。",
    "慢慢来比较快。",
]

# ============================================================
# 可调参数 —— 改这里做实验
# ============================================================
STEPS = 300          # 训练步数
LR = 1e-3            # 学习率
BATCH_SIZE = 16
MAX_LEN = 32
LOG_EVERY = 25       # 每多少步打印一次


class CharTokenizer:
    """
    最简单的分词器：一个字符 = 一个 token。

    正式项目里用 BPE（把常见词组当整体），但这里为了省事——
    反正就 30 句话，字符级完全够用，而且不用额外训练。
    """

    def __init__(self, texts):
        chars = sorted(set("".join(texts)))
        self.itos = ["<pad>"] + chars
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    def encode(self, text):
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids if 0 < i < len(self.itos))

    def __len__(self):
        return len(self.itos)


def build_dataset(tokenizer, texts, max_len):
    """把 30 句话编码成 (X, Y, loss_mask) 三件套"""
    X, Y, M = [], [], []
    for t in texts:
        ids = tokenizer.encode(t)[:max_len]
        n = len(ids)
        pad = max_len - n
        ids = ids + [0] * pad                       # 0 是 <pad>
        mask = [1] * n + [0] * pad                  # pad 位置不算 loss

        x = torch.tensor(ids[:-1], dtype=torch.long)
        y = torch.tensor(ids[1:], dtype=torch.long)
        m = torch.tensor(mask[1:], dtype=torch.float)
        X.append(x)
        Y.append(y)
        M.append(m)

    return torch.stack(X), torch.stack(Y), torch.stack(M)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- 准备数据 ----
    tok = CharTokenizer(TEXTS)
    X, Y, M = build_dataset(tok, TEXTS, MAX_LEN)
    total_chars = sum(len(t) for t in TEXTS)

    print("=" * 60)
    print("  过拟合测试")
    print("=" * 60)
    print(f"  设备:      {device}")
    if device == "cuda":
        print(f"  显卡:      {torch.cuda.get_device_name(0)}")
    print(f"  语料:      {len(TEXTS)} 句，共 {total_chars} 个字")
    print(f"  词表大小:  {len(tok)}（字符级）")
    print(f"  理论初始 loss: ln({len(tok)}) = {math.log(len(tok)):.4f}")

    # ---- 建模型（刻意用很小配置，几分钟就能过拟合）----
    cfg = ModelConfig(
        dim=128, n_layers=4, n_heads=4, n_kv_heads=2,
        vocab_size=len(tok), max_seq_len=MAX_LEN,
    )
    model = MiniLLaMA(cfg).to(device)
    print(f"  模型参数量: {model.count_parameters():,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)

    # ---- 开始训练 ----
    print()
    print("-" * 60)
    print("  开始训练")
    print("-" * 60)

    model.train()
    losses = []

    for step in range(STEPS):
        # 随机抽一批
        idx = torch.randint(0, len(TEXTS), (BATCH_SIZE,))
        xb = X[idx].to(device)
        yb = Y[idx].to(device)
        mb = M[idx].to(device)

        # 训练循环五步
        logits, loss = model(xb, yb, mb)        # 1. 前向 + 2. 算 loss
        optimizer.zero_grad()                    # 5. 清零（放前面更安全）
        loss.backward()                          # 3. 反向
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()                         # 4. 更新

        losses.append(loss.item())

        if (step + 1) % LOG_EVERY == 0 or step == 0:
            print(f"  step {step+1:>4}/{STEPS}   loss = {loss.item():.4f}")

    # ---- 看效果 ----
    print()
    print("=" * 60)
    print("  训练完成，看看背下来没有")
    print("=" * 60)
    print(f"  初始 loss: {losses[0]:.4f}")
    print(f"  最终 loss: {losses[-1]:.4f}")
    print()

    model.eval()
    print("-" * 60)
    print("  随机抽 8 句，只给前 4 个字，让它往下接")
    print("-" * 60)

    torch.manual_seed(0)
    picks = torch.randperm(len(TEXTS))[:8].tolist()

    correct = 0
    for i in picks:
        original = TEXTS[i]
        prompt = original[:4]
        ids = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=device)

        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=len(original) + 2,
                                 temperature=0.1, top_k=1)

        generated = tok.decode(out[0].tolist())
        ok = generated.startswith(original)
        correct += int(ok)

        mark = "✓" if ok else "✗"
        print(f"  {mark} 原文: {original}")
        print(f"    生成: {generated}")
        print()

    print("=" * 60)
    print(f"  背诵正确率: {correct}/{len(picks)}")
    if correct >= len(picks) - 1:
        print("  模型把训练集背下来了 —— 训练链路完全正常！")
    else:
        print("  没背全。检查一下学习率或步数是不是太小。")
    print("=" * 60)


if __name__ == "__main__":
    main()
