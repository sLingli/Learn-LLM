"""
第五步：SFT 监督微调 —— 让模型学会"回答问题"
==============================================

预训练出来的模型只会干一件事：续写。
你问"中国的首都是哪里？"，它可能回你"美国的省会是哪里？"
—— 因为在它眼里，这只是"把句子续写得通顺"，不是在回答问题。

SFT 教它：看到提问的格式，就该输出答案。

做法跟预训练几乎一模一样，只有三点不同：

    1. 数据换成对话格式（user / assistant 成对）
    2. loss 只在「回答」部分算（用 loss_mask 遮住提问）
    3. 学习率要更小（预训练的 1/10 左右）
       —— 因为已经在改一个"懂语言"的模型了，动作要轻

用法：
    python train_sft.py --ckpt ckpt/pretrain_final.pth
"""

import argparse
import os
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from config.llm_config import ModelConfig, TrainConfig
from model.llama import MiniLLaMA
from data.dataset import SFTDataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True,
                        help="预训练模型的权重路径")
    parser.add_argument("--data", type=str, default="data/processed/sft.jsonl")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5,
                        help="注意比预训练小一个数量级")
    args = parser.parse_args()

    cfg = ModelConfig()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. 造模型并加载预训练权重
    model = MiniLLaMA(cfg).to(device)
    state = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(state, strict=False)
    print(f"已加载预训练权重：{args.ckpt}")

    # 2. 数据（SFTDataset 会自动把提问部分遮掉）
    # TODO: 加载 tokenizer 和 SFTDataset

    # 3. 优化器，学习率比预训练小
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)

    # 4. 训练循环（跟预训练那五步一样）
    # TODO: 照着 train_pretrain.py 写

    # 5. 保存
    save_path = "ckpt/sft_final.pth"
    torch.save(model.state_dict(), save_path)
    print(f"完成！模型已存到 {save_path}")


# ============================================================
# SFT 数据哪来？
# ============================================================
# 几个现成的中文指令数据集（挑几万条就够，别全下）：
#
#   • BelleGroup/train_3.5M_CN   350 万条中文对话（HuggingFace）
#   • yeungkp/CHINESE-MEDICAL    中文医疗问答
#   • shibing624/medical         同上
#
# 也可以自己造！把你关心领域的问答整理成 jsonl：
#   [{"role":"user","content":"PCR 的原理是什么？"},
#    {"role":"assistant","content":"PCR 即聚合酶链式反应……"}]
#
# 💡 你的优势在这：生信方向的数据别人没有。
#    攒几千条专业问答微调出来的模型，比通用小模型在这个领域强得多。
# ============================================================

if __name__ == "__main__":
    main()
