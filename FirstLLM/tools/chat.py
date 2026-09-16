r"""
和你的模型对话（准确说是「续写」）
==================================

模型加载一次，然后你可以一直输入，不用反复重启 —— 像个聊天窗口。

用法（在项目根目录）：
    C:\Users\DELL\.workbuddy\binaries\python\envs\llm\Scripts\python.exe tools\chat.py

可选参数：
    --temp 0.5      温度：越小越保守（重复多），越大越放飞（可能乱）
    --topk 10       只在概率最高的 k 个词里挑
    --len 60        最多续写多少个 token

⚠️ 期待管理（重要）：
    这是【预训练】模型，只会「顺着往下写」，**不会回答问题**。
    所以别问它 "什么是生物信息学"，而要给它开头 "生物信息学是"。

    而且数据只有 35MB，写出来的句子会重复、跑题 —— 正常现象。
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tokenizers import Tokenizer

from config.llm_config import ModelConfig
from model.llama import MiniLLaMA

CKPT = "ckpt/pretrain_final.pth"
TOKENIZER = "tokenizer/tokenizer.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--temp", type=float, default=0.8, help="温度")
    parser.add_argument("--topk", type=int, default=10, help="top-k")
    parser.add_argument("--len", type=int, default=60, help="最多续写多少 token")
    parser.add_argument("--rep", type=float, default=1.15,
                        help="重复惩罚：1.0=不惩罚，1.1~1.3 常用，太大会不通顺")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("正在加载模型...")
    tokenizer = Tokenizer.from_file(TOKENIZER)
    cfg = ModelConfig()
    model = MiniLLaMA(cfg).to(device)
    model.load_state_dict(torch.load(CKPT, map_location=device))
    model.eval()

    print()
    print("=" * 58)
    print(f"  模型就绪（{model.count_parameters()/1e6:.1f}M 参数，{device}）")
    print(f"  温度={args.temp}  top_k={args.topk}  "
          f"重复惩罚={args.rep}  最多续写 {args.len} token")
    print("=" * 58)
    print()
    print("  给它一个开头，它往下写。输入 q 退出。")
    print()
    print("  试试这些开头：")
    print("    人工智能是")
    print("    在计算机科学中，")
    print("    生物信息学")
    print("    中国的首都是")
    print()

    while True:
        try:
            prompt = input("你 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见。")
            break

        if not prompt:
            continue
        if prompt.lower() in ("q", "quit", "exit"):
            print("再见。")
            break

        ids = torch.tensor([tokenizer.encode(prompt).ids], device=device)

        with torch.no_grad():
            out = model.generate(
                ids,
                max_new_tokens=args.len,
                temperature=args.temp,
                top_k=args.topk,
                repetition_penalty=args.rep,
            )

        text = tokenizer.decode(out[0].tolist())
        print(f"AI > {text}")
        print()


if __name__ == "__main__":
    main()
