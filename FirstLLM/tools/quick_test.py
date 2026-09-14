r"""
快速测试：你的第一个模型会说什么？
==================================

加载刚训练好的预训练模型，给它几个开头，看它往下接什么。

用法（在项目根目录）：
    C:\Users\DELL\.workbuddy\binaries\python\envs\llm\Scripts\python.exe tools\quick_test.py

⚠️ 期待管理：
    这是【预训练】模型，不是聊天机器人。它只会「顺着往下写」，
    不会「回答问题」。所以别问它 "中国的首都是哪里"，
    而要给它一个开头，比如 "中国的首都是"。

    而且我们数据量小（35MB），它写的句子不会很通顺，
    会出现重复、逻辑跳跃 —— 这是正常的，别失望。
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tokenizers import Tokenizer

from config.llm_config import ModelConfig
from model.llama import MiniLLaMA

CKPT = "ckpt/pretrain_final.pth"
TOKENIZER = "tokenizer/tokenizer.json"

# 试试这些开头（都是"续写"式的，不是"问答"式的）
PROMPTS = [
    "人工智能是",
    "生物信息学是",
    "中国的首都是",
    "计算机科学",
    "在生物学中，",
]


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 60)
    print("  加载模型")
    print("=" * 60)

    tokenizer = Tokenizer.from_file(TOKENIZER)
    cfg = ModelConfig()
    model = MiniLLaMA(cfg).to(device)
    model.load_state_dict(torch.load(CKPT, map_location=device))
    model.eval()

    print(f"  参数量: {model.count_parameters()/1e6:.2f} M")
    print(f"  设备:   {device}")
    print(f"  词表:   {cfg.vocab_size}")

    print()
    print("=" * 60)
    print("  生成测试")
    print("=" * 60)
    print()
    print(f"  {'提示词':<12} {'模型续写的内容'}")
    print("  " + "-" * 56)

    for prompt in PROMPTS:
        ids = torch.tensor([tokenizer.encode(prompt).ids], device=device)

        with torch.no_grad():
            out = model.generate(
                ids,
                max_new_tokens=40,
                temperature=0.8,
                top_k=10,
            )

        text = tokenizer.decode(out[0].tolist())
        # 把提示词和生成部分分开显示，看得清楚点
        print(f"  {prompt}")
        print(f"  {'':<12}→ {text[len(prompt):]}")
        print()

    print("=" * 60)
    print("  说明")
    print("=" * 60)
    print("""
  1. 这是预训练模型，只会「续写」，不会「问答」
  2. 数据只有 35MB，所以句子可能不通顺、重复、跑题
  3. 想让它更聪明：
       - 加大数据量（download_corpus.py 里 NUM_ARTICLES 改大）
       - 训练更多轮（config 里 epochs 改大）
       - 做 SFT 微调（train_sft.py，让它学会回答）
""")


if __name__ == "__main__":
    main()
