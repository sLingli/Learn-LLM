r"""
构造 DPO 偏好数据
==================

DPO 需要的数据是「偏好对」：同一个问题，一个好答案 + 一个差答案。

我们怎么造？
    chosen   = sft.jsonl 里的标准答案（人类写的，质量高）
    rejected = 让当前的 SFT 模型自己回答（质量差）

这叫 on-policy 偏好数据 —— 用模型自己的「坏答案」当反面教材。

用法（在项目根目录）：
    C:\Users\DELL\.workbuddy\binaries\python\envs\llm\Scripts\python.exe data\build_dpo_data.py

    # 想多造点就改 --num（注意：每条要生成一次，很慢）
    ... data\build_dpo_data.py --num 200

输出：
    data/processed/dpo.jsonl
"""

import argparse
import json
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tokenizers import Tokenizer

from config.llm_config import ModelConfig
from model.llama import MiniLLaMA

SFT_DATA = "data/processed/sft.jsonl"
OUTPUT = "data/processed/dpo.jsonl"
CKPT = "ckpt/sft_final.pth"


def build_prompt(question: str) -> str:
    return (f"<|im_start|>user\n{question}<|im_end|>\n"
            f"<|im_start|>assistant\n")


def generate_answer(model, tokenizer, question, device, max_new=160):
    """让模型自己回答（这就是 rejected 的来源）"""
    prompt = build_prompt(question)
    ids = torch.tensor([tokenizer.encode(prompt).ids], device=device)

    with torch.no_grad():
        out = model.generate(
            ids,
            max_new_tokens=max_new,
            temperature=0.8,
            top_k=20,
            repetition_penalty=1.15,
        )

    text = tokenizer.decode(out[0].tolist(), skip_special_tokens=False)
    answer = text.split("<|im_start|>assistant")[-1].split("<|im_end|>")[0]
    return answer.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num", type=int, default=200, help="造多少条偏好对")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 58)
    print("  构造 DPO 偏好数据")
    print("=" * 58)

    # ---- 1. 加载模型 ----
    print("  加载 SFT 模型...")
    tokenizer = Tokenizer.from_file("tokenizer/tokenizer.json")
    cfg = ModelConfig()
    model = MiniLLaMA(cfg).to(device)
    model.load_state_dict(torch.load(CKPT, map_location=device))
    model.eval()

    # ---- 2. 读数据 + 随机抽样 ----
    with open(SFT_DATA, encoding="utf-8") as f:
        all_items = [json.loads(line) for line in f]

    sample = random.sample(all_items, min(args.num, len(all_items)))
    print(f"  从 {len(all_items):,} 条里抽了 {len(sample)} 条")
    print()
    print("  开始生成「差答案」（每条要几秒，耐心等）...")
    print()

    # ---- 3. 逐条生成 rejected ----
    count = 0
    t0 = time.time()

    with open(OUTPUT, "w", encoding="utf-8") as f:
        for i, item in enumerate(sample):
            convs = item["conversations"]
            question = convs[0]["content"]
            chosen = convs[1]["content"]

            # 让模型自己回答 → 这就是 rejected
            rejected = generate_answer(model, tokenizer, question, device)

            # 太短或空的丢掉（不是有意义的对比）
            if len(rejected) < 10 or rejected == chosen:
                continue

            record = {
                "prompt": question,
                "chosen": chosen,
                "rejected": rejected,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1

            if (i + 1) % 20 == 0:
                elapsed = time.time() - t0
                speed = (i + 1) / elapsed
                remain = (len(sample) - i - 1) / speed
                print(f"  {i+1:>4}/{len(sample)}   已生成 {count} 条   "
                      f"剩余约 {remain/60:.1f} 分钟")

            # 每 20 条打印一个样例，看得见效果
            if (i + 1) % 20 == 0:
                print()
                print(f"    [样例] 问：{question[:40]}")
                print(f"    ✅ 好答案：{chosen[:60]}")
                print(f"    ❌ 坏答案：{rejected[:60]}")
                print()

    size_mb = os.path.getsize(OUTPUT) / 1e6
    print("=" * 58)
    print("  完成！")
    print(f"  有效偏好对: {count} 条")
    print(f"  文件大小:   {size_mb:.1f} MB")
    print(f"  位置:       {OUTPUT}")
    print("=" * 58)


if __name__ == "__main__":
    main()
