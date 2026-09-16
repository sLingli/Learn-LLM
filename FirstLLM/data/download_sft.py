r"""
下载 SFT 指令数据集（中文 Alpaca）
==================================

SFT 需要的是「一问一答」的数据，跟预训练（连续文本）完全不同。

数据源：shibing624/alpaca-zh（约 5 万条中文指令）
  走 hf-mirror.com 国内镜像，不用翻墙。

用法（在项目根目录）：
    C:\Users\DELL\.workbuddy\binaries\python\envs\llm\Scripts\python.exe data\download_sft.py

输出：
    data/processed/sft.jsonl

输出格式（每行一条）：
    {"conversations": [
        {"role": "user", "content": "解释什么是机器学习"},
        {"role": "assistant", "content": "机器学习是…"}
    ]}
"""

import json
import os
import sys

# ⚠️ 必须在 import datasets 之前设镜像
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets import load_dataset

# ============================================================
# 配置
# ============================================================
DATASET = "shibing624/alpaca-zh"
OUTPUT = "data/processed/sft.jsonl"
MAX_ANSWER_LEN = 1024     # 回答太长的丢掉（训练时会被截断，没意义）


def main():
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)

    print("=" * 58)
    print("  下载 SFT 指令数据集")
    print("=" * 58)
    print(f"  数据集: {DATASET}")
    print(f"  镜像:   {os.environ['HF_ENDPOINT']}")
    print(f"  输出:   {OUTPUT}")
    print()
    print("  首次运行需要下载，请稍等...")
    print()

    try:
        ds = load_dataset(DATASET, split="train")
    except Exception as e:
        print(f"\n[失败] 无法加载数据集：{e}")
        print("\n可以试试改 DATASET 为：hfl/alpaca_zh_51k")
        return

    print(f"  原始条数: {len(ds):,}")
    print(f"  字段:     {ds.column_names}")
    print()

    count = 0
    skipped = 0

    with open(OUTPUT, "w", encoding="utf-8") as f:
        for item in ds:
            instruction = (item.get("instruction") or "").strip()
            extra_input = (item.get("input") or "").strip()
            output = (item.get("output") or "").strip()

            # 缺内容的跳过
            if not instruction or not output:
                skipped += 1
                continue

            # 回答太长的跳过（训练时会截断，学不到完整内容）
            if len(output) > MAX_ANSWER_LEN:
                skipped += 1
                continue

            # 有些样本有额外的输入上下文，拼到问题后面
            question = instruction if not extra_input else f"{instruction}\n{extra_input}"

            record = {
                "conversations": [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": output},
                ]
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1

    size_mb = os.path.getsize(OUTPUT) / 1e6
    print("=" * 58)
    print("  完成！")
    print(f"  有效条数: {count:,}")
    print(f"  跳过:     {skipped:,}（缺内容或回答过长）")
    print(f"  文件大小: {size_mb:.1f} MB")
    print(f"  位置:     {OUTPUT}")
    print("=" * 58)
    print()
    print("  下一步：训练 SFT")
    print("    python train_sft.py")


if __name__ == "__main__":
    main()
