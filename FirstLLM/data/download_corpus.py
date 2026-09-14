r"""
下载中文语料（中文维基百科）
============================

两个"不用"：
  1. 不用翻墙 —— 走 hf-mirror.com 国内镜像
  2. 不用下全量 —— 流式读取，只取前 N 篇（维基全量 1.5GB+，我们只要一小口）

用法（在项目根目录）：
    C:\Users\DELL\.workbuddy\binaries\python\envs\llm\Scripts\python.exe data\download_corpus.py

输出：
    data/processed/pretrain.jsonl

想调数据量？改下面的 NUM_ARTICLES（实测基准：200 篇 ≈ 1.8 MB 文本）。
    5000  → 约 45 MB，几分钟跑完，适合先验证流程
    10000 → 约 90 MB，默认值
    20000 → 约 180 MB，效果更明显，但训练更久
"""

import json
import os
import sys

# ⚠️ 必须在 import datasets 之前设置镜像，否则不生效
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets import load_dataset

# ============================================================
# 配置
# ============================================================
NUM_ARTICLES = 10000      # 取多少篇文章
CHUNK_SIZE = 512          # 每块多少字（跟训练时的 max_seq_len 对齐）
MIN_CHUNK = 50            # 太短的块丢掉，没有学习价值
OUTPUT = "data/processed/pretrain.jsonl"


def main():
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)

    print("=" * 58)
    print("  下载中文维基语料")
    print("=" * 58)
    print(f"  镜像:     {os.environ['HF_ENDPOINT']}")
    print(f"  目标:     {NUM_ARTICLES} 篇文章")
    print(f"  输出:     {OUTPUT}")
    print()
    print("  首次运行需要下载，请耐心等一会儿...")
    print()

    try:
        ds = load_dataset(
            "wikimedia/wikipedia", "20231101.zh",
            split="train", streaming=True,
        )
    except Exception as e:
        print(f"\n[失败] 无法加载数据集：{e}")
        print("\n可能的原因：")
        print("  1. 网络问题 —— 试试浏览器能不能打开 https://hf-mirror.com")
        print("  2. datasets 库版本问题 —— 可以试试 pip install -U datasets")
        return

    total_chunks = 0
    total_chars = 0
    done = 0

    with open(OUTPUT, "w", encoding="utf-8") as f:
        for i, item in enumerate(ds):
            if i >= NUM_ARTICLES:
                break

            text = item.get("text", "").replace("\n", "").strip()
            if not text:
                continue

            # 按固定长度切块
            for j in range(0, len(text), CHUNK_SIZE):
                chunk = text[j:j + CHUNK_SIZE]
                if len(chunk) < MIN_CHUNK:
                    continue
                f.write(json.dumps({"text": chunk}, ensure_ascii=False) + "\n")
                total_chunks += 1
                total_chars += len(chunk)

            done = i + 1
            if done % 2000 == 0:
                print(f"  已处理 {done:>6} 篇    累计 {total_chars/1e6:>6.1f} MB 文本")

    size_mb = os.path.getsize(OUTPUT) / 1e6
    print()
    print("=" * 58)
    print("  完成！")
    print(f"  文章数:   {done} 篇")
    print(f"  数据块数: {total_chunks} 条")
    print(f"  文本量:   {total_chars/1e6:.1f} MB")
    print(f"  文件大小: {size_mb:.1f} MB")
    print(f"  位置:     {OUTPUT}")
    print("=" * 58)
    print()
    print("  下一步：训练分词器")
    print("    python data/train_tokenizer.py")


if __name__ == "__main__":
    main()
