r"""
下载 SFT 指令数据集（中文 Alpaca，约 5 万条问答）
=================================================

默认直连原生 Hugging Face（适合 Colab 海外机房满速下载）；
如在国内本地运行，加参数 `--hf-mirror` 即可切换 https://hf-mirror.com。

输出：
    data/processed/sft.jsonl
"""

import argparse
import json
import os
import sys


def parse_args():
    parser = argparse.ArgumentParser(description="下载中文 Alpaca SFT 问答数据集")
    parser.add_argument("--dataset", type=str, default="shibing624/alpaca-zh")
    parser.add_argument("--output", type=str, default="data/processed/sft.jsonl")
    parser.add_argument("--max-answer-len", type=int, default=1024)
    parser.add_argument("--hf-mirror", action="store_true",
                        help="国内网络开启 https://hf-mirror.com 镜像（Colab 上不要开）")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.hf_mirror:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from datasets import load_dataset

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co (原生直连)")

    print("=" * 58)
    print("  下载 SFT 指令数据集")
    print("=" * 58)
    print(f"  数据集: {args.dataset}")
    print(f"  节点  : {endpoint}")
    print(f"  输出  : {args.output}")
    print()

    try:
        ds = load_dataset(args.dataset, split="train")
    except Exception as e:
        print(f"\n[失败] 无法加载数据集：{e}")
        print("\n可以试试改 --dataset 为：hfl/alpaca_zh_51k")
        return

    count = 0
    skipped = 0
    with open(args.output, "w", encoding="utf-8") as f:
        for item in ds:
            instruction = (item.get("instruction") or "").strip()
            extra_input = (item.get("input") or "").strip()
            output = (item.get("output") or "").strip()

            if not instruction or not output or len(output) > args.max_answer_len:
                skipped += 1
                continue

            question = instruction if not extra_input else f"{instruction}\n{extra_input}"
            record = {
                "conversations": [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": output},
                ]
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1

    size_mb = os.path.getsize(args.output) / 1e6
    print(f"  完成！有效 {count:,} 条，跳过 {skipped:,} 条，文件 {size_mb:.1f} MB → {args.output}")


if __name__ == "__main__":
    main()
