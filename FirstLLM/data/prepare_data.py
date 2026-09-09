"""
第一步：把原始语料切成标准格式
==============================

模型不认识 txt、docx、pdf，它只认一种东西：
一行一条 JSON，每条里面有个 "text" 字段。

    {"text": "今天天气很好，我们出去玩吧。"}
    {"text": "生物信息学是交叉学科……"}

这个脚本干的事：
    原始语料（一大坨文本）→ 切成固定长度的小块 → 存成 .jsonl

为什么要切块？
    模型一次只能看 max_seq_len（512）个 token。
    一篇文章几万字，直接塞进去会爆显存，所以要切成一段一段的。

用法：
    python data/prepare_data.py
"""

import json
import os
from pathlib import Path

# ============================================================
# 配置区：改这里
# ============================================================
RAW_DIR = "data/raw"                      # 把下载的语料放这里
OUTPUT_FILE = "data/processed/pretrain.jsonl"
CHUNK_SIZE = 512                          # 每块多少字（跟 max_seq_len 对齐）
MIN_LENGTH = 20                           # 太短的块丢掉，没学习价值


def split_text(text: str, chunk_size: int = CHUNK_SIZE) -> list:
    """
    把长文本切成固定长度的块

    输入：一整篇文章
    输出：字符串列表，每个不超过 chunk_size

    实现提示：
        return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]
    """
    # TODO: 在这里实现
    raise NotImplementedError()


def read_raw_files(raw_dir: str):
    """
    读取目录下所有 .txt 文件，yield 出文本内容

    实现提示：
        用 Path(raw_dir).glob("*.txt") 遍历
        用 open(..., encoding="utf-8") 读取
    """
    # TODO: 在这里实现
    raise NotImplementedError()


def main():
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    total_chunks = 0

    with open(OUTPUT_FILE, "w", encoding="utf-8") as out:
        for text in read_raw_files(RAW_DIR):
            for chunk in split_text(text):
                if len(chunk) < MIN_LENGTH:
                    continue
                out.write(json.dumps({"text": chunk}, ensure_ascii=False) + "\n")
                total_chunks += 1

    print(f"完成！共生成 {total_chunks} 条，保存在 {OUTPUT_FILE}")


# ============================================================
# 语料从哪来？（三选一，推荐第一个）
# ============================================================
#
# 1. 【最省事】自己攒文本
#    把你手头任何中文文本（小说、新闻、百科、专业课讲义）
#    存成 txt 丢进 data/raw/ 就行。
#    目标：50~200 MB 足够跑出效果。
#
# 2. 【中文维基】用 datasets 库
#    pip install datasets
#    from datasets import load_dataset
#    ds = load_dataset("wikimedia/wikipedia", "20231101.zh", split="train")
#    国内记得设镜像：export HF_ENDPOINT=https://hf-mirror.com
#
# 3. 【教程指定】seq-monkey（10GB+，太大，不推荐全量下）
#    modelscope download --dataset ddzhu123/seq-monkey \
#        mobvoi_seq_monkey_general_open_corpus.jsonl.tar.bz2
#
# ⚠️ 别下全量数据集！你 C 盘只剩 37GB，100~300MB 语料就够看到效果了。
# ============================================================

if __name__ == "__main__":
    main()
