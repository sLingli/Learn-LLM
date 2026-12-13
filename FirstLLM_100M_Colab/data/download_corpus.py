r"""
下载并构建高纯度中文预训练语料（Chinchilla 1:20 = 20 亿 Tokens 配方）
=======================================================================

配方（默认 80% / 20% 混合）：
  - 80% opencsg/Fineweb-Edu-Chinese-V2.1 (data_dir="4_5")
        → 顶级 4~5 分中文科普/教育高分网页（原库 70GB / ~460 亿 tokens，直取最精华目录）
  - 20% wikimedia/wikipedia (20231101.zh)
        → 中文维基百科全量底料（若维基全部耗尽仍不足 20% 配额，自动由 Fineweb-Edu 补足）

设计亮点：
  1. 默认不写死国内镜像 —— 在 Colab 海外机房直连原生 Hugging Face 跑满速；
     如在国内本地调试，传 `--hf-mirror` 即可切换 https://hf-mirror.com
  2. 使用现有 tokenizer/tokenizer.json 精确统计真实 Token 数，严格凑够目标 Token 总量
  3. 先切出固定 2,000 条独立验证集（data/processed/val.jsonl），与训练集物理零重叠
  4. 交错写入（每 4 块 Edu 穿插 1 块 Wiki），天然混匀来源

用法示例（在 FirstLLM_100M_Colab 目录下）：
  # Colab 正式拉满 20 亿 Tokens（约需 15~30 分钟，产出约 7~8 GB jsonl）：
  python data/download_corpus.py --target-tokens 2000000000

  # 快速冒烟测试（只拉 50 万 Tokens，几秒完成）：
  python data/download_corpus.py --target-tokens 500000 --val-chunks 100
"""

import argparse
import json
import os
import sys
import time


def parse_args():
    parser = argparse.ArgumentParser(description="流式拉取 80% Fineweb-Edu-Chinese(4_5) + 20% 中文维基混合语料")
    parser.add_argument("--target-tokens", type=int, default=2_000_000_000,
                        help="目标预训练总 Token 数（默认 20 亿 = 100M × 20）")
    parser.add_argument("--edu-ratio", type=float, default=0.80,
                        help="Fineweb-Edu-Chinese 占比（默认 0.80）")
    parser.add_argument("--chunk-chars", type=int, default=650,
                        help="每个文本块的目标字符数（配合 16000 中文词表，~650 字≈450~500 tokens，紧贴 max_seq_len=512）")
    parser.add_argument("--min-chars", type=int, default=80,
                        help="太短的残片丢弃阈值（字符数）")
    parser.add_argument("--val-chunks", type=int, default=2000,
                        help="独立切出的固定验证集条数（默认 2000 条）")
    parser.add_argument("--tokenizer", type=str, default="tokenizer/tokenizer.json",
                        help="用于精确统计 Token 数的分词器路径")
    parser.add_argument("--out-train", type=str, default="data/processed/pretrain.jsonl")
    parser.add_argument("--out-val", type=str, default="data/processed/val.jsonl")
    parser.add_argument("--hf-mirror", action="store_true",
                        help="国内网络可开启 https://hf-mirror.com 镜像（Colab 上请勿开启！）")
    return parser.parse_args()


def clean_and_split(text: str, chunk_chars: int, min_chars: int):
    """清理多余空白并切分成贴近 512 token 窗口的文本块"""
    text = text.replace("\r\n", "\n").strip()
    if len(text) < min_chars:
        return
    # 合并连续多个空行，保留段落换行提升真实语言结构
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    joined = "\n".join(lines)
    if len(joined) < min_chars:
        return
    for j in range(0, len(joined), chunk_chars):
        chunk = joined[j: j + chunk_chars].strip()
        if len(chunk) >= min_chars:
            yield chunk


def chunk_stream(dataset_iter, chunk_chars: int, min_chars: int):
    """将 HF 流式数据集转成连续的干净文本块生成器"""
    for item in dataset_iter:
        raw = item.get("text") or ""
        if not raw:
            continue
        for chunk in clean_and_split(raw, chunk_chars, min_chars):
            yield chunk


def main():
    args = parse_args()

    # 必须在 import datasets 之前决定是否启用镜像
    if args.hf_mirror:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

    from datasets import load_dataset
    from tokenizers import Tokenizer

    os.makedirs(os.path.dirname(args.out_train) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.out_val) or ".", exist_ok=True)

    tokenizer = Tokenizer.from_file(args.tokenizer)
    edu_target = int(args.target_tokens * args.edu_ratio)
    wiki_target = args.target_tokens - edu_target

    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co (原生直连)")
    print("=" * 64)
    print("  构建 100M 预训练混合语料（Chinchilla 1:20 配方）")
    print("=" * 64)
    print(f"  数据源节点  : {endpoint}")
    print(f"  目标总 Token: {args.target_tokens:,} ({args.target_tokens/1e9:.2f}B)")
    print(f"    ├─ Fineweb-Edu-Chinese (4_5) : {edu_target:,} ({args.edu_ratio*100:.0f}%)")
    print(f"    └─ 中文维基 (20231101.zh)    : {wiki_target:,} ({(1-args.edu_ratio)*100:.0f}%)")
    print(f"  独立验证集  : {args.val_chunks:,} 条 → {args.out_val}")
    print(f"  训练集输出  : {args.out_train}")
    print("-" * 64)

    # 1. 打开两个流式数据源（直取 4_5 最高分教育子目录！）
    ds_edu = load_dataset(
        "opencsg/Fineweb-Edu-Chinese-V2.1",
        data_dir="4_5",
        split="train",
        streaming=True,
    )
    ds_wiki = load_dataset(
        "wikimedia/wikipedia",
        "20231101.zh",
        split="train",
        streaming=True,
    )

    gen_edu = chunk_stream(ds_edu, args.chunk_chars, args.min_chars)
    gen_wiki = chunk_stream(ds_wiki, args.chunk_chars, args.min_chars)

    def next_chunk(gen):
        try:
            return next(gen)
        except StopIteration:
            return None

    # ---- 阶段 1：先物理隔离切出固定验证集（按 4:1 比例） ----
    val_written = 0
    val_tokens = 0
    wiki_exhausted = False
    edu_exhausted = False

    with open(args.out_val, "w", encoding="utf-8") as fv:
        cycle = 0
        while val_written < args.val_chunks:
            use_wiki = (cycle % 5 == 4) and not wiki_exhausted
            cycle += 1
            text = next_chunk(gen_wiki) if use_wiki else next_chunk(gen_edu)
            if text is None:
                if use_wiki:
                    wiki_exhausted = True
                    continue
                else:
                    edu_exhausted = True
                    break
            toks = min(512, len(tokenizer.encode(text).ids))
            if toks < 16:
                continue
            fv.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
            val_written += 1
            val_tokens += toks

    print(f"[验证集完成] 写入 {val_written:,} 条（{val_tokens:,} tokens）→ {args.out_val}")

    # ---- 阶段 2：按 4:1 交错流式写入训练集，直至凑满目标总 Token ----
    edu_tokens = 0
    wiki_tokens = 0
    train_chunks = 0
    t0 = time.time()
    next_report = max(100_000, min(20_000_000, args.target_tokens // 20))
    report_step = next_report

    # 用 batch 批量编码（Rust 多线程 tokenizer.encode_batch 速度提升 ~10 倍！）
    BATCH_ENC = 256
    pending_texts = []
    pending_sources = []

    with open(args.out_train, "w", encoding="utf-8") as ft:
        cycle = 0
        while (edu_tokens + wiki_tokens) < args.target_tokens:
            # 决定本条从哪个源抽：优先维持 4:1；若维基吃光或满额则全走 Edu
            want_wiki = (
                (not wiki_exhausted)
                and (wiki_tokens < wiki_target)
                and ((cycle % 5 == 4) or (edu_tokens >= edu_target) or edu_exhausted)
            )
            cycle += 1

            if want_wiki:
                text = next_chunk(gen_wiki)
                if text is None:
                    wiki_exhausted = True
                    print(f"\n[提示] 中文维基已全部读完（累计 {wiki_tokens/1e6:.1f}M tokens），"
                          f"剩余配额自动由 Fineweb-Edu-Chinese(4_5) 补齐！")
                    continue
                src = "wiki"
            else:
                text = next_chunk(gen_edu)
                if text is None:
                    edu_exhausted = True
                    if wiki_exhausted:
                        print("\n[警告] 两个数据源均已读尽，提前结束。")
                        break
                    continue
                src = "edu"

            pending_texts.append(text)
            pending_sources.append(src)

            if len(pending_texts) >= BATCH_ENC:
                encs = tokenizer.encode_batch(pending_texts)
                for txt, s, enc in zip(pending_texts, pending_sources, encs):
                    n_tok = min(512, len(enc.ids))
                    if n_tok < 16:
                        continue
                    ft.write(json.dumps({"text": txt}, ensure_ascii=False) + "\n")
                    train_chunks += 1
                    if s == "wiki":
                        wiki_tokens += n_tok
                    else:
                        edu_tokens += n_tok
                    if (edu_tokens + wiki_tokens) >= args.target_tokens:
                        break
                pending_texts.clear()
                pending_sources.clear()

                total_tok = edu_tokens + wiki_tokens
                if total_tok >= next_report:
                    elapsed = max(1e-3, time.time() - t0)
                    speed = total_tok / elapsed
                    eta_min = max(0.0, (args.target_tokens - total_tok) / speed / 60.0)
                    pct = total_tok / args.target_tokens * 100
                    print(
                        f"  [{pct:5.1f}%] {total_tok/1e6:>7.1f}M / {args.target_tokens/1e6:.0f}M tok | "
                        f"Edu {edu_tokens/1e6:>6.1f}M · Wiki {wiki_tokens/1e6:>5.1f}M | "
                        f"条数 {train_chunks:>9,} | {speed/1e3:>6.1f}k tok/s | ETA {eta_min:.1f}m",
                        flush=True,
                    )
                    next_report += report_step

        # 刷掉最后一批残留
        if pending_texts and (edu_tokens + wiki_tokens) < args.target_tokens:
            encs = tokenizer.encode_batch(pending_texts)
            for txt, s, enc in zip(pending_texts, pending_sources, encs):
                n_tok = min(512, len(enc.ids))
                if n_tok < 16:
                    continue
                ft.write(json.dumps({"text": txt}, ensure_ascii=False) + "\n")
                train_chunks += 1
                if s == "wiki":
                    wiki_tokens += n_tok
                else:
                    edu_tokens += n_tok
                if (edu_tokens + wiki_tokens) >= args.target_tokens:
                    break

    total_tok = edu_tokens + wiki_tokens
    size_gb = os.path.getsize(args.out_train) / (1024 ** 3)
    elapsed_min = (time.time() - t0) / 60.0

    print()
    print("=" * 64)
    print("  语料构建完成！")
    print(f"  训练集总 Token : {total_tok:,} ({total_tok/1e9:.3f}B)")
    print(f"    ├─ Fineweb-Edu (4_5) : {edu_tokens:,} ({edu_tokens/max(1,total_tok)*100:.1f}%)")
    print(f"    └─ 中文维基          : {wiki_tokens:,} ({wiki_tokens/max(1,total_tok)*100:.1f}%)")
    print(f"  训练集总条数   : {train_chunks:,} 条")
    print(f"  训练集文件大小 : {size_gb:.2f} GB ({args.out_train})")
    print(f"  验证集条数     : {val_written:,} 条 ({args.out_val})")
    print(f"  总耗时         : {elapsed_min:.1f} 分钟")
    print("=" * 64)


if __name__ == "__main__":
    main()
