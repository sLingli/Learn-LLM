"""
FirstLLM 100M (Colab 满血一代对照组) SFT 监督微调脚本
======================================================

与原版 FirstLLM/train_sft.py 保持完全相同的算法与 loss_mask 逻辑，
补齐命令行 --batch-size / --accum-steps / --num-workers 松绑参数、
完整优化器断点保存以及 logs/train_sft.log + logs/sft_metrics.jsonl 双轨日志记录。
"""

import argparse
from datetime import datetime
import gc
import json
import math
import os
import sys
import time
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from config.llm_config import ModelConfig
from data.dataset import SFTDataset, collate_fn
from model.llama import MiniLLaMA


class Tee:
    """把输出同时写到屏幕和日志文件"""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)

    def flush(self):
        for s in self.streams:
            s.flush()


def fmt_duration(seconds: float) -> str:
    s = max(0, int(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h:02d}h{m:02d}m{sec:02d}s"


def atomic_save(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description="FirstLLM 100M SFT 监督微调")
    parser.add_argument("--ckpt", type=str, required=True, help="预训练底座权重路径")
    parser.add_argument("--data", type=str, default="data/processed/sft.jsonl")
    parser.add_argument("--out-dir", type=str, default="ckpt")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32, help="A100/L4 默认 32")
    parser.add_argument("--accum-steps", type=int, default=2, help="等效 batch = 32×2 = 64")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5, help="小步微调防灾难性遗忘")
    parser.add_argument("--max-steps", type=int, default=0, help=">0 时用于快速冒烟测试")
    parser.add_argument("--resume", type=str, default="ckpt/sft_latest.pth")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    cfg = ModelConfig()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    log_mode = "a" if not args.no_resume else "w"
    _log_file = open("logs/train_sft.log", log_mode, encoding="utf-8", buffering=1)
    _metrics_file = open("logs/sft_metrics.jsonl", log_mode, encoding="utf-8", buffering=1)
    sys.stdout = Tee(sys.stdout, _log_file)

    def log_metric(record: dict) -> None:
        record["ts"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        _metrics_file.write(json.dumps(record, ensure_ascii=False) + "\n")

    # 1. 造模型（100M）
    model = MiniLLaMA(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)

    # 1.5 加载权重（优先 SFT 断点 > 预训练底座，从 CPU 安全加载防显存泄漏）
    start_step = 0
    if (not args.no_resume) and os.path.exists(args.resume):
        print(f"检测到 SFT 断点，继续训练：{args.resume}")
        ckpt = torch.load(args.resume, map_location="cpu")
        if isinstance(ckpt, dict) and "model" in ckpt:
            model.load_state_dict(ckpt["model"], strict=False)
            if "optimizer" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer"])
            start_step = int(ckpt.get("step", 0))
            print(f"从第 {start_step} 步继续")
        else:
            model.load_state_dict(ckpt, strict=False)
        del ckpt
    else:
        print(f"从预训练权重开始：{args.ckpt}")
        ckpt = torch.load(args.ckpt, map_location="cpu")
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        model.load_state_dict(state, strict=False)
        del ckpt
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    # 2. 数据（SFTDataset 保持原版不动，自动遮蔽提问仅在回答处算 Loss）
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file("tokenizer/tokenizer.json")
    dataset = SFTDataset(args.data, tokenizer, cfg.max_seq_len)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=(device == "cuda"),
    )
    print(f"启动时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"数据集：{len(dataset):,} 条 | 参数量：{model.count_parameters()/1e6:.2f}M")

    total_steps = max(1, (len(dataloader) // args.accum_steps) * args.epochs)
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    warmup_steps = max(1, int(total_steps * 0.03))
    print(f"总步数：{total_steps:,}    学习率：{args.lr}    等效 batch：{args.batch_size * args.accum_steps}")

    model.train()
    step = start_step
    stop_early = False
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        pbar = tqdm(dataloader, desc=f"SFT Epoch {epoch}", file=sys.stderr)
        optimizer.zero_grad(set_to_none=True)
        micro = 0
        step_loss = 0.0
        step_ans_tokens = 0
        win_steps = 0
        win_loss = 0.0
        win_gnorm = 0.0
        win_tokens = 0
        t_win = time.perf_counter()

        for X, Y, loss_mask in pbar:
            ans_toks = int(loss_mask.sum().item())
            X = X.to(device, non_blocking=True)
            Y = Y.to(device, non_blocking=True)
            loss_mask = loss_mask.to(device, non_blocking=True)

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                _, loss = model(X, Y, loss_mask)

            step_loss += loss.item()
            step_ans_tokens += ans_toks
            (loss / args.accum_steps).backward()
            micro += 1

            if micro == args.accum_steps:
                gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
                if step < warmup_steps:
                    lr = args.lr * (step + 1) / warmup_steps
                else:
                    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
                    lr = args.lr * 0.1 + 0.45 * args.lr * (1.0 + math.cos(math.pi * progress))
                for g in optimizer.param_groups:
                    g["lr"] = lr

                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                step += 1
                win_steps += 1
                win_loss += step_loss / args.accum_steps
                win_gnorm += gnorm
                win_tokens += step_ans_tokens
                step_loss = 0.0
                step_ans_tokens = 0
                micro = 0

                if step % 20 == 0 or step == 1:
                    dt = max(1e-4, time.perf_counter() - t_win)
                    avg = win_loss / max(1, win_steps)
                    avg_gn = win_gnorm / max(1, win_steps)
                    ppl = math.exp(min(20.0, avg))
                    tps = win_tokens / dt
                    elapsed = time.perf_counter() - t_start
                    pbar.set_postfix({"step": step, "loss": f"{avg:.4f}", "lr": f"{lr:.2e}"})
                    print(
                        f"step {step:>4}/{total_steps} | loss={avg:.4f} ppl={ppl:>6.2f} | "
                        f"lr={lr:.2e} gnorm={avg_gn:.2f} | ans_tok/s={tps/1e3:.1f}k | {fmt_duration(elapsed)}",
                        flush=True,
                    )
                    log_metric({
                        "event": "sft",
                        "epoch": epoch,
                        "step": step,
                        "loss": round(avg, 5),
                        "ppl": round(ppl, 2),
                        "lr": lr,
                        "grad_norm": round(avg_gn, 4),
                        "ans_tok_per_s": round(tps, 1),
                        "elapsed_s": round(elapsed, 1),
                    })
                    if step % 20 == 0:
                        win_steps = 0
                        win_loss = 0.0
                        win_gnorm = 0.0
                        win_tokens = 0
                        t_win = time.perf_counter()

                if step % 200 == 0:
                    atomic_save(
                        {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step},
                        os.path.join(args.out_dir, "sft_latest.pth"),
                    )

                if args.max_steps > 0 and step >= args.max_steps:
                    stop_early = True
                    break
        if stop_early:
            break

    final_path = os.path.join(args.out_dir, "sft_final.pth")
    atomic_save(model.state_dict(), final_path)
    print(f"\nSFT 完成！总耗时：{fmt_duration(time.perf_counter() - t_start)} | 模型已保存：{final_path}")


if __name__ == "__main__":
    main()
