"""
FirstLLM 100M (Colab 满血一代对照组) 预训练脚本 —— 真断点续训 + 全维度工业级观测
================================================================================

定位说明：
  - model/llama.py 与 data/dataset.py 保持与初代 FirstLLM 100% 字节级一致（故意保留原始瓶颈供二代对比）
  - 仅在此处补齐长时云端训练与二代对比必选的观测与保命能力：
      1. 真断点续训（ckpt/pretrain_last.pt 原子写入：完整保存 model + optimizer + step + 样本位点 + 累计耗时）
      2. 固定验证集评估（data/processed/val.jsonl → 自动追踪 Val Loss 并保存 ckpt/pretrain_best.pth）
      3. 全维度工业级监控（同时输出易读 logs/train_pretrain.log + 机器可画图 logs/metrics.jsonl）：
         loss / ppl / val_loss / lr / grad_norm / clip% / tok/s / MFU% / data% / pad% / seen(B) / vram / elapsed

用法示例（在 FirstLLM_100M_Colab 目录下）：
  # A100 (40GB) 正式开训（或断网重连后直接再次运行同一条命令即可精准续训！）：
  python train_pretrain.py

  # L4 (24GB) 显存档位：
  python train_pretrain.py --batch-size 32 --accum-steps 8

  # 2 分钟摸底测速（不覆写正式断点）：
  python train_pretrain.py --max-steps 40 --no-resume --no-save
"""

import argparse
from dataclasses import asdict
from datetime import datetime
import gc
import json
import math
import os
import sys
import time

import torch
from torch.utils.data import DataLoader, Sampler
from tqdm import tqdm

from config.llm_config import ModelConfig, TrainConfig
from data.dataset import PretrainDataset, collate_fn
from model.llama import MiniLLaMA


class Tee:
    """把 print 同时写到屏幕和日志文件"""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)

    def flush(self):
        for s in self.streams:
            s.flush()


class ResumableRandomSampler(Sampler):
    """
    确定性可续读随机采样器（不改动 dataset.py 即可实现断网精准续跑）

    原理：
      用固定种子 (seed + epoch) 生成整个数据集的一次确定性随机排列 perm。
      续训时直接从 perm[start_index:] 切片继续迭代，做到：
        - 已读过的样本 1 条不重读（防过拟合）
        - 未读过的样本 1 条不遗漏
    """

    def __init__(self, data_len: int, seed: int, start_index: int = 0):
        self.data_len = data_len
        self.seed = seed
        self.start_index = min(max(0, start_index), data_len)

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed)
        perm = torch.randperm(self.data_len, generator=g).tolist()
        return iter(perm[self.start_index:])

    def __len__(self):
        return max(0, self.data_len - self.start_index)


def get_lr(step: int, total_steps: int, lr: float, warmup_steps: int) -> float:
    """标准线性 Warmup + 余弦退火（峰值 lr → 尾端 0.1 * lr）"""
    min_lr = lr * 0.1
    if warmup_steps > 0 and step < warmup_steps:
        return lr * (step + 1) / warmup_steps
    if step >= total_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def atomic_save(obj, path: str) -> None:
    """原子写入：先写 .tmp 再 os.replace，避免保存中途断网把旧断点写坏"""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def fmt_duration(seconds: float) -> str:
    """把秒格式化成 02h15m08s 方便直接对照 Colab 扣点账单"""
    s = max(0, int(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h:02d}h{m:02d}m{sec:02d}s"


def detect_gpu_peak_tflops(gpu_name: str) -> float:
    """常见 GPU 的 BF16/FP16 Dense Tensor Core 理论峰值算力（TFLOPs），用于估算 MFU"""
    name = (gpu_name or "").upper()
    if "H100" in name:
        return 989.0
    if "H200" in name:
        return 989.0
    if "B200" in name:
        return 2250.0
    if "A100" in name:
        return 312.0
    if "L40" in name:
        return 181.0
    if "L4" in name:
        return 121.0
    if "T4" in name:
        return 65.0
    if "4090" in name:
        return 330.0
    if "3090" in name:
        return 142.0
    if "3060 TI" in name:
        return 65.0
    if "3050" in name:
        return 25.0
    return 0.0


@torch.no_grad()
def evaluate(model, val_loader, device: str, max_batches: int) -> tuple[float, float]:
    """在固定验证集上测 Val Loss 与评估耗时（评估完自动切回 train 模式）"""
    t0 = time.perf_counter()
    model.eval()
    total_loss = 0.0
    n_batches = 0
    for i, (X, Y, loss_mask) in enumerate(val_loader):
        if i >= max_batches:
            break
        X = X.to(device, non_blocking=True)
        Y = Y.to(device, non_blocking=True)
        loss_mask = loss_mask.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            _, loss = model(X, Y, loss_mask)
        total_loss += loss.item()
        n_batches += 1
    model.train()
    return total_loss / max(1, n_batches), time.perf_counter() - t0


def parse_args():
    cfg = TrainConfig()
    parser = argparse.ArgumentParser(description="FirstLLM 100M 预训练（真断点续训 + 全维度观测版）")
    parser.add_argument("--data", type=str, default=cfg.data_path)
    parser.add_argument("--val-data", type=str, default=cfg.val_path)
    parser.add_argument("--out-dir", type=str, default=cfg.out_dir)
    parser.add_argument("--batch-size", type=int, default=cfg.batch_size)
    parser.add_argument("--accum-steps", type=int, default=cfg.accumulation_steps)
    parser.add_argument("--lr", type=float, default=cfg.learning_rate)
    parser.add_argument("--epochs", type=int, default=cfg.epochs)
    parser.add_argument("--num-workers", type=int, default=cfg.num_workers)
    parser.add_argument("--log-interval", type=int, default=cfg.log_interval)
    parser.add_argument("--eval-interval", type=int, default=cfg.eval_interval)
    parser.add_argument("--save-interval", type=int, default=cfg.save_interval)
    parser.add_argument("--max-steps", type=int, default=0,
                        help=">0 时只跑这么多优化步就停（用于 2 分钟吞吐测速或冒烟测试）")
    parser.add_argument("--no-resume", action="store_true", help="忽略已有断点，强制从零开始")
    parser.add_argument("--no-save", action="store_true", help="不写盘存断点（测速专用）")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = TrainConfig(
        data_path=args.data,
        val_path=args.val_data,
        out_dir=args.out_dir,
        batch_size=args.batch_size,
        accumulation_steps=args.accum_steps,
        learning_rate=args.lr,
        epochs=args.epochs,
        num_workers=args.num_workers,
        log_interval=args.log_interval,
        eval_interval=args.eval_interval,
        save_interval=args.save_interval,
        resume=(not args.no_resume),
    )
    model_cfg = ModelConfig()

    os.makedirs("logs", exist_ok=True)
    log_mode = "a" if cfg.resume else "w"
    _log_file = open("logs/train_pretrain.log", log_mode, encoding="utf-8", buffering=1)
    metrics_path = "logs/metrics.jsonl"
    _metrics_file = open(metrics_path, log_mode, encoding="utf-8", buffering=1)
    sys.stdout = Tee(sys.stdout, _log_file)

    def log_metric(record: dict) -> None:
        """实时追加一条结构化 JSON 指标到 logs/metrics.jsonl，方便后续直接画图对比"""
        record["ts"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        _metrics_file.write(json.dumps(record, ensure_ascii=False) + "\n")

    torch.manual_seed(cfg.seed)
    device = cfg.device if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    gpu_peak_tflops = detect_gpu_peak_tflops(gpu_name) if device == "cuda" else 0.0

    print("=" * 74)
    print(f"  FirstLLM 100M 预训练（Colab 原版对照组 + 真断点续训 + 全维度观测）")
    print("=" * 74)
    print(f"  启动时间  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  设备      : {device} ({gpu_name})")
    vram_total_gb = 0.0
    if device == "cuda":
        vram_total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"  总显存    : {vram_total_gb:.1f} GB   理论峰值算力(BF16): {gpu_peak_tflops:.0f} TFLOPs")

    # 1. 造模型（与一代 FirstLLM 完全相同的 MiniLLaMA）
    model = MiniLLaMA(model_cfg).to(device)
    n_params = model.count_parameters()
    print(f"  参数量    : {n_params/1e6:.2f} M  (Chinchilla 1:20 ≈ {n_params*20/1e9:.2f}B tokens)")
    print(f"  结构      : dim={model_cfg.dim}, layers={model_cfg.n_layers}, "
          f"heads={model_cfg.n_heads}/{model_cfg.n_kv_heads}, vocab={model_cfg.vocab_size}")

    # 2. 造优化器
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )

    # 3. 加载数据集与验证集
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file("tokenizer/tokenizer.json")
    dataset = PretrainDataset(cfg.data_path, tokenizer, cfg.max_seq_len)
    print(f"  训练集    : {len(dataset):,} 条 ({cfg.data_path})")

    val_loader = None
    if cfg.val_path and os.path.exists(cfg.val_path):
        val_dataset = PretrainDataset(cfg.val_path, tokenizer, cfg.max_seq_len)
        val_loader = DataLoader(
            val_dataset,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=min(2, cfg.num_workers),
            pin_memory=(device == "cuda"),
            collate_fn=collate_fn,
        )
        print(f"  验证集    : {len(val_dataset):,} 条 ({cfg.val_path})")
    else:
        print("  验证集    : 未提供（跳过 Val Loss 评估）")

    # 4. 计算总步数（按整个数据集全量算，保证续训前后学习率曲线 100% 连续）
    micro_batches_per_epoch = math.ceil(len(dataset) / cfg.batch_size)
    steps_per_epoch = max(1, micro_batches_per_epoch // cfg.accumulation_steps)
    total_steps = steps_per_epoch * cfg.epochs
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    warmup_steps = max(1, int(total_steps * cfg.warmup_ratio))

    # 5. 检查真断点续训（CPU 安全加载 + 及时释放防显存双份占用）
    last_ckpt_path = os.path.join(cfg.out_dir, "pretrain_last.pt")
    best_ckpt_path = os.path.join(cfg.out_dir, "pretrain_best.pth")
    final_ckpt_path = os.path.join(cfg.out_dir, "pretrain_final.pth")

    start_epoch = 1
    global_step = 0
    start_sample_idx = 0
    tokens_seen = 0
    best_val_loss = float("inf")
    prior_elapsed_s = 0.0

    if cfg.resume and os.path.exists(last_ckpt_path):
        print(f"  [续训] 检测到真断点，从 CPU 安全加载：{last_ckpt_path}")
        ckpt = torch.load(last_ckpt_path, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = int(ckpt.get("epoch", 1))
        global_step = int(ckpt.get("step", 0))
        start_sample_idx = int(ckpt.get("samples_consumed", 0))
        tokens_seen = int(ckpt.get("tokens_seen", 0))
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        prior_elapsed_s = float(ckpt.get("elapsed_seconds", 0.0))
        del ckpt
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        print(f"  [续训就绪] epoch={start_epoch}, step={global_step:,}/{total_steps:,}, "
              f"跳过已读样本={start_sample_idx:,}, 累计={tokens_seen/1e6:.2f}M tok, "
              f"已用时={fmt_duration(prior_elapsed_s)}, 历史最优 val={best_val_loss:.4f}")
    else:
        print("  [开局] 从随机初始化开始全新训练")

    print(f"  等效 batch: {cfg.batch_size} × {cfg.accumulation_steps} = {cfg.batch_size * cfg.accumulation_steps}")
    print(f"  总优化步数: {total_steps:,}（warmup {warmup_steps:,} 步）")
    print(f"  初始预期  : ln({model_cfg.vocab_size}) ≈ {math.log(model_cfg.vocab_size):.2f}")
    print(f"  结构化日志: {metrics_path}")
    print("-" * 74)

    log_metric({
        "event": "run_start",
        "gpu": gpu_name,
        "vram_total_gb": round(vram_total_gb, 2),
        "params": n_params,
        "batch_size": cfg.batch_size,
        "accum_steps": cfg.accumulation_steps,
        "total_steps": total_steps,
        "resume_step": global_step,
        "tokens_seen": tokens_seen,
        "model_cfg": asdict(model_cfg),
    })

    os.makedirs(cfg.out_dir, exist_ok=True)
    session_t0 = time.perf_counter()
    last_saved_step = -1

    def total_elapsed_s() -> float:
        return prior_elapsed_s + (time.perf_counter() - session_t0)

    def save_resume_checkpoint(cur_epoch: int, cur_samples: int, tag: str = "定时"):
        nonlocal last_saved_step
        if args.no_save:
            return
        t_sv = time.perf_counter()
        payload = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": cur_epoch,
            "step": global_step,
            "samples_consumed": cur_samples,
            "tokens_seen": tokens_seen,
            "best_val_loss": best_val_loss,
            "elapsed_seconds": total_elapsed_s(),
            "seed": cfg.seed,
            "model_cfg": asdict(model_cfg),
        }
        atomic_save(payload, last_ckpt_path)
        save_s = time.perf_counter() - t_sv
        last_saved_step = global_step
        print(f"\n  [{tag}断点已保存] {last_ckpt_path} "
              f"(step={global_step:,}, samples={cur_samples:,}, {tokens_seen/1e6:.2f}M tok, 存盘耗时 {save_s:.1f}s)",
              flush=True)
        log_metric({
            "event": "checkpoint",
            "tag": tag,
            "step": global_step,
            "samples_consumed": cur_samples,
            "tokens_seen": tokens_seen,
            "elapsed_s": round(total_elapsed_s(), 1),
            "save_s": round(save_s, 2),
        })

    # 开局验证一次（确认初始 Val Loss 接近 ln(16000) ≈ 9.68）
    if val_loader is not None and global_step == 0:
        init_val, val_s = evaluate(model, val_loader, device, cfg.eval_batches)
        init_ppl = math.exp(min(20.0, init_val))
        print(f"  [开局验证] step 0   val_loss={init_val:.4f}   val_ppl={init_ppl:.1f}   ({val_s:.1f}s)", flush=True)
        log_metric({
            "event": "eval",
            "step": 0,
            "tokens_seen": 0,
            "val_loss": round(init_val, 5),
            "val_ppl": round(init_ppl, 2),
            "val_s": round(val_s, 2),
            "elapsed_s": round(total_elapsed_s(), 1),
        })

    model.train()
    stop_early = False
    cur_epoch = start_epoch
    committed_samples = start_sample_idx

    try:
        for epoch in range(start_epoch, cfg.epochs + 1):
            cur_epoch = epoch
            epoch_start_idx = start_sample_idx if epoch == start_epoch else 0
            committed_samples = epoch_start_idx

            sampler = ResumableRandomSampler(
                len(dataset), seed=cfg.seed + epoch, start_index=epoch_start_idx
            )
            dataloader = DataLoader(
                dataset,
                batch_size=cfg.batch_size,
                sampler=sampler,
                num_workers=cfg.num_workers,
                pin_memory=(device == "cuda"),
                collate_fn=collate_fn,
            )

            pbar = tqdm(dataloader, desc=f"Epoch {epoch}", file=sys.stderr)
            optimizer.zero_grad(set_to_none=True)

            # 统计窗口累加器（每 log_interval 步清零一次）
            window_steps = 0
            window_loss = 0.0
            window_valid_tokens = 0
            window_total_slots = 0
            window_grad_norm_sum = 0.0
            window_grad_norm_max = 0.0
            window_clipped_count = 0
            window_data_time = 0.0

            step_loss_accum = 0.0
            step_valid_tokens = 0
            step_total_slots = 0
            step_samples_accum = 0
            micro_count = 0

            t_window = time.perf_counter()
            t_iter_start = time.perf_counter()

            for X, Y, loss_mask in pbar:
                window_data_time += time.perf_counter() - t_iter_start

                batch_n = X.size(0)
                total_slots = X.numel()
                valid_toks = int(loss_mask.sum().item())

                X = X.to(device, non_blocking=True)
                Y = Y.to(device, non_blocking=True)
                loss_mask = loss_mask.to(device, non_blocking=True)

                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                    _, loss = model(X, Y, loss_mask)

                step_loss_accum += loss.item()
                step_valid_tokens += valid_toks
                step_total_slots += total_slots
                step_samples_accum += batch_n
                micro_count += 1

                (loss / cfg.accumulation_steps).backward()

                if micro_count == cfg.accumulation_steps:
                    # clip_grad_norm_ 返回裁剪前的原始总 L2 范数（训练稳定性的“心电图”）
                    raw_grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip))
                    was_clipped = 1 if raw_grad_norm > cfg.grad_clip else 0

                    lr = get_lr(global_step, total_steps, cfg.learning_rate, warmup_steps)
                    for param_group in optimizer.param_groups:
                        param_group["lr"] = lr

                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                    global_step += 1
                    tokens_seen += step_valid_tokens
                    committed_samples += step_samples_accum

                    window_steps += 1
                    window_loss += step_loss_accum / cfg.accumulation_steps
                    window_valid_tokens += step_valid_tokens
                    window_total_slots += step_total_slots
                    window_grad_norm_sum += raw_grad_norm
                    window_grad_norm_max = max(window_grad_norm_max, raw_grad_norm)
                    window_clipped_count += was_clipped

                    step_loss_accum = 0.0
                    step_valid_tokens = 0
                    step_total_slots = 0
                    step_samples_accum = 0
                    micro_count = 0

                    if global_step % cfg.log_interval == 0 or global_step == 1:
                        dt = max(1e-4, time.perf_counter() - t_window)
                        tps = window_valid_tokens / dt
                        step_ms = (dt / max(1, window_steps)) * 1000.0
                        data_pct = min(100.0, window_data_time / dt * 100.0)
                        pad_pct = (1.0 - window_valid_tokens / max(1, window_total_slots)) * 100.0
                        avg_loss = window_loss / max(1, window_steps)
                        ppl = math.exp(min(20.0, avg_loss))
                        avg_gnorm = window_grad_norm_sum / max(1, window_steps)
                        clip_pct = window_clipped_count / max(1, window_steps) * 100.0
                        mfu_pct = (6.0 * n_params * tps / (gpu_peak_tflops * 1e12) * 100.0) if gpu_peak_tflops > 0 else 0.0
                        elapsed_now = total_elapsed_s()

                        vram_live_gb = 0.0
                        vram_peak_gb = 0.0
                        vram_str = ""
                        if device == "cuda":
                            vram_live_gb = torch.cuda.memory_allocated() / (1024 ** 3)
                            vram_peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                            vram_str = f"  vram={vram_live_gb:.1f}/{vram_peak_gb:.1f}G"

                        pbar.set_postfix({
                            "step": global_step,
                            "loss": f"{avg_loss:.4f}",
                            "tok/s": f"{tps/1e3:.1f}k",
                            "data%": f"{data_pct:.0f}%",
                        })
                        print(
                            f"step {global_step:>6}/{total_steps} | "
                            f"loss={avg_loss:.4f} ppl={ppl:>6.1f} | "
                            f"lr={lr:.2e} gnorm={avg_gnorm:.2f}(max {window_grad_norm_max:.2f}, clip {clip_pct:>3.0f}%) | "
                            f"{tps/1e3:>5.1f}k tok/s mfu={mfu_pct:>4.1f}% | "
                            f"data={data_pct:>4.1f}% pad={pad_pct:>4.1f}% {step_ms:>5.0f}ms/st | "
                            f"seen={tokens_seen/1e9:.3f}B{vram_str} | {fmt_duration(elapsed_now)}",
                            flush=True,
                        )
                        log_metric({
                            "event": "train",
                            "epoch": epoch,
                            "step": global_step,
                            "loss": round(avg_loss, 5),
                            "ppl": round(ppl, 2),
                            "lr": lr,
                            "grad_norm_avg": round(avg_gnorm, 4),
                            "grad_norm_max": round(window_grad_norm_max, 4),
                            "clip_pct": round(clip_pct, 1),
                            "tok_per_s": round(tps, 1),
                            "mfu_pct": round(mfu_pct, 2),
                            "data_wait_pct": round(data_pct, 2),
                            "pad_waste_pct": round(pad_pct, 2),
                            "step_ms": round(step_ms, 1),
                            "tokens_seen": tokens_seen,
                            "samples_consumed": committed_samples,
                            "vram_live_gb": round(vram_live_gb, 3),
                            "vram_peak_gb": round(vram_peak_gb, 3),
                            "elapsed_s": round(elapsed_now, 1),
                        })

                        if global_step % cfg.log_interval == 0:
                            window_steps = 0
                            window_loss = 0.0
                            window_valid_tokens = 0
                            window_total_slots = 0
                            window_grad_norm_sum = 0.0
                            window_grad_norm_max = 0.0
                            window_clipped_count = 0
                            window_data_time = 0.0
                            t_window = time.perf_counter()

                    did_pause_op = False
                    if val_loader is not None and global_step % cfg.eval_interval == 0:
                        val_loss, val_s = evaluate(model, val_loader, device, cfg.eval_batches)
                        val_ppl = math.exp(min(20.0, val_loss))
                        improved = val_loss < best_val_loss
                        flag = " ★ 新低!" if improved else ""
                        print(f"  [验证] step {global_step:>6}   val_loss={val_loss:.4f}   "
                              f"val_ppl={val_ppl:.2f}   ({val_s:.1f}s){flag}", flush=True)
                        log_metric({
                            "event": "eval",
                            "step": global_step,
                            "tokens_seen": tokens_seen,
                            "val_loss": round(val_loss, 5),
                            "val_ppl": round(val_ppl, 2),
                            "val_s": round(val_s, 2),
                            "is_best": improved,
                            "elapsed_s": round(total_elapsed_s(), 1),
                        })
                        if improved:
                            best_val_loss = val_loss
                            if not args.no_save:
                                atomic_save(model.state_dict(), best_ckpt_path)
                        did_pause_op = True

                    if global_step % cfg.save_interval == 0:
                        save_resume_checkpoint(epoch, committed_samples, tag="定时")
                        did_pause_op = True

                    # 若刚执行过评估/存盘，重置计时窗口，避免将评估/写盘耗时污染吞吐 tok/s
                    if did_pause_op and global_step % cfg.log_interval == 0:
                        t_window = time.perf_counter()

                    if args.max_steps > 0 and global_step >= args.max_steps:
                        stop_early = True
                        break

                t_iter_start = time.perf_counter()

            start_sample_idx = 0
            if stop_early:
                print(f"\n  [已达 --max-steps={args.max_steps}，提前结束]")
                break

    except KeyboardInterrupt:
        print("\n  [捕获中断信号 Ctrl+C] 正在紧急保存当前真断点，请勿强制杀进程...")
        save_resume_checkpoint(cur_epoch, committed_samples, tag="紧急")
        sys.exit(0)

    # 结束收尾：再跑一次最终验证 + 保存最终纯权重
    if val_loader is not None:
        final_val, val_s = evaluate(model, val_loader, device, cfg.eval_batches)
        final_ppl = math.exp(min(20.0, final_val))
        print(f"\n  [最终验证] step {global_step:,}   val_loss={final_val:.4f}   val_ppl={final_ppl:.2f}   ({val_s:.1f}s)")
        log_metric({
            "event": "eval_final",
            "step": global_step,
            "tokens_seen": tokens_seen,
            "val_loss": round(final_val, 5),
            "val_ppl": round(final_ppl, 2),
            "val_s": round(val_s, 2),
            "elapsed_s": round(total_elapsed_s(), 1),
        })
        if final_val < best_val_loss:
            best_val_loss = final_val
            if not args.no_save:
                atomic_save(model.state_dict(), best_ckpt_path)

    if not args.no_save:
        if global_step != last_saved_step:
            save_resume_checkpoint(cur_epoch, committed_samples, tag="收尾")
        atomic_save(model.state_dict(), final_ckpt_path)
        print(f"\n  训练完成！总耗时：{fmt_duration(total_elapsed_s())} | 最终纯权重：{final_ckpt_path}")
        if os.path.exists(best_ckpt_path):
            print(f"  验证集最优权重：{best_ckpt_path} (val_loss={best_val_loss:.4f})")


if __name__ == "__main__":
    main()
