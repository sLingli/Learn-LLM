"""
FirstLLM 100M (Colab 满血一代对照组) 预训练脚本 —— 支持真断点续训与固定验证集
================================================================================

定位说明：
  - model/llama.py 与 data/dataset.py 保持与初代 FirstLLM 100% 字节级一致（故意保留原始瓶颈供二代对比）
  - 仅在此处补齐长时云端训练必选的两项保命能力：
      1. 真断点续训（ckpt/pretrain_last.pt 原子写入：完整保存 model + optimizer + step + 已读样本位点）
      2. 固定验证集评估（data/processed/val.jsonl → 自动追踪 Val Loss 并保存 ckpt/pretrain_best.pth）
      3. 实时吞吐观测（tok/s、累计消耗 Tokens、峰值显存）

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
import gc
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


@torch.no_grad()
def evaluate(model, val_loader, device: str, max_batches: int) -> float:
    """在固定验证集上测 Val Loss（评估完自动切回 train 模式）"""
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
    return total_loss / max(1, n_batches)


def parse_args():
    cfg = TrainConfig()
    parser = argparse.ArgumentParser(description="FirstLLM 100M 预训练（真断点续训版）")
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
    sys.stdout = Tee(sys.stdout, _log_file)

    torch.manual_seed(cfg.seed)
    device = cfg.device if torch.cuda.is_available() else "cpu"
    print("=" * 64)
    print(f"  FirstLLM 100M 预训练（Colab 原版对照组 + 真断点续训）")
    print("=" * 64)
    print(f"  设备      : {device}")
    if device == "cuda":
        print(f"  显卡      : {torch.cuda.get_device_name(0)}")
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"  总显存    : {vram_gb:.1f} GB")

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
        del ckpt
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        print(f"  [续训就绪] epoch={start_epoch}, step={global_step:,}/{total_steps:,}, "
              f"跳过已读样本={start_sample_idx:,}, 累计={tokens_seen/1e6:.2f}M tok, "
              f"历史最优 val={best_val_loss:.4f}")
    else:
        print("  [开局] 从随机初始化开始全新训练")

    print(f"  等效 batch: {cfg.batch_size} × {cfg.accumulation_steps} = {cfg.batch_size * cfg.accumulation_steps}")
    print(f"  总优化步数: {total_steps:,}（warmup {warmup_steps:,} 步）")
    print(f"  初始预期  : ln({model_cfg.vocab_size}) ≈ {math.log(model_cfg.vocab_size):.2f}")
    print("-" * 64)

    os.makedirs(cfg.out_dir, exist_ok=True)

    def save_resume_checkpoint(cur_epoch: int, cur_samples: int, tag: str = "定时"):
        if args.no_save:
            return
        payload = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": cur_epoch,
            "step": global_step,
            "samples_consumed": cur_samples,
            "tokens_seen": tokens_seen,
            "best_val_loss": best_val_loss,
            "seed": cfg.seed,
            "model_cfg": asdict(model_cfg),
        }
        atomic_save(payload, last_ckpt_path)
        print(f"\n  [{tag}断点已保存] {last_ckpt_path} "
              f"(step={global_step:,}, samples={cur_samples:,}, {tokens_seen/1e6:.2f}M tok)", flush=True)

    # 开局验证一次（确认初始 Val Loss 接近 ln(16000) ≈ 9.68）
    if val_loader is not None and global_step == 0:
        init_val = evaluate(model, val_loader, device, cfg.eval_batches)
        print(f"  [开局验证] step 0   val_loss={init_val:.4f}   val_ppl={math.exp(min(20, init_val)):.1f}", flush=True)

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

            pbar = tqdm(dataloader, desc=f"Epoch {epoch}", file=sys.stdout)
            optimizer.zero_grad(set_to_none=True)

            running_loss = 0.0
            window_tokens = 0
            step_loss_accum = 0.0
            step_tokens_accum = 0
            step_samples_accum = 0
            micro_count = 0
            t_window = time.time()

            for X, Y, loss_mask in pbar:
                batch_n = X.size(0)
                valid_toks = int(loss_mask.sum().item())

                X = X.to(device, non_blocking=True)
                Y = Y.to(device, non_blocking=True)
                loss_mask = loss_mask.to(device, non_blocking=True)

                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                    _, loss = model(X, Y, loss_mask)

                step_loss_accum += loss.item()
                step_tokens_accum += valid_toks
                step_samples_accum += batch_n
                micro_count += 1

                (loss / cfg.accumulation_steps).backward()

                if micro_count == cfg.accumulation_steps:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)

                    lr = get_lr(global_step, total_steps, cfg.learning_rate, warmup_steps)
                    for param_group in optimizer.param_groups:
                        param_group["lr"] = lr

                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                    global_step += 1
                    tokens_seen += step_tokens_accum
                    window_tokens += step_tokens_accum
                    committed_samples += step_samples_accum
                    running_loss += step_loss_accum / cfg.accumulation_steps

                    step_loss_accum = 0.0
                    step_tokens_accum = 0
                    step_samples_accum = 0
                    micro_count = 0

                    if global_step % cfg.log_interval == 0 or global_step == 1:
                        dt = max(1e-3, time.time() - t_window)
                        tps = window_tokens / dt
                        denom = 1 if global_step == 1 and cfg.log_interval > 1 else cfg.log_interval
                        avg_loss = running_loss / denom
                        ppl = math.exp(min(20.0, avg_loss))
                        vram_str = ""
                        if device == "cuda":
                            peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                            vram_str = f"   vram={peak_gb:.2f}G"
                        pbar.set_postfix({
                            "step": global_step,
                            "loss": f"{avg_loss:.4f}",
                            "tok/s": f"{tps/1e3:.1f}k",
                        })
                        pbar.write(
                            f"step {global_step:>6}/{total_steps}   "
                            f"loss={avg_loss:.4f}   ppl={ppl:>6.1f}   lr={lr:.2e}   "
                            f"tok/s={tps/1e3:>5.1f}k   seen={tokens_seen/1e9:.3f}B{vram_str}"
                        )
                        if global_step % cfg.log_interval == 0:
                            running_loss = 0.0
                            window_tokens = 0
                            t_window = time.time()

                    if val_loader is not None and global_step % cfg.eval_interval == 0:
                        val_loss = evaluate(model, val_loader, device, cfg.eval_batches)
                        val_ppl = math.exp(min(20.0, val_loss))
                        improved = val_loss < best_val_loss
                        flag = " ★ 新低!" if improved else ""
                        pbar.write(f"  [验证] step {global_step:>6}   val_loss={val_loss:.4f}   val_ppl={val_ppl:.2f}{flag}")
                        if improved:
                            best_val_loss = val_loss
                            if not args.no_save:
                                atomic_save(model.state_dict(), best_ckpt_path)

                    if global_step % cfg.save_interval == 0:
                        save_resume_checkpoint(epoch, committed_samples, tag="定时")

                    if args.max_steps > 0 and global_step >= args.max_steps:
                        stop_early = True
                        break

            # 每个 epoch 结束后归零 start_sample_idx
            start_sample_idx = 0
            if stop_early:
                print(f"\n  [已达 --max-steps={args.max_steps}，提前结束]")
                break

    except KeyboardInterrupt:
        print("\n  [捕获中断信号 Ctrl+C] 正在紧急保存当前真断点，请勿强制杀进程...")
        save_resume_checkpoint(cur_epoch, committed_samples, tag="紧急")
        sys.exit(0)

    # 结束收尾：再跑一次最终验证 + 保存最终权重与最新断点
    if val_loader is not None:
        final_val = evaluate(model, val_loader, device, cfg.eval_batches)
        print(f"\n  [最终验证] step {global_step:,}   val_loss={final_val:.4f}   val_ppl={math.exp(min(20, final_val)):.2f}")
        if final_val < best_val_loss:
            best_val_loss = final_val
            if not args.no_save:
                atomic_save(model.state_dict(), best_ckpt_path)

    if not args.no_save:
        save_resume_checkpoint(cur_epoch, committed_samples, tag="收尾")
        atomic_save(model.state_dict(), final_ckpt_path)
        print(f"\n  训练完成！最终纯权重已保存：{final_ckpt_path}")
        if os.path.exists(best_ckpt_path):
            print(f"  验证集最优权重已保存：{best_ckpt_path} (val_loss={best_val_loss:.4f})")


if __name__ == "__main__":
    main()
