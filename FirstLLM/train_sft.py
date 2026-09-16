"""
第五步：SFT 监督微调 —— 让模型学会"回答问题"
==============================================

预训练出来的模型只会干一件事：续写。
你问"中国的首都是哪里？"，它可能回你"美国的省会是哪里？"
—— 因为在它眼里，这只是"把句子续写得通顺"，不是在回答问题。

SFT 教它：看到提问的格式，就该输出答案。

做法跟预训练几乎一模一样，只有三点不同：

    1. 数据换成对话格式（user / assistant 成对）
    2. loss 只在「回答」部分算（用 loss_mask 遮住提问）
    3. 学习率要更小（预训练的 1/10 左右）
       —— 因为已经在改一个"懂语言"的模型了，动作要轻

用法：
    python train_sft.py --ckpt ckpt/pretrain_final.pth
"""

import argparse
import os
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from config.llm_config import ModelConfig, TrainConfig
from model.llama import MiniLLaMA
from data.dataset import SFTDataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True,
                        help="预训练模型的权重路径")
    parser.add_argument("--data", type=str, default="data/processed/sft.jsonl")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5,
                        help="注意比预训练小一个数量级")
    parser.add_argument("--resume", type=str, default="ckpt/sft_latest.pth",
                        help="如果这个文件存在，就从它接着训（断电续训用）")
    args = parser.parse_args()

    cfg = ModelConfig()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. 造模型
    model = MiniLLaMA(cfg).to(device)

    # 1.5 加载权重 —— 断点续训的关键
    #     优先顺序：SFT 的续训点 > 预训练权重
    #     这样中途断电/关掉，下次跑会从上次的进度继续，不会白跑
    start_step = 0
    if os.path.exists(args.resume):
        print(f"检测到 SFT 断点，继续训练：{args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
    else:
        print(f"从预训练权重开始：{args.ckpt}")
        ckpt = torch.load(args.ckpt, map_location=device)

    # 兼容两种格式：
    #   纯 state_dict          —— 预训练的 checkpoint
    #   {"model":…, "step":…}  —— SFT 的断点（额外记了训到第几步）
    if isinstance(ckpt, dict) and "model" in ckpt:
        model.load_state_dict(ckpt["model"], strict=False)
        start_step = ckpt.get("step", 0)
        print(f"从第 {start_step} 步继续")
    else:
        model.load_state_dict(ckpt, strict=False)

    # 2. 数据（SFTDataset 会自动把提问部分遮掉）
    from tokenizers import Tokenizer
    from data.dataset import collate_fn

    tokenizer = Tokenizer.from_file("tokenizer/tokenizer.json")
    dataset = SFTDataset(args.data, tokenizer, cfg.max_seq_len)
    dataloader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=True,
        num_workers=4,
        collate_fn=collate_fn,            # 按本批最长补齐
        pin_memory=(device == "cuda"),
    )
    print(f"数据集：{len(dataset):,} 条")

    # 3. 优化器，学习率比预训练小
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)

    # 4. 训练循环（跟预训练那五步一样，只有 loss 的 mask 不同）
    import math
    from tqdm import tqdm

    total_steps = (len(dataloader) // 4) * args.epochs   # 每 4 个 batch 更新一次
    warmup_steps = max(1, int(total_steps * 0.03))

    print(f"总步数：{total_steps:,}    学习率：{args.lr}")

    model.train()
    step = start_step          # 断点续训时从上次的步数接着数
    running_loss = 0.0

    for epoch in range(1, args.epochs + 1):
        pbar = tqdm(dataloader, desc=f"Epoch {epoch}")

        for i, (X, Y, loss_mask) in enumerate(pbar):
            X = X.to(device)
            Y = Y.to(device)
            loss_mask = loss_mask.to(device)

            # 混合精度（跟预训练一样，能快一倍多）
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=(device == "cuda")):
                logits, loss = model(X, Y, loss_mask)

            loss = loss / 4                    # 梯度累积 4 步
            loss.backward()

            if (i + 1) % 4 == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

                # 学习率：warmup 上升到 args.lr，之后余弦降到 1/10
                if step < warmup_steps:
                    lr = args.lr * step / warmup_steps
                else:
                    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
                    lr = args.lr * 0.1 + 0.45 * args.lr * (
                        1 + math.cos(math.pi * progress))
                for g in optimizer.param_groups:
                    g["lr"] = lr

                optimizer.step()
                optimizer.zero_grad()

                step += 1
                running_loss += loss.item() * 4

                # 每 5 步报一次（约 35 秒），不用干等
                if step % 5 == 0:
                    avg = running_loss / 5
                    pbar.set_postfix({"step": f"{step}",
                                      "loss": f"{avg:.4f}",
                                      "ppl": f"{math.exp(avg):.1f}",
                                      "lr": f"{lr:.2e}"})
                    pbar.write(f"step {step:>4}/{total_steps}   "
                               f"loss={avg:.4f}   ppl={math.exp(avg):.1f}   lr={lr:.2e}")
                    running_loss = 0.0

                # 每 100 步存一次断点（约 15 分钟一次）
                #
                # 注意这里的小技巧：先写临时文件，再原子改名。
                # 万一正好在保存时断电，sft_latest.pth 还是完整的旧版本，
                # 不会被写坏。这叫「原子写入」，服务器上存 checkpoint 都这么干。
                if step % 100 == 0:
                    tmp = "ckpt/sft_latest.tmp"
                    torch.save({"model": model.state_dict(), "step": step}, tmp)
                    os.replace(tmp, "ckpt/sft_latest.pth")
                    pbar.write(f"已保存断点：ckpt/sft_latest.pth  (step {step})")

    # 5. 保存
    save_path = "ckpt/sft_final.pth"
    torch.save(model.state_dict(), save_path)
    print(f"完成！模型已存到 {save_path}")


# ============================================================
# SFT 数据哪来？
# ============================================================
# 几个现成的中文指令数据集（挑几万条就够，别全下）：
#
#   • BelleGroup/train_3.5M_CN   350 万条中文对话（HuggingFace）
#   • yeungkp/CHINESE-MEDICAL    中文医疗问答
#   • shibing624/medical         同上
#
# 也可以自己造！把你关心领域的问答整理成 jsonl：
#   [{"role":"user","content":"PCR 的原理是什么？"},
#    {"role":"assistant","content":"PCR 即聚合酶链式反应……"}]
#
# 💡 你的优势在这：生信方向的数据别人没有。
#    攒几千条专业问答微调出来的模型，比通用小模型在这个领域强得多。
# ============================================================

if __name__ == "__main__":
    main()
