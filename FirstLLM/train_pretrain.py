"""
第四步：预训练 —— 让模型学会"说人话"
=====================================

训练循环就五个动作，所有深度学习框架都是这套：

    for batch in dataloader:
        1. 前向：logits = model(X)                 看模型预测了啥
        2. 算 loss：loss = cross_entropy(...)      跟标准答案差多远
        3. 反向：loss.backward()                   算出每个参数该怎么调
        4. 更新：optimizer.step()                  真的去调参数
        5. 清零：optimizer.zero_grad()             梯度清空，否则会累加！

第 5 步是新手最常忘的。不清零的话，梯度会一轮轮累加，
模型几步就训飞了。

用法：
    python train_pretrain.py
"""

import os
import time
import math
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from config.llm_config import ModelConfig, TrainConfig
from model.llama import MiniLLaMA
from data.dataset import PretrainDataset


def get_lr(step: int, total_steps: int, lr: float, warmup_steps: int) -> float:
    """
    学习率调度：先预热，再余弦衰减

    为什么要预热？
        训练刚开始，参数是随机的，梯度很不稳定。
        一上来就用大学习率，模型直接训崩。
        所以前几步先把学习率从 0 慢慢升上去（热身），
        再用余弦曲线慢慢降下来（收敛）。

    曲线长这样：
        lr ↑
           |    ╭──╮
           |   ╱    ╲___
           |  ╱         ╲___
           0 └──────────────→ step
             warmup   余弦衰减
    """
    if step < warmup_steps:
        return lr * step / max(1, warmup_steps)          # 线性升
    if step > total_steps:
        return lr * 0.1                                   # 收尾保底
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return lr * 0.1 + 0.5 * lr * (1 + math.cos(math.pi * progress))  # 余弦降


def train_one_epoch(model, dataloader, optimizer, cfg: TrainConfig,
                    epoch: int, total_steps: int, warmup_steps: int,
                    device: str, scaler=None):
    """训一个 epoch"""
    model.train()
    step = 0
    running_loss = 0.0

    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    for i, (X, Y, loss_mask) in enumerate(pbar):
        X = X.to(device)
        Y = Y.to(device)
        loss_mask = loss_mask.to(device)

        # ---- 1. 前向 ----
        logits = model(X)

        # ---- 2. 算 loss ----
        # cross_entropy 要求输入是 (N, C)，所以要展平
        #   logits:     (B, T, V) → (B*T, V)
        #   Y:          (B, T)    → (B*T,)
        #   loss_mask:  (B, T)    → (B*T,)
        #
        # 带 mask 的 loss 怎么算？
        #   先算每个位置的 loss（reduction="none"），
        #   乘上 mask（padding 位置变 0），
        #   再除以真实 token 数量（而不是总长度）
        # TODO: 在这里实现
        raise NotImplementedError()

        # ---- 梯度累积 ----
        # 显存不够开大 batch？那就攒几个小 batch 的梯度再更新一次
        # 等效 batch_size = batch_size × accumulation_steps
        loss = loss / cfg.accumulation_steps

        # ---- 3. 反向 ----
        # TODO: loss.backward()

        if (i + 1) % cfg.accumulation_steps == 0:
            # ---- 梯度裁剪：防止梯度爆炸 ----
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)

            # ---- 更新学习率 ----
            lr = get_lr(step, total_steps, cfg.learning_rate, warmup_steps)
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr

            # ---- 4. 更新参数 ----
            # TODO: optimizer.step()

            # ---- 5. 清零梯度（别忘了！）----
            # TODO: optimizer.zero_grad()

            step += 1

            if step % cfg.log_interval == 0:
                pbar.set_postfix({"loss": f"{running_loss/cfg.log_interval:.4f}",
                                  "lr": f"{lr:.2e}"})
                running_loss = 0.0

            if step % cfg.save_interval == 0:
                save_path = os.path.join(cfg.out_dir, f"pretrain_step{step}.pth")
                torch.save(model.state_dict(), save_path)
                print(f"\n已保存：{save_path}")

    return step


def main():
    cfg = TrainConfig()
    model_cfg = ModelConfig()

    device = cfg.device if torch.cuda.is_available() else "cpu"
    print(f"用设备：{device}")
    if device == "cuda":
        print(f"显卡：{torch.cuda.get_device_name(0)}")

    # 1. 造模型
    model = MiniLLaMA(model_cfg).to(device)
    print(f"参数量：{model.count_parameters()/1e6:.2f} M")

    # 2. 造数据（tokenizer 要先训好）
    # TODO: 加载 tokenizer，构造 PretrainDataset 和 DataLoader

    # 3. 造优化器
    # AdamW 是标配，weight_decay 防过拟合
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )

    # 4. 开训
    # TODO: 算 total_steps 和 warmup_steps，循环 epoch 调用 train_one_epoch

    print("训练完成！")


# ============================================================
# 训练时该盯着什么？
# ============================================================
# loss 的正常走势（词表 6400，初始 loss 大约是 ln(6400) ≈ 8.76）：
#
#     step 0    : 8.7  ← 瞎猜
#     step 100  : 6.5  ← 学会字频了
#     step 500  : 5.2  ← 学会了词
#     step 2000 : 4.3  ← 开始有句子结构
#     step 5000+: 3.8  ← 能说连贯的话了
#
# 出问题时的表现：
#     loss 不动     → 学习率太小，或者数据有问题
#     loss 变成 nan → 学习率太大 / 梯度爆炸，调小 lr 或加强 clip
#     loss 先降后升 → 过拟合了，数据太少或训太久
# ============================================================

if __name__ == "__main__":
    main()
