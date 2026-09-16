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
import sys
import time
import math
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from config.llm_config import ModelConfig, TrainConfig
from model.llama import MiniLLaMA
from data.dataset import PretrainDataset, collate_fn


class Tee:
    """
    把输出同时写到两个地方 —— 像个三通水管。

    训练时用上它，日志会自动存到 logs/train.log，
    这样另开一个窗口跑 tools/watch_training.py 就能实时看进度。
    """

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)

    def flush(self):
        for s in self.streams:
            s.flush()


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

    # file=sys.stdout 很重要：不然 tqdm 走 stderr，日志里就没有进度条了
    pbar = tqdm(dataloader, desc=f"Epoch {epoch}", file=sys.stdout)
    for i, (X, Y, loss_mask) in enumerate(pbar):
        X = X.to(device)
        Y = Y.to(device)
        loss_mask = loss_mask.to(device)

        # ---- 1. 前向 + 2. 算 loss（一处搞定，还带混合精度加速）----
        #
        # autocast 是个上下文管理器：
        #   里面的矩阵乘法自动用 bfloat16 算（快一倍多），
        #   但累加、归一化这些操作仍保持 float32 精度（不炸）。
        #   这就是「混合精度训练」—— 既不慢，又不崩。
        #
        # 我们的模型 forward 已经支持直接传 targets + loss_mask 来算 loss，
        # 所以这里一行就够了（内部实现见 model/llama.py 的 forward 第 ⑤ 步）
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                            enabled=(device == "cuda")):
            logits, loss = model(X, Y, loss_mask)

        # ---- 梯度累积 ----
        # 显存不够开大 batch？那就攒几个小 batch 的梯度再更新一次
        # 等效 batch_size = batch_size × accumulation_steps
        loss = loss / cfg.accumulation_steps

        # ---- 3. 反向 ----
        # 从 loss 这一个数字出发，倒着算出每个参数的梯度
        # 这一行删掉的话：参数永远不变，loss 永远不降（就是那道题）
        loss.backward()

        if (i + 1) % cfg.accumulation_steps == 0:
            # ---- 梯度裁剪：防止梯度爆炸 ----
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)

            # ---- 更新学习率 ----
            lr = get_lr(step, total_steps, cfg.learning_rate, warmup_steps)
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr

            # ---- 4. 更新参数 ----
            # 按刚才算出的梯度，真的去调每个参数
            optimizer.step()

            # ---- 5. 清零梯度（最容易忘的一步！）----
            # 不清零的话，下一批的梯度会跟这一批累加，
            # 相当于学习率不知不觉越来越大，几步就训飞
            optimizer.zero_grad()

            step += 1
            running_loss += loss.item() * cfg.accumulation_steps   # 还原成未缩放的值

            if step % cfg.log_interval == 0:
                avg_loss = running_loss / cfg.log_interval

                # 困惑度 PPL = e^loss。
                # 含义：模型平均在几个候选词之间犹豫（比 loss 直观得多）。
                # 初始时 PPL 正好等于词表大小，说明它在"全词表瞎猜"。
                ppl = math.exp(avg_loss)

                pbar.set_postfix({"loss": f"{avg_loss:.4f}",
                                  "ppl": f"{ppl:.1f}",
                                  "lr": f"{lr:.2e}"})

                # 除了进度条上那行 postfix，再单独写一行纯文本进日志。
                # 为什么？因为进度条那行会被 tqdm 不断覆盖/重写，
                # 而这行是实打实的一行，监视器读起来更可靠。
                pbar.write(f"step {step:>4}/{total_steps}   "
                           f"loss={avg_loss:.4f}   ppl={ppl:.1f}   lr={lr:.2e}")

                running_loss = 0.0

            if step % cfg.save_interval == 0:
                save_path = os.path.join(cfg.out_dir, f"pretrain_step{step}.pth")
                torch.save(model.state_dict(), save_path)
                print(f"\n已保存：{save_path}")

    return step


def main():
    # 让输出同时进屏幕和日志文件（监视器读的就是这个文件）
    os.makedirs("logs", exist_ok=True)
    _log_file = open("logs/train.log", "w", encoding="utf-8", buffering=1)
    sys.stdout = Tee(sys.stdout, _log_file)

    cfg = TrainConfig()
    model_cfg = ModelConfig()

    device = cfg.device if torch.cuda.is_available() else "cpu"
    print(f"用设备：{device}")
    if device == "cuda":
        print(f"显卡：{torch.cuda.get_device_name(0)}")

    # 1. 造模型
    model = MiniLLaMA(model_cfg).to(device)
    print(f"参数量：{model.count_parameters()/1e6:.2f} M")

    # 1.5 断点续训：如果之前训过，加载权重接着训，而不是从随机初始化重来
    #     这叫 continue pre-training —— 结构没变的话，旧权重的知识是可以带过来的
    resume_path = os.path.join(cfg.out_dir, "pretrain_final.pth")
    if cfg.resume and os.path.exists(resume_path):
        print(f"检测到已有模型，加载后继续训练：{resume_path}")
        model.load_state_dict(torch.load(resume_path, map_location=device))
    else:
        print("从头开始训练（没找到已有模型，或 resume=False）")

    # 2. 造数据
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file("tokenizer/tokenizer.json")
    dataset = PretrainDataset(cfg.data_path, tokenizer, cfg.max_seq_len)
    dataloader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,                       # 打乱顺序，不然模型会记住"第几条"
        num_workers=cfg.num_workers,
        pin_memory=(device == "cuda"),      # 锁页内存，GPU 传输快一点
        collate_fn=collate_fn,              # 按「本批最长」补齐，省算力
    )
    print(f"数据集：{len(dataset):,} 条")

    # 3. 造优化器
    # AdamW 是标配，weight_decay 防过拟合
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )

    # 4. 开训
    # ⚠️ dataloader 的长度是「batch 数」，而每 accumulation_steps 个 batch 才算一步
    steps_per_epoch = len(dataloader) // cfg.accumulation_steps
    total_steps = steps_per_epoch * cfg.epochs
    warmup_steps = int(total_steps * cfg.warmup_ratio)

    print()
    print(f"每个 epoch：{len(dataloader):,} 个 batch → {steps_per_epoch:,} 步")
    print(f"总步数：{total_steps:,}     预热步数：{warmup_steps:,}")
    print(f"等效 batch：{cfg.batch_size} × {cfg.accumulation_steps} = "
          f"{cfg.batch_size * cfg.accumulation_steps}")
    print(f"初始 loss 预期：ln({model_cfg.vocab_size}) ≈ "
          f"{math.log(model_cfg.vocab_size):.2f}")
    print("-" * 58)

    os.makedirs(cfg.out_dir, exist_ok=True)

    for epoch in range(1, cfg.epochs + 1):
        train_one_epoch(model, dataloader, optimizer, cfg,
                        epoch, total_steps, warmup_steps, device)

    save_path = os.path.join(cfg.out_dir, "pretrain_final.pth")
    torch.save(model.state_dict(), save_path)
    print(f"\n训练完成！模型已保存：{save_path}")


# ============================================================
# 训练时该盯着什么？
# ============================================================
# loss 的正常走势（词表 16000，初始 loss 大约是 ln(16000) ≈ 9.68）：
#
#     step 0    : 9.7  ← 瞎猜
#     step 100  : 7.2  ← 学会字频了
#     step 500  : 5.8  ← 学会了词
#     step 2000 : 4.8  ← 开始有句子结构
#     step 5000+: 4.2  ← 能说连贯的话了
#
# 出问题时的表现：
#     loss 不动     → 学习率太小，或者数据有问题
#     loss 变成 nan → 学习率太大 / 梯度爆炸，调小 lr 或加强 clip
#     loss 先降后升 → 过拟合了，数据太少或训太久
# ============================================================

if __name__ == "__main__":
    main()
