r"""
第七步：DPO 偏好对齐 —— 让模型学会「什么样的回答更好」
========================================================

前面走过的路：
    预训练 → 学会说话
    SFT    → 学会回答问题
    DPO    → 学会「回答得更讨人喜欢」   ← 这一步

为什么 SFT 之后还要 DPO？
    SFT 只能模仿「标准答案」，但很多问题没有唯一答案。
    「人类更喜欢哪种回答」这种目标说不清、写不成标准答案，
    只能用「偏好对」（这个比那个好）来教。

DPO 跟 SFT 最大的不同：
    SFT：给一个正确答案，让它学着复现
    DPO：给一好一坏两个答案，让它「更偏好好的那个」

关键设计：需要一个「参考模型」（reference）
    参考模型 = 冻结的 SFT 模型，用来当基线。
    为什么要它？防止模型为了「讨好」而跑偏 ——
    比如发现「加感叹号」能得分，最后所有回答都变成「！！！」。

用法（在项目根目录）：
    C:\Users\DELL\.workbuddy\binaries\python\envs\llm\Scripts\python.exe train_dpo.py
"""

import argparse
import json
import math
import os
import sys

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from tokenizers import Tokenizer

from config.llm_config import ModelConfig
from model.llama import MiniLLaMA

SFT_CKPT = "ckpt/sft_final.pth"
DPO_DATA = "data/processed/dpo.jsonl"


# ============================================================
# 数据集：把「偏好对」转成模型能吃的张量
# ============================================================
class DPODataset(Dataset):
    """
    每条数据返回：
        chosen_ids / chosen_mask      好答案的完整序列（prompt + 回答）
        rejected_ids / rejected_mask  坏答案的完整序列
    """

    def __init__(self, path, tokenizer, max_length=512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.items = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                self.items.append(json.loads(line))

    def __len__(self):
        return len(self.items)

    def _encode_pair(self, prompt, answer):
        """
        拼成 [prompt][answer]，并生成 mask（只在 answer 部分算概率）
        """
        p_ids = self.tokenizer.encode(
            f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        ).ids
        a_ids = self.tokenizer.encode(f"{answer}<|im_end|>").ids

        ids = (p_ids + a_ids)[: self.max_length]
        mask = ([0] * len(p_ids) + [1] * len(a_ids))[: self.max_length]

        # 错位：labels 是「下一个 token」，mask 也跟着错位
        labels = ids[1:]
        ids = ids[:-1]
        mask = mask[1:]

        return (torch.tensor(ids, dtype=torch.long),
                torch.tensor(labels, dtype=torch.long),
                torch.tensor(mask, dtype=torch.float))

    def __getitem__(self, index):
        item = self.items[index]
        c_ids, c_lab, c_mask = self._encode_pair(item["prompt"], item["chosen"])
        r_ids, r_lab, r_mask = self._encode_pair(item["prompt"], item["rejected"])
        return c_ids, c_lab, c_mask, r_ids, r_lab, r_mask


def dpo_collate(batch):
    """把一批变长样本分别补齐（chosen 和 rejected 各补各的）"""

    def pad(seqs):
        max_len = max(s.size(0) for s in seqs)
        out = torch.zeros(len(seqs), max_len, dtype=torch.long)
        for i, s in enumerate(seqs):
            out[i, :s.size(0)] = s
        return out

    def pad_float(seqs):
        max_len = max(s.size(0) for s in seqs)
        out = torch.zeros(len(seqs), max_len, dtype=torch.float)
        for i, s in enumerate(seqs):
            out[i, :s.size(0)] = s
        return out

    c_ids = pad([b[0] for b in batch])
    c_lab = pad([b[1] for b in batch])
    c_mask = pad_float([b[2] for b in batch])
    r_ids = pad([b[3] for b in batch])
    r_lab = pad([b[4] for b in batch])
    r_mask = pad_float([b[5] for b in batch])

    return c_ids, c_lab, c_mask, r_ids, r_lab, r_mask


# ============================================================
# 核心：算「生成这些 token 的 log 概率之和」
# ============================================================
def compute_logps(model, input_ids, labels, loss_mask):
    """
    返回形状 (B,)：每条样本「生成答案部分」的对数概率总和

    为什么要用 log 概率而不是概率？
        概率是 0~1 的小数，几百个 token 连乘会变成 1e-300（下溢）。
        log 概率是相加，不会下溢。
    """
    logits = model(input_ids)                              # (B, T, V)
    log_probs = F.log_softmax(logits, dim=-1)              # 转成对数概率

    # 每个位置，取出「正确答案」那个 token 的 log 概率
    per_token = log_probs.gather(
        2, labels.unsqueeze(-1)
    ).squeeze(-1)                                          # (B, T)

    # 只累加答案部分（prompt 部分 mask=0，不算）
    return (per_token * loss_mask).sum(dim=-1)             # (B,)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--beta", type=float, default=0.1,
                        help="偏离参考模型的程度：越小越保守")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=5e-7,
                        help="DPO 的学习率要非常小（比 SFT 还小）")
    parser.add_argument("--batch", type=int, default=2)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 日志双写（跟预训练一样）
    os.makedirs("logs", exist_ok=True)
    _log_file = open("logs/dpo.log", "w", encoding="utf-8", buffering=1)

    class _Tee:
        def __init__(self, *streams):
            self.streams = streams

        def write(self, data):
            for s in self.streams:
                s.write(data)

        def flush(self):
            for s in self.streams:
                s.flush()

    sys.stdout = _Tee(sys.stdout, _log_file)

    print("=" * 58)
    print("  DPO 偏好对齐")
    print("=" * 58)
    print(f"  设备: {device}")
    print(f"  beta: {args.beta}    学习率: {args.lr}")

    # ---- 1. 两个模型：policy（要训）和 reference（冻结）----
    cfg = ModelConfig()
    print("\n  加载模型...")
    policy = MiniLLaMA(cfg).to(device)
    policy.load_state_dict(torch.load(SFT_CKPT, map_location=device))

    reference = MiniLLaMA(cfg).to(device)
    reference.load_state_dict(torch.load(SFT_CKPT, map_location=device))
    reference.eval()
    for p in reference.parameters():
        p.requires_grad = False          # 冻结！参考模型只读
    print(f"  参数量: {policy.count_parameters()/1e6:.1f}M × 2 个模型")

    # ---- 2. 数据 ----
    tokenizer = Tokenizer.from_file("tokenizer/tokenizer.json")
    dataset = DPODataset(DPO_DATA, tokenizer, cfg.max_seq_len)
    dataloader = DataLoader(
        dataset, batch_size=args.batch, shuffle=True,
        collate_fn=dpo_collate, num_workers=0,
    )
    print(f"  偏好对: {len(dataset)} 条")

    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=0.0)

    total_steps = len(dataloader) * args.epochs
    print(f"  总步数: {total_steps:,}")
    print("-" * 58)

    # ---- 3. 训练 ----
    policy.train()
    step = 0
    losses = []

    for epoch in range(1, args.epochs + 1):
        pbar = tqdm(dataloader, desc=f"Epoch {epoch}", file=sys.stdout)

        for batch in pbar:
            c_ids, c_lab, c_mask, r_ids, r_lab, r_mask = [x.to(device) for x in batch]

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=(device == "cuda")):
                # policy 对两个答案的 log 概率
                pi_chosen = compute_logps(policy, c_ids, c_lab, c_mask)
                pi_rejected = compute_logps(policy, r_ids, r_lab, r_mask)

            # reference 的（不需要梯度，省显存）
            with torch.no_grad():
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                    enabled=(device == "cuda")):
                    ref_chosen = compute_logps(reference, c_ids, c_lab, c_mask)
                    ref_rejected = compute_logps(reference, r_ids, r_lab, r_mask)

            # ---- DPO loss ----
            # ① 模型自己的「偏好差」
            pi_logratios = pi_chosen - pi_rejected
            # ② 参考模型的「偏好差」（当基线）
            ref_logratios = ref_chosen - ref_rejected
            # ③ 相对改善量
            logits = pi_logratios - ref_logratios
            # ④ 用 sigmoid 转概率，算交叉熵
            loss = -F.logsigmoid(args.beta * logits.float()).mean()

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()

            step += 1
            losses.append(loss.item())

            if step % 5 == 0:
                avg = sum(losses[-5:]) / 5
                # 顺便算个「偏好准确率」：模型觉得 chosen 更好的比例
                acc = (pi_logratios > 0).float().mean().item()
                pbar.set_postfix({"loss": f"{avg:.4f}", "acc": f"{acc:.2f}"})
                pbar.write(f"step {step:>4}/{total_steps}   loss={avg:.4f}   "
                           f"偏好准确率={acc:.2f}")

            if step % 200 == 0:
                tmp = "ckpt/dpo_latest.tmp"
                torch.save({"model": policy.state_dict(), "step": step}, tmp)
                os.replace(tmp, "ckpt/dpo_latest.pth")
                pbar.write(f"已保存断点：ckpt/dpo_latest.pth (step {step})")

    # ---- 4. 保存 ----
    torch.save(policy.state_dict(), "ckpt/dpo_final.pth")
    print()
    print("=" * 58)
    print(f"  完成！平均 loss: {sum(losses)/len(losses):.4f}")
    print("  模型已存到 ckpt/dpo_final.pth")
    print("=" * 58)
    print()
    print("  下一步：测试效果")
    print("    python tools/chat_sft.py   （先把 ckpt 改成 dpo_final.pth）")


# ============================================================
# DPO 的关键参数怎么理解？
# ============================================================
#
#   beta    「允许偏离参考模型多远」
#           小（0.05）→ 很保守，只做微调
#           大（0.5） → 更激进，但可能跑偏
#           常用 0.1
#
#   lr      5e-7 —— 比 SFT（2e-5）还小 40 倍！
#           因为 DPO 是「精修」，动作要更轻
#
#   acc     「偏好准确率」：模型认为 chosen 比 rejected 好的比例
#           训练成功的话，这个值应该从 0.5 涨到 0.7~0.9
#           0.5 = 完全分不清好坏（跟瞎猜一样）
# ============================================================

if __name__ == "__main__":
    main()
