"""
验证 FeedForward（SwiGLU）与 Attention
======================================

跑法（在项目根目录）：
    python tests/test_attention.py

Attention 最该验证的是「因果性」：
    第 5 个 token 不能看到第 6、7、8 个 token。
    测试方法：把后半段输入改掉，看前半段输出变不变。
    不变 → 因果掩码生效（正确）
    变了 → 模型在偷看未来（严重 bug）
"""

import math
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.llm_config import ModelConfig
from model.llama import (
    Attention,
    FeedForward,
    apply_rotary_emb,
    precompute_freqs_cis,
    repeat_kv,
)


def test_feedforward(cfg):
    print("\n" + "=" * 56)
    print("  一、FeedForward（SwiGLU 门控）")
    print("=" * 56)

    ff = FeedForward(cfg)
    B, T = 2, 6
    x = torch.randn(B, T, cfg.dim)

    out = ff(x)

    print(f"\n[1] 形状")
    print(f"    输入 {tuple(x.shape)} → 输出 {tuple(out.shape)}")
    assert out.shape == x.shape
    print("    ✓ 进去什么形状，出来什么形状")

    print(f"\n[2] 中间层被撑宽了多少（顺便看清 multiple_of 取整的影响）")
    print(f"    理想比例是 8/3 ≈ {8/3:.3f}，但 hidden_dim 必须补齐到 64 的倍数，")
    print(f"    所以实际比例总比 2.67 略大，模型越小偏得越多：\n")
    for d in [64, 256, 512, 768, 1024]:
        c = ModelConfig(dim=d, n_layers=2, n_heads=max(4, d // 64),
                        n_kv_heads=max(2, d // 128), vocab_size=1000)
        raw = int(2 * (4 * d) / 3)              # 取整前的原始值
        print(f"      dim={d:<5} 原始={raw:<5} 补齐后={c.hidden_dim:<5} "
              f"比例={c.hidden_dim/d:.3f}（多出 {c.hidden_dim-raw}）")
    print()
    print(f"    本测试的 dim={cfg.dim}: hidden_dim={cfg.hidden_dim} "
          f"≈ {cfg.hidden_dim/cfg.dim:.2f} 倍")
    assert 2.3 < cfg.hidden_dim / cfg.dim < 3.4, "隐藏层比例离谱！"
    print("    ✓ 量级正确。dim 越大越贴近 2.67；dim=512 时约 2.75")
    print("    → 所以 multiple_of=64 是用一点点参数量换 GPU 的计算效率")

    print(f"\n[3] 验证门控确实起作用")
    # 思路：把 w1 的权重清零 → w1(x) 全为 0 → SiLU(0) = 0 → 阀门全关
    #       此时两路相乘结果是 0，再经过 w2（bias=False）还是 0
    saved = ff.w1.weight.detach().clone()
    with torch.no_grad():
        ff.w1.weight.zero_()
    closed = ff(x)
    print(f"    阀门(w1)清零后，输出绝对值之和: {closed.abs().sum().item():.2e}")
    assert closed.abs().sum() < 1e-6, "阀门关死应该输出 0！"
    print("    ✓ 阀门关死 → 输出归零，证明 w1 那一路真的在当开关")

    with torch.no_grad():
        ff.w1.weight.copy_(saved)          # 恢复权重
    opened = ff(x)
    print(f"    恢复权重后，输出绝对值之和:   {opened.abs().sum().item():.4f}")
    assert opened.abs().sum() > 1e-3
    print("    ✓ 阀门打开 → 正常输出，门控机制生效")


def test_attention(cfg):
    print("\n" + "=" * 56)
    print("  二、Attention（GQA + RoPE，七个零件组装）")
    print("=" * 56)

    attn = Attention(cfg)
    attn.eval()                          # 关掉 dropout，保证结果可复现
    B, T = 2, 8
    x = torch.randn(B, T, cfg.dim)

    cos, sin = precompute_freqs_cis(cfg.head_dim, T)
    mask = torch.triu(torch.full((T, T), float("-inf")), diagonal=1)
    mask = mask[None, None, :, :]        # (1, 1, T, T)

    out = attn(x, cos, sin, mask)

    print(f"\n[1] 形状")
    print(f"    输入 {tuple(x.shape)} → 输出 {tuple(out.shape)}")
    assert out.shape == x.shape
    print("    ✓ 形状不变，可以往下一层传")

    print(f"\n[2] 头数配置")
    print(f"    Q 头 {cfg.n_heads} 个，KV 头 {cfg.n_kv_heads} 个，"
          f"每个 KV 头服务 {cfg.n_rep} 个 Q 头")
    q_width = cfg.n_heads * cfg.head_dim
    kv_width = cfg.n_kv_heads * cfg.head_dim
    print(f"    wq 输出宽度 {q_width}，wk/wv 输出宽度 {kv_width} "
          f"（省了 {(1-kv_width/q_width)*100:.0f}%）")
    assert kv_width < q_width
    print("    ✓ GQA 生效，WK/WV 确实比 WQ 窄")

    # ---- 3. 因果性：这一项最重要 ----
    print(f"\n[3] 因果性验证（最关键的一项）")
    x2 = x.clone()
    x2[:, 5:, :] = torch.randn(B, T - 5, cfg.dim) * 10   # 把位置 5 之后改掉
    out2 = attn(x2, cos, sin, mask)

    same_before = torch.allclose(out[:, :5, :], out2[:, :5, :], atol=1e-5)
    changed_after = not torch.allclose(out[:, 5:, :], out2[:, 5:, :], atol=1e-5)
    print(f"    改动位置 5 之后的输入后：")
    print(f"      位置 0~4 的输出变了吗: {not same_before}")
    print(f"      位置 5~7 的输出变了吗: {changed_after}")
    assert same_before, "位置 0~4 看到了未来！因果掩码没生效！"
    assert changed_after, "位置 5~7 不该没反应"
    print("    ✓ 前半段完全不受影响 —— 模型确实没偷看未来")

    # ---- 4. 去掉掩码会怎样？----
    print(f"\n[4] 反证：不加掩码就成了「偷看未来」")
    out_nomask = attn(x, cos, sin, mask=None)
    same_nomask = torch.allclose(out_nomask[:, :5, :], out2[:, :5, :], atol=1e-5)
    print(f"    不加掩码时，改动未来输入，前半段是否受影响: {not same_nomask}")
    assert not same_nomask, "不加掩码居然也没变？说明掩码根本没起作用"
    print("    ✓ 不加掩码就会偷看未来 —— 所以因果掩码是必需的")

    # ---- 5. 注意力权重之和为 1 ----
    print(f"\n[5] 检查注意力权重的性质")
    q = attn.wq(x).view(B, T, cfg.n_heads, cfg.head_dim)
    k = attn.wk(x).view(B, T, cfg.n_kv_heads, cfg.head_dim)
    q, k = apply_rotary_emb(q, k, cos, sin)
    k = repeat_kv(k, cfg.n_rep)
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(cfg.head_dim) + mask
    w = torch.softmax(scores.float(), dim=-1)
    sums = w.sum(-1)
    print(f"    每行权重之和: {[round(v, 6) for v in sums[0, 0, :4].tolist()]}")
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)
    print("    ✓ 每行加起来都是 1，符合概率分布")
    print(f"    位置 0 能看到几个位置: {(w[0,0,0] > 0).sum().item()}（正确答案是 1）")
    assert (w[0, 0, 0] > 0).sum().item() == 1
    print("    ✓ 第一个 token 只能看自己，因为未来全被 mask 成了 -inf")


def main():
    torch.manual_seed(0)
    cfg = ModelConfig(dim=64, n_layers=2, n_heads=8, n_kv_heads=4, vocab_size=1000)

    print("=" * 56)
    print("  SwiGLU + Attention 验证")
    print("=" * 56)
    print(f"  测试配置: dim={cfg.dim}, Q头={cfg.n_heads}, KV头={cfg.n_kv_heads}, "
          f"每头{cfg.head_dim}维")

    test_feedforward(cfg)
    test_attention(cfg)

    print("\n" + "=" * 56)
    print("  全部通过 —— 注意力模块组装完成")
    print("=" * 56)


if __name__ == "__main__":
    main()
