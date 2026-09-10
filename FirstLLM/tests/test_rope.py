"""
验证 RoPE 旋转位置编码
======================

跑法（在项目根目录）：
    python tests/test_rope.py

RoPE 最神奇的性质，测试里会直接用数字证明：

    「两个 token 的点积，只跟它们的相对距离有关，跟绝对位置无关」

    q 在位置 5、k 在位置 3   → 距离 2
    q 在位置 15、k 在位置 13 → 距离 2
    这两种情况下点积完全相同。

    但如果 q 在 5、k 在 4（距离 1），点积就变了。

这就是「相对位置编码」的含义。
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.llama import precompute_freqs_cis, apply_rotary_emb


def rotate_at(x: torch.Tensor, pos: int, cos, sin):
    """把 x 当成处在 pos 这个位置，施加一次旋转"""
    c = cos[pos:pos + 1]      # (1, Dh/2)
    s = sin[pos:pos + 1]
    out, _ = apply_rotary_emb(x, x, c, s)
    return out


def main():
    torch.manual_seed(0)
    Dh = 16          # 每个头的维度
    max_len = 64

    cos, sin = precompute_freqs_cis(Dh, max_len)
    xq = torch.randn(1, 1, 1, Dh)
    xk = torch.randn(1, 1, 1, Dh)

    print("=" * 56)
    print("  RoPE 旋转位置编码验证")
    print("=" * 56)

    # ---- 1. 角度表的形状 ----
    print(f"\n[1] 频率表形状")
    print(f"    cos: {tuple(cos.shape)}   sin: {tuple(sin.shape)}")
    print(f"    含义：(最长序列 {max_len}, 维度对数 {Dh//2})")
    assert cos.shape == (max_len, Dh // 2)

    # ---- 2. 位置 0 应该是恒等变换 ----
    print(f"\n[2] 位置 0 的旋转（cos=1, sin=0，应该原样不动）")
    print(f"    位置 0 的 cos 值: {[round(v, 6) for v in cos[0][:4].tolist()]}")
    print(f"    位置 0 的 sin 值: {[round(v, 6) for v in sin[0][:4].tolist()]}")
    q0 = rotate_at(xq, 0, cos, sin)
    assert torch.allclose(q0, xq, atol=1e-5), "位置 0 不该改变向量！"
    print("    ✓ 位置 0 确实没动，跟原始向量完全一致")

    # ---- 3. 旋转不改变长度（正交变换）----
    print(f"\n[3] 旋转是「刚体转动」，长度不该变")
    for pos in [1, 7, 30]:
        before = xq.norm(dim=-1).item()
        after = rotate_at(xq, pos, cos, sin).norm(dim=-1).item()
        print(f"    位置 {pos:>2}: {before:.6f} → {after:.6f}")
        assert abs(before - after) < 1e-4, "长度变了！"
    print("    ✓ 长度保持不变，说明只是转了个角度，没拉伸")

    # ---- 4. 核心：相对位置不变性 ----
    print(f"\n[4] 核心性质：相对距离相同 → 点积相同")
    dot_a = (rotate_at(xq, 5, cos, sin) * rotate_at(xk, 3, cos, sin)).sum(-1)
    dot_b = (rotate_at(xq, 15, cos, sin) * rotate_at(xk, 13, cos, sin)).sum(-1)
    dot_c = (rotate_at(xq, 40, cos, sin) * rotate_at(xk, 38, cos, sin)).sum(-1)
    print(f"    q@5  · k@3   （距离 2）: {dot_a.item():.8f}")
    print(f"    q@15 · k@13  （距离 2）: {dot_b.item():.8f}")
    print(f"    q@40 · k@38  （距离 2）: {dot_c.item():.8f}")
    assert torch.allclose(dot_a, dot_b, atol=1e-4), "相对距离相同，点积却不同！"
    assert torch.allclose(dot_a, dot_c, atol=1e-4)
    print("    ✓ 绝对位置差了十万八千里，只要相对距离是 2，点积就一模一样")

    # ---- 5. 反证：距离不同，点积就不同 ----
    print(f"\n[5] 反证：换个相对距离，点积立刻变")
    raw = (xq * xk).sum(-1)
    d1 = (rotate_at(xq, 5, cos, sin) * rotate_at(xk, 4, cos, sin)).sum(-1)
    d2 = (rotate_at(xq, 5, cos, sin) * rotate_at(xk, 3, cos, sin)).sum(-1)
    d3 = (rotate_at(xq, 5, cos, sin) * rotate_at(xk, 2, cos, sin)).sum(-1)
    print(f"    不旋转（原始）      : {raw.item():.8f}")
    print(f"    距离 1  (q@5,k@4)   : {d1.item():.8f}")
    print(f"    距离 2  (q@5,k@3)   : {d2.item():.8f}")
    print(f"    距离 3  (q@5,k@2)   : {d3.item():.8f}")
    assert abs(d1.item() - d2.item()) > 1e-3, "不同距离的点积应该不同！"
    assert abs(d2.item() - d3.item()) > 1e-3
    print("    ✓ 距离一变，点积就变 —— 位置信息确实被编码进去了")

    # ---- 6. 为什么能这样？看一眼角度表就懂了 ----
    print(f"\n[6] 直观理解：不同维度的「转速」不一样")
    print(f"    拿 head_dim=8 举例，看前 3 个维度对在各位置转了多少度：")
    c8, s8 = precompute_freqs_cis(8, 6)
    import math
    for pos in range(4):
        deg = [round(math.degrees(math.atan2(s8[pos][j].item(), c8[pos][j].item())), 1)
               for j in range(3)]
        print(f"      位置 {pos}: 第0对转 {deg[0]:>7.1f}°   第1对转 {deg[1]:>6.1f}°   第2对转 {deg[2]:>5.1f}°")
    print("    → 第 0 对转得飞快（管近距离），第 2 对转得慢（管远距离），像钟表的秒针和时针")

    print("\n" + "=" * 56)
    print("  RoPE 全部通过")
    print("=" * 56)


if __name__ == "__main__":
    main()
