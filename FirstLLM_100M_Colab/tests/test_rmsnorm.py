"""
验证 RMSNorm 写得对不对
========================

跑法（在项目根目录）：
    python tests/test_rmsnorm.py

为什么要写测试？
    深度学习的代码有个特点：写错了往往不报错，只是效果差一点。
    比如 RMSNorm 忘了开根号，模型照样能训，就是收敛慢一点——
    这种 bug 最难查。所以每个模块写完就验证，能省后面几小时的麻烦。
"""

import os
import sys

import torch

# 把项目根目录加进搜索路径，这样能 import 到 config 和 model
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.llama import RMSNorm


def main():
    torch.manual_seed(0)
    d = 8
    norm = RMSNorm(d)
    x = torch.randn(2, 4, d)          # (B=2, T=4, D=8)

    print("=" * 52)
    print("  RMSNorm 验证")
    print("=" * 52)

    # ---- 检查 1：形状不变 ----
    out = norm(x)
    print(f"\n[1] 形状")
    print(f"    输入 {tuple(x.shape)}  →  输出 {tuple(out.shape)}")
    assert out.shape == x.shape, "形状变了！"
    print("    ✓ 形状保持不变")

    # ---- 检查 2：归一化后 RMS 应该等于 1 ----
    #
    # ⚠️ 注意：eps 会让结果略小于 1！
    #    因为 rms_out = sqrt(m / (m + eps))，m 是 mean(x²)。
    #    m 越小，偏差越大。这不是 bug，是防除零必须付的代价。
    #    所以下面用 eps=0 的实例做精确验证，另外单独验证 eps 的影响。
    norm_exact = RMSNorm(d, eps=0.0)      # 精确版，没有 eps 干扰
    out = norm_exact(x)
    rms = out.float().pow(2).mean(-1).sqrt()
    print(f"\n[2] 归一化效果（weight 全为 1，eps=0 精确验证）")
    print(f"    输出各位置的 RMS: {[round(v, 8) for v in rms[0].tolist()]}")
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-6), "RMS 不等于 1！"
    print("    ✓ 每个位置的 RMS 都被精确拉到了 1")

    # ---- 检查 2b：默认 eps 会带来多大偏差？----
    out_e = norm(x)                        # norm 用的是默认 eps=1e-5
    rms_e = out_e.float().pow(2).mean(-1).sqrt()
    m = x.pow(2).mean(-1)
    theory = (m / (m + 1e-5)).sqrt()       # 理论值 sqrt(m/(m+eps))
    print(f"\n[2b] eps 引入的偏差（验证实现跟理论一致）")
    print(f"    实测: {[f'{v:.8f}' for v in rms_e[0].tolist()]}")
    print(f"    理论: {[f'{v:.8f}' for v in theory[0].tolist()]}")
    assert torch.allclose(rms_e, theory, atol=1e-6), "实现跟理论公式对不上！"
    print("    ✓ 实测与理论吻合，说明代码写的就是 RMSNorm 公式")

    # ---- 检查 3：weight 确实在起作用 ----
    with torch.no_grad():
        norm_exact.weight.fill_(2.0)
    out2 = norm_exact(x)
    rms2 = out2.float().pow(2).mean(-1).sqrt()
    print(f"\n[3] 可学习缩放（把 weight 全设成 2）")
    print(f"    此时 RMS: {[round(v, 8) for v in rms2[0].tolist()]}")
    assert torch.allclose(rms2, torch.full_like(rms2, 2.0), atol=1e-6)
    print("    ✓ weight 生效，RMS 跟着变成 2")

    # ---- 检查 4：只改长度，不改方向 ----
    # 这是 RMSNorm 的关键性质，对 attention 很重要
    with torch.no_grad():
        norm_exact.weight.fill_(1.0)
    out3 = norm_exact(x)
    cos = torch.nn.functional.cosine_similarity(x, out3, dim=-1)
    print(f"\n[4] 方向保持性（RMSNorm 的隐藏特性）")
    print(f"    输入与输出的余弦相似度: {[round(v, 6) for v in cos[0].tolist()]}")
    assert torch.allclose(cos, torch.ones_like(cos), atol=1e-5), "方向被改变了！"
    print("    ✓ 相似度为 1，向量方向完全没变，只改了长度")

    # ---- 对比：LayerNorm 会改变方向 ----
    ln = torch.nn.LayerNorm(d)
    with torch.no_grad():
        ln.weight.fill_(1.0)
        ln.bias.fill_(0.0)
    out_ln = ln(x)
    cos_ln = torch.nn.functional.cosine_similarity(x, out_ln, dim=-1)
    print(f"\n[5] 对比 LayerNorm（同样把 weight 设 1、bias 设 0）")
    print(f"    余弦相似度: {[round(v, 6) for v in cos_ln[0].tolist()]}")
    print("    ↑ 明显小于 1，说明 LayerNorm 因为减了均值，把方向掰弯了")

    print("\n" + "=" * 52)
    print("  RMSNorm 全部通过")
    print("=" * 52)


if __name__ == "__main__":
    main()
