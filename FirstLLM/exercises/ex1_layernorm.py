r"""
练习 1：把 RMSNorm 改造成 LayerNorm
===================================

（注意开头那个 r：因为下面写了 Windows 路径，
  \U 会被 Python 当成 Unicode 转义符而报错，
  加 r 表示"原样字符串"，路径里的反斜杠就不特殊了）

为什么挑这个练习？
    你已经看懂了 RMSNorm，现在只要"往前再走半步"——
    把当初砍掉的两样东西加回来。

    RMSNorm 砍掉了什么？想一想：
        ① 减均值（中心化）
        ② 偏置 β

    加回来就是 LayerNorm 了。

    改动量：大概 5 行。每行都有提示，不会卡死。

怎么跑：
    先填空，然后在本目录执行：

        C:\Users\DELL\.workbuddy\binaries\python\envs\llm\Scripts\python.exe exercises\ex1_layernorm.py

    程序会拿你的实现跟 PyTorch 官方的 nn.LayerNorm 对比。
    差异 < 1e-6 就算通过。
"""

import torch
import torch.nn as nn


class MyLayerNorm(nn.Module):
    """你的任务：把这个类填完整"""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps

        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # ------------------------------------------------------------
        # TODO 2：实现前向传播，比 RMSNorm 多两步
        #
        #   步骤：
        #     ① 转 float32：          xf = x.float()
        #     ② 算均值：              mean = xf.mean(-1, keepdim=True)
        #     ③ 算方差：              var  = xf.var(-1, keepdim=True, unbiased=False)
        #     ④ 归一化：              xhat = (xf - mean) / torch.sqrt(var + self.eps)
        #     ⑤ 缩放 + 平移：         out  = xhat * ??? + ???
        #     ⑥ 转回原精度：          out.type_as(x)
        #
        #   ⚠️ 两个容易错的点：
        #     • keepdim=True 必须加，否则形状对不上，广播会出错
        #     • var 一定要传 unbiased=False
        #       （PyTorch 默认 unbiased=True 是除以 N-1，而 LayerNorm 是除以 N，
        #         不传的话结果会差一点点，测试过不了）
        # ------------------------------------------------------------
        # 在这里写你的代码
        xf = x.float()

        layernorm = (xf - xf.mean(-1, keepdim=True)) / torch.sqrt(xf.var(-1, keepdim=True, unbiased=False) + self.eps)
        return (layernorm * self.weight + self.bias).type_as(x)
        


# ============================================================
#  以下是测试代码，不用改。填完上面的 TODO 直接跑。
# ============================================================
def main():
    torch.manual_seed(0)
    dim = 16
    eps = 1e-5

    print("=" * 56)
    print("  练习 1：MyLayerNorm vs PyTorch 官方 LayerNorm")
    print("=" * 56)

    try:
        mine = MyLayerNorm(dim, eps)
    except NotImplementedError as e:
        print(f"\n[还没做完] __init__ 部分：{e}")
        return

    official = nn.LayerNorm(dim, eps=eps)

    # 把官方的参数也设成 γ=1、β=0，跟你初始化的一致，才能公平对比
    with torch.no_grad():
        official.weight.fill_(1.0)
        official.bias.fill_(0.0)

    x = torch.randn(2, 4, dim)

    try:
        out_mine = mine(x)
    except NotImplementedError as e:
        print(f"\n[还没做完] forward 部分：{e}")
        return

    out_official = official(x)

    print(f"\n[1] 形状")
    print(f"    输入 {tuple(x.shape)} → 我的输出 {tuple(out_mine.shape)}")
    assert out_mine.shape == x.shape, "形状不对！"
    print("    ✓ 形状正确")

    print(f"\n[2] 跟官方实现逐元素对比")
    diff = (out_mine - out_official).abs().max().item()
    print(f"    最大差异: {diff:.3e}")
    passed = torch.allclose(out_mine, out_official, atol=1e-6)
    print(f"    是否在 1e-6 以内: {passed}")
    assert passed, "结果跟官方不一样，检查一下是不是漏了 minus mean 或者 unbiased=False"
    print("    ✓ 完全一致")

    print(f"\n[3] 验证归一化的效果")
    print(f"    输出均值（应该接近 0）: {out_mine[0, 0].mean().item():.2e}")
    print(f"    输出标准差（应该接近 1）: {out_mine[0, 0].std(unbiased=False).item():.6f}")
    assert abs(out_mine[0, 0].mean().item()) < 1e-5
    assert abs(out_mine[0, 0].std(unbiased=False).item() - 1.0) < 1e-3
    print("    ✓ 均值归零、方差归一 —— 这就是 LayerNorm 的特征")

    print(f"\n[4] 跟 RMSNorm 的差别在哪（顺带复习）")
    print(f"    LayerNorm: 减均值 → 除标准差 → γx̂ + β   （均值精确为 0）")
    print(f"    RMSNorm:   不减均值 → 除均方根 → γx̂      （均值不保证为 0）")
    print(f"    测试 [3] 里均值接近 0，正是 LayerNorm 独有的性质")

    print("\n" + "=" * 56)
    print("  练习 1 通过！你已经能改造现有代码了")
    print("=" * 56)


if __name__ == "__main__":
    main()
