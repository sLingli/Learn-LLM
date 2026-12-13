"""
验证 repeat_kv（GQA 分组查询注意力）
====================================

跑法（在项目根目录）：
    python tests/test_gqa.py

这个函数只干一件事：把 KV 头从 4 个「变」成 8 个，凑齐给 Q 用。
测试重点验证两件事：
    1. 变的形状对不对、内容对不对
    2. expand 阶段是不是真的没多占内存（这是 GQA 省显存的关键）
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.llama import repeat_kv


def main():
    torch.manual_seed(0)
    B, T, Hk, Dh = 2, 4, 4, 16      # batch=2, 序列=4, KV头=4, 每头16维
    n_rep = 2                        # 每个 KV 头复制 2 份

    x = torch.randn(B, T, Hk, Dh)

    print("=" * 56)
    print("  repeat_kv（GQA）验证")
    print("=" * 56)

    # ---- 1. 形状变换 ----
    out = repeat_kv(x, n_rep)
    print(f"\n[1] 形状变换")
    print(f"    输入: {tuple(x.shape)}   （4 个 KV 头）")
    print(f"    输出: {tuple(out.shape)}  （8 个头，够 Q 用了）")
    assert out.shape == (B, T, Hk * n_rep, Dh), "形状不对！"
    print("    ✓ 头数从 4 变成了 8")

    # ---- 2. n_rep=1 时应该原样返回 ----
    same = repeat_kv(x, 1)
    print(f"\n[2] n_rep=1（不用复制时）")
    print(f"    返回的是不是同一个对象: {same is x}")
    assert same is x, "n_rep=1 应该直接返回原张量！"
    print("    ✓ 直接原样返回，不做无用功")

    # ---- 3. 内容对不对：谁复制给了谁 ----
    print(f"\n[3] 复制对应关系（重点）")
    print(f"    KV头0 应该变成 输出头0 和 头1")
    print(f"    KV头1 应该变成 输出头2 和 头3")
    for k in range(Hk):
        ok = True
        for r in range(n_rep):
            target = out[:, :, k * n_rep + r, :]
            if not torch.allclose(target, x[:, :, k, :]):
                ok = False
        status = "✓" if ok else "✗"
        print(f"    {status} KV头{k} → 输出头{k*n_rep}~{k*n_rep+n_rep-1}")
        assert ok, f"KV头{k} 复制错了！"
    print("    ✓ 全部正确，前 n_rep 个 Q 头共用第一个 KV 头，以此类推")

    # ---- 4. 关键：expand 阶段真的没多占内存吗？----
    print(f"\n[4] expand 的省内存魔法")
    base_bytes = x.numel() * x.element_size()
    print(f"    原始张量占内存: {base_bytes} 字节")

    # 手动复现中间步骤，看看 expand 之后内存有没有变
    expanded = x[:, :, :, None, :].expand(B, T, Hk, n_rep, Dh)
    print(f"    expand 后逻辑元素数: {expanded.numel()}（是原来的 {n_rep} 倍）")
    print(f"    但底层内存指针是否相同: "
          f"{expanded.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()}")
    assert expanded.untyped_storage().data_ptr() == x.untyped_storage().data_ptr(), \
        "expand 应该共享内存才对！"
    print("    ✓ 逻辑上复制了 2 倍，物理上还是同一块内存 —— 这就是 GQA 省显存的原因")

    # reshape 之后才会真的分配新内存
    print(f"\n[5] 那 reshape 之后呢？")
    print(f"    reshape 后内存指针是否相同: "
          f"{out.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()}")
    print("    → False。因为 reshape 需要连续内存，会触发一次真正的拷贝。")
    print("    → 所以 repeat_kv 本身并没省内存！GQA 省的是另外两处，见下。")

    # ---- 6. 算笔账：GQA 到底省了多少 ----
    print(f"\n[6] 算笔账（推理时 KV Cache）")
    n_layers, seq_len, bytes_per = 8, 512, 2       # 8层、512长度、bf16
    for name, kv_heads in [("MHA", 8), ("GQA", 4), ("MQA", 1)]:
        cache = 2 * B * seq_len * kv_heads * Dh * n_layers * bytes_per
        print(f"    {name}（{kv_heads} 个 KV 头）: {cache/1024/1024:.1f} MB")
    print("    → head_dim=16 时差距看着小，但真实模型 dim=512、32 层时，")
    print("      头数减半就是几百 MB 的差距，长文本生成时尤其明显。")

    print("\n" + "=" * 56)
    print("  repeat_kv 全部通过")
    print("=" * 56)


if __name__ == "__main__":
    main()
