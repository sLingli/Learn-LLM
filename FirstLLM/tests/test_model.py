"""
完整模型验证 —— 第一次跑真正的 forward
======================================

跑法（在项目根目录）：
    .\run_test.bat model

这里有个最重要的检查项，叫 **loss 初始值 sanity check**：

    模型还没训练时，所有权重都是随机的，它对每个词的预测应该是"均匀"的。
    均匀分布下，交叉熵 loss 恰好等于 ln(词表大小)。
    词表 1000 时，ln(1000) ≈ 6.91

    如果你算出 loss ≈ 6.91，说明模型结构一切正常。
    如果差很远，说明某处实现有问题 —— 这是判断模型写没写对的最快方法。
"""

import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.llm_config import ModelConfig
from model.llama import MiniLLaMA


def main():
    torch.manual_seed(0)

    cfg = ModelConfig(
        dim=64, n_layers=2, n_heads=8, n_kv_heads=4,
        vocab_size=1000, max_seq_len=64,
    )
    model = MiniLLaMA(cfg)
    model.eval()

    print("=" * 58)
    print("  MiniLLaMA 完整模型验证")
    print("=" * 58)
    print(f"  配置: dim={cfg.dim}, {cfg.n_layers}层, "
          f"{cfg.n_heads}个Q头/{cfg.n_kv_heads}个KV头, 词表{cfg.vocab_size}")

    # ---- 1. 参数量 ----
    n_params = model.count_parameters()
    hidden = cfg.hidden_dim
    expect = (cfg.vocab_size * cfg.dim                              # 词表（共享，只算一次）
              + cfg.n_layers * (3 * cfg.dim ** 2                    # 注意力 wq/wk/wv/wo
                                + 3 * cfg.dim * hidden              # SwiGLU 三层
                                + 2 * cfg.dim)                      # 每层两个 RMSNorm
              + cfg.dim)                                            # 最后还有一层 RMSNorm
    print(f"\n[1] 参数量")
    print(f"    实测: {n_params:,}")
    print(f"    公式: {expect:,}")
    assert n_params == expect, "参数量跟公式对不上！"
    print("    ✓ 一致。两个细节：")
    print("      • 词表那部分只算了一次 —— 因为权重共享")
    print(f"      • 最后单独加了一个 {cfg.dim} —— 模型末尾还有一层 RMSNorm，别漏")

    # ---- 2. 权重共享 ----
    print(f"\n[2] 权重共享验证")
    same_mem = (model.tok_embeddings.weight.data_ptr()
                == model.output.weight.data_ptr())
    print(f"    输入词表和输出层是同一块内存吗: {same_mem}")
    assert same_mem is True or same_mem == True, "权重没共享！"
    print("    ✓ 是同一块内存。训练时更新一次，两边同时变，省一半参数")

    # ---- 3. forward 形状 ----
    B, T = 2, 16
    tokens = torch.randint(0, cfg.vocab_size, (B, T))
    logits = model(tokens)
    print(f"\n[3] 前向传播")
    print(f"    输入 tokens {tuple(tokens.shape)} → logits {tuple(logits.shape)}")
    assert logits.shape == (B, T, cfg.vocab_size)
    print(f"    ✓ 每个位置都输出了 {cfg.vocab_size} 个词的打分")

    # ---- 4. 最重要的：loss 初始值 ----
    targets = torch.randint(0, cfg.vocab_size, (B, T))
    _, loss = model(tokens, targets)
    expected_loss = math.log(cfg.vocab_size)
    print(f"\n[4] loss 初始值 sanity check（最关键）")
    print(f"    实测 loss:     {loss.item():.4f}")
    print(f"    理论值 ln({cfg.vocab_size}): {expected_loss:.4f}")
    print(f"    偏差:          {abs(loss.item()-expected_loss):.4f}")
    assert abs(loss.item() - expected_loss) < 0.15, \
        "loss 偏离理论值太多，模型某处可能有问题！"
    print("    ✓ 吻合！说明随机初始化下模型输出接近均匀分布，结构正确")

    # ---- 5. loss_mask 生效吗 ----
    print(f"\n[5] loss_mask（padding 位置不算 loss）")
    mask_all = torch.ones(B, T)
    mask_half = torch.ones(B, T)
    mask_half[:, T // 2:] = 0                    # 后半段当 padding
    _, loss_full = model(tokens, targets, mask_all)
    _, loss_half = model(tokens, targets, mask_half)
    print(f"    全部位置算 loss:     {loss_full.item():.4f}")
    print(f"    只算前一半位置:      {loss_half.item():.4f}")
    assert loss_full.item() != loss_half.item(), "mask 没生效！"
    print("    ✓ 两种设置结果不同，说明 loss_mask 真的在起作用")

    # ---- 6. 因果性（完整模型层面再验一次）----
    print(f"\n[6] 因果性（完整模型）")
    t2 = tokens.clone()
    t2[:, 8:] = torch.randint(0, cfg.vocab_size, (B, T - 8))   # 改掉后半段
    out_a = model(tokens)
    out_b = model(t2)
    same = torch.allclose(out_a[:, :8], out_b[:, :8], atol=1e-5)
    print(f"    改掉位置 8 之后的输入，前 8 个位置的输出变了吗: {not same}")
    assert same, "模型偷看了未来！"
    print("    ✓ 没变，因果掩码在完整模型里也生效")

    # ---- 7. 生成 ----
    print(f"\n[7] 自回归生成")
    prompt = torch.randint(0, cfg.vocab_size, (1, 4))
    out = model.generate(prompt, max_new_tokens=10, temperature=1.0, top_k=5)
    print(f"    起始长度 {prompt.shape[1]} → 生成后 {out.shape[1]}")
    assert out.shape == (1, 4 + 10)
    assert out.shape[1] == prompt.shape[1] + 10
    print("    ✓ 长度正确增加，生成流程跑通（内容是随机的，因为还没训练）")

    print("\n" + "=" * 58)
    print("  完整模型全部通过 —— 你的 MiniLLaMA 造好了")
    print("=" * 58)


if __name__ == "__main__":
    main()
