"""
找茬练习：这段 DecoderLayer 里埋了 3 个 bug
============================================

规则
----
1. 一共 3 个 bug
2. **全部都不会让程序报错** —— 模型照样能跑通、能出结果，只是效果变差
   （这正是最危险的一类 bug：机器测不出来，只能靠人读出来）
3. 对照物：`model/llama.py` 里的 DecoderLayer（**第 365~393 行**）

怎么找
------
把下面这个类和 `llama.py` 里的正确版本**逐行对照**。
每一行都问自己一句话：

    "这行，跟正确的比，有区别吗？"

不要跳着看。一行一行来。差一个字母也是差别。

找到之后不用改代码，直接告诉我：
    大概第几行、错在哪、为什么错

自己去 `model/llama.py` 里翻正确的版本来对照 —— 这个动作本身就是练习的一部分。
"""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.llm_config import ModelConfig
from model.llama import Attention, FeedForward, RMSNorm


class BuggyDecoderLayer(nn.Module):
    """把这个跟 llama.py 里的版本对照，找出 3 处不同"""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attention = Attention(cfg)
        self.feed_forward = FeedForward(cfg)
        self.attention_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.ffn_norm = RMSNorm(cfg.dim, cfg.norm_eps)

    def forward(self, x, freqs_cos, freqs_sin, mask=None):
        h = self.attention(self.attention_norm(x), freqs_sin, freqs_cos, mask)
        out = h + self.feed_forward(self.attention_norm(h))
        return out


# ============================================================
# 下面这段你可以跑，看看会怎样
# ============================================================
if __name__ == "__main__":
    torch.manual_seed(0)
    cfg = ModelConfig(dim=64, n_layers=2, n_heads=8, n_kv_heads=4,
                      vocab_size=1000, max_seq_len=64)

    layer = BuggyDecoderLayer(cfg)
    layer.eval()

    B, T = 1, 8
    x = torch.randn(B, T, cfg.dim)

    from model.llama import precompute_freqs_cis
    cos, sin = precompute_freqs_cis(cfg.head_dim, T)
    mask = torch.triu(torch.full((T, T), float("-inf")), diagonal=1)[None, None, :, :]

    with torch.no_grad():
        out = layer(x, cos, sin, mask)

    print("输入形状:", tuple(x.shape))
    print("输出形状:", tuple(out.shape))
    print()
    print("看出来了吗 —— 它跑通了，没报任何错。")
    print("但那 3 个 bug 都在，模型会悄悄变差。")
