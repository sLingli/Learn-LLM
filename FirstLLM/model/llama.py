"""
模型本体：一个迷你 LLaMA
========================

这个文件是整个项目的核心。里面每个模块你都已经学过了：

    RMSNorm      →  归一化，只缩放不减均值
    RoPE         →  旋转位置编码
    GQA          →  分组查询注意力，KV 头比 Q 头少
    SwiGLU       →  三层门控前馈网络
    Pre-Norm     →  归一化放在子层前面

每个函数下面都写了「输入什么形状 → 输出什么形状」，
照着形状提示填代码，不容易迷路。

形状记号：
    B = batch_size（一次喂几条）
    T = 序列长度（每条多少个 token）
    D = dim（模型宽度）
    H = n_heads（查询头数）
    Hk = n_kv_heads（键值头数）
    Dh = head_dim = D // H（每个头多少维）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

from config.llm_config import ModelConfig


class RMSNorm(nn.Module):
    """
    RMSNorm：只缩放，不减均值

    公式：out = x / sqrt(mean(x²) + eps) * weight

    输入：(*, D)      任意形状，最后一维是 D
    输出：(*, D)      形状不变

    实现提示：
      1. x.pow(2).mean(-1, keepdim=True) 求均方
      2. torch.rsqrt() 开根号取倒数
      3. 乘回 x，再乘可学习参数 weight
      4. 注意先用 float() 算再 type_as(x) 转回去，防止精度问题
    """

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))   # 只有缩放，没有偏置 β

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. 先转成 float32 再算。
        #    用 bf16/fp16 训练时，x² 可能超出半精度能表示的范围（溢出），
        #    所以先在 float32 下算完，再转回原来的精度。
        xf = x.float()

        # 2. 算均方根的倒数：1 / sqrt(mean(x²) + eps)
        #    - x.pow(2)                 每个元素平方
        #    - .mean(-1, keepdim=True)  沿最后一维求平均
        #      keepdim 是关键：不加它，形状会从 (B,T,D) 变成 (B,T)，
        #      后面就没法跟 x 广播相乘了
        #    - torch.rsqrt()            reciprocal sqrt，开根号再取倒数，一步到位
        #    - + self.eps              防止分母为 0
        rms_inv = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)

        # 3. 归一化，转回原精度，再乘可学习的缩放因子
        return (xf * rms_inv).type_as(x) * self.weight


# ============================================================
# RoPE 旋转位置编码
# ============================================================

def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0):
    """
    预先算好每个位置、每个维度要转多少角度

    参数：
        dim: head_dim（注意是每个头的维度，不是 D）
        end: 最大序列长度
    返回：
        cos, sin，形状都是 (end, dim // 2)

    实现提示：
      1. freqs = 1.0 / (theta ** (arange(0, dim, 2)[:dim//2] / dim))
      2. t = arange(end)
      3. freqs = outer(t, freqs)   外积 → (end, dim//2)
      4. 返回 cos(freqs), sin(freqs)
    """
    # TODO: 在这里实现
    raise NotImplementedError()


def reshape_for_broadcast(freqs_cis: torch.Tensor, x: torch.Tensor):
    """
    把 (T, Dh/2) 的频率掰成能跟 x 广播的形状

    输入：freqs_cis (T, Dh/2)，x (B, T, H, Dh/2)
    输出：(1, T, 1, Dh/2)
    """
    ndim = x.ndim
    shape = [d if i == 1 or i == ndim - 1 else 1 for i, d in enumerate(x.shape)]
    return freqs_cis.view(shape)


def apply_rotary_emb(xq: torch.Tensor, xk: torch.Tensor,
                     freqs_cos: torch.Tensor, freqs_sin: torch.Tensor):
    """
    把旋转作用到 Q、K 上

    输入：xq, xk 形状都是 (B, T, H, Dh)
    输出：旋转后的 xq, xk，形状不变

    核心思路（这是全项目最绕的地方，慢慢来）：
      1. 把最后一维的相邻两个数字当成一对「实部 + 虚部」
         x[..., 0::2] 是实部，x[..., 1::2] 是虚部
      2. 复数乘法展开：
         新实部 = 实部×cos - 虚部×sin
         新虚部 = 实部×sin + 虚部×cos
      3. 用 stack + flatten 交错拼回原来的形状
    """
    # TODO: 在这里实现
    raise NotImplementedError()


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    GQA：把 KV 头复制几份，凑齐到 Q 的头数

    输入：x (B, T, Hk, Dh)，n_rep 是复制倍数
    输出：(B, T, Hk * n_rep, Dh)

    实现提示（记得用 expand 而不是真复制，省显存）：
      x[:, :, :, None, :]  →  (B, T, Hk, 1, Dh)
      .expand(B, T, Hk, n_rep, Dh)
      .reshape(B, T, Hk * n_rep, Dh)
    """
    # TODO: 在这里实现
    raise NotImplementedError()


# ============================================================
# 注意力
# ============================================================

class Attention(nn.Module):
    """
    分组查询注意力（GQA）+ RoPE

    forward 输入：x (B, T, D)，freqs_cos/sin (T, Dh/2)，mask (T, T)
    forward 输出：(B, T, D)

    七个步骤：
      1. 线性变换得到 Q、K、V（注意 K/V 的输出宽度是 Hk*Dh，比 Q 窄）
      2. 拆头 reshape
      3. 给 Q、K 加 RoPE（V 不加！位置信息已经在 QK 点积里了）
      4. repeat_kv 把 K、V 补齐到 H 个头
      5. transpose 把头维度挪到前面 → (B, H, T, Dh)
      6. 核心公式：softmax(QK^T / sqrt(Dh) + mask) @ V
      7. 拼回头，过 wo 输出
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.n_rep = cfg.n_rep

        self.wq = nn.Linear(cfg.dim, cfg.n_heads * cfg.head_dim, bias=False)
        self.wk = nn.Linear(cfg.dim, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.wv = nn.Linear(cfg.dim, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.dim, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x, freqs_cos, freqs_sin, mask=None):
        # TODO: 照上面七步实现
        raise NotImplementedError()


# ============================================================
# 前馈网络
# ============================================================

class FeedForward(nn.Module):
    """
    SwiGLU 三层门控 FFN

    公式：out = W2( SiLU(W1 x) ⊙ (W3 x) )
                      ↑阀门      ↑内容

    输入：(B, T, D)      输出：(B, T, D)
    中间隐藏层宽度是 hidden_dim ≈ 2.67 × D
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.w1 = nn.Linear(cfg.dim, cfg.hidden_dim, bias=False)      # 阀门
        self.w2 = nn.Linear(cfg.hidden_dim, cfg.dim, bias=False)      # 降维
        self.w3 = nn.Linear(cfg.dim, cfg.hidden_dim, bias=False)      # 内容
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        # TODO: 一行就能写完，F.silu 是现成的
        raise NotImplementedError()


# ============================================================
# Decoder Layer 与完整模型
# ============================================================

class DecoderLayer(nn.Module):
    """
    一层 Decoder Layer，Pre-Norm 结构：

        h   = x + Attention(RMSNorm(x))
        out = h + FFN(RMSNorm(h))

    注意归一化在「子层之前」，这是 Pre-Norm，梯度有直通路径。
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attention = Attention(cfg)
        self.feed_forward = FeedForward(cfg)
        self.attention_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.ffn_norm = RMSNorm(cfg.dim, cfg.norm_eps)

    def forward(self, x, freqs_cos, freqs_sin, mask=None):
        # TODO: 两行，注意 Pre-Norm 的顺序
        raise NotImplementedError()


class MiniLLaMA(nn.Module):
    """
    完整模型：词嵌入 → N 层 Decoder → 最终归一化 → 输出层

    forward(tokens) 输入：(B, T) 的 token id
    forward(tokens) 输出：(B, T, vocab_size) 的 logits

    ⚠️ 两个容易忘的细节：
      1. 因果掩码：用 torch.triu 生成上三角为 -inf 的矩阵，
         防止模型偷看未来的 token。这个 mask 在 __init__ 里生成一次就够。
      2. 权重共享：tok_embeddings.weight = output.weight
         省一半参数，LLaMA 全系都这么干。
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg

        self.tok_embeddings = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.dropout = nn.Dropout(cfg.dropout)
        self.layers = nn.ModuleList([DecoderLayer(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.output = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)

        # TODO: 权重共享，把这两行接起来
        # TODO: 用 register_buffer 注册 RoPE 的 cos/sin（它们不是参数，不参与训练）
        # TODO: 生成因果掩码

    def forward(self, tokens, targets=None):
        """
        tokens:  (B, T)
        targets: (B, T) 训练时传，用来算 loss；生成时传 None

        返回：logits (B, T, vocab_size)，如果传了 targets 则再返回 loss
        """
        # TODO: 查嵌入 → 过 N 层 → 最终 norm → 输出层
        # TODO: 如果 targets 不为 None，用 F.cross_entropy 算 loss
        #       注意要把 (B,T,V) 和 (B,T) 展平成 (B*T, V) 和 (B*T)
        raise NotImplementedError()

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        自回归生成：一个 token 一个 token 往外吐

        idx:        (B, T) 起始 token
        temperature: 越小越保守，越大越随机
        top_k:      只在概率最高的 k 个里挑，避免抽到乱七八糟的
        """
        # TODO: 循环 max_new_tokens 次
        #   1. 截断到 max_seq_len
        #   2. forward 拿到 logits，只取最后一个位置
        #   3. 除以 temperature，可选 top_k 过滤
        #   4. softmax 成概率，torch.multinomial 抽样
        #   5. 拼回序列
        raise NotImplementedError()

    def count_parameters(self) -> int:
        """数一下有多少参数"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
