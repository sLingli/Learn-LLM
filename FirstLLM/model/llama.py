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

import math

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

    直觉：把 dim 个数字两两分组，每组当一个「复数」。
         一共 dim/2 组，每组分配一个不同的旋转速度（频率）。
         位置越靠后，转过的角度越大。
    """
    # 第 1 步：给 dim/2 个「维度对」各分配一个旋转频率
    #
    #   arange(0, dim, 2)  →  [0, 2, 4, 6, ...]  共 dim/2 个
    #   除以 dim 后做 theta 的指数：
    #       第 0 组：theta^0     = 1        → 频率 1      （转得最快）
    #       第 1 组：theta^(2/d)            → 频率稍慢
    #       最后组：theta^((d-2)/d) ≈ theta → 频率 1/10000（转得最慢）
    #
    #   生活类比 —— 钟表的三根针：
    #       秒针转得飞快 → 区分「这一分钟内」的精确位置
    #       时针转得极慢 → 表示「大概几点」这种粗略位置
    #   高频维度管近距离的精确位置，低频维度管远距离的粗略位置。
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))

    # 第 2 步：位置序列 [0, 1, 2, ..., end-1]
    t = torch.arange(end, device=freqs.device)

    # 第 3 步：外积 —— 每个位置 × 每个频率 = 该位置该维度转过的角度
    #   t     : (end,)        freqs: (dim/2,)
    #   外积后: (end, dim/2)   每个元素 = 位置 × 频率 = 角度（弧度）
    freqs = torch.outer(t, freqs).float()

    # 第 4 步：角度 → cos 和 sin
    #   为什么要 cos/sin 而不是直接存角度？
    #   因为后面做旋转时全是乘 cos、乘 sin，提前算好省事。
    freqs_cos = torch.cos(freqs)
    freqs_sin = torch.sin(freqs)
    return freqs_cos, freqs_sin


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
         x[..., 0::2] 是实部（第 0、2、4... 位）
         x[..., 1::2] 是虚部（第 1、3、5... 位）
      2. 复数乘法展开：
         新实部 = 实部×cos - 虚部×sin
         新虚部 = 实部×sin + 虚部×cos
      3. 用 stack + flatten 交错拼回原来的形状

    形状怎么变的（最卡人的地方）：
        x       : (B, T, H, Dh)      Dh 是偶数
        x_r     : (B, T, H, Dh/2)    取偶数位
        cos/sin : (T, Dh/2) → (1, T, 1, Dh/2)    靠 reshape_for_broadcast
        out_r   : (B, T, H, Dh/2)    广播相乘
        stack后 : (B, T, H, Dh/2, 2)
        flatten : (B, T, H, Dh)      最后两维合并，交错排布
    """
    # ---- 1. 拆成实部和虚部 ----
    # 先转 float，防止半精度下精度不够
    xq_r = xq.float()[..., 0::2]     # 第 0、2、4... 位 → 实部
    xq_i = xq.float()[..., 1::2]     # 第 1、3、5... 位 → 虚部
    xk_r = xk.float()[..., 0::2]
    xk_i = xk.float()[..., 1::2]

    # ---- 2. 把 (T, Dh/2) 的频率表掰成能广播的形状 (1, T, 1, Dh/2) ----
    freqs_cos = reshape_for_broadcast(freqs_cos, xq_r)
    freqs_sin = reshape_for_broadcast(freqs_sin, xq_r)

    # ---- 3. 复数乘法：(r + i·j) × (cos + sin·j) ----
    # 展开后：
    #   实部 = r·cos - i·sin
    #   虚部 = r·sin + i·cos
    xq_out_r = xq_r * freqs_cos - xq_i * freqs_sin
    xq_out_i = xq_r * freqs_sin + xq_i * freqs_cos
    xk_out_r = xk_r * freqs_cos - xk_i * freqs_sin
    xk_out_i = xk_r * freqs_sin + xk_i * freqs_cos

    # ---- 4. 交错拼回 [r0, i0, r1, i1, ...] ----
    # stack 之后是 (..., Dh/2, 2)，flatten(-2) 把最后两维合并成 Dh
    xq_out = torch.stack([xq_out_r, xq_out_i], dim=-1).flatten(-2)
    xk_out = torch.stack([xk_out_r, xk_out_i], dim=-1).flatten(-2)

    return xq_out.type_as(xq), xk_out.type_as(xk)


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    GQA：把 KV 头复制几份，凑齐到 Q 的头数

    输入：x (B, T, Hk, Dh)，n_rep 是复制倍数
    输出：(B, T, Hk * n_rep, Dh)

    实现提示（记得用 expand 而不是真复制，省显存）：
      x[:, :, :, None, :]  →  (B, T, Hk, 1, Dh)
      .expand(B, T, Hk, n_rep, Dh)
      .reshape(B, T, Hk * n_rep, Dh)

    拿具体数字走一遍，假设 B=2, T=4, Hk=4, Dh=16, n_rep=2：

        x               (2, 4, 4, 16)      4 个 KV 头
        ↓ 插一个维度
                        (2, 4, 4, 1, 16)
        ↓ expand 广播
                        (2, 4, 4, 2, 16)   每个 KV 头变成 2 份（但没真占内存）
        ↓ reshape 合并最后两维
        输出            (2, 4, 8, 16)      8 个头，够 Q 用了

    合并后的对应关系：
        KV头0 → 输出头0、头1
        KV头1 → 输出头2、头3
        KV头2 → 输出头4、头5
        KV头3 → 输出头6、头7
    也就是说：Q头0和Q头1 共用 KV头0，Q头2和Q头3 共用 KV头1……
    """
    bs, slen, n_kv_heads, head_dim = x.shape

    # 一对一时直接返回，省一次无谓的变换
    if n_rep == 1:
        return x

    return (
        # 1. 在头的维度后面插一个长度为 1 的新维度，给复制留位置
        x[:, :, :, None, :]
        # 2. 把这个维度从 1 广播成 n_rep
        #    ⚠️ 关键：expand 是「视图」，它只是让同一块内存看起来被用了多次，
        #       并不会真的把数据复制 n_rep 份！所以这一步几乎不花显存。
        .expand(bs, slen, n_kv_heads, n_rep, head_dim)
        # 3. 把 (n_kv_heads, n_rep) 这两维合并，得到 n_heads
        #    reshape 对不连续的张量会触发真正的拷贝，所以到这一步才占内存
        .reshape(bs, slen, n_kv_heads * n_rep, head_dim)
    )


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
        B, T, _ = x.shape

        # ---- 1. 线性变换：一份输入，投影成三种角色 ----
        # 注意 wk/wv 的输出宽度比 wq 窄（Hk*Dh < H*Dh），这就是 GQA 省参数的地方
        q = self.wq(x)      # (B, T, H  * Dh)
        k = self.wk(x)      # (B, T, Hk * Dh)
        v = self.wv(x)      # (B, T, Hk * Dh)

        # ---- 2. 拆头：把最后一维拆成 (头数, 每头维度) ----
        # view 不改变内存，只是换个方式看待同一块数据
        q = q.view(B, T, self.n_heads, self.head_dim)
        k = k.view(B, T, self.n_kv_heads, self.head_dim)
        v = v.view(B, T, self.n_kv_heads, self.head_dim)

        # ---- 3. 加位置信息：只有 Q 和 K 需要旋转，V 不需要 ----
        # 为什么 V 不转？
        #   因为位置信息最终是通过「Q·K 的点积」起作用的，
        #   V 只负责"搬运内容"，不参与相似度计算。
        q, k = apply_rotary_emb(q, k, freqs_cos, freqs_sin)

        # ---- 4. GQA：KV 头不够，复制补齐到跟 Q 一样多 ----
        k = repeat_kv(k, self.n_rep)
        v = repeat_kv(v, self.n_rep)

        # ---- 5. 把头维度挪到前面，方便做批量矩阵乘法 ----
        # (B, T, H, Dh) → (B, H, T, Dh)
        # 这样最后两维 (T, Dh) 就是标准的矩阵形状
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # ---- 6. 核心公式：softmax(QK^T / sqrt(Dh) + mask) @ V ----
        # QK^T: (B,H,T,Dh) @ (B,H,Dh,T) → (B,H,T,T)
        # 得到的矩阵第 [i][j] 项 = "第 i 个位置对第 j 个位置的关注分数"
        scores = q @ k.transpose(-2, -1)

        # 除以 sqrt(Dh)：Dh 越大点积越大，不缩放的话 softmax 会变成一个尖峰
        scores = scores / math.sqrt(self.head_dim)

        # 加上因果掩码：未来位置是 -inf，softmax 后正好变成 0
        if mask is not None:
            scores = scores + mask

        # softmax 前转 float32，避免半精度下指数运算溢出
        scores = F.softmax(scores.float(), dim=-1).type_as(q)

        # 注意：这里 dropout 的是「注意力权重」，不是特征
        scores = self.dropout(scores)

        # 加权求和：(B,H,T,T) @ (B,H,T,Dh) → (B,H,T,Dh)
        out = scores @ v

        # ---- 7. 拼回头，再过一次输出投影 ----
        # transpose 回来 → (B, T, H, Dh)，再合并最后两维 → (B, T, D)
        # contiguous() 是必须的：transpose 后内存不连续，view 会报错
        out = out.transpose(1, 2).contiguous().view(B, T, -1)
        return self.wo(out)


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
        # 一行就写完：阀门 × 内容，再降维
        #   F.silu(self.w1(x))  →  阀门，值域 (-0.28, +∞)，决定"放行多少"
        #   self.w3(x)          →  内容，真正的信息
        #   两者逐元素相乘       →  被门控后的信息
        #   最后 w2 降回 dim 维
        return self.dropout(self.w2(F.silu(self.w1(x)) * self.w3(x)))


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
        # 第一行：先归一化 → 进注意力 → 结果加回原来的 x
        #   self.attention_norm(x) 在 self.attention(...) 的「里面U
        #   ↑ 这就是 Pre-Norm：归一化在子层之前，残差路径上不经过 Norm
        #   freqs_cos/sin 是 RoPE 的角度表，mask 是因果掩码，原样往下传
        h = x + self.attention(self.attention_norm(x), freqs_cos, freqs_sin, mask)

        # 第二行：再归一化 → 进前馈网络 → 结果加回 h
        out = h + self.feed_forward(self.ffn_norm(h))

        return out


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

        # ---- ① 权重共享 ----
        # 让「输入词表」和「输出层」用同一块权重。
        # LLaMA 全系都这么干，直接省掉 vocab_size × dim 个参数。
        # 直觉：反正都是在做"token ↔ 向量"的映射，共用一份就够了。
        #   注意是「赋值」不是「复制」——两个名字指向同一个张量，
        #   训练时更新一次，两边同时变。
        self.tok_embeddings.weight = self.output.weight

        # ---- ② RoPE 的角度表 ----
        # 这些是提前算好的常量，**不参与训练**，所以用 register_buffer 而不是 Parameter。
        # 区别：
        #   Parameter      → 会被优化器更新，算进参数量
        #   register_buffer → 不会被更新，但会跟着 model.to("cuda") 一起搬家
        #
        # persistent=False 表示不写进 state_dict。
        # 反正随时能从配置重新算出来，存了只会让模型文件白白变大。
        freqs_cos, freqs_sin = precompute_freqs_cis(
            cfg.head_dim, cfg.max_seq_len, cfg.rope_theta
        )
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

        # ---- ③ 因果掩码 ----
        # 上三角（不含对角线）全是 -inf，其余是 0。
        # 加到 attention 分数上之后，softmax 会给"未来位置"分配 0 权重 —— 看不见未来。
        #
        # 为什么不每次 forward 现算？
        #   它是固定的，跟输入无关。算一次存下来，省时间。
        mask = torch.full((cfg.max_seq_len, cfg.max_seq_len), float("-inf"))
        mask = torch.triu(mask, diagonal=1)
        # 补两个维度 → (1, 1, T, T)，这样能广播到 attention 的 (B, H, T, T)
        self.register_buffer("mask", mask[None, None, :, :], persistent=False)

    def forward(self, tokens, targets=None, loss_mask=None):
        """
        tokens:    (B, T)         输入的 token id
        targets:   (B, T)         训练时传，要预测的下一个 token；生成时传 None
        loss_mask: (B, T)         1 = 这个位置算 loss，0 = 不算（padding 位置）

        返回：
            只传 tokens            → logits (B, T, vocab_size)
            传了 targets           → (logits, loss)
        """
        B, T = tokens.shape

        # ---- ① 查词表：token id → 向量 ----
        h = self.tok_embeddings(tokens)      # (B, T) → (B, T, dim)
        h = self.dropout(h)

        # ---- ② 从 buffer 里取出本次需要的部分 ----
        # 不用整个 max_seq_len，按实际序列长度 T 切片就够，省计算
        freqs_cos = self.freqs_cos[:T]                  # (T, head_dim/2)
        freqs_sin = self.freqs_sin[:T]
        mask = self.mask[:, :, :T, :T]                  # (1, 1, T, T)

        # ---- ③ 一层层往上堆 ----
        for layer in self.layers:
            h = layer(h, freqs_cos, freqs_sin, mask)

        # ---- ④ 最终归一化 + 投影回词表 ----
        h = self.norm(h)
        logits = self.output(h)                          # (B, T, vocab_size)

        # ---- ⑤ 要算 loss 的话 ----
        if targets is None:
            return logits

        # cross_entropy 要求输入端是 (N, C) 的形状，所以要展平：
        #   logits (B, T, V) → (B*T, V)
        #   targets (B, T)   → (B*T,)
        # 用 reduction="none" 先算出每个位置的 loss，再手动加权平均，
        # 这样才能用上 loss_mask（padding 的位置不该算 loss）
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            targets.reshape(-1),
            reduction="none",
        )

        if loss_mask is not None:
            mask_flat = loss_mask.reshape(-1).float()
            loss = loss * mask_flat                    # padding 位置乘 0
            # 除以「真实 token 数」而不是总长度 —— 否则 padding 越多，
            # loss 显得越小，会误导你判断训练效果
            loss = loss.sum() / mask_flat.sum().clamp(min=1.0)
        else:
            loss = loss.mean()

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None,
                 repetition_penalty=1.0):
        """
        自回归生成：一个 token 一个 token 往外吐

        idx:        (B, T) 起始 token
        temperature: 越小越保守，越大越随机
        top_k:      只在概率最高的 k 个里挑，避免抽到乱七八糟的
        repetition_penalty:
                    重复惩罚。1.0 = 不惩罚；>1.0 = 已经出现过的词会被降分。
                    常用 1.1 ~ 1.3，太大会导致语句不通顺。
        """
        for _ in range(max_new_tokens):
            # ---- ① 截断 ----
            # 模型最长只能看 max_seq_len 个 token，超出就只保留最近的一段
            idx_cond = idx[:, -self.cfg.max_seq_len:]

            # ---- ② 前向，但要的是「最后一个位置」的预测 ----
            # 因为自回归生成时，我们只关心"下一个 token 是什么"，
            # 前面位置的预测早就用不上了
            logits = self(idx_cond)              # (B, T, V)
            logits = logits[:, -1, :]            # (B, V)  只取最后一个位置

            # ---- ③ 重复惩罚 ----
            # 思路：把「在这句话里已经出现过的 token」的分数压低，
            #       逼模型去选没说过的话。
            #
            # 为什么正负分要分开处理？
            #   正分：除以 penalty → 变小（比如 4.0 / 1.2 = 3.33）
            #   负分：乘 penalty   → 变得更负（比如 -2.0 × 1.2 = -2.4）
            #   如果统一除以 penalty，负分反而会被"抬上来"，效果就反了。
            if repetition_penalty != 1.0:
                for b in range(idx.size(0)):
                    seen = torch.unique(idx[b])          # 这条序列里出现过的 token
                    score = logits[b, seen]
                    logits[b, seen] = torch.where(
                        score < 0,
                        score * repetition_penalty,
                        score / repetition_penalty,
                    )

            # ---- ④ 温度 ----
            # 除以 temperature：
            #   temperature < 1 → logits 被放大 → 概率分布更尖锐 → 更保守
            #   temperature > 1 → logits 被压平 → 分布更均匀 → 更随机
            logits = logits / temperature

            # ---- ⑤ top_k 过滤 ----
            # 只在概率最高的 k 个候选里挑，其余直接设成 -inf（softmax 后变 0）
            # 作用：避免偶尔抽到概率极低的离谱 token
            if top_k is not None:
                k = min(top_k, logits.size(-1))
                v, _ = torch.topk(logits, k)
                # v[:, [-1]] 是第 k 大的那个值，比它小的全部踢掉
                logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))

            # ---- ⑥ 转成概率并采样 ----
            # 注意这里不是取 argmax（那样每次结果都一样，很死板），
            # 而是按概率「掷骰子」，所以同样的问题每次回答会略有不同
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)   # (B, 1)

            # ---- ⑦ 把新 token 接到序列末尾，进入下一轮 ----
            idx = torch.cat((idx, idx_next), dim=1)

        return idx

    def count_parameters(self) -> int:
        """数一下有多少参数"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
