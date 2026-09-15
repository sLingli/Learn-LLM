"""
模型与训练的全部超参数，集中放在这里
=====================================

为什么要单独一个文件？
  改配置的时候不用翻代码。想试试"层数是 8 层好还是 12 层好"，
  只改这里一个数字就行，其他文件一行都不用动。

使用方式：
  from config.llm_config import ModelConfig, TrainConfig
  model = MiniLLaMA(ModelConfig())
"""

from dataclasses import dataclass


@dataclass
class ModelConfig:
    """模型结构参数 —— 决定模型长什么样、有多大"""

    # ---- 主体结构（跟你的 4GB 显存对齐过）----
    dim: int = 512              # 模型宽度，每个 token 用多少个数字表示
    n_layers: int = 8           # 叠几层 Decoder Layer
    n_heads: int = 8            # 查询头数量（Q 的头）
    n_kv_heads: int = 4         # 键值头数量（K/V 的头）—— 比 n_heads 少就是 GQA
    vocab_size: int = 16000     # 词表大小，要跟分词器训练时设的一致！
    max_seq_len: int = 512      # 最长能处理多少个 token
    dropout: float = 0.0        # 丢弃率，小模型一般设 0

    # ---- 细节开关 ----
    multiple_of: int = 64       # FFN 隐藏层宽度补齐到 64 的倍数（GPU 更快）
    norm_eps: float = 1e-5      # RMSNorm 里防止除以 0 的小常数
    rope_theta: float = 10000.0 # RoPE 的旋转基数

    def __post_init__(self):
        # 自动检查：KV 头数必须能被查询头数整除，否则 GQA 没法分组
        assert self.n_heads % self.n_kv_heads == 0, \
            f"n_heads({self.n_heads}) 必须能整除 n_kv_heads({self.n_kv_heads})"
        assert self.dim % self.n_heads == 0, \
            f"dim({self.dim}) 必须能整除 n_heads({self.n_heads})"

    @property
    def head_dim(self) -> int:
        """每个头分到多少维"""
        return self.dim // self.n_heads

    @property
    def n_rep(self) -> int:
        """GQA：每个 KV 头要复制几份给 Q 头用"""
        return self.n_heads // self.n_kv_heads

    @property
    def hidden_dim(self) -> int:
        """
        SwiGLU 的隐藏层宽度。

        推导（还记得吗）：
          原版两层 FFN 参数量 = 4d² + 4d² = 8d²
          SwiGLU 三层参数量   = 3 × d × h
          令两者相等 → h = 8d/3 ≈ 2.67d
        """
        h = int(2 * (4 * self.dim) / 3)
        return self.multiple_of * ((h + self.multiple_of - 1) // self.multiple_of)


@dataclass
class TrainConfig:
    """训练参数 —— 决定模型怎么学"""

    # ---- 数据与批次 ----
    data_path: str = "data/processed/pretrain.jsonl"
    batch_size: int = 8              # 每次喂多少条（4GB 显存别超过 16）
    max_seq_len: int = 512

    # ---- 优化器 ----
    learning_rate: float = 3e-4      # 学习率，小模型用这个量级
    weight_decay: float = 0.1        # 权重衰减，防止过拟合
    grad_clip: float = 1.0           # 梯度裁剪，防止梯度爆炸

    # ---- 训练节奏 ----
    epochs: int = 1
    accumulation_steps: int = 16     # 梯度累积：攒 16 个小批次再更新一次
                                     # 等效 batch = 8 × 16 = 128
    warmup_ratio: float = 0.03       # 前 3% 的步数用来预热学习率
    log_interval: int = 20           # 每多少步打印一次 loss（20 步约 30 秒）
    save_interval: int = 200         # 每多少步存一次模型

    # ---- 工程 ----
    device: str = "cuda"             # 有显卡就用 cuda
    dtype: str = "bfloat16"          # 混合精度，3050 支持 bf16
    num_workers: int = 4             # 数据加载进程数（i5-11400H 是 6 核，开到 4 合适）
    out_dir: str = "ckpt"

    # ---- 断点续训 ----
    # True：如果 ckpt/ 里已有训练好的权重，就加载它接着训（continue pre-training）
    # False：不管有没有旧权重，一律从随机初始化开始
    resume: bool = True            # 模型存哪儿


# ============================================================
# 显存不够时的降级方案（按你的 4GB 卡调过）
# ============================================================
SCALE_PRESETS = {
    # 名字          dim  层数  Q头  KV头   参数量    说明
    "tiny":  dict(dim=256,  n_layers=4,  n_heads=4,  n_kv_heads=2),   # ~8M   秒级跑通
    "small": dict(dim=512,  n_layers=8,  n_heads=8,  n_kv_heads=4),   # ~27M  推荐起步
    "base":  dict(dim=768,  n_layers=12, n_heads=12, n_kv_heads=4),   # ~83M  效果明显
    "large": dict(dim=1024, n_layers=16, n_heads=16, n_kv_heads=8),   # ~160M 4GB 极限
}


def make_model_config(preset: str = "small") -> ModelConfig:
    """用预设名快速创建配置，比如 make_model_config("small")"""
    return ModelConfig(**SCALE_PRESETS[preset])


if __name__ == "__main__":
    # 跑一下这个脚本，看看不同档位的参数量
    for name, kw in SCALE_PRESETS.items():
        cfg = ModelConfig(**kw)
        # 参数量 = 词表×宽度 + 层数 × (注意力 + FFN + 两个Norm)
        attn = 3 * cfg.dim ** 2                      # wq + wo，加上减半的 wk/wv
        ffn = 3 * cfg.dim * cfg.hidden_dim           # SwiGLU 三层
        total = cfg.vocab_size * cfg.dim + cfg.n_layers * (attn + ffn + 2 * cfg.dim)
        print(f"{name:<6} dim={cfg.dim:<5} 层数={cfg.n_layers:<3} "
              f"参数量≈{total/1e6:.1f}M  显存≈{total*12/1e9:.2f}GB")
