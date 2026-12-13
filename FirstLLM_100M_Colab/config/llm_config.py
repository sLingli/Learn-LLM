"""
FirstLLM 100M (Colab 满血一代对照组) 模型与训练超参数配置
=========================================================

核心定位：
  - 严格保留 model/llama.py 与 data/dataset.py 与原版 FirstLLM 100% 一致
  - 仅在此处将模型规模升级至 ~100M（100.39M 参数），并为 Colab A100/L4 做参数松绑
  - 按 Chinchilla 1:20 缩放定律配比 20 亿 Tokens 高纯度中文语料从零训练
"""

from dataclasses import dataclass


@dataclass
class ModelConfig:
    """模型结构参数 —— 14 层 × 768 维 ≈ 100.39M 参数（共享 16000 词表）"""

    # ---- 主体结构（~100M 档位，词表与一代 FirstLLM 完全一致便于横向比 Loss/PPL）----
    dim: int = 768              # 模型宽度，每个 token 用 768 个数字表示
    n_layers: int = 14          # 14 层 Decoder Layer（实算总参数量 100.39M）
    n_heads: int = 12           # 查询头数量（head_dim = 768 // 12 = 64）
    n_kv_heads: int = 4         # 键值头数量（GQA 3:1 分组）
    vocab_size: int = 16000     # 复用一代 16000 词表，开局理论 Loss 恒为 ln(16000) ≈ 9.68
    max_seq_len: int = 512      # 保持与一代一致的 512 上下文窗口
    dropout: float = 0.0        # 预训练严格单 Epoch 不过拟合，设 0 省算力

    # ---- 细节开关 ----
    multiple_of: int = 64       # FFN 隐藏层宽度补齐到 64 的倍数（hidden_dim = 2048）
    norm_eps: float = 1e-5      # RMSNorm 防除零常数
    rope_theta: float = 10000.0 # RoPE 旋转基频

    def __post_init__(self):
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
        """SwiGLU 隐藏层宽度（8/3 * dim 并按 64 向上对齐，768 对应恰好 2048）"""
        h = int(2 * (4 * self.dim) / 3)
        return self.multiple_of * ((h + self.multiple_of - 1) // self.multiple_of)


@dataclass
class TrainConfig:
    """训练参数 —— 为 Colab A100 (40GB) 松绑（若换 L4 24GB 可用命令行改 batch_size=32, accum=8）"""

    # ---- 数据与批次 ----
    data_path: str = "data/processed/pretrain.jsonl"
    val_path: str = "data/processed/val.jsonl"   # 固定验证集（物理隔离，追踪真实 Val Loss）
    batch_size: int = 64             # A100 40GB 松绑值；L4 24GB 建议改为 32
    max_seq_len: int = 512

    # ---- 优化器 ----
    learning_rate: float = 3e-4      # 100M 预训练经典峰值学习率
    weight_decay: float = 0.1        # 权重衰减（压住矩阵模长 + 助余弦退火稳着陆）
    grad_clip: float = 1.0           # 梯度裁剪防爆炸

    # ---- 训练节奏 ----
    epochs: int = 1                  # 严格单 Epoch 吃饱 20 亿 Tokens
    accumulation_steps: int = 4      # 等效 batch = 64 × 4 = 256（约 10 万 Tokens/步）
    warmup_ratio: float = 0.03       # 前 3% 步数线性预热
    log_interval: int = 20           # 每 20 步打印一次 loss / ppl / tok/s
    eval_interval: int = 500         # 每 500 步在固定验证集测一次 Val Loss
    eval_batches: int = 32           # 每次验证评估的 batch 数（32×64≈2048 条，覆盖整个 val.jsonl）
    save_interval: int = 500         # 每 500 步原子覆盖保存一次真断点 pretrain_last.pt

    # ---- 工程 ----
    device: str = "cuda"
    dtype: str = "bfloat16"          # A100 / L4 原生硬件 BF16
    num_workers: int = 4             # Colab A100 实例通常配 8~12 核 CPU，设 4 较稳
    out_dir: str = "ckpt"
    seed: int = 42                   # 固定随机种子，保障断点续训时数据顺序 100% 可复现

    # ---- 真断点续训 ----
    # True：启动时若发现 ckpt/pretrain_last.pt，精准恢复模型+优化器+步数+数据位置继续跑
    resume: bool = True


SCALE_PRESETS = {
    "tiny":  dict(dim=256,  n_layers=4,  n_heads=4,  n_kv_heads=2),   # ~11M
    "small": dict(dim=512,  n_layers=8,  n_heads=8,  n_kv_heads=4),   # ~31.8M (一代基准)
    "base":  dict(dim=768,  n_layers=12, n_heads=12, n_kv_heads=4),   # ~87.8M
    "100m":  dict(dim=768,  n_layers=14, n_heads=12, n_kv_heads=4),   # ~100.4M (本次默认)
    "large": dict(dim=1024, n_layers=16, n_heads=16, n_kv_heads=8),   # ~184M
}


def make_model_config(preset: str = "100m") -> ModelConfig:
    """用预设名快速创建配置"""
    return ModelConfig(**SCALE_PRESETS[preset])


if __name__ == "__main__":
    for name, kw in SCALE_PRESETS.items():
        cfg = ModelConfig(**kw)
        kv_dim = cfg.n_kv_heads * cfg.head_dim
        attn = 2 * cfg.dim * cfg.dim + 2 * cfg.dim * kv_dim
        ffn = 3 * cfg.dim * cfg.hidden_dim
        total = cfg.vocab_size * cfg.dim + cfg.n_layers * (attn + ffn + 2 * cfg.dim) + cfg.dim
        chinchilla_tok = total * 20
        print(f"{name:<6} dim={cfg.dim:<5} 层数={cfg.n_layers:<3} hidden={cfg.hidden_dim:<4} "
              f"精确参数={total/1e6:>6.2f}M   Chinchilla(1:20)≈{chinchilla_tok/1e9:.2f}B tokens")
