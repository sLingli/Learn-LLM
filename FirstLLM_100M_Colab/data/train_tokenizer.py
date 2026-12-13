"""
第二步：训练一个自己的分词器
============================

为什么不能直接按字切？
    按字切：序列太长（一句话几十个字 = 几十个 token），模型看不远
    按词切：词表爆炸（中文词汇无穷无尽），而且遇到新词就傻了
    BPE（子词）：折中方案 —— 常见的词整存，罕见的词拆开

    "生物信息学" → ["生物", "信息", "学"]   常见组合整存
    "深度学习模型" → ["深度", "学习", "模型"]

BPE 的训练过程（超直觉）：
    1. 一开始，所有字都是独立 token
    2. 统计语料里哪两个相邻 token 出现得最多
    3. 把它俩合并成一个新 token，记进词表
    4. 重复 2-3，直到词表达到目标大小

用法：
    python data/train_tokenizer.py
"""

import json
import os

from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
from tokenizers.normalizers import NFKC

# ============================================================
# 配置区
# ============================================================
DATA_PATH = "data/processed/pretrain.jsonl"
SAVE_DIR = "tokenizer"
VOCAB_SIZE = 16000       # 词表大小，要跟 config 里的 vocab_size 一致！
                         # 中文建议 16000 以上：词表太小会把词切得很碎，
                         # 序列变长 → 训练变慢 → 效果还差

# 特殊 token，顺序不能乱（id 从 0 开始按这个顺序分配）
SPECIAL_TOKENS = ["<unk>", "<s>", "</s>", "<|im_start|>", "<|im_end|>"]


def read_texts(jsonl_path: str):
    """
    从 jsonl 里一行行读文本

    输入：文件路径
    yield：每条的 text 字段

    为什么用 yield 而不是 return list？
        语料可能有几个 G，一次性读进内存会炸。
        yield 是一条一条喂给分词器的，内存占用恒定。
    """
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                yield json.loads(line)["text"]
            except (json.JSONDecodeError, KeyError):
                # 坏行跳过，不让一行脏数据毁掉整个训练
                continue


def build_tokenizer() -> Tokenizer:
    """
    搭一个空的 BPE 分词器骨架

    四件套：
      models.BPE()                          → 用 BPE 算法
      normalizers.NFKC()                    → 文本规范化（全角转半角等）
      pre_tokenizers.ByteLevel()            → 按字节预切分，中文也能处理
      decoders.ByteLevel()                  → 解码器，跟预切分配套
    """
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.normalizer = NFKC()          # 全角转半角、统一编码形式
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    return tokenizer


def train(tokenizer: Tokenizer, texts, vocab_size: int, length: int = None) -> None:
    """
    喂语料训练

    参数:
        length: 语料总字符数，**只用来显示进度条**，可以不传
    """
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        min_frequency=2,                          # 出现少于 2 次的组合不合并
        show_progress=True,
        # 把 256 个字节全部放进初始词表。
        # 好处：任何字符（生僻字、emoji、乱码）都能被拆成字节表示，
        #       永远不会出现 <unk> —— 这也是 GPT 系列处理多语言的办法。
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(texts, trainer=trainer, length=length)


def save_and_test(tokenizer: Tokenizer, save_dir: str) -> None:
    """
    保存 + 立刻验证能不能用

    必须验证这四件事，否则后面训练会出莫名其妙的错：
      1. 词表大小对不对
      2. 特殊 token 的 id 是不是 0/1/2/3/4
      3. 编码再解码能不能还原
      4. 中文切得合不合理
    """
    os.makedirs(save_dir, exist_ok=True)
    tokenizer.save(os.path.join(save_dir, "tokenizer.json"))

    test_text = "生物信息学是研究生物数据的交叉学科"
    encoded = tokenizer.encode(test_text)
    print(f"原文：{test_text}")
    print(f"切分：{encoded.tokens}")
    print(f"id  ：{encoded.ids}")
    print(f"还原：{tokenizer.decode(encoded.ids)}")


def main():
    print(f"读语料：{DATA_PATH}")
    texts = read_texts(DATA_PATH)

    print("搭骨架...")
    tokenizer = build_tokenizer()

    print(f"训练中（目标词表 {VOCAB_SIZE}）...")
    train(tokenizer, texts, VOCAB_SIZE, length=os.path.getsize(DATA_PATH))

    print("保存并验证...")
    save_and_test(tokenizer, SAVE_DIR)
    print(f"完成！分词器在 {SAVE_DIR}/tokenizer.json")


if __name__ == "__main__":
    main()
