"""
第三步：把文本变成模型能学的 (X, Y)
===================================

这是整个项目最关键的一步，也是「预训练」的核心秘密。

大语言模型的训练任务极其简单，简单到离谱：

        给你前面所有的字，预测下一个字

    "今天天气很" → 预测 "好"
    "今天天气很好" → 预测 "，"

那 (X, Y) 怎么来？就一行代码：

    X = tokens[:-1]     # 今天天气很
    Y = tokens[1:]      #   天天气很好

**错位一位。** 就这么简单。

所有 GPT / LLaMA 的预训练，本质上都在做这一件事。
模型见过的文本足够多之后，它就学会了"什么字后面该接什么字"，
看起来就像在思考一样。

举个完整例子：
    tokens = [15, 23, 47, 62, 88]
    X      = [15, 23, 47, 62]       输入
    Y      = [23, 47, 62, 88]       要预测的目标
    （第 1 个位置看到 15，要预测 23；第 2 个位置看到 15,23，要预测 47……）
"""

import json
import numpy as np
import torch
from torch.utils.data import Dataset


class PretrainDataset(Dataset):
    """
    预训练数据集：纯文本，预测下一个字

    每条数据返回三个东西：
        X          (T,)   输入 token
        Y          (T,)   要预测的目标 token
        loss_mask  (T,)   哪些位置要算 loss（padding 的位置填 0，不算）
    """

    def __init__(self, data_path: str, tokenizer, max_length: int = 512):
        self.data_path = data_path
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.padding_id = 0     # 一般 <unk> 或 <pad> 的 id 是 0

        # 预扫描：记下每一行的字节偏移
        # 这样取第 10000 条时不用从头读，直接 seek 过去，快得多
        self._offsets = [0]
        with open(data_path, "rb") as f:
            while f.readline():
                self._offsets.append(f.tell())
        self._total = len(self._offsets) - 1

    def __len__(self):
        return self._total

    def __getitem__(self, index: int):
        # 1. 用偏移量直接跳到那一行
        with open(self.data_path, "rb") as f:
            f.seek(self._offsets[index])
            line = f.readline().decode("utf-8")

        text = json.loads(line)["text"]

        # 2. 分词成 id
        input_id = self.tokenizer.encode(text).ids[: self.max_length]

        # 3. 【优化点】这里不再 padding！
        #
        #    原来每条都补到固定的 max_length（512），但数据平均长度只有 ~95，
        #    意味着 80% 的位置都是 0 —— 模型还要为这些 0 做完整的计算，纯浪费。
        #
        #    现在改成「原样返回」，真正的 padding 交给 collate_fn 去做，
        #    按「这一批里最长的那个」补 —— 算力按实际需要分配。

        # 4. 错位一位，切出 X 和 Y
        input_id = np.array(input_id)
        X = input_id[:-1].astype(np.int64)
        Y = input_id[1:].astype(np.int64)
        # 这里没补 padding，所以所有位置都是有效的
        loss_mask = np.ones_like(X, dtype=np.int64)

        return torch.from_numpy(X), torch.from_numpy(Y), torch.from_numpy(loss_mask)


def collate_fn(batch):
    """
    把一批「长度不一」的样本，补齐到「本批最长」的长度。

    这个函数由 DataLoader 在组 batch 时自动调用（要通过 collate_fn= 参数传进去）。

    为什么要它？
        数据集里的文本长短不一（有的 20 字，有的 500 字）。
        如果统一补到固定的 512，短文本就白白浪费算力。
        按「本批最长的那条」来补，浪费最少。

    参数:
        batch: 一个列表，每项是 (X, Y, loss_mask)，长度各不相同
    返回:
        X, Y, M 三个张量，形状都是 (batch_size, 本批最长长度)
    """
    xs, ys, ms = zip(*batch)                     # 拆成三列
    max_len = max(x.size(0) for x in xs)         # 本批最长的那条

    # 先建全 0 的容器（0 就是 padding）
    X = torch.zeros(len(xs), max_len, dtype=torch.long)
    Y = torch.zeros(len(ys), max_len, dtype=torch.long)
    M = torch.zeros(len(ms), max_len, dtype=torch.float)

    # 把每条真实数据填进去，剩下的位置保持 0
    for i, (x, y, m) in enumerate(batch):
        n = x.size(0)
        X[i, :n] = x
        Y[i, :n] = y
        M[i, :n] = m

    return X, Y, M


class SFTDataset(Dataset):
    """
    监督微调数据集：学「听懂问题并回答」

    跟预训练的区别在哪？

    预训练：给一段话，预测下一个字
            → 模型学会"说话"，但不会"回答问题"
            → 你问它"中国的首都是哪"，它可能接一句"美国的省会是哪里"
              （因为它只想把句子续写得通顺）

    SFT：   给一段对话，只让它学「助手回答的那部分」
            → 用 loss_mask 把问题和系统提示遮住，只在回答处算 loss

    数据长这样：
        [
          {"role": "user",      "content": "中国的首都是哪里？"},
          {"role": "assistant", "content": "北京。"}
        ]
    """

    def __init__(self, data_path: str, tokenizer, max_length: int = 512):
        self.data_path = data_path
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.padding_id = 0

        self._offsets = [0]
        with open(data_path, "rb") as f:
            while f.readline():
                self._offsets.append(f.tell())
        self._total = len(self._offsets) - 1

    def __len__(self):
        return self._total

    def _build_loss_mask(self, input_ids: list) -> list:
        """
        只在「助手回答」的位置标 1，其余标 0

        做法：找到 <|im_start|>assistant 这段标记的位置，
              从它后面开始，一直到 <|im_end|>，全部标 1。

        实现提示：
          1. 先把 "<|im_start|>assistant\n" 编码成 id 序列，记为 a_seq
          2. 在 input_ids 里滑动找匹配 a_seq 的位置
          3. 从匹配结束处开始，一直标 1，直到遇到 eos（<|im_end|>）
        """
        mask = [0] * len(input_ids)

        # ① 把「助手开场标记」也编码成 id，这样才能在序列里找它
        a_seq = self.tokenizer.encode("<|im_start|>assistant\n").ids
        n = len(a_seq)

        # ② 滑窗找匹配位置
        start = None
        for i in range(len(input_ids) - n + 1):
            if input_ids[i:i + n] == a_seq:
                start = i + n          # 匹配结束处 = 回答内容的开头
                break

        if start is None:
            # 没找到标记（数据格式不对），整条都不学
            return mask

        # ③ 从回答开头，一路标到结尾
        #     包含最后的 <|im_end|> —— 要让模型学会「什么时候该停」
        for j in range(start, len(mask)):
            mask[j] = 1

        return mask

    def __getitem__(self, index: int):
        # 1. 定位到那一行
        with open(self.data_path, "rb") as f:
            f.seek(self._offsets[index])
            line = f.readline().decode("utf-8")

        item = json.loads(line)
        conversations = item["conversations"]

        # 2. 按模板拼成一段完整的文本
        #    拼完长这样：
        #      <|im_start|>user
        #      什么是生物信息学？<|im_end|>
        #      <|im_start|>assistant
        #      它是研究生物数据的交叉学科。<|im_end|>
        text = ""
        for turn in conversations:
            text += f"<|im_start|>{turn['role']}\n{turn['content']}<|im_end|>\n"

        # 3. 编码 + 截断
        input_id = self.tokenizer.encode(text).ids[: self.max_length]

        # 4. 生成 loss_mask（关键一步：只学回答部分）
        loss_mask = self._build_loss_mask(input_id)

        # 5. 错位一位，切出 X / Y
        input_id = np.array(input_id)
        X = input_id[:-1].astype(np.int64)
        Y = input_id[1:].astype(np.int64)
        loss_mask = np.array(loss_mask[1:]).astype(np.int64)

        return torch.from_numpy(X), torch.from_numpy(Y), torch.from_numpy(loss_mask)


def build_sft_jsonl(raw_pairs, save_path: str):
    """
    把 (问题, 回答) 列表存成 SFT 用的 jsonl

    格式：
        [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]

    实现提示：
        遍历 raw_pairs，每条拼成上面的结构，json.dumps 写一行
    """
    with open(save_path, "w", encoding="utf-8") as f:
        for question, answer in raw_pairs:
            record = {
                "conversations": [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ]
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
