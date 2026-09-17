r"""
和 SFT 模型对话
================

SFT 模型跟预训练模型完全不同：
    预训练：给它半句话，它续写
    SFT：  给它问题，它回答

所以必须用训练时一样的「对话模板」，否则它看不懂你在干什么。

模板长这样：
    <|im_start|>user
    {你的问题}<|im_end|>
    <|im_start|>assistant
    {它应该在这里回答}<|im_end|>

用法（在项目根目录）：
    C:\Users\DELL\.workbuddy\binaries\python\envs\llm\Scripts\python.exe tools\chat_sft.py

    # 也可以直接问一个问题
    ... tools\chat_sft.py -q "什么是机器学习？"

    # 调整参数
    ... tools\chat_sft.py --temp 0.5 --rep 1.15
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tokenizers import Tokenizer

from config.llm_config import ModelConfig
from model.llama import MiniLLaMA

CKPT = "ckpt/sft_final.pth"
TOKENIZER = "tokenizer/tokenizer.json"

# 内置几个测试问题（都是训练数据里见过的题型）
DEFAULT_QUESTIONS = [
    "你好，你是谁？",
    "什么是机器学习？",
    "保持健康的三个提示。",
    "三原色是什么？",
    "描述原子的结构。",
]


def build_prompt(question: str) -> str:
    """按训练时的模板拼出提示词"""
    return (
        f"<|im_start|>user\n{question}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def chat(model, tokenizer, question, device,
         max_new=256, temperature=0.7, top_k=10, repetition_penalty=1.15):
    """问一个问题，返回模型的回答"""
    prompt = build_prompt(question)
    ids = tokenizer.encode(prompt).ids
    ids = torch.tensor([ids], device=device)

    with torch.no_grad():
        out = model.generate(
            ids,
            max_new_tokens=max_new,
            temperature=temperature,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
        )

    # ⚠️ 必须 skip_special_tokens=False，否则看不到 <|im_end|> 就没法截断
    text = tokenizer.decode(out[0].tolist(), skip_special_tokens=False)

    # 只取 assistant 之后的内容
    if "<|im_start|>assistant" in text:
        answer = text.split("<|im_start|>assistant")[-1]
    else:
        answer = text

    # 遇到结束符就截断（模型应该学会在这里停）
    answer = answer.split("<|im_end|>")[0]

    return answer.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-q", "--question", type=str, default=None,
                        help="直接问一个问题，不进入交互模式")
    parser.add_argument("--temp", type=float, default=0.7, help="温度")
    parser.add_argument("--topk", type=int, default=10, help="top-k")
    parser.add_argument("--rep", type=float, default=1.15, help="重复惩罚")
    parser.add_argument("--len", type=int, default=256, help="最多生成多少 token")
    parser.add_argument("--ckpt", type=str, default=CKPT,
                        help="模型权重路径（可指定 dpo_final.pth 对比效果）")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("正在加载 SFT 模型...")
    tokenizer = Tokenizer.from_file(TOKENIZER)
    cfg = ModelConfig()
    model = MiniLLaMA(cfg).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    model.eval()

    print()
    print("=" * 60)
    print(f"  模型就绪：{args.ckpt}")
    print(f"  {model.count_parameters()/1e6:.1f}M 参数，{device}")
    print(f"  温度={args.temp}  top_k={args.topk}  重复惩罚={args.rep}")
    print("=" * 60)

    # 单次提问模式
    if args.question:
        print()
        print(f"你：{args.question}")
        answer = chat(model, tokenizer, args.question, device,
                      args.len, args.temp, args.topk, args.rep)
        print(f"AI：{answer}")
        return

    # 跑一遍内置问题
    print()
    print("先用几个测试问题看看效果：")
    print()
    for q in DEFAULT_QUESTIONS:
        answer = chat(model, tokenizer, q, device,
                      args.len, args.temp, args.topk, args.rep)
        print(f"你：{q}")
        print(f"AI：{answer}")
        print()

    # 交互模式
    print("=" * 60)
    print("  现在可以自己提问了（输入 q 退出）")
    print("=" * 60)
    print()

    while True:
        try:
            question = input("你：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见。")
            break

        if not question:
            continue
        if question.lower() in ("q", "quit", "exit"):
            print("再见。")
            break

        answer = chat(model, tokenizer, question, device,
                      args.len, args.temp, args.topk, args.rep)
        print(f"AI：{answer}")
        print()


if __name__ == "__main__":
    main()
