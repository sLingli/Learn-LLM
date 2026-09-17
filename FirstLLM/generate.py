"""
第六步：加载模型，开始聊天
==========================

这是最有成就感的一步 —— 你亲手训的模型要开口说话了。

用法：
    python generate.py --ckpt ckpt/sft_final.pth
    python generate.py --ckpt ckpt/pretrain_final.pth --mode pretrain
"""

import argparse
import torch

from config.llm_config import ModelConfig
from model.llama import MiniLLaMA


def load_model(ckpt_path: str, device: str):
    """加载模型和权重"""
    cfg = ModelConfig()
    model = MiniLLaMA(cfg).to(device)
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state, strict=False)
    model.eval()      # 重要！关掉 dropout
    return model, cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--mode", type=str, default="chat",
                        choices=["chat", "pretrain"])
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="越小越保守，越大越天马行空")
    parser.add_argument("--top_k", type=int, default=8)
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--rep", type=float, default=1.15,
                        help="重复惩罚，1.0=不惩罚")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg = load_model(args.ckpt, device)
    print(f"模型加载完成（{model.count_parameters()/1e6:.1f}M 参数）")

    # 加载分词器
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file("tokenizer/tokenizer.json")

    print("\n输入 q 退出\n")
    while True:
        # ---- 1. 读输入 ----
        if args.mode == "chat":
            user_input = input("你：")
        else:
            user_input = input("续写开头：")
        if user_input.strip().lower() == "q":
            break
        if not user_input.strip():
            continue

        # ---- 2. 拼成模型认识的格式 ----
        # chat 模式必须套对话模板，而且格式要跟训练时一模一样！
        # 差一个换行都会让效果明显变差 —— 这是小模型最敏感的地方。
        if args.mode == "chat":
            prompt = (f"<|im_start|>user\n{user_input}<|im_end|>\n"
                      f"<|im_start|>assistant\n")
        else:
            prompt = user_input

        # ---- 3. 编码并生成 ----
        ids = torch.tensor([tokenizer.encode(prompt).ids], device=device)
        with torch.no_grad():
            out = model.generate(
                ids,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                repetition_penalty=args.rep,
            )

        # ---- 4. 解码打印 ----
        # 注意 skip_special_tokens=False：不然看不到 <|im_end|>，就没法截断
        text = tokenizer.decode(out[0].tolist(), skip_special_tokens=False)

        if args.mode == "chat":
            # 只取 assistant 之后的内容，并且遇到结束符就截断
            answer = text.split("<|im_start|>assistant")[-1]
            answer = answer.split("<|im_end|>")[0].strip()
            print(f"AI：{answer}\n")
        else:
            print(f"续写：{text}\n")


# ============================================================
# 采样参数怎么调？（这几个旋钮决定了输出的风格）
# ============================================================
#
#   temperature  温度，控制随机性
#                0.1~0.4  很保守，适合问答、写代码
#                0.7~0.9  平衡，日常聊天推荐
#                1.0+     放飞自我，适合写诗、头脑风暴
#
#   top_k        只在概率最高的 k 个候选里挑
#                小了输出死板但安全，大了花样多但容易胡说
#                中文小模型推荐 5~20
#
#   max_new_tokens  最多生成多少个 token，别超过 max_seq_len
#
# ⚠️ 如果生成的内容一直在重复同一句话，多半是：
#    temperature 太低了，或者 top_k 太小了
# ============================================================

if __name__ == "__main__":
    main()
