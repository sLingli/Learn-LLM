r"""
训练监视器 —— 实时看 loss 往下掉
================================

训练在后台跑的时候，这个脚本每 3 秒刷新一次，把最新的进度和 loss 显示出来，
还能画一条简易曲线。不用手动去翻日志。

用法（在项目根目录）：
    C:\Users\DELL\.workbuddy\binaries\python\envs\llm\Scripts\python.exe tools\watch_training.py

你需要补完 3 个 TODO。每个都有提示，照着写就行。
"""

import os
import re
import time

LOG_FILE = "logs/train.log"
TOTAL_BATCHES = 9124       # 一个 epoch 有多少个 batch
REFRESH_SECONDS = 3        # 每几秒刷新一次


def read_log() -> str:
    """
    读日志文件，返回全部内容。

    ⚠️ 关键：tqdm 的进度条是用 \r（回车）刷新同一行的，不是 \n（换行）。
    所以要先把它统一换成 \n，后面的处理才方便。

    提示：
        raw = open(LOG_FILE, "r", encoding="utf-8", errors="ignore").read()
        return raw.replace("\r", "\n")
    """
    with open(LOG_FILE, "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read()
    return raw.replace("\r", "\n")


def parse(text: str):
    """
    从日志文本里提取进度和 loss。

    返回一个列表，每项是 (进度, loss)，比如：
        [(980, 8.62), (981, 8.61), (982, 8.60)]

    提示（用正则表达式）：
        pattern = r"(\\d+)/9124.*?loss=([\\d.]+)"
        matches = re.findall(pattern, text)
        # matches 长这样：[('980', '8.61'), ('981', '8.60'), ...]

        # 然后转成数字：
        return [(int(a), float(b)) for a, b in matches]
    """
    # 优先匹配训练脚本输出的「纯文本行」（比进度条可靠得多）：
    #     step  240/2082   loss=6.0534   ppl=425.3   lr=3.24e-04
    pattern = r"step\s+(\d+)/(\d+)\s+loss=([\d.]+)(?:\s+ppl=([\d.]+))?"
    matches = re.findall(pattern, text)
    if matches:
        return [(int(a), float(c), float(d) if d else None)
                for a, b, c, d in matches]

    # 兜底：匹配 tqdm 进度条（老格式，没有 ppl）
    pattern2 = rf"(\d+)/{TOTAL_BATCHES}.*?loss=([\d.]+)"
    return [(int(a), float(b), None) for a, b in re.findall(pattern2, text)]


def show(records):
    """
    把记录打印出来（每刷新一次就调用一次）。

    要求：
        1. 最新的进度百分比： 进度 / 9124 * 100
        2. 最新的 loss 值
        3. 画一条简易曲线（取最近 20 条记录）

    曲线怎么画？思路很简单：
        - 找出最近的 loss 里最小值和最大值
        - 把每个 loss 映射成 0~10 的"高度"
        - 高度是几，就打印几个空格，然后打个 *

    举例（如果 loss 从 8.6 慢慢降到 8.3）：
        8.60 |*
        8.50 | *
        8.40 |  **
        8.30 |    ***
             +------------

    提示：
        - 最新一条：records[-1]
        - 最近 20 条：records[-20:]
        - 清屏（Windows）：os.system("cls")
        - 记得处理"日志还是空的时候"（records 为空）
    """
    os.system("cls")          # Windows 清屏

    if not records:
        print("=" * 52)
        print("  等待训练输出...")
        print()
        print("  （一直没反应的话，先确认训练已经在另一个窗口跑起来了）")
        print("=" * 52)
        return

    pos, loss, ppl = records[-1]

    print("=" * 52)
    print(f"  当前步数  {pos}")
    print(f"  loss      {loss:.4f}")
    if ppl is not None:
        print(f"  PPL       {ppl:.1f}   （平均在几个词里犹豫）")
    print(f"  采样点    {len(records)} 个")
    print("=" * 52)
    print()

    # ---- 画柱状图：柱子越短，loss 越小 ----
    recent = records[-20:]
    if len(recent) >= 2:
        values = [r[1] for r in recent]
        lo, hi = min(values), max(values)
        span = max(hi - lo, 1e-6)          # 防止除以 0

        print("  loss 走势（柱子越短说明 loss 越小）")
        print()
        for v in values:
            bar = int((v - lo) / span * 28) + 1
            print(f"    {v:.4f} |{'#' * bar}")

        print(f"    {'':>7} +{'-' * 30}")
        print(f"    {'':>10} 最早 ←──────────→ 最新")


# ============================================================
# 下面的 main 不用改，直接跑
# ============================================================


def main():
    print("开始监控训练...  按 Ctrl+C 退出\n")
    try:
        while True:
            text = read_log()
            records = parse(text)
            show(records)
            time.sleep(REFRESH_SECONDS)
    except KeyboardInterrupt:
        print("\n\n已退出监控。")
    except FileNotFoundError:
        print(f"\n[错误] 找不到日志文件：{LOG_FILE}")
        print("请先在另一个终端启动训练：")
        print("  python -u train_pretrain.py > logs/train.log 2>&1")


if __name__ == "__main__":
    main()
