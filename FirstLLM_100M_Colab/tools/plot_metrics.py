"""
FirstLLM 100M (Colab 满血一代对照组) 全维度训练可视化看板
==========================================================

读取 logs/metrics.jsonl 与 logs/sft_metrics.jsonl，自动过滤掉测速冒烟记录、
去重续训重叠步，并区分 L4 / A100 接力区间，生成高分辨率 6 面板毕业战报图：
    logs/training_dashboard.png

用法：
    python tools/plot_metrics.py
    python tools/plot_metrics.py --out logs/training_dashboard.png
"""

import argparse
import json
import os
import statistics
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np


def configure_cjk_font() -> str:
    """优先挑选本机可用的清晰中文字体，避免中文方块乱码。"""
    available = {f.name for f in fm.fontManager.ttflist}
    candidates = [
        "Microsoft YaHei",
        "SimHei",
        "DengXian",
        "PingFang SC",
        "Noto Sans CJK SC",
        "WenQuanYi Micro Hei",
        "Microsoft JhengHei",
    ]
    chosen = "DejaVu Sans"
    for name in candidates:
        if name in available:
            chosen = name
            break
    plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return chosen


def load_jsonl(path: str) -> List[dict]:
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def parse_pretrain(rows: List[dict]) -> Tuple[List[dict], List[dict], dict]:
    """解析完整 19,900 步预训练日志，按步去重保留最新记录并标注 GPU。"""
    cur_gpu = "unknown"
    cur_total = 0
    trains_map: Dict[int, dict] = {}
    evals_map: Dict[int, dict] = {}
    gpu_switch_step = None
    prev_gpu = None

    for r in rows:
        ev = r.get("event")
        if ev == "run_start":
            cur_gpu = r.get("gpu", "unknown")
            cur_total = int(r.get("total_steps", 0))
            if cur_total >= 10000:
                if prev_gpu and prev_gpu != cur_gpu:
                    gpu_switch_step = int(r.get("resume_step", 0))
                prev_gpu = cur_gpu
        elif cur_total >= 10000:
            if ev == "train":
                item = dict(r)
                item["_gpu"] = "A100" if "A100" in cur_gpu else ("L4" if "L4" in cur_gpu else cur_gpu)
                trains_map[int(r["step"])] = item
            elif ev in ("eval", "eval_final"):
                item = dict(r)
                item["_gpu"] = "A100" if "A100" in cur_gpu else ("L4" if "L4" in cur_gpu else cur_gpu)
                evals_map[int(r["step"])] = item

    trains = [trains_map[k] for k in sorted(trains_map)]
    evals = [evals_map[k] for k in sorted(evals_map)]

    stats = {"gpu_switch_step": gpu_switch_step, "by_gpu": {}}
    for tag in ("L4", "A100"):
        sub = [r for r in trains if r["_gpu"] == tag]
        if sub:
            stats["by_gpu"][tag] = {
                "count": len(sub),
                "step_min": sub[0]["step"],
                "step_max": sub[-1]["step"],
                "tok_s": statistics.median(r["tok_per_s"] for r in sub),
                "mfu": statistics.median(r["mfu_pct"] for r in sub),
                "data_pct": statistics.median(r["data_wait_pct"] for r in sub),
                "pad_pct": statistics.median(r["pad_waste_pct"] for r in sub),
                "vram_peak": max(r["vram_peak_gb"] for r in sub),
                "gnorm_med": statistics.median(r["grad_norm_avg"] for r in sub),
                "clip_windows": sum(1 for r in sub if r.get("clip_pct", 0) > 0),
            }
    return trains, evals, stats


def rolling_mean(arr: np.ndarray, window: int = 9) -> np.ndarray:
    if len(arr) < window:
        return arr
    kernel = np.ones(window) / window
    pad = window // 2
    padded = np.pad(arr, (pad, pad), mode="edge")
    return np.convolve(padded, kernel, mode="valid")[: len(arr)]


def build_dashboard(pre_path: str, sft_path: str, out_path: str, model_name: str = "Thymi-100M-v1") -> None:
    font_used = configure_cjk_font()
    pre_rows = load_jsonl(pre_path)
    sft_rows = load_jsonl(sft_path)
    trains, evals, stats = parse_pretrain(pre_rows)

    if not trains:
        raise RuntimeError(f"未在 {pre_path} 中找到完整预训练记录")

    # 现代科研清爽配色
    C_BG = "#FAFBFC"
    C_CARD = "#FFFFFF"
    C_GRID = "#E5E7EB"
    C_TEXT = "#111827"
    C_MUTED = "#6B7280"
    C_BLUE = "#2563EB"
    C_CORAL = "#EA580C"
    C_GREEN = "#059669"
    C_PURPLE = "#7C3AED"
    C_RED = "#DC2626"
    C_AMBER = "#D97706"

    fig, axes = plt.subplots(2, 3, figsize=(18.5, 10.6), dpi=180, facecolor=C_BG)
    fig.subplots_adjust(left=0.055, right=0.955, top=0.885, bottom=0.075, wspace=0.28, hspace=0.33)

    steps = np.array([r["step"] for r in trains])
    tok_b = np.array([r["tokens_seen"] / 1e9 for r in trains])
    losses = np.array([r["loss"] for r in trains])
    lrs = np.array([r["lr"] * 1e4 for r in trains])  # 单位 1e-4
    gnorm_avg = np.array([r["grad_norm_avg"] for r in trains])
    gnorm_max = np.array([r["grad_norm_max"] for r in trains])
    tok_s_k = np.array([r["tok_per_s"] / 1e3 for r in trains])
    mfus = np.array([r["mfu_pct"] for r in trains])

    sw_step = stats["gpu_switch_step"] or 8400
    sw_tok = next((r["tokens_seen"] / 1e9 for r in trains if r["step"] >= sw_step), 0.842)

    def style_ax(ax, title: str, xlabel: str, ylabel: str):
        ax.set_facecolor(C_CARD)
        ax.set_title(title, fontsize=12.5, fontweight="bold", color=C_TEXT, pad=10, loc="left")
        ax.set_xlabel(xlabel, fontsize=9.8, color=C_MUTED, labelpad=6)
        ax.set_ylabel(ylabel, fontsize=9.8, color=C_MUTED, labelpad=6)
        ax.grid(True, linestyle="--", linewidth=0.7, color=C_GRID, alpha=0.9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#CBD5E1")
        ax.spines["bottom"].set_color("#CBD5E1")
        ax.tick_params(colors="#374151", labelsize=8.8)

    # ================================================================
    # 面板 1：Pretrain Train Loss vs Val Loss（全 20 亿 Tokens 收敛曲线）
    # ================================================================
    ax1 = axes[0, 0]
    style_ax(ax1, "1. 预训练收敛曲线（Train vs Val Loss）", "已训练 Tokens（十亿 / B）", "Cross-Entropy Loss")
    ax1.plot(tok_b, losses, color=C_BLUE, alpha=0.22, linewidth=1.0, label="Train Loss (每20步)")
    ax1.plot(tok_b, rolling_mean(losses, 11), color=C_BLUE, linewidth=2.0, label="Train Loss (平滑)")

    ev_l4 = [e for e in evals if e["_gpu"] == "L4"]
    ev_a100 = [e for e in evals if e["_gpu"] == "A100"]
    if ev_l4:
        ax1.plot(
            [e["tokens_seen"] / 1e9 for e in ev_l4],
            [e["val_loss"] for e in ev_l4],
            "o-",
            color=C_AMBER,
            markersize=4.0,
            linewidth=1.6,
            label="Val Loss · L4 (512条)",
        )
    if ev_a100:
        ax1.plot(
            [e["tokens_seen"] / 1e9 for e in ev_a100],
            [e["val_loss"] for e in ev_a100],
            "s-",
            color=C_CORAL,
            markersize=4.0,
            linewidth=1.8,
            label="Val Loss · A100 (1024条)",
        )

    ax1.axvline(sw_tok, color=C_MUTED, linestyle=":", linewidth=1.3)
    ax1.text(sw_tok + 0.03, 5.15, "step 8,400\nL4 → A100\n(验证样本量\n512→1024)", fontsize=8.0, color=C_MUTED, va="top")

    final_ev = evals[-1]
    ax1.annotate(
        f"终局 val={final_ev['val_loss']:.4f}\n(ppl={final_ev['val_ppl']:.2f})",
        xy=(final_ev["tokens_seen"] / 1e9, final_ev["val_loss"]),
        xytext=(1.32, 3.85),
        fontsize=8.6,
        fontweight="bold",
        color=C_CORAL,
        bbox=dict(boxstyle="round,pad=0.32", fc="#FFF7ED", ec=C_CORAL, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=1.1),
    )
    ax1.set_ylim(2.85, 5.65)
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor=C_CARD, edgecolor=C_GRID)

    # ================================================================
    # 面板 2：学习率退火 & 梯度范数心电图
    # ================================================================
    ax2 = axes[0, 1]
    style_ax(ax2, "2. 梯度范数心电图 & Cosine 学习率", "优化步数（Step）", "Grad Norm (L2)")
    ax2.plot(steps, gnorm_max, color=C_CORAL, alpha=0.25, linewidth=0.9, label="Grad Norm Max")
    ax2.plot(steps, gnorm_avg, color=C_PURPLE, linewidth=1.5, label="Grad Norm Avg")
    ax2.axhline(1.0, color=C_RED, linestyle="--", linewidth=1.0, alpha=0.75, label="Clip 红线 = 1.0")
    ax2.axvline(sw_step, color=C_MUTED, linestyle=":", linewidth=1.2)
    ax2.set_ylim(0.15, 1.75)

    ax2_r = ax2.twinx()
    ax2_r.plot(steps, lrs, color=C_GREEN, linewidth=1.8, linestyle="-.", label="LR (×1e-4)")
    ax2_r.set_ylabel("学习率 (×1e-4)", fontsize=9.5, color=C_GREEN)
    ax2_r.tick_params(axis="y", colors=C_GREEN, labelsize=8.8)
    ax2_r.spines["top"].set_visible(False)
    ax2_r.set_ylim(0, 3.4)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.9, frameon=True, facecolor=C_CARD, edgecolor=C_GRID)

    # ================================================================
    # 面板 3：跨卡吞吐起飞（tok/s）与 MFU% 算力真相
    # ================================================================
    ax3 = axes[0, 2]
    style_ax(ax3, "3. L4 → A100 吞吐飙升 4.0× 与 MFU 实测", "优化步数（Step）", "有效吞吐（k tok/s）")
    l4_mask = np.array([r["_gpu"] == "L4" for r in trains])
    a100_mask = np.array([r["_gpu"] == "A100" for r in trains])
    ax3.plot(steps[l4_mask], tok_s_k[l4_mask], color=C_AMBER, linewidth=2.0, label="L4 吞吐 (~11.9k tok/s)")
    ax3.plot(steps[a100_mask], tok_s_k[a100_mask], color=C_BLUE, linewidth=2.0, label="A100 吞吐 (~47.1k tok/s)")
    ax3.axvline(sw_step, color=C_MUTED, linestyle=":", linewidth=1.2)
    ax3.set_ylim(0, 56)

    ax3_r = ax3.twinx()
    ax3_r.plot(steps, mfus, color=C_RED, linewidth=1.6, linestyle="--", alpha=0.85, label="MFU % (算力利用率)")
    ax3_r.set_ylabel("MFU 算力利用率 (%)", fontsize=9.5, color=C_RED)
    ax3_r.tick_params(axis="y", colors=C_RED, labelsize=8.8)
    ax3_r.spines["top"].set_visible(False)
    ax3_r.set_ylim(0, 25)

    ax3.annotate(
        "A100 提速 4.0×\n但 MFU 仅 9.1%\n(>90% 算力等显存搬运!)",
        xy=(14000, 47.1),
        xytext=(9400, 26),
        fontsize=8.3,
        fontweight="bold",
        color=C_TEXT,
        bbox=dict(boxstyle="round,pad=0.35", fc="#FEF2F2", ec=C_RED, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.1),
    )

    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3_r.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.9, frameon=True, facecolor=C_CARD, edgecolor=C_GRID)

    # ================================================================
    # 面板 4：L4 vs A100 瓶颈画像对比（直指二代 P0 优化靶心）
    # ================================================================
    ax4 = axes[1, 0]
    style_ax(ax4, "4. 系统瓶颈诊断：L4 vs A100 实测对比", "", "百分比 (%) / GB")
    l4_s = stats["by_gpu"].get("L4", {})
    a100_s = stats["by_gpu"].get("A100", {})
    cats = ["MFU 算力\n利用率 (%)", "Padding\n浪费 (%)", "Data 等待\n占比 (%)", "峰值显存\n占用 (GB)"]
    l4_vals = [l4_s.get("mfu", 0), l4_s.get("pad_pct", 0), l4_s.get("data_pct", 0), l4_s.get("vram_peak", 0)]
    a100_vals = [a100_s.get("mfu", 0), a100_s.get("pad_pct", 0), a100_s.get("data_pct", 0), a100_s.get("vram_peak", 0)]

    x = np.arange(len(cats))
    w = 0.34
    b1 = ax4.bar(x - w / 2, l4_vals, width=w, color=C_AMBER, alpha=0.9, label="L4 (bs=16×16)")
    b2 = ax4.bar(x + w / 2, a100_vals, width=w, color=C_BLUE, alpha=0.9, label="A100 (bs=32×8)")
    ax4.set_xticks(x)
    ax4.set_xticklabels(cats, fontsize=8.8)
    ax4.set_ylim(0, 29)
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            fmt = f"{v:.2f}" if v < 1 else f"{v:.1f}"
            ax4.text(bar.get_x() + bar.get_width() / 2, v + 0.5, fmt, ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_TEXT)
    ax4.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor=C_CARD, edgecolor=C_GRID)

    # ================================================================
    # 面板 5：SFT 监督微调曲线（2 Epochs，1,500 步）
    # ================================================================
    ax5 = axes[1, 1]
    style_ax(ax5, "5. SFT 微调曲线（Alpaca-zh 5万条 · 2 Epochs）", "SFT 优化步数（Step）", "SFT Loss（仅计算回答）")
    if sft_rows:
        s_steps = np.array([r["step"] for r in sft_rows])
        s_loss = np.array([r["loss"] for r in sft_rows])
        s_ppl = np.array([r["ppl"] for r in sft_rows])
        ep2_idx = next((i for i, r in enumerate(sft_rows) if r.get("epoch", 1) >= 2), None)
        ax5.plot(s_steps, s_loss, color=C_GREEN, linewidth=2.2, label="SFT Loss")
        if ep2_idx is not None:
            ep2_step = s_steps[ep2_idx]
            ax5.axvline(ep2_step, color=C_MUTED, linestyle=":", linewidth=1.3)
            ax5.text(ep2_step + 25, 2.86, "Epoch 2 开始", fontsize=8.3, color=C_MUTED)

        ax5_r = ax5.twinx()
        ax5_r.plot(s_steps, s_ppl, color=C_PURPLE, linewidth=1.4, linestyle="--", alpha=0.8, label="SFT PPL")
        ax5_r.set_ylabel("Perplexity (PPL)", fontsize=9.5, color=C_PURPLE)
        ax5_r.tick_params(axis="y", colors=C_PURPLE, labelsize=8.8)
        ax5_r.spines["top"].set_visible(False)

        ax5.annotate(
            f"开局 {s_loss[0]:.2f} → 终局 {s_loss[-1]:.2f}\n(PPL {s_ppl[0]:.1f} → {s_ppl[-1]:.2f}, 用时 {sft_rows[-1]['elapsed_s']/60:.1f}min)",
            xy=(s_steps[-1], s_loss[-1]),
            xytext=(420, 2.66),
            fontsize=8.3,
            fontweight="bold",
            color=C_GREEN,
            bbox=dict(boxstyle="round,pad=0.32", fc="#ECFDF5", ec=C_GREEN, lw=0.9),
            arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.1),
        )
        h1, l1 = ax5.get_legend_handles_labels()
        h2, l2 = ax5_r.get_legend_handles_labels()
        ax5.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.0, frameon=True, facecolor=C_CARD, edgecolor=C_GRID)
    else:
        ax5.text(0.5, 0.5, "未找到 sft_metrics.jsonl", ha="center", va="center", transform=ax5.transAxes, color=C_MUTED)

    # ================================================================
    # 面板 6：FirstLLM 100M 一代满血对照组毕业成绩单
    # ================================================================
    ax6 = axes[1, 2]
    ax6.set_facecolor(C_CARD)
    ax6.set_xticks([])
    ax6.set_yticks([])
    for sp in ax6.spines.values():
        sp.set_color("#CBD5E1")
        sp.set_linewidth(1.1)
    ax6.set_title(f"6. {model_name} 一代对照组毕业成绩单", fontsize=12.5, fontweight="bold", color=C_TEXT, pad=10, loc="left")

    last_tr = trains[-1]
    total_h = last_tr["elapsed_s"] / 3600.0
    sft_last = sft_rows[-1] if sft_rows else {}

    summary_lines = [
        ("模型规模", "100.39M (14L · 768d · 12Q/4KV · 16k词表)"),
        ("预训练语料", "1.995B Tokens (509.4万条 · Edu80%+Wiki20%)"),
        ("跨卡接力", f"L4 (step 0→8400) + A100 (8400→19900)"),
        ("预训练总耗时", f"{total_h:.2f} 小时 (L4 19.7h + A100 6.8h)"),
        ("预训练终局", f"Train {last_tr['loss']:.4f} / Val {final_ev['val_loss']:.4f} (PPL {final_ev['val_ppl']:.2f})"),
        ("SFT 终局", f"Loss {sft_last.get('loss', 0):.4f} (PPL {sft_last.get('ppl', 0):.2f} · 9.9 min)"),
        ("实测三大靶心", "① MFU 仅 5.9%~9.1%  ② Pad 浪费 23.2%"),
        ("", "③ 老 SFT 模板脏 + 缺 DPO & 多轮 Mask"),
        ("二代核心方向", "FlashAttn + compile + Packing + Muon + DPO"),
    ]

    y_pos = 0.94
    for k, v in summary_lines:
        if k:
            ax6.text(0.05, y_pos, k, fontsize=9.0, fontweight="bold", color=C_BLUE, transform=ax6.transAxes, va="top")
        ax6.text(0.33, y_pos, v, fontsize=8.8, color=C_TEXT, transform=ax6.transAxes, va="top")
        y_pos -= 0.084

    ax6.plot([0.05, 0.95], [0.165, 0.165], color=C_GRID, linewidth=0.9, transform=ax6.transAxes)
    ax6.text(
        0.05,
        0.135,
        "注：step 8,420 同一步跨卡比对 L4(3.1998) vs A100(3.2003) 仅差 0.00045，\n验证 16×16→32×8 续训数学等价；Val 跳变系 eval_batches=32 样本数翻倍所致。",
        fontsize=7.6,
        color=C_MUTED,
        transform=ax6.transAxes,
        va="top",
        linespacing=1.45,
    )

    # 顶栏大标题
    fig.suptitle(
        f"{model_name} 一代满血对照组（20 亿 Tokens 预训练 + SFT）全维度观测报告",
        fontsize=16.5,
        fontweight="bold",
        color=C_TEXT,
        y=0.962,
    )
    fig.text(
        0.5,
        0.922,
        f"Google Colab L4 → A100-40GB 真断点接力实测  |  总计 19,900 步 / 1.995B Tokens / 26.54 小时  |  零过拟合（Val 3.0051 ≈ Train 2.9970）",
        ha="center",
        fontsize=10.2,
        color=C_MUTED,
    )

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=C_BG)
    plt.close(fig)
    print(f"✅ 看板已生成：{out_path}（字体：{font_used}）")


def main():
    parser = argparse.ArgumentParser(description="绘制 Thymi-100M-v1 全维度训练看板")
    parser.add_argument("--pretrain-log", default="logs/metrics.jsonl")
    parser.add_argument("--sft-log", default="logs/sft_metrics.jsonl")
    parser.add_argument("--out", default="logs/training_dashboard.png")
    parser.add_argument("--name", default="Thymi-100M-v1", help="图表主标题中的模型名称")
    args = parser.parse_args()
    build_dashboard(args.pretrain_log, args.sft_log, args.out, model_name=args.name)


if __name__ == "__main__":
    main()
