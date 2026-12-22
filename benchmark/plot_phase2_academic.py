import json
import math
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PHASE1_FILE = "/mnt/workspace/vllm-agent-serving/reports/phase1_baseline_hf.json"
PHASE2_FILE = "/mnt/workspace/vllm-agent-serving/reports/phase2_quantization.json"
OUT_PNG = "/mnt/workspace/vllm-agent-serving/reports/phase2_quantization_academic.png"
OUT_PDF = "/mnt/workspace/vllm-agent-serving/reports/phase2_quantization_academic.pdf"


def wilson_ci_95(k: int, n: int):
    if n == 0:
        return 0.0, 0.0
    z = 1.96
    p = k / n
    denom = 1.0 + (z ** 2) / n
    center = (p + (z ** 2) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p)) / n + (z ** 2) / (4.0 * n ** 2))) / denom
    return max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0)


def configure_academic_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.9,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "legend.fontsize": 8.6,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def style_axes(ax, keep_right=False):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(keep_right)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.6, color="#D8D8D8", alpha=0.9, zorder=0)
    ax.set_axisbelow(True)


def main():
    configure_academic_style()

    with open(PHASE2_FILE, "r", encoding="utf-8") as f:
        p2 = json.load(f)

    hf_c8_tps = None
    if os.path.exists(PHASE1_FILE):
        with open(PHASE1_FILE, "r", encoding="utf-8") as f:
            p1 = json.load(f)
        b8 = next((x for x in p1.get("static_batch", []) if x["batch_size"] == 8), None)
        if b8:
            hf_c8_tps = b8["total_tokens_per_s"]

    order = ["vLLM-BF16", "vLLM-GPTQ-Int8", "vLLM-GPTQ-Int4", "vLLM-AWQ-Int4"]
    labels = ["BF16\n(W16A16)", "GPTQ-Int8\n(W8A16)", "GPTQ-Int4\n(W4A16)", "AWQ-Int4\n(W4A16)"]

    vram = [p2[k]["weight_vram_gb"] for k in order]
    kv_k = [p2[k]["kv_cache_tokens"] / 1000.0 for k in order]
    c1_tps = [p2[k]["single_stream"]["tokens_per_s"] for k in order]
    c8_tps = [p2[k]["concurrency_8"]["total_tps"] for k in order]
    c16_tps = [p2[k]["concurrency_16"]["total_tps"] for k in order]

    ttft_1 = [p2[k]["single_stream"]["ttft_ms"] for k in order]
    ttft_16_p99 = [p2[k]["concurrency_16"]["p99_ttft_ms"] for k in order]
    tpot_1 = [p2[k]["single_stream"]["tpot_ms"] for k in order]

    acc_pct = [p2[k]["accuracy"]["accuracy_pct"] for k in order]
    acc_k = [p2[k]["accuracy"]["correct"] for k in order]
    acc_n = [p2[k]["accuracy"]["samples"] for k in order]

    # 浅色系科研马卡龙配色（浅填色 + 深字/深折线保清晰）
    c_blue = "#8EB2DC"     # 柔和矢车菊蓝
    c_teal = "#8CCBC0"     # 柔和薄荷青
    c_sky = "#BFE0F5"      # 柔和冰川蓝
    c_rose = "#F2A79B"     # 柔和珊瑚粉
    c_apricot = "#F7CE96"  # 柔和杏橘色
    c_lav = "#C8CBE0"      # 柔和薰衣草灰

    t_blue = "#2C5282"     # 配套深蓝文字
    t_rose = "#C0483E"     # 配套珊瑚红折线与参考线
    t_edge = "#4A5568"     # 柔和炭灰描边
    t_dark = "#2D3748"     # 主文字色

    x = np.arange(len(labels))
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.0), dpi=300)
    plt.subplots_adjust(wspace=0.36, hspace=0.36)

    # (a) Memory Footprint & KV Cache Headroom
    ax = axes[0, 0]
    style_axes(ax, keep_right=True)
    bars = ax.bar(
        x, vram, width=0.48, color=c_blue,
        edgecolor=t_edge, linewidth=0.85, label="Model Weight VRAM (GiB)", zorder=3
    )
    ax.set_xlim(-0.55, 3.60)
    ax.set_ylim(0, max(vram) * 1.38)
    ax.set_ylabel("Weight VRAM (GiB)", color=t_blue, fontweight="bold")
    ax.tick_params(axis="y", labelcolor=t_blue)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("(a) Memory Footprint & KV Cache Headroom", pad=10, loc="left", color=t_dark)

    for bar, v in zip(bars, vram):
        ax.text(
            bar.get_x() + bar.get_width() / 2, v + 0.45,
            f"{v:.2f}", ha="center", va="bottom",
            fontsize=9, fontweight="bold", color=t_blue, zorder=5
        )

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(t_rose)
    ax2.spines["right"].set_linewidth(0.9)
    ax2.plot(
        x, kv_k, color=t_rose, marker="o", markersize=7,
        markerfacecolor="white", markeredgewidth=2.0, linewidth=2.1,
        label="KV Cache Capacity (k tokens)", zorder=6
    )
    ax2.set_ylim(0, max(kv_k) * 1.44)
    ax2.set_ylabel("Available KV Cache (k tokens)", color=t_rose, fontweight="bold")
    ax2.tick_params(axis="y", labelcolor=t_rose)

    kv_base = kv_k[0]
    ann_cfgs = [
        ((0, -14), "center", "top", False),
        ((-9, 7),  "right",  "bottom", True),
        ((0, 9),   "center", "bottom", True),
        ((0, 9),   "center", "bottom", True),
    ]
    for xi, kv, (xyoff, ha, va, show_ratio) in zip(x, kv_k, ann_cfgs):
        ratio = kv / kv_base
        label_txt = f"{kv:.1f}k\n({ratio:.2f}×)" if show_ratio else f"{kv:.1f}k"
        ax2.annotate(
            label_txt, (xi, kv),
            textcoords="offset points", xytext=xyoff, ha=ha, va=va,
            fontsize=8.3, fontweight="bold", color=t_rose, linespacing=1.12,
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.92),
            zorder=7
        )

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.01))

    # (b) Throughput Scaling
    ax = axes[0, 1]
    style_axes(ax)
    w = 0.25
    b1 = ax.bar(x - w, c1_tps, width=w, color=c_sky, edgecolor=t_edge, linewidth=0.75, label="Concurrency = 1", zorder=3)
    b8 = ax.bar(x, c8_tps, width=w, color=c_teal, edgecolor=t_edge, linewidth=0.75, hatch="//", label="Concurrency = 8", zorder=3)
    b16 = ax.bar(x + w, c16_tps, width=w, color=c_blue, edgecolor=t_edge, linewidth=0.75, label="Concurrency = 16", zorder=3)

    if hf_c8_tps is not None:
        ax.axhline(
            hf_c8_tps, color=t_rose, linestyle="--", linewidth=1.6, zorder=5,
            label=f"HF Static Batch=8 ({hf_c8_tps:.0f} tok/s)"
        )

    ax.set_ylim(0, max(c16_tps) * 1.30)
    ax.set_ylabel("Aggregate Throughput (tokens/s)", fontweight="bold", color=t_dark)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("(b) Throughput Scaling (vLLM V1 vs. HF Baseline)", pad=10, loc="left", color=t_dark)
    ax.legend(loc="upper left", ncol=1)

    base_c16 = c16_tps[0]
    for bar, v in zip(b1, c1_tps):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 24, f"{v:.0f}", ha="center", va="bottom", fontsize=7.9, color=t_dark)
    for bar, v in zip(b8, c8_tps):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 24, f"{v:.0f}", ha="center", va="bottom", fontsize=7.9, color=t_dark)
    for idx, (bar, v) in enumerate(zip(b16, c16_tps)):
        speedup = v / base_c16
        txt = f"{v:.0f}\n(1.00×)" if idx == 0 else f"{v:.0f}\n({speedup:.2f}×)"
        ax.text(
            bar.get_x() + bar.get_width() / 2, v + 26, txt,
            ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=t_blue
        )

    # (c) Latency Breakdown
    ax = axes[1, 0]
    style_axes(ax)
    l1_b = ax.bar(x - w, ttft_1, width=w, color=c_sky, edgecolor=t_edge, linewidth=0.75, label="Single TTFT", zorder=3)
    l2_b = ax.bar(x, ttft_16_p99, width=w, color=c_rose, edgecolor=t_edge, linewidth=0.75, label="Conc=16 P99 TTFT", zorder=3)
    l3_b = ax.bar(x + w, tpot_1, width=w, color=c_apricot, edgecolor=t_edge, linewidth=0.75, hatch="..", label="Single TPOT", zorder=3)

    ax.set_ylim(0, max(ttft_16_p99) * 1.32)
    ax.set_ylabel("Latency (ms, Lower = Better)", fontweight="bold", color=t_dark)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("(c) Prefill (TTFT) & Decode (TPOT) Latency", pad=10, loc="left", color=t_dark)
    ax.legend(loc="upper right", ncol=2)

    for bars_grp in (l1_b, l2_b, l3_b):
        for bar in bars_grp:
            val = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2, val + 1.8,
                f"{val:.1f}", ha="center", va="bottom", fontsize=8.1, color=t_dark
            )

    # (d) GSM8K Accuracy
    ax = axes[1, 1]
    style_axes(ax)

    ci_highs, err_lower, err_upper = [], [], []
    for k_i, n_i, pct_i in zip(acc_k, acc_n, acc_pct):
        lo, hi = wilson_ci_95(k_i, n_i)
        ci_highs.append(hi)
        err_lower.append(max(0.0, pct_i - lo))
        err_upper.append(max(0.0, hi - pct_i))

    bar_colors = [c_lav, c_teal, c_sky, c_blue]
    ax.bar(x, acc_pct, width=0.50, color=bar_colors, edgecolor=t_edge, linewidth=0.85, zorder=3)
    ax.errorbar(
        x, acc_pct, yerr=[err_lower, err_upper],
        fmt="none", ecolor="#333333", elinewidth=1.3, capsize=4.5, capthick=1.3, zorder=5
    )
    ax.axhline(
        acc_pct[0], color=t_rose, linestyle="--", linewidth=1.3, alpha=0.95, zorder=4,
        label=f"BF16 Baseline ({acc_pct[0]:.1f}%)"
    )

    ax.set_ylim(0, 118)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Exact Match Accuracy (%)", fontweight="bold", color=t_dark)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title(f"(d) GSM8K Accuracy (n={acc_n[0]}, 95% Wilson CI)", pad=10, loc="left", color=t_dark)
    ax.legend(loc="lower right")

    for xi, pct_i, k_i, n_i, hi in zip(x, acc_pct, acc_k, acc_n, ci_highs):
        ax.text(
            xi, hi + 2.2, f"{pct_i:.1f}%\n({k_i}/{n_i})",
            ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=t_dark
        )

    fig.suptitle(
        "Quantization Trade-off Analysis of Qwen2.5-7B-Instruct on NVIDIA A10 (24 GB, vLLM 0.35.0)",
        fontsize=13.5, fontweight="bold", color=t_dark, y=0.98
    )

    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    fig.savefig(OUT_PDF, bbox_inches="tight")
    print(f"阶段二浅色学术图已更新: {OUT_PNG}")


if __name__ == "__main__":
    main()
