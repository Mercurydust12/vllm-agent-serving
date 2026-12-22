import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import numpy as np

REPORT_FILE = "/mnt/workspace/vllm-agent-serving/reports/phase3_engines.json"
OUT_PNG = "/mnt/workspace/vllm-agent-serving/reports/phase3_vllm_vs_sglang_academic.png"
OUT_PDF = "/mnt/workspace/vllm-agent-serving/reports/phase3_vllm_vs_sglang_academic.pdf"


def configure_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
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
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.6, color="#D8D8D8", alpha=0.9, zorder=0)
    ax.set_axisbelow(True)


def main():
    configure_style()
    with open(REPORT_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    eng_keys = ["vLLM-V1", "SGLang"]
    eng_labels = ["vLLM V1", "SGLang"]

    # 与阶段二完全统一的浅色马卡龙学术配色
    c_vllm = "#8EB2DC"   # 柔和矢车菊蓝
    c_sgl = "#8CCBC0"    # 柔和薄荷青
    c_lav = "#C8CBE0"    # 柔和薰衣草灰
    c_rose = "#F2A79B"   # 柔和珊瑚粉

    t_vllm = "#2C5282"
    t_sgl = "#1F6F61"
    t_rose = "#C0483E"
    t_edge = "#4A5568"
    t_dark = "#2D3748"

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.0), dpi=300)
    plt.subplots_adjust(wspace=0.28, hspace=0.38)
    w = 0.34

    # (a) Cold vs. Warm Agent TTFT (Log Scale)
    ax = axes[0, 0]
    style_ax(ax)
    metrics_a = ["Cold Prefill\nMean TTFT (C=8)", "Warm Agent\nMean TTFT (C=16)", "Warm Agent\nP99 TTFT (C=16)"]
    v_vals = [
        data["vLLM-V1"]["cold_prefill_c8"]["mean_ttft_ms"],
        data["vLLM-V1"]["warm_tree_agent_c16"]["mean_ttft_ms"],
        data["vLLM-V1"]["warm_tree_agent_c16"]["p99_ttft_ms"],
    ]
    s_vals = [
        data["SGLang"]["cold_prefill_c8"]["mean_ttft_ms"],
        data["SGLang"]["warm_tree_agent_c16"]["mean_ttft_ms"],
        data["SGLang"]["warm_tree_agent_c16"]["p99_ttft_ms"],
    ]
    x = np.arange(len(metrics_a))
    b1 = ax.bar(x - w/2, v_vals, width=w, color=c_vllm, edgecolor=t_edge, linewidth=0.8, label="vLLM V1 (Block-Hash APC)", zorder=3)
    b2 = ax.bar(x + w/2, s_vals, width=w, color=c_sgl, edgecolor=t_edge, linewidth=0.8, hatch="//", label="SGLang (RadixAttention)", zorder=3)

    ax.set_yscale("log")
    ax.set_ylim(80, max(v_vals + s_vals) * 3.8)
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.set_yticks([100, 300, 1000, 3000, 10000])
    ax.set_ylabel("Latency (ms, Log Scale, Lower = Better)", fontweight="bold", color=t_dark)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_a)
    ax.set_title("(a) Prefix Reuse Latency: Cold vs. Warm Agent (~2.9K ctx)", pad=10, loc="left", color=t_dark)
    ax.legend(loc="upper right")

    for bar, val in zip(b1, v_vals):
        ax.text(bar.get_x() + bar.get_width()/2, val * 1.14, f"{val:.1f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=t_vllm)
    for bar, val in zip(b2, s_vals):
        ax.text(bar.get_x() + bar.get_width()/2, val * 1.14, f"{val:.1f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=t_sgl)

    # (b) Throughput & Hit Rate
    ax = axes[0, 1]
    style_ax(ax)
    cats_b = ["Cold Prefill\n(C=8, 0% Hit)", "Warm Tree-Agent\n(C=16, 4 Branches)"]
    v_tps = [data["vLLM-V1"]["cold_prefill_c8"]["output_tps"], data["vLLM-V1"]["warm_tree_agent_c16"]["output_tps"]]
    s_tps = [data["SGLang"]["cold_prefill_c8"]["output_tps"], data["SGLang"]["warm_tree_agent_c16"]["output_tps"]]
    x = np.arange(len(cats_b))
    b1 = ax.bar(x - w/2, v_tps, width=w, color=c_vllm, edgecolor=t_edge, linewidth=0.8, label="vLLM V1", zorder=3)
    b2 = ax.bar(x + w/2, s_tps, width=w, color=c_sgl, edgecolor=t_edge, linewidth=0.8, hatch="//", label="SGLang", zorder=3)

    ymax_b = max(v_tps + s_tps) * 1.38
    ax.set_ylim(0, ymax_b)
    ax.set_ylabel("Output Throughput (tokens/s, Higher = Better)", fontweight="bold", color=t_dark)
    ax.set_xticks(x)
    ax.set_xticklabels(cats_b)
    ax.set_title("(b) Agent Workload Throughput & Cache Hit Rate", pad=10, loc="left", color=t_dark)
    ax.legend(loc="upper left")

    for idx, (bar, val) in enumerate(zip(b1, v_tps)):
        txt = f"{val:.0f}\n(Hit {data['vLLM-V1']['warm_tree_agent_c16']['cache_hit_rate_pct']:.1f}%)" if idx == 1 else f"{val:.1f}"
        ax.text(bar.get_x() + bar.get_width()/2, val + ymax_b * 0.02, txt, ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=t_vllm)

    for idx, (bar, val) in enumerate(zip(b2, s_tps)):
        txt = f"{val:.0f}\n(Hit {data['SGLang']['warm_tree_agent_c16']['cache_hit_rate_pct']:.1f}%)" if idx == 1 else f"{val:.1f}"
        ax.text(bar.get_x() + bar.get_width()/2, val + ymax_b * 0.02, txt, ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=t_sgl)

    # (c) Constrained JSON Decoding
    ax = axes[1, 0]
    style_ax(ax)
    free_tps = [data[k]["json_unconstrained_c16"]["output_tps"] for k in eng_keys]
    guid_tps = [data[k]["json_guided_c16"]["output_tps"] for k in eng_keys]
    free_val = [data[k]["json_unconstrained_c16"]["valid_json_pct"] for k in eng_keys]
    guid_val = [data[k]["json_guided_c16"]["valid_json_pct"] for k in eng_keys]
    ret_pct = [data[k]["json_guided_c16"]["throughput_retention_pct"] for k in eng_keys]

    x = np.arange(len(eng_labels))
    b1 = ax.bar(x - w/2, free_tps, width=w, color=c_lav, edgecolor=t_edge, linewidth=0.8, label="Unconstrained (Prompt Only)", zorder=3)
    b2 = ax.bar(x + w/2, guid_tps, width=w, color=c_rose, edgecolor=t_edge, linewidth=0.8, hatch="..", label="Strict JSON Schema (xgrammar)", zorder=3)

    ymax_c = max(free_tps + guid_tps) * 1.40
    ax.set_ylim(0, ymax_c)
    ax.set_ylabel("Output Throughput (tokens/s, Higher = Better)", fontweight="bold", color=t_dark)
    ax.set_xticks(x)
    ax.set_xticklabels(eng_labels)
    ax.set_title("(c) Constrained JSON Decoding Throughput & Validity (C=16)", pad=10, loc="left", color=t_dark)
    ax.legend(loc="upper right")

    for bar, val, vp in zip(b1, free_tps, free_val):
        ax.text(bar.get_x() + bar.get_width()/2, val + ymax_c * 0.02, f"{val:.0f}\n(Valid {vp:.0f}%)", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#4A5568")
    for bar, val, vp, rp in zip(b2, guid_tps, guid_val, ret_pct):
        ax.text(bar.get_x() + bar.get_width()/2, val + ymax_c * 0.02, f"{val:.0f} ({rp:.1f}%)\n(Valid {vp:.0f}%)", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=t_rose)

    # (d) ITL Tail Distribution
    ax = axes[1, 1]
    style_ax(ax)
    cats_d = ["P50 ITL", "P95 ITL", "P99 ITL"]
    v_itl = [
        data["vLLM-V1"]["warm_tree_agent_c16"]["p50_itl_ms"],
        data["vLLM-V1"]["warm_tree_agent_c16"]["p95_itl_ms"],
        data["vLLM-V1"]["warm_tree_agent_c16"]["p99_itl_ms"],
    ]
    s_itl = [
        data["SGLang"]["warm_tree_agent_c16"]["p50_itl_ms"],
        data["SGLang"]["warm_tree_agent_c16"]["p95_itl_ms"],
        data["SGLang"]["warm_tree_agent_c16"]["p99_itl_ms"],
    ]
    x = np.arange(len(cats_d))
    b1 = ax.bar(x - w/2, v_itl, width=w, color=c_vllm, edgecolor=t_edge, linewidth=0.8, label="vLLM V1", zorder=3)
    b2 = ax.bar(x + w/2, s_itl, width=w, color=c_sgl, edgecolor=t_edge, linewidth=0.8, hatch="//", label="SGLang", zorder=3)

    ymax_d = max(v_itl + s_itl) * 1.36
    ax.set_ylim(0, ymax_d)
    ax.set_ylabel("Inter-Token Latency (ms, Lower = Better)", fontweight="bold", color=t_dark)
    ax.set_xticks(x)
    ax.set_xticklabels(cats_d)
    ax.set_title("(d) Decode Stability: Warm Agent ITL Distribution (C=16)", pad=10, loc="left", color=t_dark)
    ax.legend(loc="upper left")

    for bar, val in zip(b1, v_itl):
        ax.text(bar.get_x() + bar.get_width()/2, val + ymax_d * 0.02, f"{val:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=t_vllm)
    for bar, val in zip(b2, s_itl):
        ax.text(bar.get_x() + bar.get_width()/2, val + ymax_d * 0.02, f"{val:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=t_sgl)

    fig.suptitle(
        "Architectural Benchmark: vLLM V1 vs. SGLang on Agent & Structured-JSON Workloads (A10, AWQ-Int4)",
        fontsize=13.2, fontweight="bold", color=t_dark, y=0.98
    )

    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    fig.savefig(OUT_PDF, bbox_inches="tight")
    print(f"阶段三浅色学术图已更新: {OUT_PNG}")


if __name__ == "__main__":
    main()
