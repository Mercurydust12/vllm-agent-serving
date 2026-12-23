import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import numpy as np
import pandas as pd

REPORT_FILE = "/mnt/workspace/vllm-agent-serving/reports/phase4_preemption.json"
OUT_PNG = "/mnt/workspace/vllm-agent-serving/reports/phase4_preemption_academic.png"
OUT_PDF = "/mnt/workspace/vllm-agent-serving/reports/phase4_preemption_academic.pdf"


def configure_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "font.size": 10,
        "axes.titlesize": 11.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.9,
        "xtick.labelsize": 9.3,
        "ytick.labelsize": 9.3,
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "legend.fontsize": 8.4,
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

    if "chaos_baseline" not in data or "tuned_chunked" not in data:
        print("等待对照组与调优组均完成后绘图。")
        return

    c_chaos = data["chaos_baseline"]
    c_tuned = data["tuned_chunked"]
    df_chaos = pd.read_csv(c_chaos["metrics_csv"])
    df_tuned = pd.read_csv(c_tuned["metrics_csv"])

    # 统一浅色系学术配色（浅填充 + 深色线/文字）
    f_rose = "#F2A79B"
    f_teal = "#8CCBC0"
    f_blue = "#8EB2DC"
    l_rose = "#C0483E"
    l_teal = "#1F6F61"
    l_blue = "#2C5282"
    t_edge = "#4A5568"
    t_dark = "#2D3748"

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.2), dpi=300)
    plt.subplots_adjust(wspace=0.32, hspace=0.40)

    # =====================================================================
    # (a) KV Cache Utilization Time-Series
    # =====================================================================
    ax = axes[0, 0]
    style_ax(ax)
    ax.plot(df_chaos["elapsed_s"], df_chaos["kv_cache_pct"], color=l_rose, linewidth=2.0,
            label=f"Unoptimized (seqs=128, chunk=8192)", zorder=4)
    ax.fill_between(df_chaos["elapsed_s"], df_chaos["kv_cache_pct"], color=f_rose, alpha=0.25, zorder=2)

    ax.plot(df_tuned["elapsed_s"], df_tuned["kv_cache_pct"], color=l_teal, linewidth=2.0, linestyle="-",
            label=f"Tuned (seqs=20, chunk=512)", zorder=5)
    ax.fill_between(df_tuned["elapsed_s"], df_tuned["kv_cache_pct"], color=f_teal, alpha=0.28, zorder=3)

    ax.axhline(95.0, color="#888888", linestyle=":", linewidth=1.2, zorder=1)
    ax.text(max(df_chaos["elapsed_s"].max(), df_tuned["elapsed_s"].max()) * 0.98, 96.5,
            "95% Danger Threshold", ha="right", va="bottom", fontsize=8.0, color="#666666", style="italic")

    ax.set_ylim(0, 115)
    ax.set_xlabel("Elapsed Time (s)", fontweight="bold", color=t_dark)
    ax.set_ylabel("KV Cache Utilization (%)", fontweight="bold", color=t_dark)
    ax.set_title("(a) KV Cache Pressure Over Time", pad=10, loc="left", color=t_dark)
    ax.legend(loc="lower right")

    # =====================================================================
    # (b) Cumulative Preemptions Over Time
    # =====================================================================
    ax = axes[0, 1]
    style_ax(ax)
    ax.step(df_chaos["elapsed_s"], df_chaos["preemptions_delta"], where="post", color=l_rose, linewidth=2.2,
            label=f"Unoptimized (Total = {c_chaos['total_preemptions']})", zorder=4)
    ax.fill_between(df_chaos["elapsed_s"], df_chaos["preemptions_delta"], step="post", color=f_rose, alpha=0.30, zorder=2)

    ax.step(df_tuned["elapsed_s"], df_tuned["preemptions_delta"], where="post", color=l_teal, linewidth=2.2,
            label=f"Tuned (Total = {c_tuned['total_preemptions']})", zorder=5)

    max_p = max(c_chaos["total_preemptions"], c_tuned["total_preemptions"], 5)
    ax.set_ylim(-max_p * 0.05, max_p * 1.28)
    ax.set_xlabel("Elapsed Time (s)", fontweight="bold", color=t_dark)
    ax.set_ylabel(r"Cumulative Preemptions (count) $\downarrow$", fontweight="bold", color=t_dark)
    ax.set_title("(b) KV Cache Eviction / Preemption Events", pad=10, loc="left", color=t_dark)
    ax.legend(loc="upper left")

    # =====================================================================
    # (c) Scheduler Concurrency Dynamics (Running vs. Waiting)
    # =====================================================================
    ax = axes[1, 0]
    style_ax(ax)
    ax.plot(df_chaos["elapsed_s"], df_chaos["running"], color=l_rose, linewidth=2.0,
            label="Unoptimized: Running", zorder=4)
    ax.plot(df_tuned["elapsed_s"], df_tuned["running"], color=l_teal, linewidth=2.0,
            label="Tuned: Running (Capped)", zorder=5)
    ax.plot(df_tuned["elapsed_s"], df_tuned["waiting"], color=l_blue, linewidth=1.8, linestyle="--",
            label="Tuned: Waiting Queue", zorder=3)
    ax.fill_between(df_tuned["elapsed_s"], df_tuned["waiting"], color=f_blue, alpha=0.18, zorder=1)

    max_q = max(df_chaos["running"].max(), df_tuned["running"].max(), df_tuned["waiting"].max(), 20)
    ax.set_ylim(0, max_q * 1.32)
    ax.set_xlabel("Elapsed Time (s)", fontweight="bold", color=t_dark)
    ax.set_ylabel("Active Requests (count)", fontweight="bold", color=t_dark)
    ax.set_title("(c) Scheduler Admission & Queue Backpressure", pad=10, loc="left", color=t_dark)
    ax.legend(loc="upper right", ncol=1)

    # =====================================================================
    # (d) Decode Tail Latency (ITL) Comparison (Log Scale)
    # =====================================================================
    ax = axes[1, 1]
    style_ax(ax)
    cats = ["Global\nP95 ITL", "Global\nP99 ITL", "Probe\nP99 ITL", "Global\nMax ITL"]
    v_chaos = [
        c_chaos["all_p95_itl_ms"],
        c_chaos["all_p99_itl_ms"],
        c_chaos["probe_p99_itl_ms"],
        c_chaos["all_max_itl_ms"],
    ]
    v_tuned = [
        c_tuned["all_p95_itl_ms"],
        c_tuned["all_p99_itl_ms"],
        c_tuned["probe_p99_itl_ms"],
        c_tuned["all_max_itl_ms"],
    ]
    x = np.arange(len(cats))
    w = 0.34
    b1 = ax.bar(x - w/2, v_chaos, width=w, color=f_rose, edgecolor=t_edge, linewidth=0.8,
                label=f"Unoptimized ({c_chaos['effective_output_tps']:.0f} tok/s)", zorder=3)
    b2 = ax.bar(x + w/2, v_tuned, width=w, color=f_teal, edgecolor=t_edge, linewidth=0.8, hatch="//",
                label=f"Tuned ({c_tuned['effective_output_tps']:.0f} tok/s)", zorder=3)

    ax.set_yscale("log")
    ymin_d = max(5, min(v_chaos + v_tuned) * 0.5)
    ymax_d = max(v_chaos + v_tuned) * 4.2
    ax.set_ylim(ymin_d, ymax_d)
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.set_ylabel(r"Inter-Token Latency (ms, log) $\downarrow$", fontweight="bold", color=t_dark)
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_title("(d) Decode Smoothness & HoL Blocking Mitigation", pad=10, loc="left", color=t_dark)
    ax.legend(loc="upper left")

    for bar, val in zip(b1, v_chaos):
        ax.text(bar.get_x() + bar.get_width()/2, val * 1.15, f"{val:.1f}",
                ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=l_rose)
    for bar, val in zip(b2, v_tuned):
        ax.text(bar.get_x() + bar.get_width()/2, val * 1.15, f"{val:.1f}",
                ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=l_teal)

    fig.suptitle(
        "Phase 4 Diagnostics: Mitigating KV Cache Preemption & HoL Blocking via vLLM V1 Scheduling (A10, AWQ)",
        fontsize=12.8, fontweight="bold", color=t_dark, y=0.98
    )

    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    fig.savefig(OUT_PDF, bbox_inches="tight")
    print(f"阶段四浅色学术诊断图已生成: {OUT_PNG}")
    print(f"阶段四矢量 PDF 已生成: {OUT_PDF}")


if __name__ == "__main__":
    main()
