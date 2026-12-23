import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPORT_FILE = "/mnt/workspace/vllm-agent-serving/reports/phase5_gateway.json"
OUT_PNG = "/mnt/workspace/vllm-agent-serving/reports/phase5_gateway_academic.png"
OUT_PDF = "/mnt/workspace/vllm-agent-serving/reports/phase5_gateway_academic.pdf"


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
        "legend.fontsize": 8.5,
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

    rr = data["round_robin"]
    pa = data["prefix_aware"]
    cfg = data["cluster_config"]

    # 统一浅色系科研配色
    f_rose = "#F2A79B"
    f_teal = "#8CCBC0"
    f_blue = "#8EB2DC"
    f_apricot = "#F7CE96"
    l_rose = "#C0483E"
    l_teal = "#1F6F61"
    l_blue = "#2C5282"
    t_edge = "#4A5568"
    t_dark = "#2D3748"

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.2), dpi=300)
    plt.subplots_adjust(wspace=0.34, hspace=0.40)

    # =====================================================================
    # (a) Multi-Turn Mean TTFT Trajectory (Turn 1 Cold -> Turns 2-4 Steady)
    # =====================================================================
    ax = axes[0, 0]
    style_ax(ax)
    turns = [t["turn"] for t in rr["per_turn"]]
    rr_ttft = [t["mean_ttft_ms"] for t in rr["per_turn"]]
    pa_ttft = [t["mean_ttft_ms"] for t in pa["per_turn"]]

    ax.plot(turns, rr_ttft, color=l_rose, marker="s", markersize=7, markerfacecolor="white",
            markeredgewidth=2.0, linewidth=2.2, label="Round-Robin (Cache Thrashing)", zorder=4)
    ax.plot(turns, pa_ttft, color=l_teal, marker="o", markersize=7, markerfacecolor="white",
            markeredgewidth=2.0, linewidth=2.2, label="Prefix-Aware (HRW Affinity)", zorder=5)

    ymax_a = max(rr_ttft + pa_ttft) * 1.32
    ax.set_ylim(0, ymax_a)
    ax.set_xticks(turns)
    ax.set_xticklabels([f"Turn {t}\n({'Cold' if t == 1 else 'Multi-Turn'})" for t in turns])
    ax.set_ylabel(r"Mean TTFT (ms) $\downarrow$", fontweight="bold", color=t_dark)
    ax.set_title("(a) Multi-Turn TTFT Trajectory Across Waves", pad=10, loc="left", color=t_dark)
    ax.legend(loc="upper right")

    for x_i, yr, yp in zip(turns, rr_ttft, pa_ttft):
        ax.annotate(f"{yr:.0f}", (x_i, yr), textcoords="offset points", xytext=(0, 8),
                    ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=l_rose)
        offset_y = -15 if abs(yr - yp) < ymax_a * 0.12 else 8
        va_p = "top" if offset_y < 0 else "bottom"
        ax.annotate(f"{yp:.0f}", (x_i, yp), textcoords="offset points", xytext=(0, offset_y),
                    ha="center", va=va_p, fontsize=8.3, fontweight="bold", color=l_teal)

    # =====================================================================
    # (b) Steady-State (Turns 2-4) TTFT Percentile Breakdown
    # =====================================================================
    ax = axes[0, 1]
    style_ax(ax)
    cats_b = ["Mean TTFT", "P50 TTFT", "P95 TTFT", "P99 TTFT"]
    v_rr = [rr["steady_mean_ttft_ms"], rr["steady_p50_ttft_ms"], rr["steady_p95_ttft_ms"], rr["steady_p99_ttft_ms"]]
    v_pa = [pa["steady_mean_ttft_ms"], pa["steady_p50_ttft_ms"], pa["steady_p95_ttft_ms"], pa["steady_p99_ttft_ms"]]
    x = np.arange(len(cats_b))
    w = 0.34

    b1 = ax.bar(x - w/2, v_rr, width=w, color=f_rose, edgecolor=t_edge, linewidth=0.8, label="Round-Robin", zorder=3)
    b2 = ax.bar(x + w/2, v_pa, width=w, color=f_teal, edgecolor=t_edge, linewidth=0.8, hatch="//", label="Prefix-Aware", zorder=3)

    ymax_b = max(v_rr + v_pa) * 1.34
    ax.set_ylim(0, ymax_b)
    ax.set_xticks(x)
    ax.set_xticklabels(cats_b)
    ax.set_ylabel(r"TTFT Latency (ms) $\downarrow$", fontweight="bold", color=t_dark)
    ax.set_title("(b) Steady-State TTFT Distribution (Turns 2-4)", pad=10, loc="left", color=t_dark)
    ax.legend(loc="upper left")

    for bar, val in zip(b1, v_rr):
        ax.text(bar.get_x() + bar.get_width()/2, val + ymax_b * 0.02, f"{val:.0f}",
                ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=l_rose)
    for bar, val, base in zip(b2, v_pa, v_rr):
        drop = (1.0 - val / max(base, 1e-3)) * 100.0
        ax.text(bar.get_x() + bar.get_width()/2, val + ymax_b * 0.02, f"{val:.0f}\n(-{drop:.0f}%)",
                ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=l_teal)

    # =====================================================================
    # (c) Cluster Prefix Cache Hit Rate & Output Throughput
    # =====================================================================
    ax = axes[1, 0]
    style_ax(ax)
    strats = ["Round-Robin\n(Stateless)", "Prefix-Aware\n(HRW Affinity)"]
    hrs = [rr["steady_hit_rate_pct"], pa["steady_hit_rate_pct"]]
    tps = [rr["steady_output_tps"], pa["steady_output_tps"]]
    x = np.arange(len(strats))

    b_tps = ax.bar(x - w/2, tps, width=w, color=f_blue, edgecolor=t_edge, linewidth=0.8,
                   label="Cluster Throughput (tok/s)", zorder=3)
    ax.set_ylim(0, max(tps) * 1.38)
    ax.set_xticks(x)
    ax.set_xticklabels(strats)
    ax.set_ylabel(r"Output Throughput (tokens/s) $\uparrow$", fontweight="bold", color=l_blue)
    ax.tick_params(axis="y", labelcolor=l_blue)
    ax.set_title("(c) Cluster Throughput & Cache Hit Rate", pad=10, loc="left", color=t_dark)

    for bar, val in zip(b_tps, tps):
        ax.text(bar.get_x() + bar.get_width()/2, val + max(tps) * 0.025, f"{val:.0f}",
                ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=l_blue)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(l_teal)
    ax2.spines["right"].set_linewidth(0.9)
    b_hr = ax2.bar(x + w/2, hrs, width=w, color=f_teal, edgecolor=t_edge, linewidth=0.8, hatch="//",
                   label="Prefix Cache Hit Rate (%)", zorder=3)
    ax2.set_ylim(0, 128)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylabel(r"Cache Hit Rate (%) $\uparrow$", fontweight="bold", color=l_teal)
    ax2.tick_params(axis="y", labelcolor=l_teal)

    for bar, val in zip(b_hr, hrs):
        ax2.text(bar.get_x() + bar.get_width()/2, val + 2.5, f"{val:.1f}%",
                 ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=l_teal)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", ncol=1)

    # =====================================================================
    # (d) Per-Worker Cache Hit Rate & Request Balance
    # =====================================================================
    ax = axes[1, 1]
    style_ax(ax)
    workers = [w_info["worker"] for w_info in rr["steady_per_worker_cache"]]
    rr_w_hr = [w_info["hit_rate_pct"] for w_info in rr["steady_per_worker_cache"]]
    pa_w_hr = [w_info["hit_rate_pct"] for w_info in pa["steady_per_worker_cache"]]
    rr_w_cnt = [rr["backend_request_distribution"].get(wk, 0) for wk in workers]
    pa_w_cnt = [pa["backend_request_distribution"].get(wk, 0) for wk in workers]

    x = np.arange(len(workers))
    b1 = ax.bar(x - w/2, rr_w_hr, width=w, color=f_rose, edgecolor=t_edge, linewidth=0.8, label="Round-Robin Hit Rate", zorder=3)
    b2 = ax.bar(x + w/2, pa_w_hr, width=w, color=f_apricot, edgecolor=t_edge, linewidth=0.8, hatch="..", label="Prefix-Aware Hit Rate", zorder=3)

    ax.set_ylim(0, 128)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xticks(x)
    ax.set_xticklabels([wk.replace("(", "\n(port ") for wk in workers])
    ax.set_ylabel(r"Per-Worker Hit Rate (%) $\uparrow$", fontweight="bold", color=t_dark)
    ax.set_title("(d) Per-Worker Cache Efficiency & Load Split", pad=10, loc="left", color=t_dark)
    ax.legend(loc="upper right")

    for bar, val, cnt in zip(b1, rr_w_hr, rr_w_cnt):
        ax.text(bar.get_x() + bar.get_width()/2, val + 2.5, f"{val:.1f}%\n({cnt} req)",
                ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=l_rose)
    for bar, val, cnt in zip(b2, pa_w_hr, pa_w_cnt):
        ax.text(bar.get_x() + bar.get_width()/2, val + 2.5, f"{val:.1f}%\n({cnt} req)",
                ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#9C4221")

    ws_k = rr["working_set_tokens_est"] / 1000.0
    cap_k = cfg["kv_capacity_per_worker"] / 1000.0
    fig.suptitle(
        f"Phase 5 Gateway Routing: Round-Robin vs. Prefix-Aware on 2x vLLM Replicas "
        f"(Working Set {ws_k:.0f}K vs. Worker KV {cap_k:.0f}K)",
        fontsize=12.4, fontweight="bold", color=t_dark, y=0.98
    )

    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    fig.savefig(OUT_PDF, bbox_inches="tight")
    print(f"阶段五浅色学术图已生成: {OUT_PNG}")
    print(f"阶段五矢量 PDF 已生成: {OUT_PDF}")


if __name__ == "__main__":
    main()
