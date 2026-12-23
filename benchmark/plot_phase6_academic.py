import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import numpy as np

REPORT_FILE = "/mnt/workspace/vllm-agent-serving/reports/phase6_poisson_goodput.json"
OUT_PNG = "/mnt/workspace/vllm-agent-serving/reports/phase6_goodput_academic.png"
OUT_PDF = "/mnt/workspace/vllm-agent-serving/reports/phase6_goodput_academic.pdf"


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

    sla = data["sla_config"]
    rr = data["round_robin"]
    pa = data["prefix_aware"]

    qps = [x["offered_qps"] for x in rr]
    rr_ttft = [x["p99_ttft_ms"] for x in rr]
    pa_ttft = [x["p99_ttft_ms"] for x in pa]
    rr_tpot = [x["p99_tpot_ms"] for x in rr]
    pa_tpot = [x["p99_tpot_ms"] for x in pa]
    rr_gp = [x["goodput_qps"] for x in rr]
    pa_gp = [x["goodput_qps"] for x in pa]
    rr_sla = [x["sla_attainment_pct"] for x in rr]
    pa_sla = [x["sla_attainment_pct"] for x in pa]

    # 统一浅色系科研马卡龙配色
    f_rose = "#F2A79B"
    f_teal = "#8CCBC0"
    l_rose = "#C0483E"
    l_teal = "#1F6F61"
    t_edge = "#4A5568"
    t_dark = "#2D3748"

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.2), dpi=300)
    plt.subplots_adjust(wspace=0.34, hspace=0.40)

    # (a) P99 TTFT vs. Offered Load (Log Scale)
    ax = axes[0, 0]
    style_ax(ax)
    ax.plot(qps, rr_ttft, color=l_rose, marker="s", markersize=7, markerfacecolor="white",
            markeredgewidth=2.0, linewidth=2.2, label="Round-Robin", zorder=4)
    ax.plot(qps, pa_ttft, color=l_teal, marker="o", markersize=7, markerfacecolor="white",
            markeredgewidth=2.0, linewidth=2.2, label="Prefix-Aware (HRW)", zorder=5)
    ax.axhline(sla["ttft_ms_max"], color="#555555", linestyle="--", linewidth=1.4,
               label=f"SLA Ceiling ({sla['ttft_ms_max']:.0f} ms)", zorder=2)

    ax.set_yscale("log")
    ax.set_ylim(max(50, min(rr_ttft + pa_ttft) * 0.55), max(rr_ttft + pa_ttft) * 3.2)
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.set_xticks(qps)
    ax.set_xlabel(r"Poisson Arrival Rate $\lambda$ (req/s)", fontweight="bold", color=t_dark)
    ax.set_ylabel(r"P99 TTFT (ms, log) $\downarrow$", fontweight="bold", color=t_dark)
    ax.set_title("(a) Tail Prefill Latency Under Poisson Load", pad=10, loc="left", color=t_dark)
    ax.legend(loc="upper left")

    for xi, yr, yp in zip(qps, rr_ttft, pa_ttft):
        ax.annotate(f"{yr:.0f}", (xi, yr), textcoords="offset points", xytext=(0, 7),
                    ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=l_rose)
        ax.annotate(f"{yp:.0f}", (xi, yp), textcoords="offset points", xytext=(0, -13),
                    ha="center", va="top", fontsize=8.0, fontweight="bold", color=l_teal)

    # (b) P99 TPOT vs. Offered Load
    ax = axes[0, 1]
    style_ax(ax)
    ax.plot(qps, rr_tpot, color=l_rose, marker="s", markersize=7, markerfacecolor="white",
            markeredgewidth=2.0, linewidth=2.2, label="Round-Robin", zorder=4)
    ax.plot(qps, pa_tpot, color=l_teal, marker="o", markersize=7, markerfacecolor="white",
            markeredgewidth=2.0, linewidth=2.2, label="Prefix-Aware (HRW)", zorder=5)
    ax.axhline(sla["tpot_ms_max"], color="#555555", linestyle="--", linewidth=1.4,
               label=f"SLA Ceiling ({sla['tpot_ms_max']:.0f} ms)", zorder=2)

    ymax_b = max(max(rr_tpot + pa_tpot), sla["tpot_ms_max"]) * 1.34
    ax.set_ylim(0, ymax_b)
    ax.set_xticks(qps)
    ax.set_xlabel(r"Poisson Arrival Rate $\lambda$ (req/s)", fontweight="bold", color=t_dark)
    ax.set_ylabel(r"P99 TPOT (ms) $\downarrow$", fontweight="bold", color=t_dark)
    ax.set_title("(b) Tail Decode Latency Under Poisson Load", pad=10, loc="left", color=t_dark)
    ax.legend(loc="upper left")

    for xi, yr, yp in zip(qps, rr_tpot, pa_tpot):
        off_r = 8 if yr >= yp else -13
        off_p = -13 if yr >= yp else 8
        ax.annotate(f"{yr:.1f}", (xi, yr), textcoords="offset points", xytext=(0, off_r),
                    ha="center", va="bottom" if off_r > 0 else "top", fontsize=8.0, fontweight="bold", color=l_rose)
        ax.annotate(f"{yp:.1f}", (xi, yp), textcoords="offset points", xytext=(0, off_p),
                    ha="center", va="bottom" if off_p > 0 else "top", fontsize=8.0, fontweight="bold", color=l_teal)

    # (c) Effective SLA Goodput vs. Offered Load
    ax = axes[1, 0]
    style_ax(ax)
    ax.plot(qps, qps, color="#999999", linestyle=":", linewidth=1.4, label="Ideal (100% SLA)", zorder=2)
    ax.plot(qps, rr_gp, color=l_rose, marker="s", markersize=7, markerfacecolor="white",
            markeredgewidth=2.0, linewidth=2.2, label=f"Round-Robin (Peak {max(rr_gp):.2f} req/s)", zorder=4)
    ax.fill_between(qps, rr_gp, color=f_rose, alpha=0.22, zorder=1)
    ax.plot(qps, pa_gp, color=l_teal, marker="o", markersize=7, markerfacecolor="white",
            markeredgewidth=2.0, linewidth=2.2, label=f"Prefix-Aware (Peak {max(pa_gp):.2f} req/s)", zorder=5)
    ax.fill_between(qps, pa_gp, color=f_teal, alpha=0.25, zorder=2)

    ax.set_ylim(0, max(qps) * 1.25)
    ax.set_xticks(qps)
    ax.set_xlabel(r"Poisson Arrival Rate $\lambda$ (req/s)", fontweight="bold", color=t_dark)
    ax.set_ylabel(r"SLA Goodput (req/s) $\uparrow$", fontweight="bold", color=t_dark)
    ax.set_title("(c) Effective Goodput Capacity Envelope", pad=10, loc="left", color=t_dark)
    ax.legend(loc="upper left")

    for xi, yr, yp in zip(qps, rr_gp, pa_gp):
        ax.annotate(f"{yp:.2f}", (xi, yp), textcoords="offset points", xytext=(0, 8),
                    ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=l_teal)
        if abs(yp - yr) > 0.35:
            ax.annotate(f"{yr:.2f}", (xi, yr), textcoords="offset points", xytext=(0, -13),
                        ha="center", va="top", fontsize=8.0, fontweight="bold", color=l_rose)

    # (d) SLA Attainment Rate (%) Across Arrival Rates
    ax = axes[1, 1]
    style_ax(ax)
    x = np.arange(len(qps))
    w = 0.35
    b1 = ax.bar(x - w/2, rr_sla, width=w, color=f_rose, edgecolor=t_edge, linewidth=0.8, label="Round-Robin", zorder=3)
    b2 = ax.bar(x + w/2, pa_sla, width=w, color=f_teal, edgecolor=t_edge, linewidth=0.8, hatch="//", label="Prefix-Aware", zorder=3)

    ax.set_ylim(0, 126)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r:.1f}" for r in qps])
    ax.set_xlabel(r"Poisson Arrival Rate $\lambda$ (req/s)", fontweight="bold", color=t_dark)
    ax.set_ylabel(r"SLA Attainment (%) $\uparrow$", fontweight="bold", color=t_dark)
    ax.set_title("(d) Request-Level SLA Attainment Rate", pad=10, loc="left", color=t_dark)
    ax.legend(loc="upper right")

    for bar, val in zip(b1, rr_sla):
        ax.text(bar.get_x() + bar.get_width()/2, val + 2.2, f"{val:.0f}%",
                ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=l_rose)
    for bar, val in zip(b2, pa_sla):
        ax.text(bar.get_x() + bar.get_width()/2, val + 2.2, f"{val:.0f}%",
                ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=l_teal)

    fig.suptitle(
        f"Phase 6 Capacity Planning: Open-Loop Poisson Goodput (SLA: TTFT <= {sla['ttft_ms_max']:.0f}ms, TPOT <= {sla['tpot_ms_max']:.0f}ms)",
        fontsize=12.6, fontweight="bold", color=t_dark, y=0.98
    )

    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    fig.savefig(OUT_PDF, bbox_inches="tight")
    print(f"阶段六浅色学术 Goodput 图已生成: {OUT_PNG}")
    print(f"阶段六矢量 PDF 已生成: {OUT_PDF}")


if __name__ == "__main__":
    main()
