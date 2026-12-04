"""Generate experiment analysis figures from observed pipeline outputs."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from step4_neutralize import STYLE_COLS

ROOT = Path(__file__).parent
DATA = ROOT / "data"
FIGS = ROOT / "figures"
FIGS.mkdir(exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#fafafa",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
})


def make_fig1_pit_coverage():
    yearly = pd.read_csv(DATA / "sp500_yearly.csv").groupby("year")["ticker"].nunique()
    meta = pd.read_csv(DATA / "panel_meta.csv").groupby("year")["cik"].nunique()
    step4 = pd.read_csv(DATA / "step4_neutralized.csv")
    q_counts = pd.to_datetime(step4["filingDate"]).dt.quarter.value_counts().sort_index()
    q_pct = q_counts / q_counts.sum() * 100

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    years = yearly.index.to_numpy()
    w = 0.38
    ax1.bar(years - w / 2, yearly.values, width=w, label="PIT S&P 500 Constituents", color="#94a3b8")
    ax1.bar(years + w / 2, meta.reindex(years).values, width=w, label="Active-CIK 10-K Coverage", color="#2563eb")
    ax1.set_title("Point-in-Time S&P 500 vs. 10-K Coverage (2015-2024)", fontweight="bold")
    ax1.set_xticks(years)
    ax1.set_xticklabels(years, rotation=45)
    ax1.set_ylabel("Number of Issuers")
    ax1.set_ylim(0, 620)
    ax1.legend(frameon=False, loc="upper left", ncol=2, fontsize=8.5)

    bars = ax2.bar(["Q1", "Q2", "Q3", "Q4"], q_pct.values, color=["#2563eb", "#cbd5e1", "#cbd5e1", "#cbd5e1"])
    ax2.set_title("10-K Filing Seasonality (n = 3,395)", fontweight="bold")
    ax2.set_ylabel("Share of Filings (%)")
    ax2.set_ylim(0, 95)
    for b, cnt, pct in zip(bars, q_counts.values, q_pct.values):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.8, f"{pct:.1f}%\n({cnt})", ha="center", fontsize=9)

    fig.tight_layout()
    fig.savefig(FIGS / "fig1_pit_coverage.png", dpi=160)
    plt.close(fig)


def make_fig2_orthogonality():
    df_tf = pd.read_csv(DATA / "step4_neutralized.csv")
    df_em = pd.read_csv(DATA / "step4_embed_neutralized.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
    y = np.arange(len(STYLE_COLS))
    h = 0.36

    for ax, df, title in [
        (ax1, df_tf, "TF-IDF Baseline (n = 3,395)"),
        (ax2, df_em, "Embedding + Full LM Branch (n = 3,282)"),
    ]:
        c_raw = df[STYLE_COLS].corrwith(df["raw_signal"]).values
        c_alp = df[STYLE_COLS].corrwith(df["alpha_signal"]).values
        ax.barh(y - h / 2, c_raw, height=h, label="Before Neutralization (raw_signal)", color="#ef4444", alpha=0.8)
        ax.barh(y + h / 2, c_alp, height=h, label="After Neutralization (alpha_signal)", color="#10b981")
        ax.axvline(0, color="#334155", linewidth=0.9)
        ax.set_yticks(y)
        ax.set_yticklabels(STYLE_COLS)
        ax.set_xlabel("Correlation with Factor Exposure")
        ax.set_title(title, fontweight="bold")
        ax.set_xlim(-0.16, 0.08)
        ax.legend(frameon=False, fontsize=8.5, loc="lower left")

    fig.tight_layout()
    fig.savefig(FIGS / "fig2_neutralization_orthogonality.png", dpi=160)
    plt.close(fig)


def make_fig3_subfeature_attribution():
    # Observed neutralized OOS Rank IC per individual sub-feature (from our Step 4/5 diagnostic)
    feats = [
        "rf_cosine_dist (1A)", "rf_rev_intensity (1A)", "rf_expansion (1A)",
        "rev_uncert (Tone)", "rev_net_tone (Tone)",
        "mdna_cosine_dist (7)", "mdna_rev_intensity (7)", "rev_litig (Tone)",
    ]
    ic_21_d1 = [-0.0239, -0.0105, -0.0077, -0.0147, -0.0116, 0.0199, 0.0143, 0.0284]
    ic_21_d2 = [-0.0198, -0.0165, -0.0145, -0.0249, -0.0009, -0.0031, 0.0029, 0.0272]

    y = np.arange(len(feats))
    h = 0.36
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.barh(y - h / 2, ic_21_d1, height=h, label="21d Forward Return (Delay = 1d)", color="#2563eb")
    ax.barh(y + h / 2, ic_21_d2, height=h, label="21d Forward Return (Delay = 2d)", color="#60a5fa")
    ax.axvline(0, color="#334155", linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(feats)
    ax.invert_yaxis()
    ax.set_xlabel("Pooled OOS Spearman Rank IC (Style & Momentum Neutralized)")
    ax.set_title("Sub-Feature Attribution: Item 1A & Uncertainty vs. Item 7 MD&A Sign Conflict", fontweight="bold")
    ax.set_xlim(-0.035, 0.038)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGS / "fig3_subfeature_attribution.png", dpi=160)
    plt.close(fig)


def make_fig4_alpha_decay():
    delays = np.array([1, 2, 3, 4, 5])
    # Exact observed results across iterations
    base_w = [0.0064, 0.0206, 0.0099, 0.0102, 0.0039]
    schA_w = [0.0307, 0.0390, 0.0226, 0.0254, 0.0133]
    gics_w = [0.0301, 0.0335, 0.0182, 0.0177, 0.0053]

    base_p = [0.0034, 0.0165, 0.0091, 0.0099, 0.0034]
    schA_p = [0.0301, 0.0376, 0.0230, 0.0293, 0.0161]
    gics_p = [0.0275, 0.0316, 0.0183, 0.0226, 0.0097]

    emb = pd.read_csv(DATA / "step5_embed_decay.csv")
    emb_w = emb["w_ic"].tolist()
    emb_p = emb["pool_ic"].tolist()
    emb_t = emb["pool_t"].tolist()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))

    for ax, series_dict, title, ylabel in [
        (ax1, {
            "1. Baseline TF-IDF": (base_w, "#94a3b8", "--o"),
            "2. Scheme A (TF-IDF)": (schA_w, "#3b82f6", "-s"),
            "3. Scheme A + GICS": (gics_w, "#10b981", "-^"),
            "4. Embed (MiniLM) + Full LM": (emb_w, "#dc2626", "-D"),
        }, "Sample-Weighted Quarterly OOS Rank IC", "Weighted Rank IC"),
        (ax2, {
            "1. Baseline TF-IDF": (base_p, "#94a3b8", "--o"),
            "2. Scheme A (TF-IDF)": (schA_p, "#3b82f6", "-s"),
            "3. Scheme A + GICS": (gics_p, "#10b981", "-^"),
            "4. Embed (MiniLM) + Full LM": (emb_p, "#dc2626", "-D"),
        }, "Pooled OOS Rank IC (2017-2024, 21d Horizon)", "Pooled Rank IC"),
    ]:
        for lbl, (vals, col, fmt) in series_dict.items():
            ax.plot(delays, vals, fmt, color=col, linewidth=2.0, markersize=6, label=lbl)
        ax.axhline(0.014, color="#64748b", linestyle=":", linewidth=1.1, label="Target Benchmark (0.014)")
        ax.set_xticks(delays)
        ax.set_xlabel("Delayed Entry Window (Trading Days after Acceptance)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        ax.set_ylim(0.0, 0.056)
        ax.legend(frameon=False, fontsize=8.2, loc="upper right")

    for d, v, t in zip(delays, emb_p, emb_t):
        ax2.annotate(f"t={t:.2f}", (d, v), textcoords="offset points", xytext=(0, 8),
                     ha="center", fontsize=8.5, color="#b91c1c", fontweight="bold")

    fig.tight_layout()
    fig.savefig(FIGS / "fig4_alpha_decay_comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_pit_coverage()
    make_fig2_orthogonality()
    make_fig3_subfeature_attribution()
    make_fig4_alpha_decay()
    print("Generated 4 figures in", FIGS)
