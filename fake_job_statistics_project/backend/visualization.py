"""
Publication-grade static Matplotlib/Seaborn charts (saved to outputs/graphs/)
and structured visualization JSON payloads for the interactive React/Recharts frontend.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from analysis import (
    get_all_conditional_probabilities,
    get_dataset_overview,
    get_descriptive_statistics,
    get_missing_values_analysis,
)
from bayesian import get_bayesian_comparison_summary
from data_loader import PROJECT_ROOT

GRAPHS_DIR = PROJECT_ROOT / "outputs" / "graphs"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "statistical_reports"

PALETTE = {
    "navy": "#0F172A",
    "slate": "#334155",
    "blue": "#2563EB",
    "teal": "#0D9488",
    "amber": "#D97706",
    "crimson": "#DC2626",
    "light_grid": "#E2E8F0",
}


def _configure_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
    })


def generate_all_static_charts(output_dir: Path | None = None) -> list[str]:
    """Generate all 5 required publication-quality charts and return saved file paths."""
    out_dir = output_dir or GRAPHS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    _configure_style()

    overview = get_dataset_overview()
    missing = get_missing_values_analysis()
    cond_all = get_all_conditional_probabilities()
    bayes_summary = get_bayesian_comparison_summary()
    saved_paths: list[str] = []

    # 1. Class distribution (Legitimate vs Fraudulent)
    cls = overview["class_distribution"]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    labels = ["Legitimate (0)", "Fraudulent (1)"]
    counts = [cls["legitimate_count"], cls["fraudulent_count"]]
    pcts = [cls["legitimate_pct"], cls["fraudulent_pct"]]
    colors = [PALETTE["teal"], PALETTE["crimson"]]
    bars = ax.bar(labels, counts, color=colors, width=0.52, edgecolor="#1E293B", linewidth=0.6)
    ax.set_title("Class Distribution: Legitimate vs. Fraudulent Job Postings (N = 17,880)")
    ax.set_ylabel("Number of Job Postings")
    ax.set_ylim(0, max(counts) * 1.18)
    ax.grid(axis="x", visible=False)
    for bar, count, pct in zip(bars, counts, pcts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 350,
            f"{count:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color=PALETTE["navy"],
        )
    fig.tight_layout()
    p1 = out_dir / "01_class_distribution.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(str(p1))

    # 2. Missing values analysis
    cols_mv = [c for c in missing["columns"] if c["missing_count"] > 0]
    cols_mv_sorted = sorted(cols_mv, key=lambda x: x["missing_pct"])
    fig, ax = plt.subplots(figsize=(8.8, 5.6))
    y_labels = [c["column"] for c in cols_mv_sorted]
    y_vals = [c["missing_pct"] for c in cols_mv_sorted]
    bars = ax.barh(y_labels, y_vals, color=PALETTE["blue"], edgecolor="#1E293B", linewidth=0.5, alpha=0.9)
    ax.set_title("Missing Values Percentage Across Dataset Columns")
    ax.set_xlabel("Missing Values (%)")
    ax.set_xlim(0, 98)
    ax.grid(axis="y", visible=False)
    for bar, item in zip(bars, cols_mv_sorted):
        ax.text(
            bar.get_width() + 1.1,
            bar.get_y() + bar.get_height() / 2,
            f"{item['missing_pct']:.2f}% ({item['missing_count']:,})",
            va="center",
            fontsize=8.8,
            color=PALETTE["navy"],
        )
    fig.tight_layout()
    p2 = out_dir / "02_missing_values.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(str(p2))

    # 3. Feature frequency comparison (Within-class prevalence of key risk indicators)
    key_signals = [
        ("No Company Profile", "has_company_profile", "0"),
        ("No Company Logo", "has_company_logo", "0"),
        ("No Screening Questions", "has_questions", "0"),
        ("Telecommuting = Yes", "telecommuting", "1"),
        ("Salary Range Present", "has_salary_range", "1"),
    ]
    n_legit = cls["legitimate_count"]
    n_fraud = cls["fraudulent_count"]
    sig_labels = []
    legit_prev = []
    fraud_prev = []
    feat_lookup = {f["feature_key"]: f for f in cond_all["features"]}
    for disp, fkey, raw_v in key_signals:
        prob_item = next(p for p in feat_lookup[fkey]["probabilities"] if p["raw_value"] == raw_v)
        sig_labels.append(disp)
        legit_prev.append(prob_item["legitimate_count"] / n_legit * 100)
        fraud_prev.append(prob_item["numerator_fraudulent"] / n_fraud * 100)

    x_idx = range(len(sig_labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    b1 = ax.bar([i - width / 2 for i in x_idx], legit_prev, width, label="Legitimate Postings (%)", color=PALETTE["teal"])
    b2 = ax.bar([i + width / 2 for i in x_idx], fraud_prev, width, label="Fraudulent Postings (%)", color=PALETTE["crimson"])
    ax.set_title("Within-Class Feature Prevalence: Legitimate vs. Fraudulent Postings")
    ax.set_ylabel("Prevalence Within Class (%)")
    ax.set_xticks(list(x_idx))
    ax.set_xticklabels(sig_labels, rotation=15, ha="right")
    ax.set_ylim(0, 88)
    ax.legend(frameon=True)
    ax.grid(axis="x", visible=False)
    for bar in b1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.2, f"{bar.get_height():.1f}%", ha="center", fontsize=8.5)
    for bar in b2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.2, f"{bar.get_height():.1f}%", ha="center", fontsize=8.5)
    fig.tight_layout()
    p3 = out_dir / "03_feature_frequency_comparison.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(str(p3))

    # 4. Conditional probability comparison P(F | X) across key states
    cond_items = []
    for fkey in ["has_company_profile", "has_company_logo", "has_questions", "telecommuting", "has_salary_range"]:
        for p in feat_lookup[fkey]["probabilities"]:
            cond_items.append((p["label"], p["p_fraud_given_x_pct"]))
    cond_items.sort(key=lambda x: x[1])
    fig, ax = plt.subplots(figsize=(9.2, 5.8))
    c_labels = [x[0] for x in cond_items]
    c_vals = [x[1] for x in cond_items]
    c_colors = [PALETTE["crimson"] if v > cls["fraudulent_pct"] else PALETTE["teal"] for v in c_vals]
    bars = ax.barh(c_labels, c_vals, color=c_colors, edgecolor="#1E293B", linewidth=0.5)
    ax.axvline(cls["fraudulent_pct"], color=PALETTE["navy"], linestyle="--", linewidth=1.4, label=f"Baseline Prior P(F) = {cls['fraudulent_pct']:.2f}%")
    ax.set_title("Conditional Probability P(Fraudulent | X) Across Binary Job Characteristics")
    ax.set_xlabel("Conditional Fraud Probability (%)")
    ax.set_xlim(0, max(c_vals) + 4.0)
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="y", visible=False)
    for bar, val in zip(bars, c_vals):
        ax.text(bar.get_width() + 0.35, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center", fontsize=9, fontweight="bold")
    fig.tight_layout()
    p4 = out_dir / "04_conditional_probability_comparison.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(str(p4))

    # 5. Bayesian posterior probability comparison (Prior vs Posterior across top risk signals)
    ranked = bayes_summary["ranked_risk_signals"][:10]
    ranked_rev = list(reversed(ranked))
    fig, ax = plt.subplots(figsize=(9.6, 5.8))
    r_labels = [f"{r['feature_label']}: {r['observed_label']}" for r in ranked_rev]
    r_vals = [r["probabilities"]["posterior_p_f_given_x_pct"] for r in ranked_rev]
    prior_pct = bayes_summary["prior_fraud_pct"]
    bar_colors = [PALETTE["crimson"] if v >= 10 else (PALETTE["amber"] if v > prior_pct else PALETTE["blue"]) for v in r_vals]
    bars = ax.barh(r_labels, r_vals, color=bar_colors, edgecolor="#1E293B", linewidth=0.5)
    ax.axvline(prior_pct, color=PALETTE["navy"], linestyle="--", linewidth=1.4, label=f"Prior P(F) = {prior_pct:.2f}%")
    ax.set_title("Bayesian Posterior Probability P(F | X) Ranked by Fraud Signal Strength")
    ax.set_xlabel("Posterior Fraud Probability (%)")
    ax.set_xlim(0, max(r_vals) + 4.2)
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="y", visible=False)
    for bar, r in zip(bars, ranked_rev):
        pct = r["probabilities"]["posterior_p_f_given_x_pct"]
        lift = r["probabilities"]["posterior_to_prior_lift"]
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2, f"{pct:.2f}% ({lift:.2f}x)", va="center", fontsize=8.8)
    fig.tight_layout()
    p5 = out_dir / "05_bayesian_posterior_comparison.png"
    fig.savefig(p5, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(str(p5))

    return saved_paths


def export_statistical_reports(output_dir: Path | None = None) -> str:
    """Export computed descriptive, conditional, and Bayesian summaries to outputs/statistical_reports/."""
    out_dir = output_dir or REPORTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "overview": get_dataset_overview(),
        "missing_values": get_missing_values_analysis(),
        "descriptive_statistics": get_descriptive_statistics(),
        "conditional_probabilities": get_all_conditional_probabilities(),
        "bayesian_summary": get_bayesian_comparison_summary(),
    }
    report_path = out_dir / "statistical_summary.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return str(report_path)


def get_distribution_chart_data() -> dict[str, Any]:
    overview = get_dataset_overview()
    missing = get_missing_values_analysis()
    cond_all = get_all_conditional_probabilities()
    cls = overview["class_distribution"]

    feat_lookup = {f["feature_key"]: f for f in cond_all["features"]}
    n_legit = cls["legitimate_count"]
    n_fraud = cls["fraudulent_count"]

    feature_prevalence = []
    for label, fkey, raw_v in [
        ("No Company Profile", "has_company_profile", "0"),
        ("No Company Logo", "has_company_logo", "0"),
        ("No Screening Questions", "has_questions", "0"),
        ("Telecommuting = Yes", "telecommuting", "1"),
        ("Salary Range Present", "has_salary_range", "1"),
    ]:
        p_item = next(p for p in feat_lookup[fkey]["probabilities"] if p["raw_value"] == raw_v)
        feature_prevalence.append({
            "feature": label,
            "legitimate_pct": round(p_item["legitimate_count"] / n_legit * 100, 2),
            "fraudulent_pct": round(p_item["numerator_fraudulent"] / n_fraud * 100, 2),
            "legitimate_count": p_item["legitimate_count"],
            "fraudulent_count": p_item["numerator_fraudulent"],
        })

    return {
        "class_distribution": [
            {"name": "Legitimate (0)", "count": cls["legitimate_count"], "percentage": cls["legitimate_pct"]},
            {"name": "Fraudulent (1)", "count": cls["fraudulent_count"], "percentage": cls["fraudulent_pct"]},
        ],
        "missing_values": missing["columns"],
        "feature_prevalence": feature_prevalence,
    }


def get_conditional_chart_data() -> dict[str, Any]:
    cond_all = get_all_conditional_probabilities()
    overview = get_dataset_overview()
    prior_pct = overview["class_distribution"]["fraudulent_pct"]
    items = []
    for feat in cond_all["features"]:
        for p in feat["probabilities"]:
            if p["p_fraud_given_x_pct"] is not None:
                items.append({
                    "feature_key": feat["feature_key"],
                    "feature_label": feat["label"],
                    "category": p["label"],
                    "display_name": f"{feat['label']}: {p['label']}",
                    "fraud_rate_pct": p["p_fraud_given_x_pct"],
                    "legit_rate_pct": p["p_legit_given_x_pct"],
                    "count_total": p["denominator_total_with_x"],
                    "count_fraud": p["numerator_fraudulent"],
                    "relative_risk": p["relative_risk_vs_prior"],
                })
    return {
        "baseline_prior_pct": prior_pct,
        "items": items,
    }


def get_bayesian_chart_data() -> dict[str, Any]:
    summary = get_bayesian_comparison_summary()
    ranked = [
        {
            "signal": f"{r['feature_label']}: {r['observed_label']}",
            "feature_key": r["feature_key"],
            "observed_value": r["observed_value"],
            "prior_pct": r["probabilities"]["prior_p_f_pct"],
            "likelihood_pct": r["probabilities"]["likelihood_p_x_given_f_pct"],
            "evidence_pct": r["probabilities"]["evidence_p_x_pct"],
            "posterior_pct": r["probabilities"]["posterior_p_f_given_x_pct"],
            "lift": r["probabilities"]["posterior_to_prior_lift"],
            "count_x": r["counts"]["observed_x_count"],
            "count_x_fraud": r["counts"]["fraud_and_x_count"],
        }
        for r in summary["ranked_risk_signals"]
    ]
    return {
        "prior_fraud_pct": summary["prior_fraud_pct"],
        "ranked_signals": ranked,
    }
