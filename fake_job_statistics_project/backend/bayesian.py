"""
Central Bayes' Theorem implementation and direct conditional probability verification
for Fake Job Posting statistical analysis.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from analysis import CONDITIONAL_FEATURE_SPECS, compute_conditional_for_feature
from data_loader import get_datasets

VERIFICATION_TOLERANCE = 1e-12


def _spec_map() -> dict[str, dict[str, Any]]:
    return {spec["key"]: spec for spec in CONDITIONAL_FEATURE_SPECS}


def get_available_bayesian_features() -> dict[str, Any]:
    """Return all available job characteristics and their valid observed values."""
    _, prepared_df, _ = get_datasets()
    features = []
    for spec in CONDITIONAL_FEATURE_SPECS:
        col = spec["column"]
        vc = prepared_df[col].value_counts()
        value_labels = spec["value_labels"]
        options = []
        for raw_val, count in vc.items():
            label = value_labels.get(raw_val, str(raw_val)) if value_labels else str(raw_val)
            options.append({
                "value": str(raw_val),
                "label": label,
                "count": int(count),
            })
        features.append({
            "feature_key": spec["key"],
            "label": spec["label"],
            "feature_type": spec["feature_type"],
            "missing_policy": spec["missing_policy"],
            "options": options,
        })
    return {"features": features}


def calculate_bayes_for_observation(feature_key: str, observed_value: str) -> dict[str, Any]:
    """
    Compute P(F|X) = [P(X|F) * P(F)] / P(X) using actual dataset frequencies
    and verify against direct conditional probability P(F ∩ X) / P(X).
    """
    specs = _spec_map()
    if feature_key not in specs:
        raise ValueError(
            f"Unsupported feature '{feature_key}'. Valid features: {sorted(specs.keys())}"
        )

    spec = specs[feature_key]
    col = spec["column"]
    _, prepared_df, _ = get_datasets()

    # Normalize observed_value matching
    series_as_str = prepared_df[col].astype(str)
    valid_raw_values = list(series_as_str.unique())
    target_str = str(observed_value).strip()

    if target_str not in valid_raw_values:
        # Allow case-insensitive match or label match for convenience
        lower_map = {v.lower(): v for v in valid_raw_values}
        if target_str.lower() in lower_map:
            target_str = lower_map[target_str.lower()]
        elif spec["value_labels"]:
            label_to_raw = {lbl.lower(): str(k) for k, lbl in spec["value_labels"].items()}
            if target_str.lower() in label_to_raw:
                target_str = label_to_raw[target_str.lower()]

    n_total = int(len(prepared_df))
    fraud_mask = prepared_df["fraudulent"] == 1
    legit_mask = prepared_df["fraudulent"] == 0
    n_fraud = int(fraud_mask.sum())
    n_legit = int(legit_mask.sum())

    x_mask = series_as_str == target_str
    n_x = int(x_mask.sum())
    n_x_and_fraud = int((x_mask & fraud_mask).sum())
    n_x_and_legit = int((x_mask & legit_mask).sum())

    display_label = target_str
    if spec["value_labels"]:
        for k, lbl in spec["value_labels"].items():
            if str(k) == target_str:
                display_label = lbl
                break

    if n_total == 0 or n_fraud == 0:
        raise ValueError("Dataset does not contain valid observations or fraudulent cases.")

    prior_f = n_fraud / n_total
    prior_not_f = n_legit / n_total

    # Zero denominator guard
    if n_x == 0:
        return {
            "feature_key": feature_key,
            "feature_label": spec["label"],
            "observed_value": target_str,
            "observed_label": display_label,
            "undefined": True,
            "error_reason": (
                f"Zero observations found for '{spec['label']} = {target_str}'. "
                "Because the evidence P(X) = 0 / N = 0, the denominator of Bayes' Theorem is zero "
                "and P(F|X) is mathematically undefined."
            ),
            "counts": {
                "total_postings": n_total,
                "total_fraudulent": n_fraud,
                "total_legitimate": n_legit,
                "observed_x_count": 0,
                "fraud_and_x_count": 0,
                "legit_and_x_count": 0,
            },
        }

    likelihood_x_given_f = n_x_and_fraud / n_fraud
    likelihood_x_given_not_f = n_x_and_legit / n_legit
    evidence_x = n_x / n_total
    evidence_law_total_prob = (likelihood_x_given_f * prior_f) + (likelihood_x_given_not_f * prior_not_f)

    posterior_f_given_x = (likelihood_x_given_f * prior_f) / evidence_x
    posterior_not_f_given_x = 1.0 - posterior_f_given_x
    direct_conditional = n_x_and_fraud / n_x

    abs_diff = abs(posterior_f_given_x - direct_conditional)
    verified = abs_diff <= VERIFICATION_TOLERANCE

    likelihood_ratio = (
        likelihood_x_given_f / likelihood_x_given_not_f
        if likelihood_x_given_not_f > 0
        else None
    )
    lift_vs_prior = posterior_f_given_x / prior_f if prior_f > 0 else None

    cond_detail = compute_conditional_for_feature(spec)

    step_by_step = [
        {
            "step": 1,
            "title": "Prior Probability P(F)",
            "formula": "P(F) = Count(Fraudulent) / N",
            "substitution": f"{n_fraud:,} / {n_total:,}",
            "value": round(prior_f, 6),
            "percentage": round(prior_f * 100, 4),
            "meaning": f"Before observing any feature, {prior_f*100:.2f}% of all {n_total:,} postings in the dataset are fraudulent.",
        },
        {
            "step": 2,
            "title": "Likelihood P(X | F)",
            "formula": "P(X | F) = Count(X ∩ F) / Count(F)",
            "substitution": f"{n_x_and_fraud:,} / {n_fraud:,}",
            "value": round(likelihood_x_given_f, 6),
            "percentage": round(likelihood_x_given_f * 100, 4),
            "meaning": f"Among the {n_fraud:,} confirmed fraudulent postings, {likelihood_x_given_f*100:.2f}% exhibit '{display_label}'.",
        },
        {
            "step": 3,
            "title": "Evidence P(X)",
            "formula": "P(X) = Count(X) / N = P(X|F)P(F) + P(X|Fᶜ)P(Fᶜ)",
            "substitution": f"{n_x:,} / {n_total:,}",
            "value": round(evidence_x, 6),
            "percentage": round(evidence_x * 100, 4),
            "meaning": f"Across the entire dataset, {evidence_x*100:.2f}% ({n_x:,} postings) exhibit '{display_label}'.",
        },
        {
            "step": 4,
            "title": "Posterior Probability P(F | X)",
            "formula": "P(F | X) = [P(X | F) × P(F)] / P(X)",
            "substitution": f"({likelihood_x_given_f:.6f} × {prior_f:.6f}) / {evidence_x:.6f}",
            "value": round(posterior_f_given_x, 6),
            "percentage": round(posterior_f_given_x * 100, 4),
            "meaning": f"Updating the prior belief after observing '{display_label}' yields a posterior fraud probability of {posterior_f_given_x*100:.2f}%.",
        },
        {
            "step": 5,
            "title": "Direct Conditional Verification",
            "formula": "P(F | X) = Count(X ∩ F) / Count(X)",
            "substitution": f"{n_x_and_fraud:,} / {n_x:,}",
            "value": round(direct_conditional, 6),
            "percentage": round(direct_conditional * 100, 4),
            "meaning": f"Matches Bayes' Theorem exactly (absolute difference = {abs_diff:.2e} ≤ {VERIFICATION_TOLERANCE:.0e}).",
        },
    ]

    direction_word = "increases" if posterior_f_given_x > prior_f else "decreases"
    lift_text = f"{lift_vs_prior:.2f}×" if lift_vs_prior is not None else "N/A"

    interpretation = (
        f"Observing '{spec['label']} = {display_label}' {direction_word} the probability of fraud from "
        f"the baseline prior of {prior_f*100:.2f}% to a posterior probability of {posterior_f_given_x*100:.2f}% "
        f"({lift_text} the baseline rate). Conversely, the probability that the posting is legitimate is "
        f"{posterior_not_f_given_x*100:.2f}% ({n_x_and_legit:,} out of {n_x:,} postings). "
        f"Because this is a single-feature statistical association on an imbalanced dataset ({n_legit:,} legitimate vs {n_fraud:,} fraudulent), "
        f"it provides probabilistic evidence rather than deterministic proof or causal confirmation."
    )

    return {
        "feature_key": feature_key,
        "feature_label": spec["label"],
        "observed_value": target_str,
        "observed_label": display_label,
        "undefined": False,
        "formula": "P(F | X) = [P(X | F) × P(F)] / P(X)",
        "counts": {
            "total_postings": n_total,
            "total_fraudulent": n_fraud,
            "total_legitimate": n_legit,
            "observed_x_count": n_x,
            "fraud_and_x_count": n_x_and_fraud,
            "legit_and_x_count": n_x_and_legit,
        },
        "probabilities": {
            "prior_p_f": round(prior_f, 6),
            "prior_p_f_pct": round(prior_f * 100, 4),
            "prior_p_not_f": round(prior_not_f, 6),
            "likelihood_p_x_given_f": round(likelihood_x_given_f, 6),
            "likelihood_p_x_given_f_pct": round(likelihood_x_given_f * 100, 4),
            "likelihood_p_x_given_not_f": round(likelihood_x_given_not_f, 6),
            "likelihood_p_x_given_not_f_pct": round(likelihood_x_given_not_f * 100, 4),
            "evidence_p_x": round(evidence_x, 6),
            "evidence_p_x_pct": round(evidence_x * 100, 4),
            "evidence_law_total_prob": round(evidence_law_total_prob, 6),
            "posterior_p_f_given_x": round(posterior_f_given_x, 6),
            "posterior_p_f_given_x_pct": round(posterior_f_given_x * 100, 4),
            "posterior_p_not_f_given_x": round(posterior_not_f_given_x, 6),
            "posterior_p_not_f_given_x_pct": round(posterior_not_f_given_x * 100, 4),
            "direct_conditional_p_f_given_x": round(direct_conditional, 6),
            "direct_conditional_p_f_given_x_pct": round(direct_conditional * 100, 4),
            "abs_verification_diff": float(f"{abs_diff:.4e}"),
            "verified_within_tolerance": bool(verified),
            "likelihood_ratio": round(likelihood_ratio, 4) if likelihood_ratio is not None else None,
            "posterior_to_prior_lift": round(lift_vs_prior, 4) if lift_vs_prior is not None else None,
        },
        "step_by_step": step_by_step,
        "contingency_table": cond_detail["contingency_table"],
        "missing_policy": spec["missing_policy"],
        "interpretation": interpretation,
        "statistical_disclaimer": (
            "Statistical Estimate Notice: This posterior probability reflects historical conditional frequencies "
            "from the Kaggle dataset (N = 17,880). It does not predict any individual job posting with certainty "
            "and does not imply causation."
        ),
    }


def get_bayesian_comparison_summary() -> dict[str, Any]:
    """
    Calculate and compare Bayesian posteriors for all binary features and key categorical risk states,
    plus provide complete worked numerical examples using real dataset frequencies.
    """
    binary_pairs = [
        ("has_company_profile", "0"),
        ("has_company_profile", "1"),
        ("has_company_logo", "0"),
        ("has_company_logo", "1"),
        ("telecommuting", "1"),
        ("telecommuting", "0"),
        ("has_salary_range", "1"),
        ("has_salary_range", "0"),
        ("has_questions", "0"),
        ("has_questions", "1"),
    ]
    categorical_highlights = [
        ("employment_type", "Part-time"),
        ("employment_type", "Unknown / Not Specified"),
        ("employment_type", "Full-time"),
        ("employment_type", "Contract"),
        ("employment_type", "Temporary"),
    ]

    binary_results = [calculate_bayes_for_observation(fk, val) for fk, val in binary_pairs]
    categorical_results = [calculate_bayes_for_observation(fk, val) for fk, val in categorical_highlights]

    # Sort risk signals descending by posterior P(F|X)
    all_signals = binary_results + categorical_results
    ranked_risk_signals = sorted(
        all_signals,
        key=lambda item: item["probabilities"]["posterior_p_f_given_x"],
        reverse=True,
    )

    worked_examples = [
        calculate_bayes_for_observation("has_company_logo", "0"),
        calculate_bayes_for_observation("has_company_profile", "0"),
        calculate_bayes_for_observation("has_questions", "0"),
    ]

    all_verified = all(item["probabilities"]["verified_within_tolerance"] for item in all_signals)

    return {
        "prior_fraud_probability": binary_results[0]["probabilities"]["prior_p_f"],
        "prior_fraud_pct": binary_results[0]["probabilities"]["prior_p_f_pct"],
        "all_verified": all_verified,
        "verification_tolerance": VERIFICATION_TOLERANCE,
        "binary_feature_results": binary_results,
        "categorical_highlight_results": categorical_results,
        "ranked_risk_signals": ranked_risk_signals,
        "worked_examples": worked_examples,
    }
