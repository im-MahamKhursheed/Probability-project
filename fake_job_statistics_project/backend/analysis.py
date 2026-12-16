"""
Descriptive statistical analysis, missing value diagnostics, dataset exploration,
probability laws, distribution/Z-score diagnostics, and conditional probability
contingency analysis on `fake_job_postings.csv`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu, norm, normaltest

from data_loader import get_datasets

NUMERICAL_FEATURES_META = [
    {
        "column": "title_char_length",
        "label": "Job Title Length (Characters)",
        "unit": "characters",
        "explanation": "Number of characters in the job title; measures headline verbosity.",
    },
    {
        "column": "description_char_length",
        "label": "Job Description Length (Characters)",
        "unit": "characters",
        "explanation": "Total characters in the posting description; measures detail completeness.",
    },
    {
        "column": "description_word_count",
        "label": "Job Description Word Count",
        "unit": "words",
        "explanation": "Number of whitespace-separated words in the job description.",
    },
    {
        "column": "company_profile_char_length",
        "label": "Company Profile Length (Characters, When Present)",
        "unit": "characters",
        "explanation": "Length of company background text among postings that include a profile.",
    },
    {
        "column": "requirements_char_length",
        "label": "Requirements Length (Characters, When Present)",
        "unit": "characters",
        "explanation": "Length of applicant requirements text among postings that include requirements.",
    },
    {
        "column": "missing_fields_count",
        "label": "Missing Fields per Posting",
        "unit": "columns",
        "explanation": "Count of empty/null columns (out of 18) per job advertisement.",
    },
]

CONDITIONAL_FEATURE_SPECS = [
    {
        "key": "has_company_logo",
        "column": "has_company_logo",
        "label": "Company Logo Availability",
        "feature_type": "binary",
        "value_labels": {0: "No Company Logo (0)", 1: "Has Company Logo (1)"},
        "missing_policy": "No missing values in original binary column (0 = absent, 1 = present).",
    },
    {
        "key": "has_questions",
        "column": "has_questions",
        "label": "Screening Questions",
        "feature_type": "binary",
        "value_labels": {0: "No Screening Questions (0)", 1: "Has Screening Questions (1)"},
        "missing_policy": "No missing values in original binary column (0 = absent, 1 = present).",
    },
    {
        "key": "telecommuting",
        "column": "telecommuting",
        "label": "Telecommuting / Remote Work",
        "feature_type": "binary",
        "value_labels": {0: "Not Telecommuting (0)", 1: "Telecommuting (1)"},
        "missing_policy": "No missing values in original binary column (0 = on-site/not tagged remote, 1 = telecommuting).",
    },
    {
        "key": "has_company_profile",
        "column": "has_company_profile",
        "label": "Company Profile Availability",
        "feature_type": "binary_derived",
        "value_labels": {0: "No Company Profile (Missing)", 1: "Has Company Profile (Present)"},
        "missing_policy": "Derived transparently from non-empty text in `company_profile` (3,308 missing = absent).",
    },
    {
        "key": "has_salary_range",
        "column": "has_salary_range",
        "label": "Salary Information Availability",
        "feature_type": "binary_derived",
        "value_labels": {0: "No Salary Range (Missing)", 1: "Has Salary Range (Present)"},
        "missing_policy": "Derived from `salary_range` presence (15,012 missing). Raw salary figures mix hourly/annual scales and 27 date-corrupted strings, so presence vs absence is analyzed reliably.",
    },
    {
        "key": "employment_type",
        "column": "employment_type_clean",
        "label": "Employment Type",
        "feature_type": "categorical",
        "value_labels": None,
        "missing_policy": "Missing values (3,471 rows) are explicitly isolated as 'Unknown / Not Specified' rather than merged into 'Other' or assumed negative.",
    },
    {
        "key": "required_experience",
        "column": "required_experience_clean",
        "label": "Required Experience Level",
        "feature_type": "categorical",
        "value_labels": None,
        "missing_policy": "Missing values (7,050 rows) are explicitly labeled 'Unknown / Not Specified'.",
    },
    {
        "key": "required_education",
        "column": "required_education_clean",
        "label": "Required Education Level",
        "feature_type": "categorical",
        "value_labels": None,
        "missing_policy": "Missing values (8,105 rows) are explicitly labeled 'Unknown / Not Specified'.",
    },
]


def _safe_float(val: Any, decimals: int = 6) -> float | None:
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return None
    return round(float(val), decimals)


def get_dataset_overview() -> dict[str, Any]:
    raw_df, prepared_df, meta = get_datasets()
    total = int(len(raw_df))
    fraud_count = int((raw_df["fraudulent"] == 1).sum())
    legit_count = int((raw_df["fraudulent"] == 0).sum())
    fraud_pct = round(fraud_count / total * 100, 4)
    legit_pct = round(legit_count / total * 100, 4)
    imbalance_ratio = round(legit_count / fraud_count, 2) if fraud_count > 0 else None

    total_cells = int(raw_df.shape[0] * raw_df.shape[1])
    total_missing_cells = int(raw_df.isna().sum().sum())

    return {
        "dataset_info": {
            **meta,
            "source_url": "https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction",
            "total_cells": total_cells,
            "total_missing_cells": total_missing_cells,
            "overall_missing_pct": round(total_missing_cells / total_cells * 100, 4),
        },
        "class_distribution": {
            "total_postings": total,
            "legitimate_count": legit_count,
            "fraudulent_count": fraud_count,
            "legitimate_pct": legit_pct,
            "fraudulent_pct": fraud_pct,
            "prior_fraud_prob": round(fraud_count / total, 6),
            "prior_legitimate_prob": round(legit_count / total, 6),
            "imbalance_ratio_legit_to_fraud": imbalance_ratio,
        },
    }


def get_columns_metadata() -> list[dict[str, Any]]:
    raw_df, _, _ = get_datasets()
    n = len(raw_df)
    cols = []
    role_map = {
        "job_id": "Identifier (non-analytical)",
        "fraudulent": "Binary Target (0 = Legitimate, 1 = Fraudulent)",
        "telecommuting": "Binary Indicator (0/1)",
        "has_company_logo": "Binary Indicator (0/1)",
        "has_questions": "Binary Indicator (0/1)",
        "employment_type": "Categorical",
        "required_experience": "Categorical / Ordinal",
        "required_education": "Categorical",
        "industry": "Categorical",
        "function": "Categorical",
        "salary_range": "Semi-structured Range Text",
        "location": "Geographic Text",
        "department": "Categorical / Free Text",
        "title": "Free Text",
        "company_profile": "Free Text",
        "description": "Free Text",
        "requirements": "Free Text",
        "benefits": "Free Text",
    }
    for col in raw_df.columns:
        missing = int(raw_df[col].isna().sum())
        non_null = int(n - missing)
        unique_cnt = int(raw_df[col].nunique(dropna=True))
        sample_vals = [str(v)[:60] for v in raw_df[col].dropna().head(3).tolist()]
        cols.append({
            "name": col,
            "dtype": str(raw_df[col].dtype),
            "statistical_role": role_map.get(col, "Text / Categorical"),
            "non_null_count": non_null,
            "missing_count": missing,
            "missing_pct": round(missing / n * 100, 2),
            "unique_values": unique_cnt,
            "sample_values": sample_vals,
        })
    return cols


def get_dataset_preview(
    page: int = 1,
    page_size: int = 20,
    search: str = "",
    fraudulent: int | None = None,
    sort_by: str = "job_id",
    sort_order: str = "asc",
    raw_csv: bool = False,
) -> dict[str, Any]:
    raw_df, _, _ = get_datasets()
    df = raw_df

    if fraudulent in (0, 1):
        df = df[df["fraudulent"] == fraudulent]

    if search and search.strip():
        q = search.strip().lower()
        search_cols = ["title", "location", "department", "industry", "employment_type"]
        mask = pd.Series(False, index=df.index)
        for col in search_cols:
            mask = mask | df[col].fillna("").astype(str).str.lower().str.contains(q, regex=False)
        df = df[mask]

    if sort_by in df.columns:
        ascending = sort_order.lower() != "desc"
        df = df.sort_values(by=sort_by, ascending=ascending, na_position="last")

    total_filtered = int(len(df))
    total_pages = max(1, math.ceil(total_filtered / page_size))
    safe_page = max(1, min(page, total_pages))
    start = (safe_page - 1) * page_size
    end = start + page_size

    preview_cols = list(raw_df.columns) if raw_csv else [
        "job_id",
        "title",
        "location",
        "employment_type",
        "has_company_logo",
        "has_questions",
        "telecommuting",
        "salary_range",
        "required_experience",
        "industry",
        "fraudulent",
    ]
    slice_df = df.iloc[start:end][preview_cols].copy()
    records = []
    for _, row in slice_df.iterrows():
        rec = {}
        for c in preview_cols:
            val = row[c]
            if pd.isna(val):
                rec[c] = None
            elif isinstance(val, (np.integer, int)):
                rec[c] = int(val)
            else:
                text = str(val)
                rec[c] = (text[:140] + "…") if (raw_csv and len(text) > 140) else text
        records.append(rec)

    return {
        "page": safe_page,
        "page_size": page_size,
        "total_records": total_filtered,
        "total_pages": total_pages,
        "columns": preview_cols,
        "records": records,
    }


def get_missing_values_analysis() -> dict[str, Any]:
    raw_df, _, _ = get_datasets()
    n = len(raw_df)
    items = []
    for col in raw_df.columns:
        miss_all = int(raw_df[col].isna().sum())
        miss_legit = int(raw_df.loc[raw_df["fraudulent"] == 0, col].isna().sum())
        miss_fraud = int(raw_df.loc[raw_df["fraudulent"] == 1, col].isna().sum())
        n_legit = int((raw_df["fraudulent"] == 0).sum())
        n_fraud = int((raw_df["fraudulent"] == 1).sum())
        items.append({
            "column": col,
            "missing_count": miss_all,
            "present_count": int(n - miss_all),
            "missing_pct": round(miss_all / n * 100, 2),
            "missing_pct_legitimate": round(miss_legit / n_legit * 100, 2),
            "missing_pct_fraudulent": round(miss_fraud / n_fraud * 100, 2),
        })
    items.sort(key=lambda x: x["missing_count"], reverse=True)
    return {
        "total_rows": n,
        "columns": items,
        "key_observation": (
            "Salary range has the highest overall missingness (83.96%), followed by department (64.58%) "
            "and required_education (45.33%). Notably, company_profile is missing in 67.78% of fraudulent "
            "postings compared to only 15.99% of legitimate postings."
        ),
    }


def _compute_numeric_summary(series: pd.Series) -> dict[str, Any]:
    s = series.dropna().astype(float)
    n = int(len(s))
    if n == 0:
        return {"count": 0}
    mode_vals = s.mode()
    mode_val = float(mode_vals.iloc[0]) if not mode_vals.empty else None
    q1 = float(s.quantile(0.25))
    q2 = float(s.median())
    q3 = float(s.quantile(0.75))
    iqr = q3 - q1
    min_v = float(s.min())
    max_v = float(s.max())
    whisker_low = max(min_v, q1 - 1.5 * iqr)
    whisker_high = min(max_v, q3 + 1.5 * iqr)
    pcts = {
        "p5": round(float(s.quantile(0.05)), 4),
        "p10": round(float(s.quantile(0.10)), 4),
        "p25": round(q1, 4),
        "p50": round(q2, 4),
        "p75": round(q3, 4),
        "p90": round(float(s.quantile(0.90)), 4),
        "p95": round(float(s.quantile(0.95)), 4),
        "p99": round(float(s.quantile(0.99)), 4),
    }
    return {
        "count": n,
        "mean": round(float(s.mean()), 4),
        "median": round(q2, 4),
        "mode": round(mode_val, 4) if mode_val is not None else None,
        "variance": round(float(s.var(ddof=1)), 4) if n > 1 else 0.0,
        "std_dev": round(float(s.std(ddof=1)), 4) if n > 1 else 0.0,
        "min": round(min_v, 4),
        "max": round(max_v, 4),
        "range": round(max_v - min_v, 4),
        "q1": round(q1, 4),
        "q2": round(q2, 4),
        "q3": round(q3, 4),
        "iqr": round(iqr, 4),
        "whisker_low": round(whisker_low, 4),
        "whisker_high": round(whisker_high, 4),
        "skewness": round(float(s.skew()), 4) if n > 2 else 0.0,
        "kurtosis": round(float(s.kurt()), 4) if n > 3 else 0.0,
        "percentiles": pcts,
    }


def _build_histogram_bins(df: pd.DataFrame, column: str, bins: int = 16) -> list[dict[str, Any]]:
    valid = df[[column, "fraudulent"]].dropna(subset=[column])
    vals = valid[column].astype(float).values
    legit_vals = valid.loc[valid["fraudulent"] == 0, column].astype(float).values
    fraud_vals = valid.loc[valid["fraudulent"] == 1, column].astype(float).values

    if column == "missing_fields_count":
        min_int = int(vals.min())
        max_int = int(vals.max())
        edges = np.arange(min_int, max_int + 2, dtype=float) - 0.5
        is_discrete = True
    else:
        # Cap upper tail at 99th percentile for readable bins, or use full range if narrow
        edges = np.histogram_bin_edges(vals, bins=bins)
        is_discrete = False

    total_counts, _ = np.histogram(vals, bins=edges)
    legit_counts, _ = np.histogram(legit_vals, bins=edges)
    fraud_counts, _ = np.histogram(fraud_vals, bins=edges)

    n_total = max(1, len(vals))
    n_legit = max(1, len(legit_vals))
    n_fraud = max(1, len(fraud_vals))

    out = []
    for i in range(len(total_counts)):
        lo = float(edges[i])
        hi = float(edges[i + 1])
        if is_discrete:
            label = str(int(round((lo + hi) / 2)))
        else:
            label = f"{int(round(lo))}–{int(round(hi))}"
        out.append({
            "bin_label": label,
            "bin_start": round(lo, 2),
            "bin_end": round(hi, 2),
            "total_count": int(total_counts[i]),
            "legitimate_count": int(legit_counts[i]),
            "fraudulent_count": int(fraud_counts[i]),
            "total_pct": round(int(total_counts[i]) / n_total * 100, 2),
            "legit_pct": round(int(legit_counts[i]) / n_legit * 100, 2),
            "fraud_pct": round(int(fraud_counts[i]) / n_fraud * 100, 2),
        })
    return out


def get_descriptive_statistics() -> dict[str, Any]:
    raw_df, prepared_df, _ = get_datasets()
    overview = get_dataset_overview()

    numerical_stats = []
    for meta in NUMERICAL_FEATURES_META:
        col = meta["column"]
        overall = _compute_numeric_summary(prepared_df[col])
        legit_s = prepared_df.loc[prepared_df["fraudulent"] == 0, col].dropna().astype(float)
        fraud_s = prepared_df.loc[prepared_df["fraudulent"] == 1, col].dropna().astype(float)
        legit_summary = _compute_numeric_summary(legit_s)
        fraud_summary = _compute_numeric_summary(fraud_s)

        mw_stat, mw_p = mannwhitneyu(legit_s, fraud_s, alternative="two-sided")
        histogram = _build_histogram_bins(prepared_df, col)
        numerical_stats.append({
            **meta,
            "overall": overall,
            "legitimate": legit_summary,
            "fraudulent": fraud_summary,
            "mann_whitney_u": round(float(mw_stat), 2),
            "mann_whitney_p": float(f"{mw_p:.4e}"),
            "histogram": histogram,
        })

    categorical_cols = [
        ("has_company_logo", "Company Logo Availability", {0: "No Company Logo (0)", 1: "Has Company Logo (1)"}),
        ("has_questions", "Screening Questions", {0: "No Screening Questions (0)", 1: "Has Screening Questions (1)"}),
        ("telecommuting", "Telecommuting", {0: "Not Telecommuting (0)", 1: "Telecommuting (1)"}),
        ("has_company_profile", "Company Profile Availability", {0: "No Company Profile (Missing)", 1: "Has Company Profile (Present)"}),
        ("has_salary_range", "Salary Range Availability", {0: "No Salary Range (Missing)", 1: "Has Salary Range (Present)"}),
        ("employment_type_clean", "Employment Type", None),
        ("required_experience_clean", "Required Experience", None),
        ("required_education_clean", "Required Education", None),
    ]

    categorical_distributions = []
    total_n = len(prepared_df)
    for col, label, mapping in categorical_cols:
        vc = prepared_df[col].value_counts(dropna=False)
        rows = []
        for raw_val, count in vc.items():
            display_label = mapping.get(raw_val, str(raw_val)) if mapping else str(raw_val)
            rows.append({
                "value": str(raw_val),
                "label": display_label,
                "count": int(count),
                "percentage": round(int(count) / total_n * 100, 2),
            })
        categorical_distributions.append({
            "column": col,
            "label": label,
            "categories": rows,
        })

    measure_explanations = [
        {
            "measure": "Mean (Arithmetic Average)",
            "formula": "x̄ = (1 / n) Σ xᵢ",
            "purpose": "Balances all observations equally; useful as a reference center, though right-skewed outliers pull it above the median.",
        },
        {
            "measure": "Median (Q2 / 50th Percentile) & Quartiles (Q1, Q3)",
            "formula": "Q1 = 25th pct, Q2 = 50th pct, Q3 = 75th pct",
            "purpose": "Divides sorted observations into four equal quarters, accurately representing typical values without distortion from extreme text lengths.",
        },
        {
            "measure": "Range & Interquartile Range (IQR)",
            "formula": "Range = Max − Min,   IQR = Q3 − Q1",
            "purpose": "Range captures total span including extremes, whereas IQR measures the spread of the middle 50% of postings.",
        },
        {
            "measure": "Sample Variance (s²) & Standard Deviation (s)",
            "formula": "s² = Σ(xᵢ - x̄)² / (n - 1),   s = √s²",
            "purpose": "Measures typical deviation around the mean in squared units (variance) and original units (standard deviation).",
        },
        {
            "measure": "Mode & Categorical Proportions",
            "formula": "Most frequent value; p = count / N for categories",
            "purpose": "Identifies the most common value; binary flags (0/1) and IDs are summarized via counts and proportions rather than continuous means.",
        },
    ]

    return {
        "class_distribution": overview["class_distribution"],
        "numerical_statistics": numerical_stats,
        "categorical_distributions": categorical_distributions,
        "measure_explanations": measure_explanations,
    }


def _resolve_feature_mask(prepared_df: pd.DataFrame, feature_key: str, observed_value: str) -> tuple[pd.Series, str, str]:
    specs = {s["key"]: s for s in CONDITIONAL_FEATURE_SPECS}
    if feature_key not in specs:
        raise ValueError(f"Unsupported feature '{feature_key}'. Valid features: {sorted(specs.keys())}")
    spec = specs[feature_key]
    col = spec["column"]
    series_str = prepared_df[col].astype(str)
    valid_vals = list(series_str.unique())
    target = str(observed_value).strip()
    if target not in valid_vals:
        lower_map = {v.lower(): v for v in valid_vals}
        if target.lower() in lower_map:
            target = lower_map[target.lower()]
        elif spec["value_labels"]:
            lbl_map = {lbl.lower(): str(k) for k, lbl in spec["value_labels"].items()}
            if target.lower() in lbl_map:
                target = lbl_map[target.lower()]

    display_lbl = target
    if spec["value_labels"]:
        for k, lbl in spec["value_labels"].items():
            if str(k) == target:
                display_lbl = lbl
                break
    mask = series_str == target
    return mask, spec["label"], display_lbl


def get_probability_laws_analysis(
    event_a_key: str = "has_company_logo",
    event_a_value: str = "0",
    event_b_key: str = "has_questions",
    event_b_value: str = "0",
) -> dict[str, Any]:
    """
    Compute Complement, Addition, Multiplication, and Independence laws
    for two observable job posting events A and B from actual dataset frequencies.
    """
    _, prepared_df, _ = get_datasets()
    n_total = int(len(prepared_df))
    fraud_mask = prepared_df["fraudulent"] == 1

    mask_a, feat_a_lbl, val_a_lbl = _resolve_feature_mask(prepared_df, event_a_key, event_a_value)
    mask_b, feat_b_lbl, val_b_lbl = _resolve_feature_mask(prepared_df, event_b_key, event_b_value)

    n_a = int(mask_a.sum())
    n_b = int(mask_b.sum())
    n_not_a = n_total - n_a
    n_not_b = n_total - n_b
    n_a_and_b = int((mask_a & mask_b).sum())
    n_a_or_b = int((mask_a | mask_b).sum())
    n_f_and_ab = int((fraud_mask & mask_a & mask_b).sum())

    p_a = n_a / n_total
    p_not_a = 1.0 - p_a
    p_b = n_b / n_total
    p_not_b = 1.0 - p_b

    p_a_and_b_direct = n_a_and_b / n_total
    p_a_or_b_direct = n_a_or_b / n_total
    p_a_or_b_addition = p_a + p_b - p_a_and_b_direct

    p_b_given_a = (n_a_and_b / n_a) if n_a > 0 else None
    p_a_given_b = (n_a_and_b / n_b) if n_b > 0 else None
    p_a_and_b_mult = (p_a * p_b_given_a) if p_b_given_a is not None else 0.0

    p_independent_expected = p_a * p_b
    independence_diff = abs(p_a_and_b_direct - p_independent_expected)
    is_independent = independence_diff < 0.005

    p_fraud_given_ab = (n_f_and_ab / n_a_and_b) if n_a_and_b > 0 else None
    baseline_prior = int(fraud_mask.sum()) / n_total

    return {
        "total_postings": n_total,
        "event_a": {
            "feature_key": event_a_key,
            "feature_label": feat_a_lbl,
            "value": event_a_value,
            "label": f"{feat_a_lbl}: {val_a_lbl}",
            "count": n_a,
            "complement_count": n_not_a,
            "p_a": round(p_a, 6),
            "p_a_pct": round(p_a * 100, 2),
            "p_not_a": round(p_not_a, 6),
            "p_not_a_pct": round(p_not_a * 100, 2),
        },
        "event_b": {
            "feature_key": event_b_key,
            "feature_label": feat_b_lbl,
            "value": event_b_value,
            "label": f"{feat_b_lbl}: {val_b_lbl}",
            "count": n_b,
            "complement_count": n_not_b,
            "p_b": round(p_b, 6),
            "p_b_pct": round(p_b * 100, 2),
            "p_not_b": round(p_not_b, 6),
            "p_not_b_pct": round(p_not_b * 100, 2),
        },
        "addition_law": {
            "formula": "P(A ∪ B) = P(A) + P(B) − P(A ∩ B)",
            "union_count": n_a_or_b,
            "intersection_count": n_a_and_b,
            "p_a_or_b_formula": round(p_a_or_b_addition, 6),
            "p_a_or_b_direct": round(p_a_or_b_direct, 6),
            "p_a_or_b_pct": round(p_a_or_b_direct * 100, 2),
            "mutually_exclusive": n_a_and_b == 0,
            "verified_diff": float(f"{abs(p_a_or_b_addition - p_a_or_b_direct):.2e}"),
        },
        "multiplication_law": {
            "formula": "P(A ∩ B) = P(A) × P(B | A) = P(B) × P(A | B)",
            "intersection_count": n_a_and_b,
            "p_b_given_a": _safe_float(p_b_given_a, 6),
            "p_b_given_a_pct": _safe_float(p_b_given_a * 100 if p_b_given_a is not None else None, 2),
            "p_a_given_b": _safe_float(p_a_given_b, 6),
            "p_a_given_b_pct": _safe_float(p_a_given_b * 100 if p_a_given_b is not None else None, 2),
            "p_a_and_b_formula": round(p_a_and_b_mult, 6),
            "p_a_and_b_direct": round(p_a_and_b_direct, 6),
            "p_a_and_b_pct": round(p_a_and_b_direct * 100, 2),
            "p_independent_expected": round(p_independent_expected, 6),
            "p_independent_expected_pct": round(p_independent_expected * 100, 2),
            "independence_diff": round(independence_diff, 6),
            "approximately_independent": is_independent,
        },
        "joint_fraud_risk": {
            "n_a_and_b": n_a_and_b,
            "n_fraud_and_ab": n_f_and_ab,
            "p_fraud_given_ab": _safe_float(p_fraud_given_ab, 6),
            "p_fraud_given_ab_pct": _safe_float(p_fraud_given_ab * 100 if p_fraud_given_ab is not None else None, 2),
            "baseline_prior_pct": round(baseline_prior * 100, 2),
            "lift_vs_prior": _safe_float(p_fraud_given_ab / baseline_prior if p_fraud_given_ab is not None else None, 2),
        },
    }


def get_normal_distribution_analysis(column: str = "missing_fields_count", x_value: float | None = None) -> dict[str, Any]:
    """
    Evaluate a numerical variable against the Normal Distribution, Z-scores,
    and the Empirical Rule (68%, 95%, 99.7%), explicitly reporting skewness
    and non-normality rather than forcing a Normal assumption where unjustified.
    """
    meta_map = {m["column"]: m for m in NUMERICAL_FEATURES_META}
    if column not in meta_map:
        raise ValueError(f"Unsupported numerical variable '{column}'. Valid options: {sorted(meta_map.keys())}")

    meta = meta_map[column]
    _, prepared_df, _ = get_datasets()
    s = prepared_df[column].dropna().astype(float)
    n = int(len(s))
    mu = float(s.mean())
    sigma = float(s.std(ddof=1))
    median_val = float(s.median())
    skew = float(s.skew())
    kurt = float(s.kurt())
    stat, norm_p = normaltest(s)

    # Actual vs Theoretical Empirical Rule coverage
    within_1 = float(((s >= mu - sigma) & (s <= mu + sigma)).mean() * 100)
    within_2 = float(((s >= mu - 2 * sigma) & (s <= mu + 2 * sigma)).mean() * 100)
    within_3 = float(((s >= mu - 3 * sigma) & (s <= mu + 3 * sigma)).mean() * 100)

    empirical_rule = [
        {
            "band": "μ ± 1σ",
            "lower_bound": round(mu - sigma, 2),
            "upper_bound": round(mu + sigma, 2),
            "theoretical_pct": 68.27,
            "actual_pct": round(within_1, 2),
            "difference_pct": round(within_1 - 68.27, 2),
        },
        {
            "band": "μ ± 2σ",
            "lower_bound": round(mu - 2 * sigma, 2),
            "upper_bound": round(mu + 2 * sigma, 2),
            "theoretical_pct": 95.45,
            "actual_pct": round(within_2, 2),
            "difference_pct": round(within_2 - 95.45, 2),
        },
        {
            "band": "μ ± 3σ",
            "lower_bound": round(mu - 3 * sigma, 2),
            "upper_bound": round(mu + 3 * sigma, 2),
            "theoretical_pct": 99.73,
            "actual_pct": round(within_3, 2),
            "difference_pct": round(within_3 - 99.73, 2),
        },
    ]

    # Z-score calculation for target x_value (defaults to median or rounded mean+sigma)
    eval_x = float(x_value) if x_value is not None else round(mu + sigma, 2)
    z_score = (eval_x - mu) / sigma if sigma > 0 else 0.0
    theoretical_cdf = float(norm.cdf(z_score) * 100)
    theoretical_upper = 100.0 - theoretical_cdf
    actual_empirical_pct = float((s <= eval_x).mean() * 100)

    # Histogram density vs theoretical Normal PDF curve
    if column == "missing_fields_count":
        edges = np.arange(int(s.min()), int(s.max()) + 2, dtype=float) - 0.5
    else:
        upper_cap = float(s.quantile(0.99))
        trimmed = s[s <= upper_cap]
        edges = np.histogram_bin_edges(trimmed.values, bins=18)

    counts, _ = np.histogram(s.values, bins=edges)
    widths = np.diff(edges)
    densities = counts / (n * widths)
    distribution_curve = []
    for i in range(len(counts)):
        mid = float((edges[i] + edges[i + 1]) / 2)
        distribution_curve.append({
            "x_mid": round(mid, 2),
            "bin_label": str(int(round(mid))) if column == "missing_fields_count" else f"{int(round(edges[i]))}–{int(round(edges[i+1]))}",
            "empirical_density": round(float(densities[i]), 6),
            "normal_pdf": round(float(norm.pdf(mid, loc=mu, scale=sigma)), 6),
            "count": int(counts[i]),
        })

    # Standard Normal Z-curve (-3.5 to +3.5)
    z_grid = np.linspace(-3.5, 3.5, 29)
    standard_normal_curve = [
        {
            "z": round(float(zv), 2),
            "pdf": round(float(norm.pdf(zv)), 5),
        }
        for zv in z_grid
    ]

    is_approx_normal = abs(skew) < 0.5 and abs(kurt) < 1.0 and norm_p >= 0.05
    if abs(skew) >= 1.0:
        normality_assessment = (
            f"Strongly right-skewed (skewness = {skew:.2f}, kurtosis = {kurt:.2f}, D'Agostino p = {norm_p:.2e}). "
            f"This variable does NOT follow a Normal distribution—note how μ ± 1σ contains {within_1:.2f}% of postings "
            f"instead of the theoretical 68.27%, and the Empirical Rule serves only as a rough reference benchmark."
        )
    else:
        normality_assessment = (
            f"Mildly asymmetric discrete count (skewness = {skew:.2f}, kurtosis = {kurt:.2f}, D'Agostino p = {norm_p:.2e}). "
            f"Although more symmetric than text-length variables, it is bounded (0–18) and discrete, so the Normal curve "
            f"is an approximate model rather than an exact fit."
        )

    return {
        "column": column,
        "label": meta["label"],
        "unit": meta["unit"],
        "n": n,
        "mean": round(mu, 4),
        "median": round(median_val, 4),
        "std_dev": round(sigma, 4),
        "skewness": round(skew, 4),
        "kurtosis": round(kurt, 4),
        "normality_test_stat": round(float(stat), 2),
        "normality_p_value": float(f"{norm_p:.4e}"),
        "is_approximately_normal": is_approx_normal,
        "normality_assessment": normality_assessment,
        "empirical_rule": empirical_rule,
        "z_score_calc": {
            "x_value": round(eval_x, 4),
            "z_score": round(z_score, 4),
            "theoretical_normal_percentile": round(theoretical_cdf, 2),
            "theoretical_upper_tail_pct": round(theoretical_upper, 2),
            "actual_empirical_percentile": round(actual_empirical_pct, 2),
            "percentile_gap": round(actual_empirical_pct - theoretical_cdf, 2),
        },
        "distribution_curve": distribution_curve,
        "standard_normal_curve": standard_normal_curve,
    }


def compute_conditional_for_feature(spec: dict[str, Any]) -> dict[str, Any]:
    _, prepared_df, _ = get_datasets()
    col = spec["column"]
    n_total = int(len(prepared_df))
    total_fraud = int((prepared_df["fraudulent"] == 1).sum())
    total_legit = int((prepared_df["fraudulent"] == 0).sum())
    baseline_prior = total_fraud / n_total

    ct = pd.crosstab(prepared_df[col], prepared_df["fraudulent"])
    for cls in (0, 1):
        if cls not in ct.columns:
            ct[cls] = 0
    ct = ct[[0, 1]]

    chi2_val, p_val, dof, _ = chi2_contingency(ct.values)

    categories_out = []
    contingency_rows = []
    value_labels = spec["value_labels"]

    for raw_val in ct.index:
        legit_c = int(ct.loc[raw_val, 0])
        fraud_c = int(ct.loc[raw_val, 1])
        row_total = legit_c + fraud_c
        label = value_labels.get(raw_val, str(raw_val)) if value_labels else str(raw_val)

        if row_total == 0:
            p_f_given_x = None
            p_l_given_x = None
            rel_risk = None
            interpretation = f"No observations recorded for {label}; conditional probability is undefined (denominator = 0)."
        else:
            p_f_given_x = fraud_c / row_total
            p_l_given_x = legit_c / row_total
            rel_risk = p_f_given_x / baseline_prior if baseline_prior > 0 else None
            ratio_str = f"{rel_risk:.2f}x" if rel_risk is not None else "N/A"
            direction = "higher" if p_f_given_x > baseline_prior else "lower"
            interpretation = (
                f"Among {row_total:,} postings with '{label}', {fraud_c:,} are fraudulent. "
                f"Thus P(Fraudulent | {label}) = {fraud_c}/{row_total} = {p_f_given_x*100:.2f}%, "
                f"which is {ratio_str} ({direction} than) the overall dataset fraud rate of {baseline_prior*100:.2f}%."
            )

        categories_out.append({
            "raw_value": str(raw_val),
            "label": label,
            "numerator_fraudulent": fraud_c,
            "legitimate_count": legit_c,
            "denominator_total_with_x": row_total,
            "p_x": round(row_total / n_total, 6),
            "p_fraud_given_x": _safe_float(p_f_given_x, 6),
            "p_fraud_given_x_pct": _safe_float(p_f_given_x * 100 if p_f_given_x is not None else None, 2),
            "p_legit_given_x": _safe_float(p_l_given_x, 6),
            "p_legit_given_x_pct": _safe_float(p_l_given_x * 100 if p_l_given_x is not None else None, 2),
            "relative_risk_vs_prior": _safe_float(rel_risk, 4),
            "interpretation": interpretation,
        })

        contingency_rows.append({
            "category": label,
            "legitimate_0": legit_c,
            "fraudulent_1": fraud_c,
            "row_total": row_total,
            "fraud_rate_pct": _safe_float(p_f_given_x * 100 if p_f_given_x is not None else None, 2),
        })

    return {
        "feature_key": spec["key"],
        "column": col,
        "label": spec["label"],
        "feature_type": spec["feature_type"],
        "missing_policy": spec["missing_policy"],
        "baseline_prior_fraud": round(baseline_prior, 6),
        "baseline_prior_fraud_pct": round(baseline_prior * 100, 2),
        "chi_square_statistic": round(float(chi2_val), 4),
        "chi_square_dof": int(dof),
        "chi_square_p_value": float(f"{p_val:.4e}"),
        "contingency_table": {
            "rows": contingency_rows,
            "totals": {
                "legitimate_0": total_legit,
                "fraudulent_1": total_fraud,
                "grand_total": n_total,
            },
        },
        "probabilities": categories_out,
    }


def get_all_conditional_probabilities() -> dict[str, Any]:
    features = [compute_conditional_for_feature(spec) for spec in CONDITIONAL_FEATURE_SPECS]

    highlights = {}
    target_pairs = [
        ("has_company_logo", "0", "P(Fraudulent | No Company Logo)"),
        ("has_questions", "0", "P(Fraudulent | No Screening Questions)"),
        ("has_company_profile", "0", "P(Fraudulent | No Company Profile)"),
    ]
    for feat_res in features:
        for fkey, raw_val, title in target_pairs:
            if feat_res["feature_key"] == fkey:
                for p in feat_res["probabilities"]:
                    if p["raw_value"] == raw_val:
                        highlights[title] = p

    return {
        "formula": "P(F | X) = P(F ∩ X) / P(X) = Count(F ∩ X) / Count(X)",
        "highlighted_probabilities": highlights,
        "features": features,
    }
