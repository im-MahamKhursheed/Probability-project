"""
Dataset loading, encoding-safe ingestion, validation, and transparent feature preparation
for the Fake Job Postings dataset (`fake_job_postings.csv`).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "fake_job_postings.csv"

REQUIRED_COLUMNS = [
    "job_id",
    "title",
    "location",
    "department",
    "salary_range",
    "company_profile",
    "description",
    "requirements",
    "benefits",
    "telecommuting",
    "has_company_logo",
    "has_questions",
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "function",
    "fraudulent",
]

BINARY_COLUMNS = ["telecommuting", "has_company_logo", "has_questions", "fraudulent"]


class DatasetLoadError(RuntimeError):
    """Raised when the dataset file is missing, unreadable, or fails structural validation."""


def resolve_dataset_path(csv_path: Path | str | None = None) -> Path:
    """Resolve and verify the path to the original Kaggle CSV file."""
    path = Path(csv_path) if csv_path is not None else DEFAULT_DATA_PATH
    if not path.exists():
        raise DatasetLoadError(
            f"Original dataset not found at '{path}'. "
            "Please place 'fake_job_postings.csv' from Kaggle "
            "(https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction) "
            "inside the 'data/' directory."
        )
    if not path.is_file():
        raise DatasetLoadError(f"Expected a CSV file at '{path}', found a directory or non-file.")
    return path


def _clean_text_presence(series: pd.Series) -> pd.Series:
    """Return 1 where a text field has non-empty non-whitespace content, else 0."""
    return (
        series.notna() & (series.astype(str).str.strip() != "")
    ).astype(int)


def load_raw_dataset(csv_path: Path | str | None = None) -> pd.DataFrame:
    """
    Load the original CSV without modifying the source file.
    Uses UTF-8 with replacement for any stray invalid continuation bytes
    (row ~2373 contains a single truncated 0xC2 byte in the original Kaggle CSV).
    """
    path = resolve_dataset_path(csv_path)
    try:
        df = pd.read_csv(path, encoding="utf-8", encoding_errors="replace")
    except Exception as exc:
        raise DatasetLoadError(f"Failed to read CSV at '{path}': {exc}") from exc

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise DatasetLoadError(f"Dataset is missing required columns: {missing_cols}")

    if df.empty:
        raise DatasetLoadError("Dataset is empty (0 rows).")

    invalid_targets = set(df["fraudulent"].dropna().unique()) - {0, 1}
    if invalid_targets or df["fraudulent"].isna().any():
        raise DatasetLoadError(
            f"Target column 'fraudulent' must contain only 0 and 1; found {invalid_targets}."
        )

    return df


def prepare_analysis_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Create a non-destructive copy with transparent derived indicator and numerical text-length
    columns. Missing categorical values are explicitly labeled as 'Unknown / Not Specified'
    rather than assumed to represent a negative attribute.
    """
    df = raw_df.copy()

    # Binary presence indicators for text fields where absence itself is analyzed
    df["has_company_profile"] = _clean_text_presence(df["company_profile"])
    df["has_salary_range"] = _clean_text_presence(df["salary_range"])
    df["has_requirements"] = _clean_text_presence(df["requirements"])
    df["has_benefits"] = _clean_text_presence(df["benefits"])

    # Clean categorical columns: preserve missingness explicitly
    for cat_col in ["employment_type", "required_experience", "required_education", "industry", "function"]:
        clean_col = f"{cat_col}_clean"
        df[clean_col] = (
            df[cat_col]
            .where(df[cat_col].notna() & (df[cat_col].astype(str).str.strip() != ""), "Unknown / Not Specified")
            .astype(str)
        )

    # Meaningful ratio/discrete numerical metrics derived from original fields
    df["title_char_length"] = df["title"].fillna("").astype(str).str.len()
    df["description_char_length"] = df["description"].where(df["description"].notna()).map(
        lambda x: len(str(x)) if pd.notna(x) else None
    )
    df["description_word_count"] = df["description"].where(df["description"].notna()).map(
        lambda x: len(str(x).split()) if pd.notna(x) else None
    )
    df["company_profile_char_length"] = df["company_profile"].where(df["company_profile"].notna()).map(
        lambda x: len(str(x)) if pd.notna(x) else None
    )
    df["requirements_char_length"] = df["requirements"].where(df["requirements"].notna()).map(
        lambda x: len(str(x)) if pd.notna(x) else None
    )
    df["missing_fields_count"] = raw_df.isna().sum(axis=1)

    return df


@lru_cache(maxsize=1)
def get_datasets() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load, validate, and cache raw and prepared DataFrames along with dataset metadata."""
    path = resolve_dataset_path()
    raw_df = load_raw_dataset(path)
    prepared_df = prepare_analysis_dataframe(raw_df)

    metadata = {
        "file_name": path.name,
        "file_path": str(path),
        "file_size_bytes": path.stat().st_size,
        "rows": int(raw_df.shape[0]),
        "columns": int(raw_df.shape[1]),
        "exact_duplicate_rows": int(raw_df.duplicated().sum()),
        "content_duplicate_rows_excl_id": int(raw_df.drop(columns=["job_id"]).duplicated().sum()),
        "encoding_note": (
            "Loaded as UTF-8 with replacement for a single malformed byte sequence "
            "(0xC2 before comma in row ~2373) in the original Kaggle CSV; all 17,880 rows preserved."
        ),
    }
    return raw_df, prepared_df, metadata
