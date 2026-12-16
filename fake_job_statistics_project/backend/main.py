
"""
FastAPI REST API backend for:
"A Bayesian Approach to Fake Job Posting Detection:
A Statistical Analysis of Fraudulent and Legitimate Job Advertisements"
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from analysis import (
    get_all_conditional_probabilities,
    get_columns_metadata,
    get_dataset_overview,
    get_dataset_preview,
    get_descriptive_statistics,
    get_missing_values_analysis,
    get_normal_distribution_analysis,
    get_probability_laws_analysis,
)

from bayesian import (
    calculate_bayes_for_observation,
    get_available_bayesian_features,
    get_bayesian_comparison_summary,
)

from data_loader import DatasetLoadError, get_datasets

from visualization import (
    GRAPHS_DIR,
    REPORTS_DIR,
    export_statistical_reports,
    generate_all_static_charts,
    get_bayesian_chart_data,
    get_conditional_chart_data,
    get_distribution_chart_data,
)


# --------------------------------------------------
# REQUEST MODELS
# --------------------------------------------------

class BayesCalculateRequest(BaseModel):
    feature_key: str = Field(
        ...,
        min_length=1,
        description="Feature key, e.g., 'has_company_logo'"
    )
    observed_value: str = Field(
        ...,
        min_length=1,
        description="Observed value, e.g., '0' or 'Part-time'"
    )


# --------------------------------------------------
# APPLICATION LIFESPAN
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):

    # Load and validate original CSV dataset
    get_datasets()

    # Generate charts if missing
    expected_graphs = [
        GRAPHS_DIR / "01_class_distribution.png",
        GRAPHS_DIR / "02_missing_values.png",
        GRAPHS_DIR / "03_feature_frequency_comparison.png",
        GRAPHS_DIR / "04_conditional_probability_comparison.png",
        GRAPHS_DIR / "05_bayesian_posterior_comparison.png",
    ]

    if not all(p.exists() for p in expected_graphs):
        generate_all_static_charts()

    # Generate statistical reports if missing
    if not (REPORTS_DIR / "statistical_summary.json").exists():
        export_statistical_reports()

    yield


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="Bayesian Fake Job Posting Statistical Analysis API",
    description=(
        "REST API computing descriptive statistics, conditional probabilities, "
        "contingency tables, and Bayes' Theorem posteriors dynamically "
        "from the original Kaggle dataset (`fake_job_postings.csv`)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# --------------------------------------------------
# CORS CONFIGURATION
# --------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        # Production Vercel domain
        "https://probability-project.vercel.app",

        # Previous Vercel deployment
        "https://probability-project-mqnc7bxqd-im-mahamkhursheeds-projects.vercel.app",

        # Current Vercel deployment
        "https://probability-project-o1xt0a3gz-im-mahamkhursheeds-projects.vercel.app",

        # Local development
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
        "http://localhost:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/api/health")
def health_check():
    try:
        _, _, meta = get_datasets()

        return {
            "status": "ok",
            "dataset_loaded": True,
            "rows": meta["rows"],
            "columns": meta["columns"],
            "file_name": meta["file_name"],
        }

    except DatasetLoadError as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc)
        ) from exc


# --------------------------------------------------
# DATASET ENDPOINTS
# --------------------------------------------------

@app.get("/api/dataset/overview")
def dataset_overview():
    try:
        return get_dataset_overview()

    except DatasetLoadError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/dataset/columns")
def dataset_columns():
    try:
        return {"columns": get_columns_metadata()}

    except DatasetLoadError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/dataset/preview")
def dataset_preview(
    page: int = Query(1, ge=1, description="1-based page number"),
    page_size: int = Query(15, ge=5, le=100, description="Rows per page"),
    search: str = Query(
        "",
        description="Case-insensitive text filter across title, location, department, industry"
    ),
    fraudulent: Optional[int] = Query(
        None,
        ge=0,
        le=1,
        description="Filter by target: 0 (Legitimate) or 1 (Fraudulent)"
    ),
    sort_by: str = Query("job_id", description="Column name to sort by"),
    sort_order: str = Query(
        "asc",
        pattern="^(asc|desc)$",
        description="Sort direction: asc or desc"
    ),
    raw_csv: bool = Query(False, description="Return all 18 raw CSV columns"),
):
    try:
        return get_dataset_preview(
            page=page,
            page_size=page_size,
            search=search,
            fraudulent=fraudulent,
            sort_by=sort_by,
            sort_order=sort_order,
            raw_csv=raw_csv,
        )

    except DatasetLoadError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# --------------------------------------------------
# STATISTICS ENDPOINTS
# --------------------------------------------------

@app.get("/api/statistics/descriptive")
def descriptive_statistics():
    try:
        return get_descriptive_statistics()

    except DatasetLoadError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/statistics/missing-values")
def missing_values():
    try:
        return get_missing_values_analysis()

    except DatasetLoadError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# --------------------------------------------------
# PROBABILITY ENDPOINTS
# --------------------------------------------------

@app.get("/api/probability/conditional")
def conditional_probabilities():
    try:
        return get_all_conditional_probabilities()

    except DatasetLoadError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/probability/laws")
def probability_laws(
    event_a_key: str = Query("has_company_logo"),
    event_a_value: str = Query("0"),
    event_b_key: str = Query("has_questions"),
    event_b_value: str = Query("0"),
):
    try:
        return get_probability_laws_analysis(
            event_a_key,
            event_a_value,
            event_b_key,
            event_b_value
        )

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    except DatasetLoadError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# --------------------------------------------------
# NORMAL DISTRIBUTION ENDPOINT
# --------------------------------------------------

@app.get("/api/statistics/distribution-normality")
def distribution_normality(
    column: str = Query("missing_fields_count"),
    x_value: Optional[float] = Query(None),
):
    try:
        return get_normal_distribution_analysis(
            column=column,
            x_value=x_value
        )

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    except DatasetLoadError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# --------------------------------------------------
# BAYESIAN ENDPOINTS
# --------------------------------------------------

@app.get("/api/bayesian/features")
def bayesian_features():
    try:
        return get_available_bayesian_features()

    except DatasetLoadError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/bayesian/summary")
def bayesian_summary():
    try:
        return get_bayesian_comparison_summary()

    except DatasetLoadError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/bayesian/calculate")
def bayesian_calculate(payload: BayesCalculateRequest):
    try:
        return calculate_bayes_for_observation(
            payload.feature_key,
            payload.observed_value
        )

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    except DatasetLoadError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# --------------------------------------------------
# VISUALIZATION ENDPOINTS
# --------------------------------------------------

@app.get("/api/visualizations/distribution")
def visualization_distribution():
    try:
        return get_distribution_chart_data()

    except DatasetLoadError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/visualizations/conditional")
def visualization_conditional():
    try:
        return get_conditional_chart_data()

    except DatasetLoadError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/visualizations/bayesian")
def visualization_bayesian():
    try:
        return get_bayesian_chart_data()

    except DatasetLoadError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# --------------------------------------------------
# GENERATED GRAPH FILES
# --------------------------------------------------

@app.get("/api/visualizations/graphs/{filename}")
def get_generated_graph(filename: str):

    safe_name = Path(filename).name
    target = GRAPHS_DIR / safe_name

    if not target.exists() or target.suffix.lower() != ".png":
        raise HTTPException(
            status_code=404,
            detail=f"Graph '{safe_name}' not found."
        )

    return FileResponse(
        target,
        media_type="image/png"
    )
