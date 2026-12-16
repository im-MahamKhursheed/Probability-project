"""
Automated statistical validation and FastAPI endpoint tests
for the Fake Job Postings Bayesian Statistical Analysis backend.
"""

from pathlib import Path
import sys

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from bayesian import VERIFICATION_TOLERANCE, calculate_bayes_for_observation, get_bayesian_comparison_summary
from main import app
from visualization import GRAPHS_DIR, REPORTS_DIR, export_statistical_reports, generate_all_static_charts


def test_bayesian_matches_direct_conditional():
    summary = get_bayesian_comparison_summary()
    assert summary["all_verified"] is True
    for item in summary["ranked_risk_signals"]:
        probs = item["probabilities"]
        assert abs(probs["posterior_p_f_given_x"] - probs["direct_conditional_p_f_given_x"]) <= VERIFICATION_TOLERANCE


def test_zero_denominator_guard():
    res = calculate_bayes_for_observation("employment_type", "NonExistentCategoryXYZ")
    assert res["undefined"] is True
    assert "denominator of Bayes' Theorem is zero" in res["error_reason"]


def test_invalid_feature_raises_value_error():
    try:
        calculate_bayes_for_observation("nonexistent_feature", "0")
        assert False, "Expected ValueError for unsupported feature"
    except ValueError:
        pass


def test_static_charts_and_report_generation():
    paths = generate_all_static_charts()
    assert len(paths) == 5
    for p in paths:
        assert Path(p).exists() and Path(p).stat().st_size > 10_000
    report_path = Path(export_statistical_reports())
    assert report_path.exists() and report_path.stat().st_size > 10_000


def test_fastapi_endpoints():
    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        assert r.json()["rows"] == 17880
        assert r.json()["columns"] == 18

        r = client.get("/api/dataset/overview")
        assert r.status_code == 200
        cls = r.json()["class_distribution"]
        assert cls["legitimate_count"] == 17014
        assert cls["fraudulent_count"] == 866

        r = client.get("/api/dataset/preview?page=1&page_size=10&fraudulent=1")
        assert r.status_code == 200
        assert len(r.json()["records"]) == 10
        assert all(rec["fraudulent"] == 1 for rec in r.json()["records"])

        r_raw = client.get("/api/dataset/preview?page=1&page_size=5&raw_csv=true")
        assert r_raw.status_code == 200
        assert len(r_raw.json()["columns"]) == 18
        assert len(r_raw.json()["records"]) == 5

        r = client.get("/api/dataset/columns")
        assert r.status_code == 200
        assert len(r.json()["columns"]) == 18

        r = client.get("/api/statistics/descriptive")
        assert r.status_code == 200
        assert len(r.json()["numerical_statistics"]) == 6

        r = client.get("/api/statistics/missing-values")
        assert r.status_code == 200
        assert r.json()["total_rows"] == 17880

        r = client.get("/api/probability/conditional")
        assert r.status_code == 200
        assert "P(Fraudulent | No Company Logo)" in r.json()["highlighted_probabilities"]

        r = client.get("/api/probability/laws?event_a_key=has_company_logo&event_a_value=0&event_b_key=has_questions&event_b_value=0")
        assert r.status_code == 200
        laws = r.json()
        assert laws["addition_law"]["verified_diff"] <= 1e-12
        assert abs(laws["event_a"]["p_a"] + laws["event_a"]["p_not_a"] - 1.0) <= 1e-6

        r = client.get("/api/statistics/distribution-normality?column=missing_fields_count&x_value=5")
        assert r.status_code == 200
        norm_data = r.json()
        assert len(norm_data["empirical_rule"]) == 3
        assert norm_data["is_approximately_normal"] is False

        r = client.get("/api/bayesian/features")
        assert r.status_code == 200
        assert len(r.json()["features"]) >= 6

        r = client.post("/api/bayesian/calculate", json={"feature_key": "has_company_logo", "observed_value": "0"})
        assert r.status_code == 200
        data = r.json()
        assert data["probabilities"]["verified_within_tolerance"] is True
        assert abs(data["probabilities"]["posterior_p_f_given_x_pct"] - 15.9290) < 0.01

        r = client.post("/api/bayesian/calculate", json={"feature_key": "bad_feature", "observed_value": "0"})
        assert r.status_code == 400

        for ep in ["/api/visualizations/distribution", "/api/visualizations/conditional", "/api/visualizations/bayesian"]:
            rv = client.get(ep)
            assert rv.status_code == 200

        rg = client.get("/api/visualizations/graphs/01_class_distribution.png")
        assert rg.status_code == 200
