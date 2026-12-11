from pathlib import Path
import pandas as pd

from evaluation.main import audit_predictions, score_against_samples
from src.loader import DatasetLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = REPO_ROOT / "dataset"


def test_score_against_samples_exact_match():
    loader = DatasetLoader(DATASET_DIR)
    sample_df = loader.sample_requests_df.head(3)
    # Using sample_df as its own predictions should score 100%
    pred_df = sample_df[
        [
            "request_id",
            "amount_safe_to_pay",
            "affordability_status",
            "recommended_payment_method",
            "payment_plan",
            "earliest_date_for_full_payment",
            "spending_changes_needed",
            "decision_explanation",
        ]
    ].copy()
    scores = score_against_samples(pred_df, sample_df)
    assert scores["n"] == 3
    assert scores["status_acc"] == 1.0
    assert scores["method_acc"] == 1.0
    assert scores["amount_safe_acc"] == 1.0
    assert scores["plan_acc"] == 1.0


def test_audit_predictions_on_sample_ground_truth():
    loader = DatasetLoader(DATASET_DIR)
    sample_df = loader.sample_requests_df
    pred_df = sample_df[
        [
            "request_id",
            "amount_safe_to_pay",
            "affordability_status",
            "recommended_payment_method",
            "payment_plan",
            "earliest_date_for_full_payment",
            "spending_changes_needed",
            "decision_explanation",
        ]
    ].copy()
    res = audit_predictions(pred_df, loader, use_samples=True)
    assert res["total_expected"] == 25
    assert res["valid_rows"] == 25
    assert res["errors"] == []
