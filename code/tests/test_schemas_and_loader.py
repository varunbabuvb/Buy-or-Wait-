from pathlib import Path
import pytest
from pydantic import ValidationError

from src.loader import DatasetLoader
from src.schemas import AgentDecision, OUTPUT_COLUMNS


REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = REPO_ROOT / "dataset"


def test_agent_decision_valid_and_invariants():
    d = AgentDecision(
        request_id="request_01",
        amount_safe_to_pay=25256,
        affordability_status="affordable_now",
        recommended_payment_method="full_payment",
        payment_plan="2024-03-03:25256",
        earliest_date_for_full_payment="2024-03-03",
        spending_changes_needed="none",
        decision_explanation="Pay ZAR 25,256 today.",
    )
    d.validate_against_request(requested_amount=25256, request_date="2024-03-03")
    row = d.to_csv_row()
    assert list(row.keys()) == OUTPUT_COLUMNS


def test_agent_decision_rejects_bad_payment_plan_order():
    with pytest.raises(ValidationError):
        AgentDecision(
            request_id="request_02",
            amount_safe_to_pay=100,
            affordability_status="affordable_with_plan",
            recommended_payment_method="installments",
            payment_plan="2025-09-07:50|2025-08-08:50",
            earliest_date_for_full_payment="2025-09-15",
            spending_changes_needed="none",
            decision_explanation="Out of order dates should fail.",
        )


def test_agent_decision_rejects_duplicate_spending_change():
    with pytest.raises(ValidationError):
        AgentDecision(
            request_id="request_06",
            amount_safe_to_pay=600,
            affordability_status="affordable_with_plan",
            recommended_payment_method="full_payment",
            payment_plan="2026-01-03:620.4",
            earliest_date_for_full_payment="2026-01-15",
            spending_changes_needed="stop:event_476|reduce_to:event_476:10",
            decision_explanation="Cannot both stop and reduce the same event.",
        )


def test_agent_decision_normalizes_none_phrases():
    d = AgentDecision(
        request_id="request_05",
        amount_safe_to_pay=0,
        affordability_status="not_affordable",
        recommended_payment_method="not_recommended",
        payment_plan="No payment plan needed.",
        earliest_date_for_full_payment="none",
        spending_changes_needed="No spending changes needed.",
        decision_explanation="Not affordable.",
    )
    assert d.payment_plan == "none"
    assert d.earliest_date_for_full_payment == ""
    assert d.spending_changes_needed == "none"


def test_loader_counts_and_context():
    loader = DatasetLoader(DATASET_DIR)
    assert len(loader.list_requests(use_samples=False)) == 250
    assert len(loader.list_requests(use_samples=True)) == 25

    ctx = loader.get_request_context("request_03", use_samples=True)
    assert ctx.request["user_id"] == "user_03"
    assert ctx.profile["home_currency"] == "IDR"
    assert len(ctx.events) > 0
    assert len(ctx.payment_options) >= 2
    assert len(ctx.images) == 1
    assert ctx.images[0]["exists"] is True
