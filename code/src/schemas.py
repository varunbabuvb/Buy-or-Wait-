from __future__ import annotations

import re
from datetime import date
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

OUTPUT_COLUMNS = [
    "request_id",
    "amount_safe_to_pay",
    "affordability_status",
    "recommended_payment_method",
    "payment_plan",
    "earliest_date_for_full_payment",
    "spending_changes_needed",
    "decision_explanation",
]

AffordabilityStatus = Literal[
    "affordable_now",
    "affordable_with_plan",
    "affordable_later",
    "not_affordable",
]

PaymentMethod = Literal[
    "full_payment",
    "partial_payment",
    "installments",
    "wait",
    "not_recommended",
]

FactActionType = Literal[
    "cancel",
    "delay",
    "amend_amount",
    "confirm",
    "new_commitment",
    "fill_blank_amount",
    "pending_unconfirmed",
    "irrelevant",
]

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_STOP_RE = re.compile(r"^stop:([A-Za-z0-9_]+)$")
_REDUCE_RE = re.compile(r"^reduce_to:([A-Za-z0-9_]+):([0-9]+(?:\.[0-9]+)?)$")


def _parse_iso_date(value: str, field_name: str) -> date:
    if not _DATE_RE.match(value):
        raise ValueError(f"{field_name} must be YYYY-MM-DD, got {value!r}")
    return date.fromisoformat(value)


class ExtractedFact(BaseModel):
    """Structured financial fact extracted from an untrusted message or image."""

    source_type: Literal["message", "image"]
    source_id: str
    related_event_id: Optional[str] = None
    action_type: FactActionType
    effective_date: Optional[str] = None
    amount: Optional[float] = None
    currency: Optional[str] = None
    summary: str = Field(..., min_length=1)
    is_confirmed: bool = False

    @field_validator("effective_date")
    @classmethod
    def _check_effective_date(cls, v: Optional[str]) -> Optional[str]:
        if v is None or v == "":
            return None
        _parse_iso_date(v, "effective_date")
        return v


class ExtractedEvidenceBundle(BaseModel):
    """All sanitized facts extracted for a single request."""

    request_id: str
    facts: list[ExtractedFact] = Field(default_factory=list)


_NONE_PHRASES = {
    "",
    "none",
    "n/a",
    "na",
    "null",
    "nil",
    "no payment plan",
    "no payment plan needed",
    "no payment needed",
    "no spending changes",
    "no spending changes needed",
    "no changes needed",
    "no changes",
    "not applicable",
}


def _is_none_phrase(v: str) -> bool:
    return v.strip().rstrip(".").lower() in _NONE_PHRASES


class AgentDecision(BaseModel):
    """Validated prediction row matching output.csv schema."""

    request_id: str
    amount_safe_to_pay: float = Field(..., ge=0.0)
    affordability_status: AffordabilityStatus
    recommended_payment_method: PaymentMethod
    payment_plan: str
    earliest_date_for_full_payment: str = ""
    spending_changes_needed: str = "none"
    decision_explanation: str = Field(..., min_length=1)

    @field_validator("earliest_date_for_full_payment")
    @classmethod
    def _check_earliest_date(cls, v: str) -> str:
        v = (v or "").strip()
        if _is_none_phrase(v):
            return ""
        _parse_iso_date(v, "earliest_date_for_full_payment")
        return v

    @field_validator("payment_plan")
    @classmethod
    def _check_payment_plan(cls, v: str) -> str:
        v = (v or "").strip()
        if _is_none_phrase(v):
            return "none"
        parts = v.split("|")
        prev_date: Optional[date] = None
        for part in parts:
            if ":" not in part:
                raise ValueError(f"Invalid payment_plan entry {part!r}; expected YYYY-MM-DD:amount")
            d_str, amt_str = part.split(":", 1)
            d = _parse_iso_date(d_str.strip(), "payment_plan date")
            try:
                amt = float(amt_str.strip())
            except ValueError as exc:
                raise ValueError(f"Invalid amount in payment_plan entry {part!r}") from exc
            if amt <= 0:
                raise ValueError(f"payment_plan amount must be > 0, got {amt}")
            if prev_date is not None and d < prev_date:
                raise ValueError("payment_plan entries must be in chronological order")
            prev_date = d
        return v

    @field_validator("spending_changes_needed")
    @classmethod
    def _check_spending_changes(cls, v: str) -> str:
        v = (v or "none").strip()
        if _is_none_phrase(v):
            return "none"
        items = v.split("|")
        if len(items) > 3:
            raise ValueError("spending_changes_needed may contain at most 3 items")
        seen_events: set[str] = set()
        for item in items:
            m_stop = _STOP_RE.match(item)
            m_red = _REDUCE_RE.match(item)
            if m_stop:
                event_id = m_stop.group(1)
            elif m_red:
                event_id = m_red.group(1)
            else:
                raise ValueError(
                    f"Invalid spending_changes_needed entry {item!r}; expected stop:<event_id> or reduce_to:<event_id>:<amount>"
                )
            if event_id in seen_events:
                raise ValueError(f"Duplicate event_id {event_id!r} in spending_changes_needed")
            seen_events.add(event_id)
        return v

    @model_validator(mode="after")
    def _check_consistency(self) -> "AgentDecision":
        if self.recommended_payment_method == "not_recommended" and self.payment_plan != "none":
            raise ValueError("not_recommended must have payment_plan == 'none'")
        if self.recommended_payment_method == "partial_payment":
            if self.affordability_status != "affordable_with_plan":
                raise ValueError("partial_payment requires affordability_status == 'affordable_with_plan'")
            if self.payment_plan == "none" or len(self.payment_plan.split("|")) != 2:
                raise ValueError("partial_payment requires exactly two payments in payment_plan")
        return self

    def validate_against_request(self, requested_amount: float, request_date: str) -> None:
        """Verify request-specific invariants before writing output.csv."""
        if self.amount_safe_to_pay < 0 or self.amount_safe_to_pay > requested_amount + 1e-6:
            raise ValueError(
                f"amount_safe_to_pay ({self.amount_safe_to_pay}) must be in [0, {requested_amount}]"
            )
        if self.affordability_status == "affordable_now":
            if self.earliest_date_for_full_payment != request_date:
                raise ValueError(
                    f"affordable_now requires earliest_date_for_full_payment == {request_date}, got {self.earliest_date_for_full_payment!r}"
                )

    def to_csv_row(self) -> dict[str, object]:
        return {
            "request_id": self.request_id,
            "amount_safe_to_pay": round(self.amount_safe_to_pay, 2),
            "affordability_status": self.affordability_status,
            "recommended_payment_method": self.recommended_payment_method,
            "payment_plan": self.payment_plan,
            "earliest_date_for_full_payment": self.earliest_date_for_full_payment,
            "spending_changes_needed": self.spending_changes_needed,
            "decision_explanation": self.decision_explanation,
        }


class RequestContext(BaseModel):
    """Complete read-only context bundle for a single request."""

    request: dict
    profile: dict
    events: list[dict]
    payment_options: list[dict]
    exchange_rates: list[dict]
    messages: list[dict]
    images: list[dict]
