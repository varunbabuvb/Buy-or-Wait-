from __future__ import annotations

import ast
import json
import subprocess
import sys
from typing import Any

ALLOWED_MODULES = {
    "math",
    "datetime",
    "collections",
    "itertools",
    "statistics",
    "decimal",
    "json",
    "re",
}

BLOCKED_CALLS = {
    "open",
    "exec",
    "eval",
    "compile",
    "__import__",
    "input",
    "breakpoint",
}


def _validate_ast(code: str) -> None:
    """Reject unsafe imports, file I/O, or dynamic execution before running."""
    tree = ast.parse(code, mode="exec")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in ALLOWED_MODULES:
                    raise ValueError(f"Import of {alias.name!r} is not allowed in sandbox")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in ALLOWED_MODULES:
                raise ValueError(f"Import from {node.module!r} is not allowed in sandbox")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in BLOCKED_CALLS:
                raise ValueError(f"Call to {node.func.id!r} is not allowed in sandbox")


_RUNNER_TEMPLATE = r'''
import json, sys, math, datetime, collections, itertools, statistics, decimal, re

payload = json.loads(sys.stdin.read())
DATA = payload["data"]
USER_CODE = payload["code"]

def parse_date(s):
    return datetime.date.fromisoformat(str(s).strip())

def add_days(s, n):
    return (parse_date(s) + datetime.timedelta(days=int(n))).isoformat()

def convert_fx(amount, from_curr, to_curr, rate_date, exchange_rates=None):
    amt = float(amount)
    if not from_curr or from_curr == to_curr:
        return amt
    rates = exchange_rates if exchange_rates is not None else DATA.get("exchange_rates", [])
    # Exact date match first
    for r in rates:
        if r["from_currency"] == from_curr and r["to_currency"] == to_curr and r["rate_date"] == rate_date:
            return amt * float(r["rate"])
    # Inverse match on exact date
    for r in rates:
        if r["from_currency"] == to_curr and r["to_currency"] == from_curr and r["rate_date"] == rate_date:
            return amt / float(r["rate"])
    # Fallback: latest rate on or before rate_date
    candidates = [
        r for r in rates
        if r["from_currency"] == from_curr and r["to_currency"] == to_curr and r["rate_date"] <= rate_date
    ]
    if candidates:
        candidates.sort(key=lambda x: x["rate_date"])
        return amt * float(candidates[-1]["rate"])
    raise ValueError(f"Missing FX rate {from_curr}->{to_curr} on {rate_date}")

def inspect_request():
    """Return a concise summary of request, profile, payment options, extracted facts, and active/flexible events."""
    req = DATA["request"]
    prof = DATA["profile"]
    req_date = req["request_date"]
    home_curr = prof["home_currency"]
    events = DATA.get("events", [])
    facts = DATA.get("extracted_facts", [])
    pending = [e for e in events if e.get("status") in ("pending", "scheduled")]
    flexible = [
        {
            "event_id": e["event_id"],
            "description": e["description"],
            "category": e["category"],
            "amount": e["amount"],
            "currency": e["currency"],
            "event_date": e["event_date"],
            "flexibility": e["flexibility"],
            "minimum_allowed_amount": e.get("minimum_allowed_amount", ""),
        }
        for e in events
        if e.get("flexibility") in ("stoppable", "reducible", "reducible_or_stoppable", "flexible")
    ]
    return {
        "request_id": req["request_id"],
        "request_date": req_date,
        "requested_amount": float(req["requested_amount"]),
        "desired_completion_date": req["desired_completion_date"],
        "allows_partial_payment": str(req["allows_partial_payment"]).lower() == "true",
        "home_currency": home_curr,
        "current_available_balance": float(prof["current_available_balance"]),
        "minimum_balance_to_keep": float(prof["minimum_balance_to_keep"]),
        "payment_methods_accepted": prof.get("payment_methods_user_will_consider", ""),
        "max_installment_months": prof.get("max_installment_months", ""),
        "categories_to_protect": prof.get("expense_categories_to_protect", ""),
        "categories_willing_to_reduce": prof.get("expense_categories_user_is_willing_to_reduce", ""),
        "categories_willing_to_stop": prof.get("expense_categories_user_is_willing_to_stop", ""),
        "payment_options": DATA.get("payment_options", []),
        "extracted_facts": facts,
        "pending_or_scheduled_events": pending,
        "flexible_events": flexible,
    }

def _event_amount_home(ev, home_curr):
    raw_amt = str(ev.get("amount", "")).strip()
    if raw_amt == "":
        return None
    amt = float(raw_amt)
    ev_curr = ev.get("currency") or home_curr
    s_date = ev.get("settlement_date") or ev.get("event_date")
    if ev_curr != home_curr:
        amt = convert_fx(amt, ev_curr, home_curr, s_date)
    return amt

def build_projected_cashflows(stop_events=None, reduce_events=None):
    """Build conservative 90-day cashflow items from settled history, pending/scheduled events, and extracted_facts."""
    req = DATA["request"]
    prof = DATA["profile"]
    req_date = parse_date(req["request_date"])
    horizon_end = req_date + datetime.timedelta(days=90)
    home_curr = prof["home_currency"]
    stop_set = set(stop_events or [])
    reduce_map = dict(reduce_events or {})
    events = DATA.get("events", [])
    facts = DATA.get("extracted_facts", [])

    # Index extracted facts by related_event_id
    facts_by_ev = collections.defaultdict(list)
    for f in facts:
        if f.get("related_event_id"):
            facts_by_ev[f["related_event_id"]].append(f)

    # Track explicit future/pending/scheduled events in [req_date, horizon_end]
    cashflows = []  # list of (date, amount_signed, label)
    explicit_cats = set()

    for ev in events:
        eid = ev["event_id"]
        if eid in stop_set:
            continue
        status = str(ev.get("status", "")).lower()
        if status in ("cancelled", "failed", "unrealized"):
            continue
        ev_facts = facts_by_ev.get(eid, [])
        if any(f.get("action_type") == "cancel" for f in ev_facts):
            continue
        if any(f.get("action_type") == "pending_unconfirmed" and not f.get("is_confirmed") for f in ev_facts):
            continue

        amt = _event_amount_home(ev, home_curr)
        # Apply fill_blank_amount or amend_amount from extracted_facts
        for f in ev_facts:
            if f.get("action_type") in ("fill_blank_amount", "amend_amount") and f.get("amount") is not None:
                f_curr = f.get("currency") or home_curr
                f_date = f.get("effective_date") or ev.get("settlement_date") or req["request_date"]
                amt = convert_fx(float(f["amount"]), f_curr, home_curr, f_date)
        if amt is None:
            continue
        if eid in reduce_map:
            amt = float(reduce_map[eid])

        s_date_str = ev.get("settlement_date") or ev.get("event_date")
        for f in ev_facts:
            if f.get("action_type") == "delay" and f.get("effective_date"):
                s_date_str = f["effective_date"]
        s_date = parse_date(s_date_str)

        direction = str(ev.get("direction", "")).lower()
        is_pending_credit = (status == "pending" and direction == "credit")
        if is_pending_credit:
            continue

        if req_date <= s_date <= horizon_end and status in ("pending", "scheduled", "confirmed"):
            signed = amt if direction == "credit" else -amt
            cashflows.append((s_date, signed, f"{eid}:{ev['category']}({status})"))
            explicit_cats.add((ev.get("category", ""), direction))

    # Project recurring settled debit patterns (rent, utilities, groceries, subscriptions, etc.)
    # Never auto-project historical settled income/credits — confirmed future income appears as scheduled/confirmed events or in messages/images.
    by_cat = collections.defaultdict(list)
    for ev in events:
        if str(ev.get("status", "")).lower() != "settled":
            continue
        if str(ev.get("direction", "")).lower() == "credit":
            continue
        if ev["event_id"] in stop_set:
            continue
        amt = _event_amount_home(ev, home_curr)
        if amt is None:
            continue
        s_date = parse_date(ev.get("settlement_date") or ev.get("event_date"))
        if s_date <= req_date:
            by_cat[(ev.get("category", ""), str(ev.get("direction", "")).lower(), ev.get("description", ""))].append((s_date, amt, ev["event_id"], ev.get("flexibility", "fixed")))

    for (cat, direction, desc), items in by_cat.items():
        if len(items) < 2:
            continue
        items.sort(key=lambda x: x[0])
        gaps = [(items[i][0] - items[i - 1][0]).days for i in range(1, len(items)) if (items[i][0] - items[i - 1][0]).days > 0]
        if not gaps:
            continue
        med_gap = statistics.median(gaps)
        if not (5 <= med_gap <= 35):
            continue
        step_days = 7 if med_gap <= 10 else (14 if med_gap <= 20 else 30)
        last_date, last_amt, last_eid, flex = items[-1]
        if last_eid in stop_set:
            continue
        # Use conservative amount for variable debits (average of recent 3, or last_amt)
        recent_amts = [x[1] for x in items[-3:]]
        proj_amt = sum(recent_amts) / len(recent_amts) if direction == "debit" else last_amt
        if last_eid in reduce_map:
            proj_amt = float(reduce_map[last_eid])

        # Skip if an explicit scheduled/pending event already covers this exact category+direction near next_date
        nxt = last_date + datetime.timedelta(days=step_days)
        while nxt <= req_date:
            nxt += datetime.timedelta(days=step_days)
        while nxt <= horizon_end:
            # Avoid double counting with explicit scheduled/pending same category within 3 days
            duplicate = any(
                abs((d - nxt).days) <= 3 and f":{cat}(" in lbl
                for d, _, lbl in cashflows
            )
            if not duplicate:
                signed = proj_amt if direction == "credit" else -proj_amt
                cashflows.append((nxt, signed, f"proj:{cat}({last_eid})"))
            nxt += datetime.timedelta(days=step_days)

    cashflows.sort(key=lambda x: x[0])
    return cashflows

def simulate_90_days(payment_plan=None, stop_events=None, reduce_events=None):
    """Simulate 90-day daily balance for a candidate payment_plan=[(date_str, amt), ...]."""
    req = DATA["request"]
    prof = DATA["profile"]
    req_date = parse_date(req["request_date"])
    horizon_end = req_date + datetime.timedelta(days=90)
    start_bal = float(prof["current_available_balance"])
    min_keep = float(prof["minimum_balance_to_keep"])

    cashflows = build_projected_cashflows(stop_events=stop_events, reduce_events=reduce_events)
    for d_str, amt in (payment_plan or []):
        cashflows.append((parse_date(d_str), -float(amt), "request_payment"))
    cashflows.sort(key=lambda x: x[0])

    by_day = collections.defaultdict(list)
    for d, signed, lbl in cashflows:
        if req_date <= d <= horizon_end:
            by_day[d].append((signed, lbl))

    bal = start_bal
    min_bal = start_bal
    min_date = req_date.isoformat()
    cur = req_date
    while cur <= horizon_end:
        for signed, _ in by_day.get(cur, []):
            bal += signed
        if bal < min_bal:
            min_bal = bal
            min_date = cur.isoformat()
        cur += datetime.timedelta(days=1)

    # Also compute baseline (no request payment) to get amount_safe_to_pay today & earliest_date_for_full_payment
    base_sim = None
    if payment_plan:
        base_sim = simulate_90_days(payment_plan=[], stop_events=stop_events, reduce_events=reduce_events)
        amt_safe_today = base_sim["amount_safe_to_pay_today"]
        earliest_full = base_sim["earliest_date_for_full_payment"]
    else:
        req_amt = float(req["requested_amount"])
        amt_safe_today = max(0.0, min(req_amt, round(min_bal - min_keep, 2)))
        # Find earliest date where paying req_amt keeps all subsequent days >= min_keep
        earliest_full = ""
        # Compute running balance at each day without request payment
        day_bals = {}
        b = start_bal
        c = req_date
        while c <= horizon_end:
            for signed, _ in by_day.get(c, []):
                b += signed
            day_bals[c] = b
            c += datetime.timedelta(days=1)
        c = req_date
        while c <= horizon_end:
            # Paying req_amt on date c reduces all balances from c..horizon_end by req_amt
            min_after = min(day_bals[d] - req_amt for d in day_bals if d >= c)
            if min_after >= min_keep:
                earliest_full = c.isoformat()
                break
            c += datetime.timedelta(days=1)

    return {
        "is_safe": min_bal >= min_keep,
        "min_balance": round(min_bal, 2),
        "min_balance_date": min_date,
        "minimum_balance_to_keep": min_keep,
        "amount_safe_to_pay_today": amt_safe_today,
        "earliest_date_for_full_payment": earliest_full,
        "cashflows_count": len(cashflows),
    }

env = {
    "DATA": DATA,
    "json": json,
    "math": math,
    "datetime": datetime,
    "collections": collections,
    "itertools": itertools,
    "statistics": statistics,
    "decimal": decimal,
    "re": re,
    "parse_date": parse_date,
    "add_days": add_days,
    "convert_fx": convert_fx,
    "inspect_request": inspect_request,
    "build_projected_cashflows": build_projected_cashflows,
    "simulate_90_days": simulate_90_days,
}
exec(compile(USER_CODE, "<agent_python>", "exec"), env, env)
'''


class SandboxedPythonTool:
    """Executes agent-written Python calculations in an isolated subprocess."""

    def __init__(self, data: dict[str, Any], timeout_seconds: float = 5.0) -> None:
        self.data = data
        self.timeout_seconds = timeout_seconds

    def run(self, code: str) -> dict[str, Any]:
        try:
            _validate_ast(code)
        except Exception as exc:
            return {"ok": False, "stdout": "", "error": f"Sandbox validation error: {exc}"}

        stdin_payload = json.dumps({"data": self.data, "code": code}, ensure_ascii=False)
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", _RUNNER_TEMPLATE],
                input=stdin_payload,
                text=True,
                capture_output=True,
                timeout=self.timeout_seconds,
                encoding="utf-8",
            )
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "stdout": "",
                "error": f"Execution timed out after {self.timeout_seconds}s",
            }

        stdout = (proc.stdout or "")[:8000]
        stderr = (proc.stderr or "")[:2000]
        if proc.returncode != 0:
            return {"ok": False, "stdout": stdout, "error": stderr or f"Exit code {proc.returncode}"}
        return {"ok": True, "stdout": stdout, "error": ""}
