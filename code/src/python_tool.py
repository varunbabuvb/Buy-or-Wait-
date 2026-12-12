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

def _add_months(d, months=1):
    m = d.month - 1 + months
    y = d.year + m // 12
    m = m % 12 + 1
    # Clamp day to last valid day of target month
    if m in (1, 3, 5, 7, 8, 10, 12):
        max_d = 31
    elif m in (4, 6, 9, 11):
        max_d = 30
    else:
        max_d = 29 if (y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)) else 28
    return datetime.date(y, m, min(d.day, max_d))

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

    # Project recurring settled debits AND regular recurring salary credits (unless terminated/ended).
    # Non-salary credits (bonuses, refunds, commissions, etc.) are never projected.
    salary_terminated = False
    for f in facts:
        s_txt = (f.get("summary") or "").lower()
        if any(kw in s_txt for kw in ("contract has ended", "contract ended", "final payroll", "no renewal", "employment ended", "laid off", "job ended", "no further salary")):
            salary_terminated = True

    by_cat = collections.defaultdict(list)
    for ev in events:
        if str(ev.get("status", "")).lower() != "settled":
            continue
        direction = str(ev.get("direction", "")).lower()
        cat = str(ev.get("category", "")).lower()
        if direction == "credit":
            if cat != "salary":
                continue
            if salary_terminated:
                continue
        if ev["event_id"] in stop_set:
            continue
        amt = _event_amount_home(ev, home_curr)
        if amt is None:
            continue
        s_date = parse_date(ev.get("settlement_date") or ev.get("event_date"))
        if s_date <= req_date:
            by_cat[(ev.get("category", ""), direction, ev.get("description", ""))].append((s_date, amt, ev["event_id"], ev.get("flexibility", "fixed")))

    # Check if latest settled salary event indicates termination (e.g. "Final employer payroll")
    settled_salaries = [
        ev for ev in events
        if str(ev.get("status", "")).lower() == "settled"
        and str(ev.get("category", "")).lower() == "salary"
        and str(ev.get("direction", "")).lower() == "credit"
    ]
    if settled_salaries:
        settled_salaries.sort(key=lambda e: e.get("settlement_date") or e.get("event_date"))
        last_sal_desc = str(settled_salaries[-1].get("description", "")).lower()
        if any(kw in last_sal_desc for kw in ("final", "severance", "last payroll", "termination")):
            salary_terminated = True

    for (cat, direction, desc), items in by_cat.items():
        if direction == "credit" and salary_terminated:
            continue
        if len(items) < 2:
            continue
        items.sort(key=lambda x: x[0])
        gaps = [(items[i][0] - items[i - 1][0]).days for i in range(1, len(items)) if (items[i][0] - items[i - 1][0]).days > 0]
        if not gaps:
            continue
        med_gap = statistics.median(gaps)
        if not (5 <= med_gap <= 35):
            continue
        is_monthly = med_gap > 20
        step_days = 7 if med_gap <= 10 else (14 if med_gap <= 20 else 30)
        last_date, last_amt, last_eid, flex = items[-1]
        if last_eid in stop_set:
            continue
        # Use rolling mean of recent 3 settled occurrences for variable debits (robust to single outliers), latest for credits
        recent_amts = [x[1] for x in items[-3:]]
        proj_amt = (sum(recent_amts) / len(recent_amts)) if direction == "debit" else last_amt
        if last_eid in reduce_map:
            proj_amt = float(reduce_map[last_eid])

        # Advance using exact calendar months for monthly items so the 15th stays on the 15th
        k = 1
        while True:
            nxt = _add_months(last_date, k) if is_monthly else (last_date + datetime.timedelta(days=step_days * k))
            k += 1
            if nxt < req_date:
                continue
            if nxt > horizon_end:
                break
            # Avoid double counting with explicit scheduled/pending same category within 5 days
            duplicate = any(
                abs((d - nxt).days) <= 5 and f":{cat}(" in lbl
                for d, _, lbl in cashflows
            )
            if not duplicate:
                signed = proj_amt if direction == "credit" else -proj_amt
                cashflows.append((nxt, signed, f"proj:{cat}({last_eid})"))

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

def evaluate_all_options():
    """Pre-simulate baseline, full payment, partial payment, installment options, and eligible single flexible spending changes."""
    info = inspect_request()
    req_date = info["request_date"]
    req_amt = info["requested_amount"]
    desired = info["desired_completion_date"]
    accepted = {m.strip() for m in str(info["payment_methods_accepted"]).split("|") if m.strip()}
    max_months_raw = str(info.get("max_installment_months", "")).strip()
    max_months = int(float(max_months_raw)) if max_months_raw else None

    baseline = simulate_90_days()
    safe_today = baseline["amount_safe_to_pay_today"]
    earliest_full = baseline["earliest_date_for_full_payment"]

    results = {
        "baseline": baseline,
        "full_payment_eligible": ("full_payment" in accepted),
        "full_payment_today_safe": (safe_today >= req_amt),
        "wait_eligible_by_deadline": bool("full_payment" in accepted and earliest_full and earliest_full <= desired),
        "partial_payment": None,
        "installment_options": [],
        "single_spending_changes_making_full_safe": [],
    }

    if info["allows_partial_payment"] and "partial_payment" in accepted and 0 < safe_today < req_amt and earliest_full and earliest_full <= desired:
        rem = round(req_amt - safe_today, 2)
        plan = [(req_date, safe_today), (earliest_full, rem)]
        sim = simulate_90_days(payment_plan=plan)
        results["partial_payment"] = {
            "plan": f"{req_date}:{safe_today}|{earliest_full}:{rem}",
            "is_safe": sim["is_safe"],
            "min_balance": sim["min_balance"],
            "total_paid": round(safe_today + rem, 2),
        }

    if "installments" in accepted:
        for opt in info["payment_options"]:
            if opt.get("payment_method") != "installments":
                continue
            n_pay = int(float(opt["number_of_payments"]))
            if max_months is not None and n_pay > max_months:
                continue
            first_d = opt["first_payment_date"]
            freq = int(float(opt["payment_frequency_days"] or 30))
            amt = float(opt["payment_amount"])
            plan = [(add_days(first_d, i * freq), amt) for i in range(n_pay)]
            last_d = plan[-1][0]
            sim = simulate_90_days(payment_plan=plan)
            results["installment_options"].append({
                "payment_option_id": opt["payment_option_id"],
                "number_of_payments": n_pay,
                "total_payable_amount": float(opt["total_payable_amount"]),
                "completes_by_deadline": last_d <= desired,
                "last_payment_date": last_d,
                "plan": "|".join(f"{d}:{round(a, 2)}" for d, a in plan),
                "is_safe": sim["is_safe"],
                "min_balance": sim["min_balance"],
            })

    # Quick check of single stop / reduce_to flexible changes if full payment today is accepted and not yet safe
    if "full_payment" in accepted and safe_today < req_amt:
        stop_cats = {c.strip() for c in str(info.get("categories_willing_to_stop", "")).split("|") if c.strip()}
        red_cats = {c.strip() for c in str(info.get("categories_willing_to_reduce", "")).split("|") if c.strip()}
        protect_cats = {c.strip() for c in str(info.get("categories_to_protect", "")).split("|") if c.strip()}
        seen_cats = set()
        for fe in reversed(info["flexible_events"]):
            cat = fe["category"]
            if cat in protect_cats or cat in seen_cats:
                continue
            flex = fe["flexibility"]
            eid = fe["event_id"]
            if cat in stop_cats and flex in ("stoppable", "reducible_or_stoppable", "flexible"):
                sim = simulate_90_days(payment_plan=[(req_date, req_amt)], stop_events=[eid])
                if sim["is_safe"]:
                    results["single_spending_changes_making_full_safe"].append({
                        "change": f"stop:{eid}",
                        "category": cat,
                        "min_balance": sim["min_balance"],
                    })
                    seen_cats.add(cat)
            elif cat in red_cats and flex in ("reducible", "reducible_or_stoppable", "flexible") and fe.get("minimum_allowed_amount"):
                min_amt = float(fe["minimum_allowed_amount"])
                sim = simulate_90_days(payment_plan=[(req_date, req_amt)], reduce_events={eid: min_amt})
                if sim["is_safe"]:
                    results["single_spending_changes_making_full_safe"].append({
                        "change": f"reduce_to:{eid}:{min_amt}",
                        "category": cat,
                        "min_balance": sim["min_balance"],
                    })
                    seen_cats.add(cat)
    return results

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
    "evaluate_all_options": evaluate_all_options,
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
