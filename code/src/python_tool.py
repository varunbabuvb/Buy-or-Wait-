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
