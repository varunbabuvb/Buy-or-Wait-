from __future__ import annotations

import json
import re
from typing import Any

from src.llm_client import LLMClient
from src.python_tool import SandboxedPythonTool
from src.schemas import AgentDecision, ExtractedEvidenceBundle, RequestContext

AGENT_SYSTEM_PROMPT = """You are an expert financial decision agent for the "Buy or Wait?" challenge.
You have access to `run_python(code)` where `DATA` is preloaded with:
- `DATA["request"]`: the request row (request_id, request_date, requested_amount, desired_completion_date, allows_partial_payment, request_text)
- `DATA["profile"]`: user profile (home_currency, current_available_balance, minimum_balance_to_keep, expense_categories_to_protect, expense_categories_user_is_willing_to_reduce, expense_categories_user_is_willing_to_stop, payment_methods_user_will_consider, max_installment_months)
- `DATA["events"]`: historical, pending, scheduled, settled, cancelled, failed, and unrealized events
- `DATA["payment_options"]`: seller payment options for this request
- `DATA["exchange_rates"]`: dated FX rates (also helper `convert_fx(amount, from_curr, to_curr, rate_date)`)
- `DATA["extracted_facts"]`: sanitized facts extracted from messages and images (already filtered for prompt injections)

MANDATORY WORKFLOW:
1. ALWAYS call `run_python` to reconstruct the 90-day cashflow starting from `request_date` (day 0 to day 90) and verify every number. Do NOT do multi-day cashflow arithmetic in your head.
   - TIP: Keep `run_python` scripts concise! Call `inspect_request()` and `simulate_90_days(payment_plan=..., stop_events=..., reduce_events=...)` first — `simulate_90_days()` already projects recurring expenses/income, applies `extracted_facts`, reserves pending debits, converts FX, and returns `amount_safe_to_pay_today`, `earliest_date_for_full_payment`, `min_balance`, and `is_safe`! Then use `build_projected_cashflows()` if you need to inspect individual projected items or test candidate installment schedules and spending changes.
2. Financial rules:
   - Start from `current_available_balance`.
   - Apply `extracted_facts` using conflict resolution: explicit cancellation/settlement/amendment > newer same-source > settled > safer interpretation.
   - Fill any blank `amount` on events using `fill_blank_amount` facts.
   - Reserve pending debits; IGNORE pending credits, unconfirmed bonuses/commissions/refunds, failed/cancelled events, duplicates, and unrealized investment values.
   - Count confirmed salary only on its settlement date.
   - Project recurring income and recurring/essential expenses over the 90-day window.
   - Convert foreign-currency events using `exchange_rates` on settlement_date.
   - Safety constraint: projected balance must NEVER fall below `minimum_balance_to_keep` on any day in the 90-day horizon.
3. Compute:
   - `amount_safe_to_pay`: largest amount safe on `request_date` BEFORE optional spending changes, capped at `requested_amount` (>= 0).
   - `earliest_date_for_full_payment`: first date in [request_date, request_date+90d] where paying full `requested_amount` as a single payment passes the 90-day safety check without optional spending changes (empty string "" if never safe).
4. Choose the best eligible plan (STRICT RULES):
   - `affordable_now` is ONLY allowed when full payment is safe today AND `full_payment` is in `payment_methods_user_will_consider`. If the user only accepts `installments` or `partial_payment`, use `affordable_with_plan` even if the full amount is safe today.
   - Immediate methods (`full_payment`, `partial_payment`, `installments`) are eligible ONLY if in `payment_methods_user_will_consider`.
   - `installments` must also satisfy `number_of_payments <= max_installment_months` and match a supplied `payment_option` schedule exactly.
   - `partial_payment` is eligible ONLY when `allows_partial_payment` is true, user accepts `partial_payment`, `0 < amount_safe_to_pay < requested_amount`, and `earliest_date_for_full_payment <= desired_completion_date`. Plan must be `<request_date>:<amount_safe_to_pay>|<earliest_date>:<remaining>`.
   - Flexible spending changes (`stop:<event_id>` or `reduce_to:<event_id>:<new_amount>`, max 3, different events, only non-protected flexible recurring events in user-permitted categories) may be used if needed to make a plan safe.
   - `wait` (`affordable_later`) is ONLY eligible when `full_payment` is accepted AND `earliest_date_for_full_payment` is non-empty AND `earliest_date_for_full_payment <= desired_completion_date`.
   - If full payment is NOT safe by `desired_completion_date` and no eligible plan/spending change works by the deadline, output `affordable_status = "not_affordable"`, `recommended_payment_method = "not_recommended"`, `payment_plan = "none"`, and `earliest_date_for_full_payment = ""`.
   - Rank safe eligible plans by: (1) complete by `desired_completion_date`, (2) no spending changes, (3) min total paid, (4) earlier start, (5) fewer payments, (6) lowest `payment_option_id`.

LATENCY TIP:
- The initial user message ALREADY includes precomputed `inspect_request()` + `evaluate_all_options()` JSON output from the sandbox.
- If those numbers are already clear and consistent with `extracted_facts`, you can return the final JSON decision directly without wasting extra `run_python` turns! Use `run_python` only when you need to double-check an edge case, combine multiple spending changes, or inspect raw `DATA["events"]`.

OUTPUT FORMAT (STRICT — DO NOT USE PROSE IN STRUCTURED FIELDS):
After verifying with `run_python`, respond with ONLY a valid JSON object matching:
{
  "request_id": "...",
  "amount_safe_to_pay": 0.0,
  "affordability_status": "affordable_now | affordable_with_plan | affordable_later | not_affordable",
  "recommended_payment_method": "full_payment | partial_payment | installments | wait | not_recommended",
  "payment_plan": "YYYY-MM-DD:amount|YYYY-MM-DD:amount OR exact literal 'none'",
  "earliest_date_for_full_payment": "YYYY-MM-DD OR exact empty string ''",
  "spending_changes_needed": "exact literal 'none' OR stop:event_X|reduce_to:event_Y:100",
  "decision_explanation": "Short grounded explanation with exact currency/amounts."
}
"""


def _extract_json_object(text: str) -> dict[str, Any]:
    """Extract a JSON object from raw LLM text (handles markdown code fences)."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


class FinancialDecisionAgent:
    """Stage 2 Pure LLM Agent with Sandboxed Python execution."""

    def __init__(self, llm_client: LLMClient, max_tool_turns: int = 6) -> None:
        self.llm = llm_client
        self.max_tool_turns = max_tool_turns

    def decide(
        self,
        ctx: RequestContext,
        evidence: ExtractedEvidenceBundle,
    ) -> AgentDecision:
        data = {
            "request": ctx.request,
            "profile": ctx.profile,
            "events": ctx.events,
            "payment_options": ctx.payment_options,
            "exchange_rates": ctx.exchange_rates,
            "extracted_facts": [f.model_dump() for f in evidence.facts],
        }
        python_tool = SandboxedPythonTool(data=data)

        # Precompute inspect_request() + evaluate_all_options() locally to avoid 2-4 redundant tool round-trips
        precomp = python_tool.run("print(json.dumps({'options_eval': evaluate_all_options(), 'extracted_facts': DATA['extracted_facts']}, indent=2))")
        precomp_block = precomp["stdout"] if precomp["ok"] else f"(precompute error: {precomp['error']})"

        summary_prompt = (
            f"Evaluate request {ctx.request['request_id']} for user {ctx.request['user_id']}.\n"
            f"Request Date: {ctx.request['request_date']}\n"
            f"Requested Amount: {ctx.request['requested_amount']} {ctx.profile['home_currency']}\n"
            f"Desired Completion Date: {ctx.request['desired_completion_date']}\n"
            f"Allows Partial Payment: {ctx.request['allows_partial_payment']}\n"
            f"Request Text: {ctx.request['request_text']}\n"
            f"Minimum Balance To Keep: {ctx.profile['minimum_balance_to_keep']}\n"
            f"Current Available Balance: {ctx.profile['current_available_balance']}\n"
            f"Accepted Payment Methods: {ctx.profile['payment_methods_user_will_consider']}\n"
            f"Max Installment Months: {ctx.profile['max_installment_months']}\n\n"
            f"PRECOMPUTED 90-DAY EVALUATION (from sandboxed Python):\n{precomp_block}\n\n"
            "Verify against extracted_facts and challenge rules (call `run_python` only if you need to check raw events or combine multiple spending changes), "
            "and return ONLY the final JSON decision."
        )

        raw_response = self.llm.run_with_python_tool(
            prompt=summary_prompt,
            system_instruction=AGENT_SYSTEM_PROMPT,
            python_tool=python_tool,
            max_tool_turns=self.max_tool_turns,
        )

        req_amt = float(ctx.request["requested_amount"])
        req_date = str(ctx.request["request_date"])
        desired_date = str(ctx.request["desired_completion_date"])
        accepted_methods = {
            m.strip()
            for m in str(ctx.profile.get("payment_methods_user_will_consider", "")).split("|")
            if m.strip()
        }

        def _enforce_policy_rules(dec: AgentDecision) -> AgentDecision:
            # Rule 1: affordable_now requires full_payment in accepted methods
            if dec.affordability_status == "affordable_now" and "full_payment" not in accepted_methods:
                dec.affordability_status = "affordable_with_plan"
            # Rule 2: wait / affordable_later requires earliest_date <= desired_completion_date
            if dec.recommended_payment_method == "wait":
                if not dec.earliest_date_for_full_payment or dec.earliest_date_for_full_payment > desired_date:
                    dec.affordability_status = "not_affordable"
                    dec.recommended_payment_method = "not_recommended"
                    dec.payment_plan = "none"
                    dec.earliest_date_for_full_payment = ""
            return dec

        try:
            parsed = _extract_json_object(raw_response)
            parsed["request_id"] = ctx.request["request_id"]
            decision = _enforce_policy_rules(AgentDecision.model_validate(parsed))
            decision.validate_against_request(req_amt, req_date)
            return decision
        except Exception as exc:
            # One self-correction attempt via Python-less JSON repair
            repair_prompt = (
                f"Your previous JSON output failed validation: {exc}\n\n"
                f"Previous output:\n{raw_response}\n\n"
                f"Constraints: request_id={ctx.request['request_id']!r}, "
                f"0 <= amount_safe_to_pay <= {req_amt}, "
                f"affordable_now => earliest_date_for_full_payment == {req_date!r}.\n"
                "Return ONLY a corrected valid JSON object."
            )
            repaired = self.llm.generate_json(
                prompt=repair_prompt,
                schema_cls=AgentDecision,
                system_instruction="Fix the JSON validation error and return a valid AgentDecision.",
            )
            return _enforce_policy_rules(repaired)
