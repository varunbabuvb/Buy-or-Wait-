from pathlib import Path

from src.agent import FinancialDecisionAgent
from src.loader import DatasetLoader
from src.python_tool import SandboxedPythonTool
from src.schemas import ExtractedEvidenceBundle

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = REPO_ROOT / "dataset"


def test_python_tool_executes_safe_math_and_fx():
    data = {
        "exchange_rates": [
            {"rate_date": "2024-03-03", "from_currency": "USD", "to_currency": "ZAR", "rate": "19.0"}
        ]
    }
    tool = SandboxedPythonTool(data=data)
    res = tool.run("print(round(convert_fx(100, 'USD', 'ZAR', '2024-03-03'), 2))")
    assert res["ok"] is True
    assert res["stdout"].strip() == "1900.0"


def test_python_tool_blocks_unsafe_imports_and_open():
    tool = SandboxedPythonTool(data={})
    res1 = tool.run("import os\nprint(os.getcwd())")
    assert res1["ok"] is False
    assert "not allowed" in res1["error"]

    res2 = tool.run("open('evil.txt', 'w').write('x')")
    assert res2["ok"] is False
    assert "not allowed" in res2["error"]


class _FakeAgentLLM:
    def run_with_python_tool(self, prompt, system_instruction, python_tool, max_tool_turns=6):
        # Verify the fake agent can actually invoke the sandboxed python tool
        out = python_tool.run("print(DATA['request']['requested_amount'])")
        assert out["ok"] is True
        return (
            '{"request_id": "request_01", "amount_safe_to_pay": 25256, '
            '"affordability_status": "affordable_now", "recommended_payment_method": "full_payment", '
            '"payment_plan": "2024-03-03:25256", "earliest_date_for_full_payment": "2024-03-03", '
            '"spending_changes_needed": "none", "decision_explanation": "Safe to pay today."}'
        )


def test_agent_decide_with_fake_llm():
    loader = DatasetLoader(DATASET_DIR)
    ctx = loader.get_request_context("request_01", use_samples=True)
    evidence = ExtractedEvidenceBundle(request_id="request_01", facts=[])

    agent = FinancialDecisionAgent(_FakeAgentLLM())  # type: ignore[arg-type]
    decision = agent.decide(ctx, evidence)
    assert decision.request_id == "request_01"
    assert decision.affordability_status == "affordable_now"
    assert decision.amount_safe_to_pay == 25256
