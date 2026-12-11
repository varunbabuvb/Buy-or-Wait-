import pytest

from src.llm_client import LLMClient


def test_retry_succeeds_after_503_unavailable():
    client = LLMClient("gemini:gemini-2.5-flash", max_retries=4, base_delay=0.01)
    attempts = {"n": 0}

    def flaky():
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise RuntimeError(
                "503 UNAVAILABLE. {'error': {'code': 503, 'message': 'This model is currently experiencing high demand.', 'status': 'UNAVAILABLE'}}"
            )
        return "ok"

    assert client._retry(flaky) == "ok"
    assert attempts["n"] == 3


def test_retry_stops_after_max_retries_on_503():
    client = LLMClient("gemini:gemini-2.5-flash", max_retries=3, base_delay=0.01)
    attempts = {"n": 0}

    def always_503():
        attempts["n"] += 1
        raise RuntimeError("503 UNAVAILABLE")

    with pytest.raises(RuntimeError, match="503 UNAVAILABLE"):
        client._retry(always_503)
    assert attempts["n"] == 3
