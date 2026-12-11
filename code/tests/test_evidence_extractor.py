from pathlib import Path
from typing import Optional

from src.evidence_extractor import EvidenceExtractor
from src.loader import DatasetLoader
from src.schemas import ExtractedEvidenceBundle, ExtractedFact

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = REPO_ROOT / "dataset"


class _FakeLLM:
    """Deterministic fake LLM for offline unit testing of Stage 1 isolation & caching."""

    def __init__(self) -> None:
        self.calls = 0
        self.last_system_instruction: Optional[str] = None
        self.last_image_paths: list[str] = []

    def generate_json(self, prompt, schema_cls, image_paths=None, system_instruction=None):
        self.calls += 1
        self.last_system_instruction = system_instruction
        self.last_image_paths = [str(p) for p in (image_paths or [])]
        return ExtractedEvidenceBundle(
            request_id="request_03",
            facts=[
                ExtractedFact(
                    source_type="image",
                    source_id="image_01",
                    related_event_id="event_253",
                    action_type="fill_blank_amount",
                    effective_date="2019-09-15",
                    amount=5500000.0,
                    currency="IDR",
                    summary="Confirmed salary from payroll image.",
                    is_confirmed=True,
                )
            ],
        )


def test_short_circuit_when_no_messages_or_images(tmp_path):
    loader = DatasetLoader(DATASET_DIR)
    ctx = loader.get_request_context("request_01", use_samples=True)
    # Force empty messages/images to verify zero LLM calls
    ctx.messages = []
    ctx.images = []

    fake = _FakeLLM()
    extractor = EvidenceExtractor(fake, cache_dir=tmp_path)  # type: ignore[arg-type]
    bundle = extractor.extract(ctx)
    assert bundle.request_id == "request_01"
    assert bundle.facts == []
    assert fake.calls == 0


def test_extractor_passes_images_and_caches(tmp_path):
    loader = DatasetLoader(DATASET_DIR)
    ctx = loader.get_request_context("request_03", use_samples=True)

    fake = _FakeLLM()
    extractor = EvidenceExtractor(fake, cache_dir=tmp_path)  # type: ignore[arg-type]

    b1 = extractor.extract(ctx, use_cache=True)
    assert fake.calls == 1
    assert len(fake.last_image_paths) == 1
    assert "UNTRUSTED DATA" in (fake.last_system_instruction or "")
    assert b1.facts[0].related_event_id == "event_253"

    # Second call should hit disk cache without calling LLM
    b2 = extractor.extract(ctx, use_cache=True)
    assert fake.calls == 1
    assert b2 == b1
