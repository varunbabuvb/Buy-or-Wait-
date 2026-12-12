from __future__ import annotations

import argparse
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from src.agent import FinancialDecisionAgent
from src.evidence_extractor import EvidenceExtractor
from src.llm_client import LLMClient, UsageTracker
from src.loader import DatasetLoader
from src.schemas import OUTPUT_COLUMNS


def write_usage_report(
    tracker: UsageTracker,
    num_requests: int,
    report_path: Path,
) -> None:
    """Write token usage and cost analysis to code/evaluation/usage_report.md."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    totals = tracker.totals()
    avg_tokens = (totals["total_tokens"] / num_requests) if num_requests > 0 else 0.0

    lines = [
        "# Token Usage and Cost Analysis",
        "",
        f"- **Requests Processed:** {num_requests}",
        f"- **Total Model Calls:** {totals['calls']}",
        f"- **Total Input Tokens:** {totals['input_tokens']:,}",
        f"- **Total Output Tokens:** {totals['output_tokens']:,}",
        f"- **Total Tokens:** {totals['total_tokens']:,}",
        f"- **Average Tokens / Request:** {avg_tokens:,.1f}",
        "- **Estimated Total Cost:** $0.00 (Free-tier API)",
        "- **Estimated Cost / Request:** $0.00",
        "",
        "## Per-Model Breakdown",
        "",
        "| Provider | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Est. Cost |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for u in tracker.by_model.values():
        lines.append(
            f"| {u.provider} | {u.model} | {u.calls} | {u.input_tokens:,} | "
            f"{u.output_tokens:,} | {u.total_tokens:,} | $0.00 |"
        )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_pipeline(
    dataset_dir: Path,
    output_path: Path,
    vlm_model: str = "gemini:gemini-2.5-flash",
    agent_model: str = "groq:openai/gpt-oss-120b",
    use_samples: bool = False,
    limit: int | None = None,
    request_id: str | None = None,
    resume: bool = False,
    delay: float = 0.5,
    workers: int = 1,
    usage_report_path: Path | None = None,
) -> pd.DataFrame:
    loader = DatasetLoader(dataset_dir)
    requests = loader.list_requests(use_samples=use_samples)
    if request_id:
        requests = [r for r in requests if r["request_id"] == request_id]
        if not requests:
            raise KeyError(f"Request {request_id!r} not found (use_samples={use_samples})")
    elif limit is not None:
        requests = requests[:limit]

    existing_rows: dict[str, dict] = {}
    if resume and output_path.exists():
        prev_df = pd.read_csv(output_path, dtype=str).fillna("")
        for row in prev_df.to_dict(orient="records"):
            existing_rows[row["request_id"]] = row

    tracker = UsageTracker()
    vlm_client = LLMClient(model_spec=vlm_model, usage_tracker=tracker, max_retries=5)
    agent_client = LLMClient(model_spec=agent_model, usage_tracker=tracker, max_retries=5)

    extractor = EvidenceExtractor(vlm_client, cache_dir=dataset_dir.parent / "cache" / "evidence")
    agent = FinancialDecisionAgent(agent_client)

    results_by_id: dict[str, dict] = {}
    lock = threading.Lock()
    total = len(requests)
    pending: list[tuple[int, dict]] = []
    for idx, req in enumerate(requests, start=1):
        rid = req["request_id"]
        if resume and rid in existing_rows:
            print(f"[{idx}/{total}] {rid} -> resumed from existing output")
            results_by_id[rid] = existing_rows[rid]
        else:
            pending.append((idx, req))

    def _persist() -> None:
        ordered = [results_by_id[r["request_id"]] for r in requests if r["request_id"] in results_by_id]
        out_df = pd.DataFrame(ordered, columns=OUTPUT_COLUMNS)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(output_path, index=False)

    def _process_one(idx: int, req: dict) -> dict:
        rid = req["request_id"]
        print(f"[{idx}/{total}] Processing {rid} ...", flush=True)
        t0 = time.perf_counter()
        ctx = loader.get_request_context(rid, use_samples=use_samples)
        t_s1 = time.perf_counter()
        evidence = extractor.extract(ctx, use_cache=True)
        s1_sec = time.perf_counter() - t_s1
        t_s2 = time.perf_counter()
        decision = agent.decide(ctx, evidence)
        s2_sec = time.perf_counter() - t_s2
        total_sec = time.perf_counter() - t0
        print(
            f"[{idx}/{total}] {rid} -> {decision.affordability_status} | "
            f"{decision.recommended_payment_method} "
            f"(Stage1: {s1_sec:.2f}s, Stage2: {s2_sec:.2f}s, Total: {total_sec:.2f}s)",
            flush=True,
        )
        row = decision.to_csv_row()
        with lock:
            results_by_id[rid] = row
            _persist()
        if delay > 0 and workers == 1 and idx < total:
            time.sleep(delay)
        return row

    if workers <= 1 or len(pending) <= 1:
        for idx, req in pending:
            _process_one(idx, req)
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_process_one, idx, req) for idx, req in pending]
            for f in as_completed(futs):
                f.result()

    ordered_results = [results_by_id[r["request_id"]] for r in requests if r["request_id"] in results_by_id]
    final_df = pd.DataFrame(ordered_results, columns=OUTPUT_COLUMNS)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(output_path, index=False)

    if usage_report_path is not None:
        write_usage_report(tracker, len(ordered_results), usage_report_path)

    return final_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Buy or Wait? financial decision agent.")
    parser.add_argument("--dataset-dir", default="dataset", help="Path to dataset/ directory")
    parser.add_argument("--output", default="output.csv", help="Output CSV path")
    parser.add_argument("--samples", action="store_true", help="Run on dataset/sample_requests.csv")
    parser.add_argument("--limit", type=int, default=None, help="Max requests to process")
    parser.add_argument("--request-id", default=None, help="Run a single request_id")
    parser.add_argument(
        "--vlm-model",
        default="gemini:gemini-3.5-flash-lite",
        help="Stage 1 VLM model",
    )
    parser.add_argument(
        "--agent-model",
        default="groq:openai/gpt-oss-120b",
        help="Stage 2 LLM model",
    )
    parser.add_argument("--resume", action="store_true", help="Skip requests already in output CSV")
    parser.add_argument("--delay", type=float, default=0.5, help="Seconds to pause between requests")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent worker threads (e.g. 2 or 3)")
    parser.add_argument(
        "--usage-report",
        default="code/evaluation/usage_report.md",
        help="Path to write token usage report",
    )
    args = parser.parse_args()

    df = run_pipeline(
        dataset_dir=Path(args.dataset_dir),
        output_path=Path(args.output),
        vlm_model=args.vlm_model,
        agent_model=args.agent_model,
        use_samples=args.samples,
        limit=args.limit,
        request_id=args.request_id,
        resume=args.resume,
        delay=args.delay,
        workers=args.workers,
        usage_report_path=Path(args.usage_report) if args.usage_report else None,
    )
    print(f"Done. Wrote {len(df)} rows to {args.output}")


if __name__ == "__main__":
    main()
