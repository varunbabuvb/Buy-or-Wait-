from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from main import run_pipeline
from src.loader import DatasetLoader
from src.schemas import AgentDecision, OUTPUT_COLUMNS


def audit_predictions(
    pred_df: pd.DataFrame,
    loader: DatasetLoader,
    use_samples: bool = False,
) -> dict[str, Any]:
    """Deterministically verify schema, bounds, payment options, and flexible spending rules."""
    expected_reqs = loader.list_requests(use_samples=use_samples)
    expected_ids = [r["request_id"] for r in expected_reqs]

    errors: list[str] = []
    if list(pred_df.columns) != OUTPUT_COLUMNS:
        errors.append(f"Column mismatch: got {list(pred_df.columns)}, expected {OUTPUT_COLUMNS}")

    pred_ids = list(pred_df["request_id"].astype(str))
    if len(pred_ids) != len(expected_ids) or set(pred_ids) != set(expected_ids):
        missing = sorted(set(expected_ids) - set(pred_ids))
        extra = sorted(set(pred_ids) - set(expected_ids))
        if missing:
            errors.append(f"Missing request_ids: {missing[:5]} (total {len(missing)})")
        if extra:
            errors.append(f"Unexpected request_ids: {extra[:5]} (total {len(extra)})")

    req_map = {r["request_id"]: r for r in expected_reqs}
    valid_rows = 0

    for row in pred_df.fillna("").to_dict(orient="records"):
        rid = str(row.get("request_id", ""))
        if rid not in req_map:
            continue
        req = req_map[rid]
        try:
            dec = AgentDecision.model_validate(row)
            dec.validate_against_request(float(req["requested_amount"]), str(req["request_date"]))
            ctx = loader.get_request_context(rid, use_samples=use_samples)

            # Check installment plan matches a supplied option if installments chosen
            if dec.recommended_payment_method == "installments":
                opts = [
                    o for o in ctx.payment_options if o["payment_method"] == "installments"
                ]
                n_payments = len(dec.payment_plan.split("|"))
                if not any(int(float(o["number_of_payments"])) == n_payments for o in opts):
                    raise ValueError(
                        f"Installment count {n_payments} does not match supplied options"
                    )

            # Check spending changes target only flexible events
            if dec.spending_changes_needed != "none":
                flex_ids = {
                    e["event_id"]
                    for e in ctx.events
                    if str(e.get("flexibility", "")).lower()
                    in ("stoppable", "reducible", "reducible_or_stoppable", "flexible")
                }
                for item in dec.spending_changes_needed.split("|"):
                    ev_id = item.split(":")[1]
                    if ev_id not in flex_ids:
                        raise ValueError(f"Event {ev_id} is not marked flexible")

            valid_rows += 1
        except Exception as exc:
            errors.append(f"{rid}: {exc}")

    return {
        "total_expected": len(expected_ids),
        "total_rows": len(pred_df),
        "valid_rows": valid_rows,
        "pass_rate": (valid_rows / len(expected_ids)) if expected_ids else 0.0,
        "errors": errors,
    }


def score_against_samples(
    pred_df: pd.DataFrame,
    sample_df: pd.DataFrame,
) -> dict[str, float]:
    """Score predictions against solved ground-truth rows in sample_requests.csv."""
    merged = pd.merge(
        sample_df.fillna(""),
        pred_df.fillna(""),
        on="request_id",
        suffixes=("_gt", "_pred"),
    )
    n = len(merged)
    if n == 0:
        return {
            "n": 0,
            "status_acc": 0.0,
            "method_acc": 0.0,
            "amount_safe_acc": 0.0,
            "earliest_date_acc": 0.0,
            "plan_acc": 0.0,
            "spending_acc": 0.0,
        }

    status_ok = 0
    method_ok = 0
    amt_ok = 0
    date_ok = 0
    plan_ok = 0
    spend_ok = 0

    for row in merged.to_dict(orient="records"):
        if row["affordability_status_pred"] == row["affordability_status_gt"]:
            status_ok += 1
        if row["recommended_payment_method_pred"] == row["recommended_payment_method_gt"]:
            method_ok += 1
        if row["earliest_date_for_full_payment_pred"] == row["earliest_date_for_full_payment_gt"]:
            date_ok += 1
        if row["payment_plan_pred"] == row["payment_plan_gt"]:
            plan_ok += 1
        if row["spending_changes_needed_pred"] == row["spending_changes_needed_gt"]:
            spend_ok += 1

        try:
            gt_amt = float(row["amount_safe_to_pay_gt"])
            pred_amt = float(row["amount_safe_to_pay_pred"])
            tol = max(1.0, abs(gt_amt) * 0.01)
            if abs(gt_amt - pred_amt) <= tol:
                amt_ok += 1
        except ValueError:
            pass

    return {
        "n": n,
        "status_acc": status_ok / n,
        "method_acc": method_ok / n,
        "amount_safe_acc": amt_ok / n,
        "earliest_date_acc": date_ok / n,
        "plan_acc": plan_ok / n,
        "spending_acc": spend_ok / n,
    }


def compare_models(
    models: list[str],
    dataset_dir: Path,
    vlm_model: str = "gemini:gemini-2.5-flash",
    limit: int | None = None,
    delay: float = 0.5,
    report_path: Path = Path("code/evaluation/comparison_report.md"),
) -> list[dict[str, Any]]:
    """Run validation on sample_requests.csv for each Stage 2 model and write comparison report."""
    loader = DatasetLoader(dataset_dir)
    sample_df = loader.sample_requests_df
    if limit is not None:
        sample_df = sample_df.head(limit)

    summaries: list[dict[str, Any]] = []
    for model_spec in models:
        safe_name = model_spec.replace(":", "_").replace("/", "_")
        out_csv = dataset_dir.parent / "cache" / f"eval_{safe_name}.csv"
        print(f"\n=== Evaluating {model_spec} (VLM={vlm_model}) on {len(sample_df)} sample requests ===", flush=True)
        t0 = time.perf_counter()
        pred_df = run_pipeline(
            dataset_dir=dataset_dir,
            output_path=out_csv,
            vlm_model=vlm_model,
            agent_model=model_spec,
            use_samples=True,
            limit=limit,
            resume=True,
            delay=delay,
            usage_report_path=None,
        )
        elapsed = time.perf_counter() - t0
        scores = score_against_samples(pred_df, sample_df)
        summaries.append(
            {
                "model": model_spec,
                "elapsed_sec": round(elapsed, 2),
                **scores,
            }
        )

    lines = [
        "# Model Comparison Report (Sample Validation)",
        "",
        "| Model | N | Status Acc | Method Acc | Safe Amt Acc | Earliest Date Acc | Plan Acc | Spending Acc | Time (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        lines.append(
            f"| {s['model']} | {s['n']} | {s['status_acc']:.1%} | {s['method_acc']:.1%} | "
            f"{s['amount_safe_acc']:.1%} | {s['earliest_date_acc']:.1%} | "
            f"{s['plan_acc']:.1%} | {s['spending_acc']:.1%} | {s['elapsed_sec']} |"
        )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate and compare Buy or Wait? models.")
    parser.add_argument("--dataset-dir", default="dataset", help="Path to dataset/ directory")
    parser.add_argument(
        "--audit",
        default=None,
        help="Audit an existing predictions CSV (e.g. output.csv) without calling LLMs",
    )
    parser.add_argument(
        "--samples",
        action="store_true",
        help="When auditing, validate against sample_requests.csv instead of requests.csv",
    )
    parser.add_argument(
        "--vlm-model",
        default="gemini:gemini-3.5-flash-lite",
        help="Stage 1 VLM model for image/message extraction",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "groq:openai/gpt-oss-120b",
            "groq:qwen/qwen3.8-27b",
        ],
        help="Stage 2 LLM models to compare on sample_requests.csv",
    )
    parser.add_argument("--limit", type=int, default=5, help="Max sample requests per model")
    parser.add_argument("--delay", type=float, default=0.5, help="Seconds between requests")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    if args.audit:
        loader = DatasetLoader(dataset_dir)
        pred_df = pd.read_csv(args.audit, dtype=str).fillna("")
        res = audit_predictions(pred_df, loader, use_samples=args.samples)
        print(
            f"Audit: {res['valid_rows']}/{res['total_expected']} valid "
            f"({res['pass_rate']:.1%}), {len(res['errors'])} error(s)"
        )
        for err in res["errors"][:20]:
            print("  -", err)
        if res["errors"]:
            sys.exit(1)
        return

    compare_models(
        models=args.models,
        dataset_dir=dataset_dir,
        vlm_model=args.vlm_model,
        limit=args.limit,
        delay=args.delay,
    )


if __name__ == "__main__":
    main()
