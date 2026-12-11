# Buy or Wait? — AI-Powered Financial Decision Agent

Solution repository for the **HackerRank Orchestrate (September 2026)** challenge: **Buy or Wait?**.

## Problem Statement (In Brief)
Given a user's financial request (e.g., *"Can I afford this laptop?"*), current balance, minimum balance preference, historical/recurring/pending transactions, dated FX rates, seller payment options, and unstructured evidence (multilingual messages and images), the agent must forecast the user's cashflow over a **90-day horizon** and decide whether the user should:
- **Pay in full** (`full_payment`)
- **Pay partially** (`partial_payment`)
- **Use installments** (`installments`)
- **Wait** (`wait`)
- **Not proceed** (`not_recommended`)

A recommendation is safe only if the user can complete the full payment plan by `desired_completion_date`, cover essential/protected expenses, and never fall below `minimum_balance_to_keep` across all 90 days. Predictions are written to `output.csv` in the repository root with the exact 8-column schema specified in [`problem_statement.md`](./problem_statement.md).

---

## Architecture & Implementation Plan

```text
dataset/*.csv + media/images/*.png (untrusted)
        │
        ▼
[Stage 1: Tool-less VLM/LLM Evidence Extractor]  (code/src/evidence_extractor.py)
  • Zero tool/filesystem access (prevents prompt injection from messages/images)
  • Extracts cancellations, delays, amendments, and blank-amount receipts into strict JSON
  • Model-namespaced disk caching under cache/evidence/
        │
        ▼
[Stage 2: Pure LLM Reasoning Agent + Sandboxed Python]  (code/src/agent.py, code/src/python_tool.py)
  • Reasons end-to-end with a sandboxed `run_python` tool (AST-restricted, no network/file writes)
  • Simulates 90-day daily cashflow, applies dated FX rates, resolves conflicts, and ranks safe plans
  • Validates every decision against Pydantic schema & request invariants (code/src/schemas.py)
        │
        ▼
[Evaluation & Model Comparison]  (code/evaluation/main.py)
  • Scores predictions against solved examples in dataset/sample_requests.csv
  • Audits schema, bounds, installment options, and flexible spending changes
  • Logs token usage & cost analysis to code/evaluation/usage_report.md
```

### Project Layout
```text
.
├── code/
│   ├── main.py                      # CLI entry point (writes output.csv)
│   ├── requirements.txt             # Python dependencies
│   ├── src/
│   │   ├── schemas.py               # Pydantic models & output.csv validators
│   │   ├── loader.py                # Read-only dataset/ CSV & media loader
│   │   ├── llm_client.py            # Free-tier Gemini / Groq / OpenRouter client + 503/429 retry
│   │   ├── evidence_extractor.py    # Stage 1 untrusted multimodal extractor
│   │   ├── python_tool.py           # Sandboxed Python execution tool with FX & cashflow helpers
│   │   └── agent.py                 # Stage 2 Pure LLM financial decision agent
│   ├── evaluation/
│   │   ├── main.py                  # Model comparison & deterministic output.csv auditor
│   │   └── usage_report.md          # Token usage & cost summary
│   └── tests/                       # Pytest unit & integration tests
├── dataset/                         # Challenge CSVs and media/images/
├── .env.example                     # API key template (GEMINI_API_KEY, GROQ_API_KEY, etc.)
└── problem_statement.md             # Full challenge specification
```

---

## Quick Start

1. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   pip install -r code/requirements.txt
   ```

2. **Configure free-tier API keys:**
   ```bash
   cp .env.example .env
   # Add your GEMINI_API_KEY and/or GROQ_API_KEY in .env
   ```

3. **Run unit tests:**
   ```bash
   pytest code/tests -v
   ```

4. **Evaluate & compare models on solved samples (`dataset/sample_requests.csv`):**
   ```bash
   python code/evaluation/main.py --limit 5
   ```

5. **Run the full dataset & audit `output.csv`:**
   ```bash
   python code/main.py --resume
   python code/evaluation/main.py --audit output.csv
   ```
