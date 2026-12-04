# SUBMISSION.md — Problem 2: Illiquid Asset Valuation & Uncertainty Calibration

**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration
**Candidate Name:** [Fill In]
**Institution & Roll Identifier:** [College Name | Roll Number]
**GitHub Repository Link:** [URL]
**Target Commit Hash:** [Exact 7-to-40 character SHA]

## 1. Problem Definition
[To be finalized in Hour 6 after benchmarks — <= 800 words total.]

## 2. Solution Approach with Usecase
- Spread-space Quantile GBDT (`scikit-learn`) + Mondrian Conformalized Quantile Regression (`conformal.py`) feeding a vectorized deterministic `30/360` DCF pricer (`pricer.py`).

## 3. User Interface Design
- CLI (`yubi-val run|evaluate|self-check`) outputting machine-readable JSON on `stdout`, artifacts/plots in `--output-dir`, and structured diagnostics on `stderr`.

## 4. System Architecture & Technical Approach
- [To be finalized in Hour 6.]

## 5. Invariants, Concurrency & Edge Conditions
- [To be finalized in Hour 6.]

## 6. Empirical Benchmarks & Performance Metrics
- [To be populated in Hour 5/6 after running chronological + shifted-volatility holdouts and 3-way ablation.]

## 7. Trade-Off Analysis & Scalability Limits
- [To be finalized in Hour 6.]

## 8. AI Assistance Audit Log (Mandatory)
- **Tools used:** Antigravity (Gemini 4 Hydrogen) + Codex CLI (`codex exec`) for architectural review and implementation assistance.
- **Defect caught & fixed:** [Document concrete AI bug diagnosed and fixed during Hours 2–6.]
