# SUBMISSION.md — Problem 2: Illiquid Asset Valuation & Uncertainty Calibration

**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration
**Candidate Name:** Srivardhan S T
**Institution & Roll Identifier:** Madras Institute of Technology | 2023503037
**GitHub Repository Link:** https://github.com/Srii-vardhan/illiquid_asset_validation
**Target Commit Hash:** fb9fca4cb5da2588b907291a5b78512eca277a69

## 1. Problem Definition
Illiquid corporate bonds trade infrequently with sparse, stale quotes, making point-only matrix pricing misleading when liquidity dries up. We build a deterministic engine valuing **non-callable fixed-rate bullet corporate bonds** that outputs calibrated clean-price intervals (`price_lower <= price_estimate <= price_upper`) targeting `90%` (`1 - alpha`) coverage across liquid and illiquid regimes.

## 2. Solution Approach with Usecase
Predicting raw bond prices directly with trees violates coupon, maturity, and yield-curve convexity invariants. We decompose valuation into three decoupled stages:
1. **Spread-Space Quantile GBDT (`model.py`):** Three `HistGradientBoostingRegressor(loss="quantile")` estimators predict `(alpha/2, 0.50, 1 - alpha/2)` credit+illiquidity spreads (bps) from bond terms, liquidity proxies (`days_since_last_trade`, `bid_ask_proxy`, `issue_size_mm`), and Treasury anchors, sorted isotonically against crossing.
2. **Mondrian Conformalized Quantile Regression (`conformal.py`):** Split-conformal calibration across `(IG/HY x Liquid/Illiquid)` (`min_bucket_size=100`, explicit `global_fallback` provenance) adapts interval widths separately for high-risk, illiquid strata.
3. **Deterministic `30/360` DCF Pricer (`pricer.py`):** O(1)-memory closed-form annuity formulas convert calibrated spreads into monotonic `[price_lower, price_estimate, price_upper]`, dirty price, accrued interest, and modified duration.

## 3. User Interface Design
Headless CLI (`yubi-val run|evaluate|self-check`): `stdout` emits machine-readable JSON; `stderr` emits structured errors (`ERR_EVAL_CSV_SCHEMA` exit `2`, `ERR_UNSUPPORTED_INSTRUMENT` exit `3`, `ERR_CALIBRATION_BUCKET` exit `4`, `ERR_RUNTIME` exit `1`); `--output-dir` receives `model_bundle.joblib`, `run_summary.json`, `benchmark_report.md`, `calibration_coverage.png`, `interval_widths.png`, and `predictions.csv`/`predictions.json`.

## 4. System Architecture & Technical Approach
Typed contracts (`contracts.py`) isolate `data -> model -> conformal -> pricer -> report`, orchestrated by `pipeline.py` and `cli.py`. Frozen FRED ICE BofA corporate OAS and US Treasury curve anchors (`2026-12-04`) sit in `data/anchors/`. The benchmark dataset uses independent `SeedSequence` streams per chronological split (`train=2200`, `calib=800`, `holdout_in_regime=600`, `holdout_shifted=400`) without coupon-to-residual leakage.

## 5. Invariants, Concurrency & Edge Conditions
- **Bond Math & Ordering:** Exact par-bond identity (`coupon == yield => clean_price == 100`), yield-price monotonicity, O(1) memory up to 100-year maturities, and near-zero yield Taylor stability (`|N*r| <= 1e-3`).
- **Fail-Closed Validation & Security:** Streaming `--eval-csv` parser rejects `NUL`, `NaN`/`Inf`, duplicates, extra columns, and callable/floating/distressed bonds (`exit 3`). Artifacts write atomically (`os.replace`), sanitize CSV formula prefixes, check CLI/bundle hyperparameter parity, and enforce `_RestrictedNumpyUnpickler` allowlists blocking object-dtype arrays, oversized allocations, direct `ndarray` construction, and cyclic/OOB `TreePredictor` Cython nodes.

## 6. Empirical Benchmarks & Performance Metrics
Measured deterministically (`seed=42`, `alpha=0.10`, target `90.0%`):
- **Holdout In-Regime (`n=600`):** Quantile GBDT attains `27.15 bps` spread MAE (`$1.265` price MAE) vs. Matrix Pricing `28.68 bps` (`$1.309`). Coverage: Uncalibrated `80.50%` (worst-bucket gap `10.65%`); Global CQR `89.50%` (worst-bucket gap `5.56%`, `HY_ILLIQUID` `84.44%`); **Mondrian CQR `89.33%`** (worst-bucket gap reduced to **`2.22%`**: `HY_ILLIQUID` `87.78%`, `HY_LIQUID` `88.30%`, `IG_ILLIQUID` `92.45%`, `IG_LIQUID` `89.03%`).
- **Holdout Shifted Stress (`n=400`):** Global CQR `80.75%` (worst-bucket gap `31.18%`) vs. Mondrian CQR `81.75%` (`IG_ILLIQUID` `89.55%`, worst-bucket gap `28.24%`).
- **Speed & Tests:** Full 4,000-bond DCF pricing takes `~1.7 ms`; end-to-end `run` finishes in `~2.2 s`. Automated `self-check` passes all `35` pytest invariants.

## 7. Trade-Off Analysis & Scalability Limits
Coarse 4-stratum Mondrian buckets preserve `>= 100` calibration samples per bucket at the cost of notch-level granularity. Restricting to non-callable `30/360` bullet bonds guarantees exact closed-form math without binomial OAS trees. Under extreme volatility shifts (`holdout_shifted`), conformal exchangeability weakens, leaving ~`20–28%` HY undercoverage until recalibrated on stressed data.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools used:** Antigravity (Gemini) for implementation, adversarial security review, and regression test authoring.
- **Defects Caught & Fixed:**
  1. **Near-Zero Yield Cancellation (`pricer.py`):** Fixed `s1` numerical instability via scaled `|N*r| <= 1e-3` Taylor branch verified to `1e-12` yield.
  2. **Ablation `n_calib` Overwrite (`pipeline.py`):** Removed erroneous bucket-count override that reported `n_calib=127` on uncalibrated (`0`) and global CQR (`800`) rows.
  3. **Unpickler RCE & Cython Bounds (`conformal.py`):** Closed `joblib` `dispatch[BUILD]` bypass allowing `dtype=object` `pickle.load`, direct `np.ndarray` `REDUCE`, and cyclic `TreePredictor` arrays.
