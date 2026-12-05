# Illiquid Fixed-Income Valuation & Uncertainty Calibration (Yubi Challenge — Problem #2)

A deterministic, reproducible inference engine that values **non-callable fixed-rate bullet corporate bonds** (regular equal-period `30/360` schedule supporting coupon frequencies `1, 2, 4, 12`) and outputs **regime-calibrated clean-price confidence intervals** (`price_lower <= price_estimate <= price_upper`) via spread-space Quantile GBDT + Mondrian Conformalized Quantile Regression (CQR).

## Architecture

1. **`contracts.py`:** Strict typed domain contracts (`BondTerms`, `FeatureFrame`, `SpreadPrediction`, `CalibratedSpreadInterval`, `PriceInterval`, `EvaluationConfig`), structured `ValuationError` exit codes, and CSV formula sanitization (`sanitize_csv_cell`).
2. **`data.py` & `data/anchors/`:** Frozen macro anchors (`2026-12-04` FRED ICE BofA corporate OAS by rating + US Treasury par yield curve), empirical-anchored DGP with `SeedSequence`-isolated chronological and shifted-volatility splits, leak-free feature extraction, and streaming UTF-8/BOM-safe `--eval-csv` validator.
3. **`model.py`:** `MatrixPricingBaseline` (`(rating, tenor_bucket)` median baseline) and `QuantileSpreadModel` (`HistGradientBoostingRegressor(loss="quantile")` predicting `(0.05, 0.50, 0.95)` spreads in bps with isotonic sorting).
4. **`conformal.py`:** `GlobalCQRCalibrator` and `MondrianCQRCalibrator` stratified by `(IG/HY x Liquid/Illiquid)` (`min_bucket_size=100`, `calibration_scope="global_fallback"` provenance) with symlink-safe, atomic `save_bundle` and restricted `load_bundle` (`_RestrictedNumpyUnpickler` blocking arbitrary globals, object-dtype arrays, direct `ndarray` constructors, and malformed `TreePredictor` Cython arrays).
5. **`pricer.py`:** O(1)-memory closed-form vectorized `30/360` DCF bond pricer computing clean price, dirty price, accrued interest, and modified duration with smooth near-zero yield Taylor branches.
6. **`pipeline.py` & `report.py`:** Orchestration (`run_benchmark_pipeline`, `run_evaluation_pipeline`), 3-way ablation evaluation, headless `Agg` Matplotlib charts (`calibration_coverage.png`, `interval_widths.png`), and Markdown/JSON summaries (`benchmark_report.md`, `run_summary.json`).
7. **`cli.py`:** Machine-safe CLI (`run`, `evaluate`, `self-check`) emitting JSON to `stdout` and structured diagnostics to `stderr`.

## Quickstart (Docker — Recommended)

- **Cold build budget:** ~60–120s (downloads pinned base image and hash-verified wheels)
- **Warm run budget:** < 10s (`< 3 min` challenge mandate)

```bash
# Example 1: Build container and run full benchmark, ablation, bundle, and plots into ./out
docker build -t yubi-p2 .
mkdir -p out
docker run --rm -v "${PWD}/out:/out" yubi-p2 run --output-dir /out
```

*(On Linux hosts where `./out` is owned by a different UID than container `appuser`, add `--user "$(id -u):$(id -g)"` to `docker run`.)*

## Copy-Pasteable CLI Examples

```bash
# Example 2: Local end-to-end benchmark run via uv
uv sync --locked
uv run yubi-val run --alpha 0.10 --min-bucket-size 100 --seed 42 --output-dir ./out

# Example 3: Evaluate an unseen external bond CSV against a saved bundle
docker run --rm -v "${PWD}/data:/data" -v "${PWD}/out:/out" yubi-p2 \
  evaluate --eval-csv /data/eval.csv --model-dir /out --output-dir /out

# Example 4: Run automated invariant, math, leakage, and security regression suite
uv run yubi-val self-check

# Example 5: Fail closed unless every Mondrian bucket reaches min_bucket_size samples
uv run yubi-val run --min-bucket-size 100 --require-bucket-calibration --output-dir ./out
```

## Generated Output Artifacts (`--output-dir`)

- `model_bundle.joblib`: Persisted model + calibrators + baseline reused by `evaluate`.
- `run_summary.json`: Training, calibration (`n_calib`, `q_hat_bps`), latency, and 3-way ablation metrics across `holdout_in_regime` and `holdout_shifted`.
- `benchmark_report.md`: Formatted ablation and per-bucket coverage summary.
- `calibration_coverage.png` & `interval_widths.png`: Regime coverage and interval-width plots.
- `predictions.csv` & `predictions.json` *(from `evaluate`)*: Per-bond `price_lower`, `price_estimate`, `price_upper`, spreads (bps), duration, and bucket provenance.

## `--eval-csv` Schema Contract (`schema_version=1.0.0`)

Exact 12-column header (streaming UTF-8/BOM parser, NUL-safe, duplicate/extra columns rejected; assumes semiannual `frequency=2` and `face_value=100.0`):
- `bond_id`: unique non-empty string (`<= 128` chars)
- `coupon_rate`: decimal (`0 <= coupon_rate <= 1.0`)
- `maturity_years`: float (`0 < maturity_years <= 100.0`)
- `rating`: `AAA`, `AA(+/-)`, `A(+/-)`, `BBB(+/-)`, `BB(+/-)`, `B(+/-)` (notches canonicalized)
- `sector`: non-empty string (`<= 128` chars; ASCII control characters and leading `=`, `+`, `@` rejected)
- `days_since_last_trade`: float (`>= 0`)
- `issue_size_mm`: float (`> 0`)
- `bid_ask_proxy`: bps, float (`>= 0`)
- `benchmark_yield`: decimal (`-0.10 <= benchmark_yield <= 1.50`; `benchmark_yield + spread` in `[-0.10, 2.00]` and `1 + annual_yield / freq > 0.5`)
- `coupon_type`: must be `"fixed"`
- `is_callable`: must be `"false"`
- `is_distressed`: must be `"false"`

## Error Codes

- `ERR_EVAL_CSV_SCHEMA` (exit `2`): Invalid CLI flags, missing/empty/malformed CSV, `NaN`/`Inf`, or out-of-domain bond terms.
- `ERR_UNSUPPORTED_INSTRUMENT` (exit `3`): Fail-closed rejection of non-fixed, callable, or distressed bonds.
- `ERR_CALIBRATION_BUCKET` (exit `4`): Raised when `--require-bucket-calibration` is enabled and any bucket falls back globally.
- `ERR_RUNTIME` (exit `1`): Bundle validation, I/O, or unexpected runtime failure (add `--debug` for traceback).
