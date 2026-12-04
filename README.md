# Illiquid Fixed-Income Valuation & Uncertainty Calibration (Yubi Challenge — Problem #2)

> **Build Status:** Hour-2 Pricer complete (`cli.py`, `contracts.py`, `pricer.py` O(1)-memory closed-form regular-period `30/360` DCF pricer, pinned `requirements.txt`, `Dockerfile`, frozen macro anchors). The data/ML/conformal modules (`data.py`, `model.py`, `conformal.py`) are scheduled for Hours 3–6; `evaluate` currently fails closed until those modules land.

A deterministic, reproducible inference engine that prices **non-callable fixed-rate bullet corporate bonds** (regular equal-period `30/360` schedule inferred from `maturity_years`, supporting coupon frequencies `1, 2, 4, 12`) and outputs **regime-calibrated confidence intervals** (`price_lower <= price_estimate <= price_upper`) via spread-space Quantile GBDT + Mondrian Conformalized Quantile Regression (CQR).

## Planned Architecture

1. **`data/anchors/` & `data.py` *(Hour 3)*:** Frozen macro anchors (December 2026 FRED ICE BofA corporate OAS by rating + US Treasury par yield curve), empirical-anchored stress generator, and strict `--eval-csv` schema validator.
2. **`model.py` *(Hour 4)*:** `HistGradientBoostingRegressor(loss="quantile")` predicting `(0.05, 0.50, 0.95)` credit+illiquidity spreads (bps) with isotonic quantile sorting.
3. **`conformal.py` *(Hour 4)*:** Mondrian CQR stratified by `(IG/HY x Liquid/Illiquid)` with `min_bucket_size=100` and explicit `global_fallback` provenance.
4. **`pricer.py` *(Hour 2)*:** Vectorized deterministic `30/360` DCF bond pricer mapping calibrated spread intervals to clean/dirty price intervals and modified duration.
5. **`cli.py` *(Hour 1 scaffold; wired Hour 6)*:** Machine-safe CLI (`run`, `evaluate`, `self-check`) emitting JSON on `stdout` and structured diagnostics on `stderr`.

## Quickstart (Docker — Recommended)

- **Cold build budget:** ~60–120s (downloads base image & hash-pinned wheels)
- **Warm run budget:** < 30s (`< 3 min` challenge mandate)

```bash
# 1. Build reproducible container
docker build -t yubi-p2 .

# 2. Pre-create writable output dir and run default command into ./out
mkdir -p out
docker run --rm -v "${PWD}/out:/out" yubi-p2 run --output-dir /out

# 3. Run automated invariant & contract tests
docker run --rm yubi-p2 self-check

# 4. Evaluate an unseen bond CSV (available after Hours 2-4)
docker run --rm -v "${PWD}/data:/data" -v "${PWD}/out:/out" yubi-p2 evaluate --eval-csv /data/eval.csv --model-dir /out --output-dir /out
```

*(Note on Linux hosts: if `./out` is owned by a different UID than container `appuser`, add `--user "$(id -u):$(id -g)"` to `docker run`.)*

## Quickstart (Local Python via `uv`)

```bash
uv sync --locked
uv run yubi-val run --output-dir ./out
uv run yubi-val self-check
```

## `--eval-csv` Schema Contract (`schema_version=1.0.0`)

Required exact 12-column schema (streaming UTF-8 / UTF-8-BOM parser, NUL-byte safe, unexpected extra columns rejected fail-closed; assumes semiannual `frequency=2` and `face_value=100.0`):
- `bond_id` (unique non-empty string `<= 128` chars)
- `coupon_rate` (decimal, e.g. `0.055` for 5.5%, `0 <= coupon_rate <= 1.0`)
- `maturity_years` (float `0 < maturity_years <= 100.0`)
- `rating` (`AAA`, `AA(+/-)`, `A(+/-)`, `BBB(+/-)`, `BB(+/-)`, `B(+/-)` — notches canonicalized to base tier)
- `sector` (non-empty string `<= 128` chars)
- `days_since_last_trade` (float `>= 0`)
- `issue_size_mm` (float `> 0`)
- `bid_ask_proxy` (bps, float `>= 0`)
- `benchmark_yield` (decimal, `-0.10 <= benchmark_yield <= 1.50`; combined yield satisfies `[-0.10, 2.00]` and `1 + annual_yield/freq > 0.5`)
- `coupon_type` (must be `"fixed"`; non-fixed fails closed)
- `is_callable` (must be `"false"`; `"true"` fails closed)
- `is_distressed` (must be `"false"`; `"true"` fails closed)

## Error Codes

- `ERR_EVAL_CSV_SCHEMA` (exit `2`): Invalid CLI flags, missing/empty CSV, schema mismatch, `NaN`/`Inf`, or out-of-domain bond terms.
- `ERR_UNSUPPORTED_INSTRUMENT` (exit `3`): Fail-closed rejection of callable, floating-rate, or distressed instruments.
- `ERR_CALIBRATION_BUCKET` (exit `4`): Raised when `--require-bucket-calibration` is set and a bucket has `< min_bucket_size` calibration samples.
- `ERR_RUNTIME` (exit `1`): Unexpected runtime or I/O failure (re-run with `--debug` for full traceback).
