# Security Audit & Code Review v1 (`security_audit_v1`)

- **Target:** `e:\Projects\Yubi` (Yubi Engineering Campus Challenge — Problem #2: Illiquid Asset Valuation & Uncertainty Calibration)
- **Source Ref:** Branch `main` at commit `5205c4f` + uncommitted Hours 3–4 working tree (`src/yubi_valuation/{data,model,conformal}.py`, `tests/test_{data,model_conformal}.py`, edits to `contracts.py` and `README.md`)
- **Audit Scope:** Full read of `Dockerfile`, `pyproject.toml`, `requirements.txt`, `Makefile`, `README.md`, `.dockerignore`, `data/anchors/manifest.json`, `data/anchors/*.csv`, `src/yubi_valuation/{__init__,contracts,cli,pricer,data,model,conformal}.py`. Summary-mode review of `tests/*.py`.
- **Review Sources & Coverage:**
  - Parent checklist + Native in-host adversarial/security auditor (`research` subagent): **Completed (13 findings)**
  - Outside voice (Codex CLI): **Unavailable (`quota_exhausted` — ChatGPT Codex usage limit reached until Dec 31, 2026)**
  - Test suite baseline (`uv run yubi-val self-check`): **26 passed** (prior to audit; no files modified during audit)
- **Gate Edits:** None detected.

---

## Executive Summary

| Severity | Count | Findings |
|---|---|---|
| **Critical** | 1 | `F1` (Arbitrary code execution via `joblib.load()` on untrusted bundles) |
| **High** | 5 | `F4` (`load_eval_csv` memory/quoted-newline issues), `F5` (silently ignored extra CSV columns), `F9` (DCF Taylor $O(r^2)$ monotonicity reversal), `F10` (CQR 2D `(N, 1)` broadcasting & `NaN`), `F13` (Hour-1 `cli.py` stubs awaiting Hour-5 wiring) |
| **Medium** | 5 | `F2` (`/out` `chmod 1777` & `.write_probe`), `F3` (unpinned base image & `.dockerignore`), `F6` (shared `/tmp` cache & `YUBI_PROJECT_ROOT` fallback), `F7` (CSV formula/control-char handling), `F11` (conformal quantile off-by-one via `method="higher"`) |
| **Low** | 2 | `F8` (`run_summary.json` `allow_nan` & `SystemExit` bool/str exit code), `F12` (fallback `n_calib` reporting & NumPy scalar type checks) |

**Overall Verdict:** **1 Critical, 5 High** items require resolution (`AUTO-FIX` / `ASK` / Hour-5 wiring) before Hour-6 freeze and Docker submission.

---

## 1. Deserialization, Supply Chain & Container Security

### [F1] Critical (Blocks: yes) — Arbitrary Code Execution via `joblib.load()` on Untrusted Bundles (`ASK`)
- **Location:** `src/yubi_valuation/conformal.py:258-288`, `Dockerfile:14`, `README.md:32`
- **Trust Boundary & Scenario:** `--model-dir` -> `load_bundle(path)`. `joblib.load()` invokes pickle deserialization (`NumpyUnpickler`), executing attacker-controlled Python callables embedded in pickle opcodes *before* `isinstance(loaded, ModelBundle)` or version checks run. Combined with `README.md:32` pointing `--model-dir` and `--output-dir` at shared `/out` and `Dockerfile:14` creating `/out` with `chmod 1777`, any tampered `model_bundle.joblib` achieves code execution as `appuser`, with no bundle size limit against decompression bombs.
- **Smallest Effective Fix:** Enforce `MAX_BUNDLE_BYTES`, reject symlinks (`path.is_symlink()`), and replace `joblib.load(path)` with a restricted `NumpyUnpickler` allowlisting only the exact `yubi_valuation`, `sklearn.ensemble._hist_gradient_boosting`, `sklearn._loss`, and `numpy` predictor/array classes (or serialize parameters/trees via pickle-free JSON + `np.savez(..., allow_pickle=False)`).

### [F2] Medium (Blocks: no) — World-Writable `/out` (`chmod 1777`) & Fixed `.write_probe` (`AUTO-FIX`)
- **Location:** `Dockerfile:11-14`, `src/yubi_valuation/cli.py:134-136, 244`
- **Trust Boundary & Scenario:** Container `/out` directory. `chmod 1777 /out` makes `/out` writable by any container UID; `.write_probe` and `run_summary.json` follow symlinks via `.write_text()`.
- **Smallest Effective Fix:** Change `Dockerfile:14` to `chmod 0755 /out` (relying on `--user "$(id -u):$(id -g)"` already documented in `README.md:35`), use `tempfile.NamedTemporaryFile(dir=out_path, delete=True)` for write probing, and reject symlinks on output writes.

### [F3] Medium (Blocks: no) — Unpinned Base Image Digest & `.dockerignore` Data Bake-In Risk (`AUTO-FIX`)
- **Location:** `Dockerfile:1, 21`, `.dockerignore:1-12`
- **Trust Boundary & Scenario:** Docker build context / supply chain. `FROM python:3.11-slim` floats without a `@sha256:` digest, and `.dockerignore` does not exclude `data/*` (other than `data/anchors/`), `.env*`, or `*.csv`. If a user places `data/eval.csv` locally (per `README.md:32`) and runs `docker build`, `COPY data/ /app/data/` bakes that local CSV into the image layer.
- **Smallest Effective Fix:** Pin `FROM python:3.11-slim@sha256:<digest>` in `Dockerfile:1` and exclude `data/*`, `!data/anchors/`, `*.csv`, `!data/anchors/*.csv`, `.env*`, `*.pem`, `*.key` in `.dockerignore`.

---

## 2. Input Validation, CSV & CLI Trust Boundaries

### [F4] High (Blocks: yes) — `load_eval_csv` Memory Spike, `splitlines()` Quoted-Field Corruption & Unbounded Header Width (`AUTO-FIX`)
- **Location:** `src/yubi_valuation/data.py:447, 469-518`
- **Trust Boundary & Scenario:** `--eval-csv` -> `load_eval_csv`. Reading `csv_path.read_bytes()`, decoding a full `text` string, and calling `text.splitlines()` allocates ~3 full copies in RAM before `max_rows` is checked. Worse, `str.splitlines()` splits on Unicode line separators (`\x0b`, `\x0c`, `\u2028`, `\u2029`) and splits inside RFC 4180 quoted multiline fields. Additionally, `header` has no column-count cap, allowing millions of tiny columns in a 64 MB header line.
- **Smallest Effective Fix:** Stream directly with `csv_path.open("r", encoding="utf-8-sig", newline="")` passed into `csv.reader(handle)` (catching `csv.Error` for NUL bytes / malformed CSV as `SchemaValidationError`), and enforce `len(raw_header) <= 64`.

### [F5] High (Blocks: yes) — Extra Columns (`frequency`, `face_value`, `day_count`) Silently Ignored in `--eval-csv` (`ASK`)
- **Location:** `src/yubi_valuation/data.py:25-38, 517, 585-599`, `README.md:5, 47-59`
- **Trust Boundary & Scenario:** `--eval-csv` -> `load_eval_csv` -> `pricer.py`. `load_eval_csv` checks only `missing_cols` and hardcodes `frequency=2, face_value=100.0`. An evaluator passing `frequency=4`, `face_value=1000`, or `day_count=ACT/365` in `--eval-csv` gets silent mispricing instead of honored values or fail-closed rejection.
- **Smallest Effective Fix:** Reject unexpected columns (`set(header) - set(REQUIRED_EVAL_COLUMNS)` -> `SchemaValidationError`), or explicitly allowlist optional `frequency`/`face_value` columns while failing closed on all unknown columns.

### [F6] Medium (Blocks: no) — Predictable `/tmp/yubi_pytest_cache` & Silent `YUBI_PROJECT_ROOT` Fallback (`AUTO-FIX`)
- **Location:** `src/yubi_valuation/cli.py:35-46, 280-284`
- **Trust Boundary & Scenario:** Local environment -> `cli.py`. If `YUBI_PROJECT_ROOT` points to an invalid path, `_project_root()` silently falls back to `parents[2]` or `Path.cwd()`. `_cmd_self_check()` uses a predictable `/tmp/yubi_pytest_cache` path in shared `/tmp`.
- **Smallest Effective Fix:** Fail closed if `YUBI_PROJECT_ROOT` is set but invalid, and pass `["-p", "no:cacheprovider", str(tests_dir)]` in `_cmd_self_check()`.

### [F7] Medium (Blocks: no) — Unsanitized Spreadsheet Formula Prefixes & Terminal Control Chars (`ASK`)
- **Location:** `src/yubi_valuation/contracts.py:155-181`, `src/yubi_valuation/data.py:534-555`
- **Trust Boundary & Scenario:** `--eval-csv` -> `BondTerms` -> JSON/CSV outputs. `bond_id` and `sector` allow ASCII control characters (e.g., ANSI `\x1b`) and leading formula triggers (`=`, `+`, `-`, `@`, `\t`), and `BondTerms.__post_init__` checks `len(strip())` rather than raw string length.
- **Smallest Effective Fix:** Reject ASCII control characters (`ord(ch) < 32 or ord(ch) == 127`) and unstripped `len(...) > MAX_STRING_LEN` at ingest, and neutralize leading `=`, `+`, `-`, `@`, `\t`, `\r` with `'` in the Hour-5 CSV report writer.

### [F8] Low (Blocks: no) — `run_summary.json` Missing `allow_nan=False` & `SystemExit` Masking (`AUTO-FIX`)
- **Location:** `src/yubi_valuation/cli.py:244, 306-307`
- **Trust Boundary & Scenario:** CLI exit/JSON output. `run_summary.json` omits `allow_nan=False`, and `except SystemExit` converts string messages to exit `0` and treats `bool` as `int`.
- **Smallest Effective Fix:** Add `allow_nan=False` on line 244 and return `0` for `None`, exact `int` (not `bool`), and `1` otherwise.

---

## 3. Quantitative, Conformal & ML Correctness

### [F9] High (Blocks: yes) — Wrong $O(r^2)$ Coefficient in `s0_taylor` & Unscaled `|r| <= 1e-5` Cause Price-Yield Monotonicity Reversal (`AUTO-FIX`)
- **Location:** `src/yubi_valuation/pricer.py:238-257, 378-383`
- **Failure Scenario:** In $\sum_{k=0}^{N-1} (1+r)^{-k}$, the $r^2$ coefficient is $\frac{N(N-1)(N+1)}{6}$, not $\frac{N(N-1)(2N-1)}{6}$. Switching at unscaled `|r| <= 1e-5` causes `clean_price` on a long bond (`coupon=1.0, T=100, freq=12`) to jump **upward** by `+0.238` when yield increases across `r = -1e-5`, violating strict price-yield monotonicity and breaking `price_spread_intervals`.
- **Smallest Effective Fix:** Compute `u = np.log1p(r)` and `s0 = np.where(r == 0.0, n_periods, -np.expm1(-n_periods * np.where(r == 0.0, 1.0, u)) / one_minus_a)` (smooth across all `r != 0`), and gate `s1` Taylor expansion on `np.abs(n_periods * r) <= 1e-3`.

### [F10] High (Blocks: yes) — Silent 2D `(N, 1)` Broadcasting in CQR & Missing `NaN`/`alpha`-Type Checks in `GlobalCQRCalibrator` (`AUTO-FIX`)
- **Location:** `src/yubi_valuation/conformal.py:48-77, 115-128`, `src/yubi_valuation/model.py:44-56, 122-134`
- **Failure Scenario:** Passing a `(N, 1)` column vector `y` to `MondrianCQRCalibrator.fit()` or `GlobalCQRCalibrator.fit()` broadcasts `(N,) - (N, 1)` into an `(N, N)` matrix of cross-bond residuals without error. `GlobalCQRCalibrator.fit()` also skips `np.all(np.isfinite(y))` (letting `NaN` poison `q_hat_bps`), and `GlobalCQRCalibrator.__init__` raises raw `TypeError` on non-numeric `alpha`.
- **Smallest Effective Fix:** Reject `y.ndim != 1` with `SchemaValidationError` in all four `.fit()` methods, check `np.all(np.isfinite(y))` in `GlobalCQRCalibrator.fit()`, and match `MondrianCQRCalibrator.__init__` `alpha` validation.

### [F11] Medium (Blocks: no) — Conformal Quantile Off-By-One via `np.quantile(..., method="higher")` (`AUTO-FIX`)
- **Location:** `src/yubi_valuation/conformal.py:34-45, 74-75`
- **Failure Scenario:** `np.quantile(scores, ceil((n + 1)(1 - alpha)) / n, method="higher")` indexes `ceil(level * (n - 1))`, picking the `(k + 1)`-th order statistic instead of the exact finite-sample `k = ceil((n + 1)(1 - alpha))`-th order statistic (systematically over-widening intervals by 1 rank).
- **Smallest Effective Fix:** Compute `k = math.ceil((n + 1) * (1.0 - alpha))` and select `float(np.partition(scores, k - 1)[k - 1])` directly for `1 <= k <= n` (returning `np.max(scores)` when `k > n`).

### [F12] Low (Blocks: no) — Fallback `n_calib` Provenance, Unvalidated `EvaluationConfig` & NumPy Scalar Rejection (`AUTO-FIX`)
- **Location:** `src/yubi_valuation/conformal.py:192-194`, `src/yubi_valuation/model.py:101-120`, `src/yubi_valuation/contracts.py:64, 362-372`
- **Failure Scenario:** Underpopulated buckets falling back to `global_q_hat_bps` report `stats.n_calib` instead of `self.global_n_calib`. `EvaluationConfig` and `QuantileSpreadModel` hyperparameters (`max_iter`, `seed`, `learning_rate`) lack `__post_init__` bounds, and `isinstance(val, (int, float))` rejects `np.int64` / `np.float32` scalars.
- **Smallest Effective Fix:** Report `self.global_n_calib` when `scope == "global_fallback"`, add `__post_init__` checks, and accept `numbers.Real` / `numbers.Integral` (excluding `bool`, `np.bool_`).

---

## 4. Architecture Wiring & Contract Drift

### [F13] High (Blocks: yes) — Hour-1 `cli.py` Stubs Not Yet Wired to Hours 2–4 Pipeline (`SCHEDULED_HOUR_5`)
- **Location:** `src/yubi_valuation/cli.py:53-116, 225-268`, `README.md:2-3, 32`
- **Scenario:** `_cmd_run` and `_cmd_evaluate` still run Hour-1 stubs, `cli.py:_validate_anchors` duplicates `data.load_macro_anchors`, and `evaluate` does not yet reconcile `--alpha` / `--min-bucket-size` against `ModelBundle` metadata.
- **Smallest Effective Fix:** Wire `run` and `evaluate` to `data -> model -> conformal -> pricer` in Hour 5, replace `_validate_anchors` with `data.load_macro_anchors`, enforce `args.alpha == bundle.alpha` and `args.min_bucket_size == bundle.min_bucket_size` on `evaluate`, and update `README.md`.

---

## Summary of `tests/*.py` (Reviewed in Summary Mode)
- `tests/test_smoke.py` (8), `tests/test_pricer.py` (8), `tests/test_data.py` (5), `tests/test_model_conformal.py` (4) all pass (`26 passed`).
- **Priority Test Additions for Hour 5:** `|r| <= 1e-5` with `N=1200` monotonicity check (`F9`), `(N, 1)` broadcasting & `NaN` checks (`F10`), exact conformal rank `k = ceil((n+1)(1-alpha))` (`F11`), multiline quoted CSV + `> 64` columns + extra columns (`F4`/`F5`), restricted unpickler rejection of malicious pickle payloads (`F1`), `holdout_shifted` 3-way ablation, and wired `run`/`evaluate` CLI tests (`F13`).
