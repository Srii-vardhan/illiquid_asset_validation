"""End-to-end training, Mondrian CQR ablation benchmark, and evaluation pipelines."""

from __future__ import annotations

import csv
import json
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from yubi_valuation import __version__
from yubi_valuation.conformal import (
    GlobalCQRCalibrator,
    ModelBundle,
    MondrianCQRCalibrator,
    load_bundle,
    save_bundle,
)
from yubi_valuation.contracts import (
    BondTerms,
    CalibratedSpreadInterval,
    FeatureFrame,
    SchemaValidationError,
    SpreadPrediction,
    ValuationError,
    sanitize_csv_cell,
)
from yubi_valuation.data import (
    extract_features,
    generate_benchmark_dataset,
    load_eval_csv,
    load_macro_anchors,
)
from yubi_valuation.model import (
    MAX_PREDICTED_SPREAD_BPS,
    MIN_PREDICTED_SPREAD_BPS,
    MatrixPricingBaseline,
    QuantileSpreadModel,
)
from yubi_valuation.pricer import BPS_PER_UNIT, price_bullet_bonds_batch, price_spread_intervals
from yubi_valuation.report import generate_run_artifacts

PREDICTION_CSV_FIELDS: tuple[str, ...] = (
    "bond_id",
    "rating",
    "sector",
    "bucket",
    "calibration_scope",
    "n_calib",
    "spread_lower_bps",
    "spread_estimate_bps",
    "spread_upper_bps",
    "price_lower",
    "price_estimate",
    "price_upper",
    "dirty_price_estimate",
    "accrued_interest",
    "modified_duration",
    "alpha",
)


def _check_not_symlink(path: Path) -> None:
    """Refuse writing through a symlink target."""
    if path.is_symlink():
        raise ValuationError(
            what=f"Refusing to write artifact through symlink: {path}",
            fix=f"Remove symlink at {path} and retry.",
            context={"path": str(path)},
        )


def validate_output_dir_candidate(output_dir: str | Path) -> Path:
    """Validate --output-dir path syntax and non-file target without creating directories."""
    raw = str(output_dir)
    if not raw or not raw.strip():
        raise SchemaValidationError(
            what="--output-dir cannot be empty.",
            fix="Provide a writable directory path via --output-dir (e.g., --output-dir ./out).",
        )
    if "\x00" in raw:
        raise SchemaValidationError(
            what="NUL byte detected in --output-dir path.",
            fix="Provide a clean directory path without NUL bytes via --output-dir.",
        )
    out_path = Path(output_dir).resolve()
    if out_path.exists() and not out_path.is_dir():
        raise SchemaValidationError(
            what=f"--output-dir points to an existing non-directory file: {out_path}",
            fix="Pass a directory path for --output-dir instead of a file path.",
            context={"output_dir": str(out_path)},
        )
    return out_path


def ensure_writable_output_dir(output_dir: str | Path) -> Path:
    """Validate and prepare writable output directory."""
    out_path = validate_output_dir_candidate(output_dir)
    try:
        out_path.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            dir=out_path,
            prefix=".probe_",
            delete=True,
            encoding="utf-8",
        ) as handle:
            handle.write("ok")
    except PermissionError as exc:
        raise ValuationError(
            what=f"Output directory is not writable: {out_path}",
            fix="Pre-create a writable host directory or pass `--user $(id -u):$(id -g)` to `docker run`.",
            context={"output_dir": str(out_path)},
        ) from exc
    except OSError as exc:
        raise ValuationError(
            what=f"Cannot prepare output directory {out_path}: {exc}",
            fix="Check parent directory permissions and disk availability, then retry.",
            context={"output_dir": str(out_path)},
        ) from exc
    return out_path


def _atomic_write_bytes(path: Path, content: bytes) -> Path:
    """Write binary payload atomically via a same-directory temp file and os.replace."""
    _check_not_symlink(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.stem}_",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(content)
        try:
            os.chmod(tmp_path, 0o644)
        except OSError:
            pass
        os.replace(tmp_path, path)
        return path
    except OSError as exc:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise ValuationError(
            what=f"Failed to write artifact {path}: {exc}",
            fix="Verify directory permissions and free disk space, then retry.",
            context={"path": str(path)},
        ) from exc
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_text(path: Path, content: str) -> Path:
    """Write UTF-8 text atomically via a same-directory temp file and os.replace."""
    return _atomic_write_bytes(path, content.encode("utf-8"))


def _write_json_safe(path: Path, payload: dict[str, Any]) -> Path:
    """Write strictly valid RFC 8259 JSON atomically to a non-symlink file path."""
    return _atomic_write_text(path, json.dumps(payload, indent=2, allow_nan=False) + "\n")


def _format_positive_metric(val: float) -> float:
    """Round standard values to 6 decimals while keeping tiny positive prices > 0."""
    if val > 0.0 and val < 1e-6:
        return float(val)
    return round(float(val), 6)


def _write_predictions_csv_safe(path: Path, rows: Sequence[dict[str, Any]]) -> Path:
    """Write sanitized prediction rows atomically to CSV without following symlinks."""
    _check_not_symlink(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    str_cols = {"bond_id", "rating", "sector", "bucket", "calibration_scope"}
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            dir=path.parent,
            prefix=f".{path.stem}_",
            suffix=".tmp",
            delete=False,
            encoding="utf-8",
            newline="",
        ) as handle:
            tmp_path = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=list(PREDICTION_CSV_FIELDS))
            writer.writeheader()
            for row in rows:
                safe_row: dict[str, Any] = {}
                for col in PREDICTION_CSV_FIELDS:
                    val = row[col]
                    if col in str_cols:
                        safe_row[col] = sanitize_csv_cell(str(val))
                    elif col == "alpha":
                        safe_row[col] = float(val)
                    elif isinstance(val, float):
                        safe_row[col] = _format_positive_metric(val)
                    else:
                        safe_row[col] = val
                writer.writerow(safe_row)
        try:
            os.chmod(tmp_path, 0o644)
        except OSError:
            pass
        os.replace(tmp_path, path)
        return path
    except OSError as exc:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise ValuationError(
            what=f"Failed to write predictions CSV {path}: {exc}",
            fix="Verify directory permissions and free disk space, then retry.",
            context={"path": str(path)},
        ) from exc
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _subset_split(
    bonds: Sequence[BondTerms],
    true_spread_bps: np.ndarray,
    true_clean_price: np.ndarray,
    splits: np.ndarray,
    split_name: str,
) -> tuple[list[BondTerms], FeatureFrame, np.ndarray, np.ndarray]:
    mask = splits == split_name
    indices = np.flatnonzero(mask)
    if indices.size == 0:
        raise ValuationError(
            what=f"Dataset split '{split_name}' is empty.",
            fix="Ensure n_total is large enough to populate all benchmark splits.",
            context={"split": split_name},
        )
    sub_bonds = [bonds[int(i)] for i in indices]
    sub_features = extract_features(sub_bonds)
    return sub_bonds, sub_features, true_spread_bps[indices], true_clean_price[indices]


def _uncalibrated_intervals(
    preds: Sequence[SpreadPrediction],
    buckets: Sequence[str],
) -> list[CalibratedSpreadInterval]:
    """Convert raw quantile predictions into CalibratedSpreadInterval with zero conformal padding."""
    if len(preds) != len(buckets):
        raise SchemaValidationError(
            what=f"Length mismatch: {len(preds)} predictions vs {len(buckets)} buckets.",
            fix="Pass aligned prediction and bucket sequences.",
        )
    intervals: list[CalibratedSpreadInterval] = []
    for pred, bucket in zip(preds, buckets, strict=True):
        low = float(min(max(pred.q_lower_bps, MIN_PREDICTED_SPREAD_BPS), MAX_PREDICTED_SPREAD_BPS))
        high = float(min(max(pred.q_upper_bps, MIN_PREDICTED_SPREAD_BPS), MAX_PREDICTED_SPREAD_BPS))
        if low > high:
            low, high = high, low
        est = float(min(max(pred.q_point_bps, low), high))
        intervals.append(
            CalibratedSpreadInterval(
                spread_lower_bps=low,
                spread_estimate_bps=est,
                spread_upper_bps=high,
                bucket=bucket,
                calibration_scope="uncalibrated_quantile",
                n_calib=0,
            )
        )
    return intervals


def _price_from_spreads(bonds: Sequence[BondTerms], spread_bps: np.ndarray) -> np.ndarray:
    c_rate = np.array([b.coupon_rate for b in bonds], dtype=np.float64)
    mat = np.array([b.maturity_years for b in bonds], dtype=np.float64)
    bench = np.array([b.benchmark_yield for b in bonds], dtype=np.float64)
    freq = np.array([b.frequency for b in bonds], dtype=np.int64)
    face = np.array([b.face_value for b in bonds], dtype=np.float64)
    annual_yield = bench + spread_bps / BPS_PER_UNIT
    return price_bullet_bonds_batch(c_rate, mat, annual_yield, freq, face).clean_price


def _summarize_interval_method(
    bonds: Sequence[BondTerms],
    spread_intervals: Sequence[CalibratedSpreadInterval],
    true_spread_bps: np.ndarray,
    true_clean_price: np.ndarray,
    alpha: float,
) -> dict[str, Any]:
    price_intervals = price_spread_intervals(bonds, spread_intervals, alpha=alpha)
    n = len(price_intervals)
    target_cov = 1.0 - alpha

    p_low = np.array([p.price_lower for p in price_intervals], dtype=np.float64)
    p_est = np.array([p.price_estimate for p in price_intervals], dtype=np.float64)
    p_high = np.array([p.price_upper for p in price_intervals], dtype=np.float64)
    s_low = np.array([s.spread_lower_bps for s in spread_intervals], dtype=np.float64)
    s_high = np.array([s.spread_upper_bps for s in spread_intervals], dtype=np.float64)

    covered_price = (p_low <= true_clean_price + 1e-9) & (true_clean_price <= p_high + 1e-9)
    covered_spread = (s_low <= true_spread_bps + 1e-9) & (true_spread_bps <= s_high + 1e-9)
    width_price = p_high - p_low
    width_spread = s_high - s_low

    buckets = np.array([p.bucket for p in price_intervals], dtype=object)
    by_bucket: dict[str, dict[str, Any]] = {}
    worst_undercov = 0.0
    for b_name in sorted(set(buckets)):
        mask = buckets == b_name
        b_cov = float(np.mean(covered_price[mask]))
        b_gap = b_cov - target_cov
        worst_undercov = max(worst_undercov, max(0.0, -b_gap))
        idx0 = int(np.argmax(mask))
        by_bucket[b_name] = {
            "n_eval": int(np.sum(mask)),
            "n_calib": int(spread_intervals[idx0].n_calib),
            "calibration_scope": price_intervals[idx0].calibration_scope,
            "target_coverage": round(target_cov, 6),
            "achieved_coverage": round(b_cov, 6),
            "spread_coverage": round(float(np.mean(covered_spread[mask])), 6),
            "coverage_gap": round(b_gap, 6),
            "avg_width_price": round(float(np.mean(width_price[mask])), 6),
            "avg_width_spread_bps": round(float(np.mean(width_spread[mask])), 6),
        }

    overall_cov = float(np.mean(covered_price))
    return {
        "n_eval": n,
        "target_coverage": round(target_cov, 6),
        "achieved_coverage": round(overall_cov, 6),
        "spread_coverage": round(float(np.mean(covered_spread)), 6),
        "coverage_gap": round(overall_cov - target_cov, 6),
        "worst_bucket_undercoverage": round(worst_undercov, 6),
        "avg_width_price": round(float(np.mean(width_price)), 6),
        "avg_width_spread_bps": round(float(np.mean(width_spread)), 6),
        "point_price_mae": round(float(np.mean(np.abs(p_est - true_clean_price))), 6),
        "by_bucket": by_bucket,
    }


def _evaluate_split(
    bonds: Sequence[BondTerms],
    features: FeatureFrame,
    true_spread_bps: np.ndarray,
    true_clean_price: np.ndarray,
    matrix_baseline: MatrixPricingBaseline,
    quantile_model: QuantileSpreadModel,
    global_calibrator: GlobalCQRCalibrator,
    mondrian_calibrator: MondrianCQRCalibrator,
    alpha: float,
    require_bucket_calibration: bool,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    matrix_spreads = matrix_baseline.predict(bonds)
    matrix_prices = _price_from_spreads(bonds, matrix_spreads)
    matrix_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    preds = quantile_model.predict(features)
    gbdt_point_spreads = np.array([p.q_point_bps for p in preds], dtype=np.float64)
    gbdt_point_prices = _price_from_spreads(bonds, gbdt_point_spreads)
    gbdt_ms = (time.perf_counter() - t1) * 1000.0

    uncal_intervals = _uncalibrated_intervals(preds, features.mondrian_buckets)
    global_intervals = global_calibrator.calibrate(preds, features.mondrian_buckets)
    mondrian_intervals = mondrian_calibrator.calibrate(
        preds,
        features.mondrian_buckets,
        require_bucket_calibration=require_bucket_calibration,
    )

    return {
        "n_bonds": len(bonds),
        "point_accuracy": {
            "matrix_pricing": {
                "spread_mae_bps": round(float(np.mean(np.abs(matrix_spreads - true_spread_bps))), 6),
                "price_mae": round(float(np.mean(np.abs(matrix_prices - true_clean_price))), 6),
                "latency_ms": round(matrix_ms, 3),
            },
            "quantile_gbdt_median": {
                "spread_mae_bps": round(float(np.mean(np.abs(gbdt_point_spreads - true_spread_bps))), 6),
                "price_mae": round(float(np.mean(np.abs(gbdt_point_prices - true_clean_price))), 6),
                "latency_ms": round(gbdt_ms, 3),
            },
        },
        "intervals": {
            "uncalibrated_quantile": _summarize_interval_method(
                bonds, uncal_intervals, true_spread_bps, true_clean_price, alpha
            ),
            "global_cqr": _summarize_interval_method(
                bonds, global_intervals, true_spread_bps, true_clean_price, alpha
            ),
            "mondrian_cqr": _summarize_interval_method(
                bonds, mondrian_intervals, true_spread_bps, true_clean_price, alpha
            ),
        },
    }


def run_benchmark_pipeline(
    project_root: Path,
    output_dir: Path,
    alpha: float = 0.10,
    min_bucket_size: int = 100,
    seed: int = 42,
    require_bucket_calibration: bool = False,
    n_total: int = 4000,
) -> dict[str, Any]:
    """Run full train -> calib -> 3-way ablation benchmark pipeline and persist ModelBundle."""
    t_start = time.perf_counter()
    validate_output_dir_candidate(output_dir)
    anchors = load_macro_anchors(project_root)
    dataset = generate_benchmark_dataset(anchors=anchors, seed=seed, n_total=n_total)

    train_bonds, train_feat, train_sp, _ = _subset_split(
        dataset.bonds, dataset.true_spread_bps, dataset.true_clean_price, dataset.splits, "train"
    )
    _, calib_feat, calib_sp, _ = _subset_split(
        dataset.bonds, dataset.true_spread_bps, dataset.true_clean_price, dataset.splits, "calib"
    )
    in_bonds, in_feat, in_sp, in_px = _subset_split(
        dataset.bonds, dataset.true_spread_bps, dataset.true_clean_price, dataset.splits, "holdout_in_regime"
    )
    sh_bonds, sh_feat, sh_sp, sh_px = _subset_split(
        dataset.bonds, dataset.true_spread_bps, dataset.true_clean_price, dataset.splits, "holdout_shifted"
    )

    t_fit = time.perf_counter()
    matrix_baseline = MatrixPricingBaseline().fit(train_bonds, train_sp)
    quantile_model = QuantileSpreadModel(alpha=alpha, seed=seed).fit(train_feat, train_sp)
    fit_ms = (time.perf_counter() - t_fit) * 1000.0

    t_cal = time.perf_counter()
    calib_preds = quantile_model.predict(calib_feat)
    global_calibrator = GlobalCQRCalibrator(alpha=alpha).fit(calib_preds, calib_sp)
    mondrian_calibrator = MondrianCQRCalibrator(alpha=alpha, min_bucket_size=min_bucket_size).fit(
        calib_preds,
        calib_sp,
        calib_feat.mondrian_buckets,
        require_bucket_calibration=require_bucket_calibration,
    )
    calib_ms = (time.perf_counter() - t_cal) * 1000.0

    in_regime_eval = _evaluate_split(
        in_bonds,
        in_feat,
        in_sp,
        in_px,
        matrix_baseline,
        quantile_model,
        global_calibrator,
        mondrian_calibrator,
        alpha,
        require_bucket_calibration,
    )
    shifted_eval = _evaluate_split(
        sh_bonds,
        sh_feat,
        sh_sp,
        sh_px,
        matrix_baseline,
        quantile_model,
        global_calibrator,
        mondrian_calibrator,
        alpha,
        require_bucket_calibration,
    )

    # Benchmark O(1)-memory vectorized DCF pricing throughput on the full dataset
    t_dcf = time.perf_counter()
    _price_from_spreads(dataset.bonds, dataset.true_spread_bps)
    dcf_batch_ms = (time.perf_counter() - t_dcf) * 1000.0

    bundle = ModelBundle(
        quantile_model=quantile_model,
        mondrian_calibrator=mondrian_calibrator,
        global_calibrator=global_calibrator,
        matrix_baseline=matrix_baseline,
        version=__version__,
        schema_version=anchors.schema_version,
        anchor_version=anchors.snapshot_date,
        seed=int(seed),
        alpha=float(alpha),
        min_bucket_size=int(min_bucket_size),
    )

    resolved_out = ensure_writable_output_dir(output_dir)
    bundle_target = resolved_out / "model_bundle.joblib"
    summary_target = resolved_out / "run_summary.json"
    _check_not_symlink(bundle_target)
    _check_not_symlink(summary_target)
    for rel_name in ("calibration_coverage.png", "interval_widths.png", "benchmark_report.md"):
        _check_not_symlink(resolved_out / rel_name)
    bundle_path = save_bundle(bundle, bundle_target)

    calib_bucket_summary = {
        name: {
            "n_calib": st.n_calib,
            "q_hat_bps": round(st.q_hat_bps, 6),
            "calibration_scope": st.calibration_scope,
        }
        for name, st in sorted(mondrian_calibrator.bucket_stats.items())
    }

    summary: dict[str, Any] = {
        "status": "ok",
        "command": "run",
        "version": __version__,
        "schema_version": anchors.schema_version,
        "anchor_version": anchors.snapshot_date,
        "alpha": float(alpha),
        "target_coverage": round(1.0 - float(alpha), 6),
        "min_bucket_size": int(min_bucket_size),
        "require_bucket_calibration": bool(require_bucket_calibration),
        "seed": int(seed),
        "output_dir": str(resolved_out),
        "bundle_path": str(bundle_path),
        "split_sizes": {
            "train": len(train_bonds),
            "calib": len(calib_feat.rows),
            "holdout_in_regime": len(in_bonds),
            "holdout_shifted": len(sh_bonds),
        },
        "global_q_hat_bps": round(global_calibrator.q_hat_bps, 6),
        "calibration_buckets": calib_bucket_summary,
        "latency_ms": {
            "fit": round(fit_ms, 3),
            "calibrate": round(calib_ms, 3),
            "dcf_batch_all": round(dcf_batch_ms, 3),
            "report": 0.0,
            "total_pipeline": 0.0,
        },
        "ablation": {
            "holdout_in_regime": in_regime_eval,
            "holdout_shifted": shifted_eval,
        },
    }
    report_artifacts = generate_run_artifacts(
        summary=summary,
        output_dir=resolved_out,
        check_symlink_fn=_check_not_symlink,
        write_bytes_fn=_atomic_write_bytes,
        write_text_fn=_atomic_write_text,
        t_start=t_start,
    )
    summary["artifacts"] = report_artifacts
    _write_json_safe(summary_target, summary)
    return summary


def run_evaluation_pipeline(
    eval_csv: Path,
    model_dir: Path,
    output_dir: Path,
    alpha: float,
    min_bucket_size: int,
    require_bucket_calibration: bool = False,
) -> dict[str, Any]:
    """Load persisted ModelBundle and score an external evaluation CSV end-to-end."""
    t_start = time.perf_counter()
    if not str(model_dir).strip():
        raise SchemaValidationError(
            what="--model-dir cannot be empty.",
            fix="Provide a directory containing model_bundle.joblib (e.g., --model-dir ./out).",
        )
    out_candidate = validate_output_dir_candidate(output_dir)

    bonds = load_eval_csv(eval_csv)
    bundle_path = model_dir.resolve() / "model_bundle.joblib"
    bundle = load_bundle(bundle_path)

    if not math.isclose(float(alpha), bundle.alpha, rel_tol=0.0, abs_tol=1e-9) or int(min_bucket_size) != int(bundle.min_bucket_size):
        raise SchemaValidationError(
            what=(
                f"Evaluation flags (--alpha={alpha}, --min-bucket-size={min_bucket_size}) "
                f"do not match loaded bundle (--alpha={bundle.alpha}, --min-bucket-size={bundle.min_bucket_size})."
            ),
            fix=(
                f"Pass --alpha {bundle.alpha} --min-bucket-size {bundle.min_bucket_size} to `evaluate`, "
                "or re-run `yubi-val run` with the desired calibration parameters."
            ),
            context={
                "requested_alpha": alpha,
                "bundle_alpha": bundle.alpha,
                "requested_min_bucket_size": min_bucket_size,
                "bundle_min_bucket_size": bundle.min_bucket_size,
            },
        )

    features = extract_features(bonds)
    preds = bundle.quantile_model.predict(features)
    spread_intervals = bundle.mondrian_calibrator.calibrate(
        preds,
        features.mondrian_buckets,
        require_bucket_calibration=require_bucket_calibration,
    )
    price_intervals = price_spread_intervals(bonds, spread_intervals, alpha=bundle.alpha)

    records: list[dict[str, Any]] = []
    bucket_counts: dict[str, int] = {}
    scope_counts: dict[str, int] = {}
    for bond, sp, px in zip(bonds, spread_intervals, price_intervals, strict=True):
        bucket_counts[px.bucket] = bucket_counts.get(px.bucket, 0) + 1
        scope_counts[px.calibration_scope] = scope_counts.get(px.calibration_scope, 0) + 1
        records.append(
            {
                "bond_id": px.bond_id,
                "rating": bond.rating,
                "sector": bond.sector,
                "bucket": px.bucket,
                "calibration_scope": px.calibration_scope,
                "n_calib": sp.n_calib,
                "spread_lower_bps": round(sp.spread_lower_bps, 6),
                "spread_estimate_bps": round(sp.spread_estimate_bps, 6),
                "spread_upper_bps": round(sp.spread_upper_bps, 6),
                "price_lower": _format_positive_metric(px.price_lower),
                "price_estimate": _format_positive_metric(px.price_estimate),
                "price_upper": _format_positive_metric(px.price_upper),
                "dirty_price_estimate": round(px.dirty_price_estimate, 6),
                "accrued_interest": round(px.accrued_interest, 6),
                "modified_duration": round(px.modified_duration, 6),
                "alpha": px.alpha,
            }
        )

    resolved_out = ensure_writable_output_dir(output_dir)
    csv_target = resolved_out / "predictions.csv"
    json_target = resolved_out / "predictions.json"
    _check_not_symlink(csv_target)
    _check_not_symlink(json_target)

    pred_csv_path = _write_predictions_csv_safe(csv_target, records)
    eval_ms = (time.perf_counter() - t_start) * 1000.0
    summary: dict[str, Any] = {
        "status": "ok",
        "command": "evaluate",
        "version": __version__,
        "schema_version": bundle.schema_version,
        "anchor_version": bundle.anchor_version,
        "alpha": bundle.alpha,
        "min_bucket_size": bundle.min_bucket_size,
        "require_bucket_calibration": bool(require_bucket_calibration),
        "eval_csv": str(eval_csv),
        "model_bundle": str(bundle_path),
        "output_dir": str(resolved_out),
        "predictions_csv": str(pred_csv_path),
        "predictions_json": str(json_target),
        "n_bonds": len(records),
        "bucket_counts": dict(sorted(bucket_counts.items())),
        "calibration_scope_counts": dict(sorted(scope_counts.items())),
        "latency_ms": round(eval_ms, 3),
    }
    _write_json_safe(
        json_target,
        {
            **summary,
            "predictions": records,
        },
    )
    return summary
