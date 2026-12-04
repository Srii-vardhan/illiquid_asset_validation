"""Mondrian Conformalized Quantile Regression (CQR) calibrator and restricted bundle persistence."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
from joblib.numpy_pickle import NumpyUnpickler

from yubi_valuation import __anchor_version__, __schema_version__, __version__
from yubi_valuation.contracts import (
    CalibratedSpreadInterval,
    CalibrationBucketError,
    SchemaValidationError,
    SpreadPrediction,
    ValuationError,
    is_integral_number,
    is_real_number,
)
from yubi_valuation.model import MAX_PREDICTED_SPREAD_BPS, MIN_PREDICTED_SPREAD_BPS, MatrixPricingBaseline, QuantileSpreadModel

MAX_BUNDLE_BYTES = 64 * 1024 * 1024  # 64 MB cap

ALLOWED_BUNDLE_GLOBALS: frozenset[tuple[str, str]] = frozenset(
    {
        ("_loss", "CyPinballLoss"),
        ("joblib.numpy_pickle", "NumpyArrayWrapper"),
        ("numpy", "dtype"),
        ("numpy", "ndarray"),
        ("numpy._core.multiarray", "scalar"),
        ("numpy.random._pcg64", "PCG64"),
        ("numpy.random._pickle", "__bit_generator_ctor"),
        ("numpy.random._pickle", "__generator_ctor"),
        ("numpy.random.bit_generator", "SeedSequence"),
        ("numpy.random.bit_generator", "__pyx_unpickle_SeedSequence"),
        ("sklearn._loss.link", "IdentityLink"),
        ("sklearn._loss.link", "Interval"),
        ("sklearn._loss.loss", "PinballLoss"),
        ("sklearn.ensemble._hist_gradient_boosting.binning", "_BinMapper"),
        ("sklearn.ensemble._hist_gradient_boosting.gradient_boosting", "HistGradientBoostingRegressor"),
        ("sklearn.ensemble._hist_gradient_boosting.predictor", "TreePredictor"),
        ("yubi_valuation.conformal", "BucketCalibrationStats"),
        ("yubi_valuation.conformal", "GlobalCQRCalibrator"),
        ("yubi_valuation.conformal", "ModelBundle"),
        ("yubi_valuation.conformal", "MondrianCQRCalibrator"),
        ("yubi_valuation.model", "MatrixPricingBaseline"),
        ("yubi_valuation.model", "QuantileSpreadModel"),
    }
)


class _RestrictedNumpyUnpickler(NumpyUnpickler):
    """Strict allowlist unpickler blocking arbitrary module/builtin execution."""

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in ALLOWED_BUNDLE_GLOBALS:
            raise ValuationError(
                what=f"Blocked disallowed pickle global ({module}.{name}) while loading model bundle.",
                fix="Regenerate model_bundle.joblib using `yubi-val run` and never load untrusted bundles.",
                context={"blocked_global": f"{module}.{name}"},
            )
        return super().find_class(module, name)


@dataclass(frozen=True)
class BucketCalibrationStats:
    """Calibration statistics reported per Mondrian bucket."""

    bucket: str
    n_calib: int
    q_hat_bps: float
    calibration_scope: str  # "mondrian_bucket" | "global_fallback"


def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Exact finite-sample conformal quantile selecting the k = ceil((n + 1)(1 - alpha)) order statistic."""
    n = int(scores.shape[0])
    if n < 1:
        raise CalibrationBucketError(
            what="Cannot compute conformal quantile on empty calibration bucket.",
            fix="Provide at least 1 calibration observation.",
        )
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        return float(np.max(scores))
    k = max(1, k)
    return float(np.partition(scores, k - 1)[k - 1])


def _compute_cqr_scores(preds: Sequence[SpreadPrediction], y_true_bps: np.ndarray) -> np.ndarray:
    """Romano et al. (2019) CQR nonconformity score: max(q_low - y, y - q_high)."""
    q_low = np.array([p.q_lower_bps for p in preds], dtype=np.float64)
    q_high = np.array([p.q_upper_bps for p in preds], dtype=np.float64)
    return np.maximum(q_low - y_true_bps, y_true_bps - q_high)


class GlobalCQRCalibrator:
    """Global Split-CQR baseline without regime stratification (for ablation)."""

    def __init__(self, alpha: float = 0.10) -> None:
        if not is_real_number(alpha) or not math.isfinite(float(alpha)) or not (0.01 <= float(alpha) <= 0.50):
            raise SchemaValidationError(what=f"Invalid alpha={alpha!r}.", fix="Provide finite alpha in [0.01, 0.50].")
        self.alpha = float(alpha)
        self.q_hat_bps: float = 0.0
        self.n_calib: int = 0
        self.is_fitted: bool = False

    def fit(self, preds: Sequence[SpreadPrediction], y_true_bps: np.ndarray) -> GlobalCQRCalibrator:
        y = np.asarray(y_true_bps, dtype=np.float64)
        if y.ndim != 1 or len(preds) == 0 or len(preds) != y.shape[0]:
            raise SchemaValidationError(
                what="GlobalCQRCalibrator.fit requires non-empty aligned predictions and 1D targets.",
                fix="Provide non-empty predictions and 1D targets.",
            )
        if not np.all(np.isfinite(y)):
            raise SchemaValidationError(
                what="Non-finite target values in GlobalCQRCalibrator.fit.",
                fix="Ensure calibration targets are finite.",
            )
        scores = _compute_cqr_scores(preds, y)
        self.n_calib = int(scores.shape[0])
        self.q_hat_bps = _conformal_quantile(scores, self.alpha)
        self.is_fitted = True
        return self

    def calibrate(self, preds: Sequence[SpreadPrediction], buckets: Sequence[str]) -> list[CalibratedSpreadInterval]:
        if not self.is_fitted:
            raise ValuationError(what="GlobalCQRCalibrator.calibrate called before fit.", fix="Fit before calibrating.")
        if len(preds) != len(buckets):
            raise SchemaValidationError(what="Length mismatch between preds and buckets.", fix="Pass aligned sequences.")
        return [
            _build_interval(p, self.q_hat_bps, bucket, "global_cqr", self.n_calib)
            for p, bucket in zip(preds, buckets)
        ]


class MondrianCQRCalibrator:
    """Regime-stratified Mondrian CQR with explicit global_fallback provenance."""

    def __init__(self, alpha: float = 0.10, min_bucket_size: int = 100) -> None:
        if not is_real_number(alpha) or not math.isfinite(float(alpha)) or not (0.01 <= float(alpha) <= 0.50):
            raise SchemaValidationError(what=f"Invalid alpha={alpha!r}.", fix="Provide finite alpha in [0.01, 0.50].")
        if not is_integral_number(min_bucket_size) or int(min_bucket_size) < 1:
            raise SchemaValidationError(
                what=f"Invalid min_bucket_size={min_bucket_size!r}.",
                fix="Provide integer min_bucket_size >= 1.",
            )
        self.alpha = float(alpha)
        self.min_bucket_size = int(min_bucket_size)
        self.global_q_hat_bps: float = 0.0
        self.global_n_calib: int = 0
        self.bucket_stats: dict[str, BucketCalibrationStats] = {}
        self.is_fitted: bool = False

    def fit(
        self,
        preds: Sequence[SpreadPrediction],
        y_true_bps: np.ndarray,
        buckets: Sequence[str],
        require_bucket_calibration: bool = False,
    ) -> MondrianCQRCalibrator:
        y = np.asarray(y_true_bps, dtype=np.float64)
        if y.ndim != 1 or len(preds) == 0 or not (len(preds) == len(buckets) == y.shape[0]):
            raise SchemaValidationError(
                what="MondrianCQRCalibrator.fit requires non-empty aligned predictions, 1D targets, and buckets.",
                fix="Pass equal-length non-empty 1D calibration arrays.",
            )
        if not np.all(np.isfinite(y)):
            raise SchemaValidationError(
                what="Non-finite target values in calibration set.",
                fix="Ensure calibration targets are finite.",
            )

        scores = _compute_cqr_scores(preds, y)
        self.global_n_calib = int(scores.shape[0])
        self.global_q_hat_bps = _conformal_quantile(scores, self.alpha)

        min_finite_sample_n = max(1, math.ceil(1.0 / self.alpha) - 1)
        effective_min = max(self.min_bucket_size, min_finite_sample_n)

        bucket_arr = np.asarray(buckets, dtype=object)
        self.bucket_stats = {}
        for bucket_name in sorted(set(buckets)):
            mask = bucket_arr == bucket_name
            b_scores = scores[mask]
            n_b = int(b_scores.shape[0])
            if n_b >= effective_min:
                q_b = _conformal_quantile(b_scores, self.alpha)
                scope = "mondrian_bucket"
            else:
                if require_bucket_calibration:
                    raise CalibrationBucketError(
                        what=f"Calibration bucket '{bucket_name}' has n={n_b} < required {effective_min}.",
                        fix="Increase calibration dataset size, lower --min-bucket-size, or omit --require-bucket-calibration.",
                        context={"bucket": bucket_name, "n_calib": n_b, "required": effective_min},
                    )
                q_b = self.global_q_hat_bps
                scope = "global_fallback"

            self.bucket_stats[bucket_name] = BucketCalibrationStats(
                bucket=bucket_name,
                n_calib=n_b,
                q_hat_bps=q_b,
                calibration_scope=scope,
            )

        self.is_fitted = True
        return self

    def calibrate(
        self,
        preds: Sequence[SpreadPrediction],
        buckets: Sequence[str],
        require_bucket_calibration: bool = False,
    ) -> list[CalibratedSpreadInterval]:
        if not self.is_fitted:
            raise ValuationError(
                what="MondrianCQRCalibrator.calibrate called before fit.",
                fix="Fit calibrator on calibration split before calling calibrate().",
            )
        if len(preds) != len(buckets):
            raise SchemaValidationError(
                what=f"Length mismatch: {len(preds)} predictions vs {len(buckets)} buckets.",
                fix="Provide aligned predictions and bucket labels.",
            )

        intervals: list[CalibratedSpreadInterval] = []
        for pred, bucket in zip(preds, buckets):
            stats = self.bucket_stats.get(bucket)
            if stats is None or stats.calibration_scope != "mondrian_bucket":
                if require_bucket_calibration:
                    n_b = stats.n_calib if stats else 0
                    raise CalibrationBucketError(
                        what=f"Bucket '{bucket}' lacks bucket-specific calibration (n_calib={n_b}).",
                        fix="Recalibrate with adequate bucket samples or omit --require-bucket-calibration.",
                        context={"bucket": bucket, "n_calib": n_b},
                    )
                q_hat = self.global_q_hat_bps
                scope = "global_fallback"
                # Report the sample size of the global quantile actually used
                n_calib = self.global_n_calib
            else:
                q_hat = stats.q_hat_bps
                scope = stats.calibration_scope
                n_calib = stats.n_calib

            intervals.append(_build_interval(pred, q_hat, bucket, scope, n_calib))
        return intervals


def _build_interval(
    pred: SpreadPrediction,
    q_hat_bps: float,
    bucket: str,
    calibration_scope: str,
    n_calib: int,
) -> CalibratedSpreadInterval:
    """Apply conformal margin, enforce non-empty ordering, and clamp point estimate inside bounds."""
    raw_low = pred.q_lower_bps - q_hat_bps
    raw_high = pred.q_upper_bps + q_hat_bps

    if raw_low > raw_high:
        mid = 0.5 * (raw_low + raw_high)
        raw_low, raw_high = mid, mid

    low = float(min(max(raw_low, MIN_PREDICTED_SPREAD_BPS), MAX_PREDICTED_SPREAD_BPS))
    high = float(min(max(raw_high, MIN_PREDICTED_SPREAD_BPS), MAX_PREDICTED_SPREAD_BPS))
    if low > high:
        low, high = high, low
    est = float(min(max(pred.q_point_bps, low), high))

    return CalibratedSpreadInterval(
        spread_lower_bps=low,
        spread_estimate_bps=est,
        spread_upper_bps=high,
        bucket=bucket,
        calibration_scope=calibration_scope,
        n_calib=n_calib,
    )


@dataclass(frozen=True)
class ModelBundle:
    """Persisted model + calibrators + baseline artifact with provenance metadata."""

    quantile_model: QuantileSpreadModel
    mondrian_calibrator: MondrianCQRCalibrator
    global_calibrator: GlobalCQRCalibrator
    matrix_baseline: MatrixPricingBaseline
    version: str
    schema_version: str
    anchor_version: str
    seed: int
    alpha: float
    min_bucket_size: int


def save_bundle(bundle: ModelBundle, path: Path) -> Path:
    if path.is_symlink():
        raise ValuationError(
            what=f"Refusing to write model bundle through symlink: {path}",
            fix="Provide a non-symlink output path for model_bundle.joblib.",
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    # Use compress=0 so load_bundle reads directly with bounded size + RestrictedNumpyUnpickler
    joblib.dump(bundle, path, compress=0)
    return path


def load_bundle(path: Path, max_bytes: int = MAX_BUNDLE_BYTES) -> ModelBundle:
    if path.is_symlink():
        raise ValuationError(
            what=f"Refusing to load model bundle from symlink: {path}",
            fix="Provide a regular file generated by `yubi-val run`.",
            context={"bundle_path": str(path)},
        )
    if not path.is_file():
        raise ValuationError(
            what=f"Model bundle not found at {path}.",
            fix="Run `yubi-val run --output-dir <dir>` first or pass `--model-dir <dir>` pointing to model_bundle.joblib.",
            context={"bundle_path": str(path)},
        )
    fsize = path.stat().st_size
    if fsize == 0 or fsize > max_bytes:
        raise ValuationError(
            what=f"Model bundle size ({fsize} bytes) out of bounds [1, {max_bytes}].",
            fix="Regenerate model_bundle.joblib using `yubi-val run`.",
            context={"bundle_path": str(path), "size_bytes": fsize},
        )
    try:
        with path.open("rb") as handle:
            loaded: Any = _RestrictedNumpyUnpickler(str(path), handle).load()
    except ValuationError:
        raise
    except Exception as exc:
        raise ValuationError(
            what=f"Failed to load model bundle at {path}: {exc}",
            fix="Regenerate the model bundle by running `yubi-val run`.",
            context={"bundle_path": str(path)},
        ) from exc

    if not isinstance(loaded, ModelBundle):
        raise ValuationError(
            what=f"Unexpected object type in {path}: expected ModelBundle, got {type(loaded).__name__}.",
            fix="Regenerate model_bundle.joblib with `yubi-val run`.",
        )
    if loaded.schema_version != __schema_version__ or loaded.anchor_version != __anchor_version__ or loaded.version != __version__:
        raise ValuationError(
            what="Model bundle version mismatch against current package/schema/anchor versions.",
            fix="Re-run `yubi-val run` to build a fresh compatible model_bundle.joblib.",
            context={
                "bundle_version": loaded.version,
                "expected_version": __version__,
                "bundle_schema": loaded.schema_version,
                "expected_schema": __schema_version__,
                "bundle_anchor": loaded.anchor_version,
                "expected_anchor": __anchor_version__,
            },
        )
    return loaded
