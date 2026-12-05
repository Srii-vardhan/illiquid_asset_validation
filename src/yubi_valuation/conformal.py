"""Mondrian Conformalized Quantile Regression (CQR) calibrator and restricted bundle persistence."""

from __future__ import annotations

import io
import math
import os
import pickle
import stat
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
from joblib.numpy_pickle import NDArrayWrapper, NumpyArrayWrapper, NumpyUnpickler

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
    """Strict allowlist unpickler blocking arbitrary globals, object-dtype RCE, and OOM shapes."""

    def __init__(self, filename: str, file_handle: Any, max_bytes: int = MAX_BUNDLE_BYTES) -> None:
        self._max_bytes = int(max_bytes)
        super().__init__(filename, file_handle)

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in ALLOWED_BUNDLE_GLOBALS:
            raise ValuationError(
                what=f"Blocked disallowed pickle global ({module}.{name}) while loading model bundle.",
                fix="Regenerate model_bundle.joblib using `yubi-val run` and never load untrusted bundles.",
                context={"blocked_global": f"{module}.{name}"},
            )
        return super().find_class(module, name)

    def load_build(self) -> None:
        if len(self.stack) >= 2:
            target = self.stack[-2]
            state = self.stack[-1]
            if isinstance(target, np.ndarray):
                raise ValuationError(
                    what="Blocked direct ndarray.__setstate__ while loading model bundle.",
                    fix="Regenerate model_bundle.joblib using `yubi-val run`.",
                )
            if type(target).__name__ == "SeedSequence":
                _validate_seed_sequence_state(state)
        super(NumpyUnpickler, self).load_build()
        if not self.stack:
            return
        top = self.stack[-1]
        if isinstance(top, NDArrayWrapper):
            raise ValuationError(
                what="Blocked legacy NDArrayWrapper while loading model bundle.",
                fix="Regenerate model_bundle.joblib using `yubi-val run`.",
            )
        if isinstance(top, NumpyArrayWrapper):
            if getattr(top, "subclass", None) is not np.ndarray:
                raise ValuationError(
                    what="Blocked non-ndarray subclass in NumpyArrayWrapper while loading model bundle.",
                    fix="Regenerate model_bundle.joblib using `yubi-val run`.",
                )
            dtype = getattr(top, "dtype", None)
            if not isinstance(dtype, np.dtype) or dtype.hasobject or dtype.kind == "O" or dtype.itemsize <= 0:
                raise ValuationError(
                    what="Disallowed object-dtype or invalid dtype in model bundle array.",
                    fix="Regenerate model_bundle.joblib using `yubi-val run`.",
                    context={"dtype": str(dtype)},
                )
            shape = getattr(top, "shape", None)
            if not isinstance(shape, tuple) or not all(is_integral_number(dim) and int(dim) >= 0 for dim in shape):
                raise ValuationError(
                    what="Invalid non-integer or negative array shape in model bundle.",
                    fix="Regenerate model_bundle.joblib using `yubi-val run`.",
                )
            total_bytes = math.prod(int(dim) for dim in shape) * int(dtype.itemsize)
            max_allowed = self._max_bytes
            if isinstance(self.file_handle, io.BytesIO):
                remaining = self.file_handle.getbuffer().nbytes - self.file_handle.tell()
                max_allowed = min(max_allowed, max(0, remaining))
            else:
                try:
                    remaining = os.fstat(self.file_handle.fileno()).st_size - self.file_handle.tell()
                    max_allowed = min(max_allowed, max(0, remaining))
                except (AttributeError, OSError):
                    pass
            if total_bytes > max_allowed:
                raise ValuationError(
                    what=f"Model bundle array payload size ({total_bytes} bytes) exceeds bounded limit ({max_allowed} bytes).",
                    fix="Regenerate model_bundle.joblib using `yubi-val run`.",
                    context={"array_bytes": total_bytes, "max_bytes": max_allowed},
                )
            wrapper = self.stack.pop()
            self.stack.append(wrapper.read(self))

    def load_reduce(self) -> None:
        if len(self.stack) >= 2:
            func = self.stack[-2]
            args = self.stack[-1]
            if func is np.ndarray:
                raise ValuationError(
                    what="Blocked direct ndarray REDUCE constructor while loading model bundle.",
                    fix="Regenerate model_bundle.joblib using `yubi-val run`.",
                )
            from numpy.random import PCG64, SeedSequence

            if func is SeedSequence or func is PCG64:
                raise ValuationError(
                    what=f"Blocked direct {func.__name__} REDUCE constructor while loading model bundle.",
                    fix="Regenerate model_bundle.joblib using `yubi-val run`.",
                )
            if (
                getattr(func, "__module__", None) == "numpy.random._pickle"
                and getattr(func, "__name__", None) in ("__generator_ctor", "__bit_generator_ctor")
            ):
                valid_arg = bool(
                    isinstance(args, tuple)
                    and len(args) == 1
                    and (isinstance(args[0], PCG64) or args[0] is PCG64 or args[0] == "PCG64")
                )
                if not valid_arg:
                    raise ValuationError(
                        what="Blocked invalid RNG constructor argument while loading model bundle.",
                        fix="Regenerate model_bundle.joblib using `yubi-val run`.",
                    )
        super(NumpyUnpickler, self).load_reduce()

    def load_newobj(self) -> None:
        if len(self.stack) >= 2:
            from numpy.random import PCG64, SeedSequence

            if self.stack[-2] is np.ndarray or self.stack[-2] is SeedSequence or self.stack[-2] is PCG64:
                raise ValuationError(
                    what=f"Blocked direct {self.stack[-2].__name__} NEWOBJ constructor while loading model bundle.",
                    fix="Regenerate model_bundle.joblib using `yubi-val run`.",
                )
        super(NumpyUnpickler, self).load_newobj()

    def load_newobj_ex(self) -> None:
        if len(self.stack) >= 3:
            from numpy.random import PCG64, SeedSequence

            if self.stack[-3] is np.ndarray or self.stack[-3] is SeedSequence or self.stack[-3] is PCG64:
                raise ValuationError(
                    what=f"Blocked direct {self.stack[-3].__name__} NEWOBJ_EX constructor while loading model bundle.",
                    fix="Regenerate model_bundle.joblib using `yubi-val run`.",
                )
        super(NumpyUnpickler, self).load_newobj_ex()

    def load_inst(self) -> None:
        raise ValuationError(
            what="Blocked legacy pickle INST opcode while loading model bundle.",
            fix="Regenerate model_bundle.joblib using `yubi-val run`.",
        )

    def load_obj(self) -> None:
        raise ValuationError(
            what="Blocked legacy pickle OBJ opcode while loading model bundle.",
            fix="Regenerate model_bundle.joblib using `yubi-val run`.",
        )

    dispatch = NumpyUnpickler.dispatch.copy()
    dispatch[pickle.BUILD[0]] = load_build
    dispatch[pickle.REDUCE[0]] = load_reduce
    dispatch[pickle.NEWOBJ[0]] = load_newobj
    dispatch[pickle.NEWOBJ_EX[0]] = load_newobj_ex
    dispatch[pickle.INST[0]] = load_inst
    dispatch[pickle.OBJ[0]] = load_obj


def _validate_seed_sequence_state(state: Any) -> None:
    """Bound SeedSequence pickle state to prevent quadratic big-int/pool CPU DoS."""
    entropy = None
    pool_size = 4
    spawn_key: Any = ()
    if isinstance(state, tuple) and len(state) >= 5:
        entropy, _, _, pool_size, spawn_key = state[:5]
    elif isinstance(state, dict):
        entropy = state.get("entropy")
        pool_size = state.get("pool_size", 4)
        spawn_key = state.get("spawn_key", ())
    else:
        raise ValuationError(
            what="Blocked unexpected SeedSequence state layout in model bundle.",
            fix="Regenerate model_bundle.joblib using `yubi-val run`.",
        )

    def _valid_entropy(val: Any) -> bool:
        if val is None:
            return True
        if is_integral_number(val):
            return int(val).bit_length() <= 4096
        if isinstance(val, (tuple, list)) and len(val) <= 64:
            return all(is_integral_number(v) and int(v).bit_length() <= 4096 for v in val)
        return False

    if (
        not _valid_entropy(entropy)
        or not is_integral_number(pool_size)
        or not (1 <= int(pool_size) <= 64)
        or not isinstance(spawn_key, (tuple, list))
        or len(spawn_key) > 32
    ):
        raise ValuationError(
            what="SeedSequence entropy or pool parameters exceed safe bounds in model bundle.",
            fix="Regenerate model_bundle.joblib using `yubi-val run`.",
        )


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


def _validate_seed_sequence_state(state: Any) -> None:
    """Bound SeedSequence pickle state to prevent quadratic big-int/pool CPU DoS."""
    entropy = None
    pool_size = 4
    spawn_key: Any = ()
    if isinstance(state, tuple) and len(state) >= 5:
        entropy, _, _, pool_size, spawn_key = state[:5]
    elif isinstance(state, dict):
        entropy = state.get("entropy")
        pool_size = state.get("pool_size", 4)
        spawn_key = state.get("spawn_key", ())
    else:
        raise ValuationError(
            what="Blocked unexpected SeedSequence state layout in model bundle.",
            fix="Regenerate model_bundle.joblib using `yubi-val run`.",
        )

    def _valid_entropy(val: Any) -> bool:
        if val is None:
            return True
        if is_integral_number(val):
            return int(val).bit_length() <= 4096
        if isinstance(val, (tuple, list)) and len(val) <= 64:
            return all(is_integral_number(v) and int(v).bit_length() <= 4096 for v in val)
        return False

    if (
        not _valid_entropy(entropy)
        or not is_integral_number(pool_size)
        or not (1 <= int(pool_size) <= 64)
        or not isinstance(spawn_key, (tuple, list))
        or len(spawn_key) > 32
    ):
        raise ValuationError(
            what="SeedSequence entropy or pool parameters exceed safe bounds in model bundle.",
            fix="Regenerate model_bundle.joblib using `yubi-val run`.",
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
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.stem}_",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
        # compress=0 so load_bundle reads directly with bounded size + RestrictedNumpyUnpickler
        joblib.dump(bundle, tmp_path, compress=0)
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
            what=f"Failed to persist model bundle to {path}: {exc}",
            fix="Verify output directory permissions and available disk space, then retry.",
            context={"bundle_path": str(path)},
        ) from exc
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _validate_loaded_bundle(loaded: ModelBundle, path: Path) -> None:
    """Enforce structural, fittedness, and cross-component invariants on unpickled bundles."""
    if (
        not isinstance(loaded.quantile_model, QuantileSpreadModel)
        or not isinstance(loaded.mondrian_calibrator, MondrianCQRCalibrator)
        or not isinstance(loaded.global_calibrator, GlobalCQRCalibrator)
        or not isinstance(loaded.matrix_baseline, MatrixPricingBaseline)
    ):
        raise ValuationError(
            what=f"Corrupt ModelBundle component types in {path}.",
            fix="Regenerate model_bundle.joblib using `yubi-val run`.",
            context={"bundle_path": str(path)},
        )
    if (
        not is_real_number(loaded.alpha)
        or not math.isfinite(float(loaded.alpha))
        or not (0.01 <= float(loaded.alpha) <= 0.50)
        or not is_integral_number(loaded.min_bucket_size)
        or int(loaded.min_bucket_size) < 1
        or not is_integral_number(loaded.seed)
        or not (0 <= int(loaded.seed) < 2**32)
    ):
        raise ValuationError(
            what=f"Out-of-domain ModelBundle hyperparameters in {path}.",
            fix="Regenerate model_bundle.joblib using `yubi-val run`.",
            context={"bundle_path": str(path)},
        )
    if not (
        bool(loaded.quantile_model.is_fitted)
        and bool(loaded.mondrian_calibrator.is_fitted)
        and bool(loaded.global_calibrator.is_fitted)
        and bool(loaded.matrix_baseline.is_fitted)
    ):
        raise ValuationError(
            what=f"ModelBundle in {path} contains unfitted estimator or calibrator components.",
            fix="Regenerate model_bundle.joblib using `yubi-val run`.",
            context={"bundle_path": str(path)},
        )
    b_alpha = float(loaded.alpha)
    if (
        not math.isclose(float(loaded.quantile_model.alpha), b_alpha, rel_tol=0.0, abs_tol=1e-9)
        or not math.isclose(float(loaded.mondrian_calibrator.alpha), b_alpha, rel_tol=0.0, abs_tol=1e-9)
        or not math.isclose(float(loaded.global_calibrator.alpha), b_alpha, rel_tol=0.0, abs_tol=1e-9)
        or int(loaded.mondrian_calibrator.min_bucket_size) != int(loaded.min_bucket_size)
    ):
        raise ValuationError(
            what=f"ModelBundle invariant failed: sub-component alpha or min_bucket_size mismatch in {path}.",
            fix="Regenerate a consistent model_bundle.joblib using `yubi-val run`.",
            context={
                "bundle_alpha": b_alpha,
                "quantile_alpha": loaded.quantile_model.alpha,
                "mondrian_alpha": loaded.mondrian_calibrator.alpha,
                "global_alpha": loaded.global_calibrator.alpha,
                "bundle_min_bucket_size": loaded.min_bucket_size,
                "mondrian_min_bucket_size": loaded.mondrian_calibrator.min_bucket_size,
            },
        )
    from sklearn._loss.link import IdentityLink
    from sklearn._loss.loss import PinballLoss
    from sklearn.ensemble._hist_gradient_boosting.binning import _BinMapper
    from sklearn.ensemble._hist_gradient_boosting.gradient_boosting import HistGradientBoostingRegressor
    from sklearn.ensemble._hist_gradient_boosting.predictor import PREDICTOR_RECORD_DTYPE, TreePredictor

    from yubi_valuation.data import FEATURE_NAMES

    n_features = len(FEATURE_NAMES)
    if (
        not isinstance(loaded.quantile_model.feature_names, tuple)
        or loaded.quantile_model.feature_names != FEATURE_NAMES
    ):
        raise ValuationError(
            what=f"ModelBundle in {path} has invalid quantile feature schema.",
            fix="Regenerate model_bundle.joblib using `yubi-val run`.",
            context={"bundle_path": str(path)},
        )

    for est_name, est in (
        ("model_low", loaded.quantile_model.model_low),
        ("model_point", loaded.quantile_model.model_point),
        ("model_high", loaded.quantile_model.model_high),
    ):
        if (
            not isinstance(est, HistGradientBoostingRegressor)
            or getattr(est, "n_features_in_", None) != n_features
            or bool(getattr(est, "_in_fit", False))
            or getattr(est, "_preprocessor", None) is not None
            or getattr(est, "n_trees_per_iteration_", None) != 1
            or not isinstance(getattr(est, "_loss", None), PinballLoss)
            or not isinstance(getattr(est._loss, "link", None), IdentityLink)
            or not isinstance(getattr(est, "_bin_mapper", None), _BinMapper)
            or not isinstance(getattr(est._bin_mapper, "is_categorical_", None), np.ndarray)
            or est._bin_mapper.is_categorical_.dtype != np.uint8
            or est._bin_mapper.is_categorical_.shape != (n_features,)
            or bool(np.any(est._bin_mapper.is_categorical_ != 0))
            or not isinstance(getattr(est._bin_mapper, "bin_thresholds_", None), (list, tuple))
            or len(est._bin_mapper.bin_thresholds_) != n_features
            or not all(
                isinstance(th, np.ndarray)
                and th.ndim == 1
                and np.issubdtype(th.dtype, np.floating)
                and bool(np.all(np.isfinite(th)))
                for th in est._bin_mapper.bin_thresholds_
            )
            or not isinstance(getattr(est, "_baseline_prediction", None), np.ndarray)
            or est._baseline_prediction.shape != (1, 1)
            or est._baseline_prediction.dtype != np.float64
            or not bool(np.all(np.isfinite(est._baseline_prediction)))
            or hasattr(est, "feature_names_in_")
            or not isinstance(getattr(est, "_predictors", None), list)
            or not (1 <= len(est._predictors) <= 2_000)
        ):
            raise ValuationError(
                what=f"ModelBundle estimator '{est_name}' has invalid fitted state or schema in {path}.",
                fix="Regenerate model_bundle.joblib using `yubi-val run`.",
                context={"bundle_path": str(path), "estimator": est_name},
            )
        seen_tp_ids: set[int] = set()
        total_unique_nodes = 0
        for iter_preds in est._predictors:
            if not isinstance(iter_preds, list) or len(iter_preds) != 1 or not isinstance(iter_preds[0], TreePredictor):
                raise ValuationError(
                    what=f"Invalid TreePredictor list layout in '{est_name}' ({path}).",
                    fix="Regenerate model_bundle.joblib using `yubi-val run`.",
                    context={"bundle_path": str(path), "estimator": est_name},
                )
            tp = iter_preds[0]
            if id(tp) in seen_tp_ids:
                continue
            seen_tp_ids.add(id(tp))
            nodes = getattr(tp, "nodes", None)
            cat_bits = getattr(tp, "raw_left_cat_bitsets", None)
            if (
                not isinstance(nodes, np.ndarray)
                or nodes.ndim != 1
                or not (1 <= nodes.shape[0] <= 4_096)
                or not nodes.flags["C_CONTIGUOUS"]
                or nodes.dtype != PREDICTOR_RECORD_DTYPE
                or not isinstance(cat_bits, np.ndarray)
                or cat_bits.ndim != 2
                or not cat_bits.flags["C_CONTIGUOUS"]
                or cat_bits.dtype != np.uint32
                or cat_bits.shape[1] != 8
                or not bool(np.all(np.isfinite(nodes["value"])))
            ):
                raise ValuationError(
                    what=f"Corrupt TreePredictor node or bitset array in '{est_name}' ({path}).",
                    fix="Regenerate model_bundle.joblib using `yubi-val run`.",
                    context={"bundle_path": str(path), "estimator": est_name},
                )
            total_unique_nodes += int(nodes.shape[0])
            if total_unique_nodes > 500_000:
                raise ValuationError(
                    what=f"ModelBundle estimator '{est_name}' exceeds safe total TreePredictor node limit in {path}.",
                    fix="Regenerate model_bundle.joblib using `yubi-val run`.",
                    context={"bundle_path": str(path), "estimator": est_name, "total_nodes": total_unique_nodes},
                )
            n_nodes = int(nodes.shape[0])
            internal_idx = np.flatnonzero(nodes["is_leaf"] == 0)
            if internal_idx.size > 0:
                internal = nodes[internal_idx]
                valid_feat = bool(np.all((internal["feature_idx"] >= 0) & (internal["feature_idx"] < n_features)))
                # Strict child index ordering guarantees bounds and DAG acyclicity before Cython predict()
                valid_children = bool(
                    np.all((internal["left"] > internal_idx) & (internal["left"] < n_nodes))
                    and np.all((internal["right"] > internal_idx) & (internal["right"] < n_nodes))
                )
                # Reject any categorical split flags (numeric-only schema) and verify bounds + DAG acyclicity
                valid_cat = not bool(np.any(internal["is_categorical"] != 0))
                if not (valid_feat and valid_children and valid_cat):
                    raise ValuationError(
                        what=f"TreePredictor out-of-bounds or cyclic node indices detected in '{est_name}' ({path}).",
                        fix="Regenerate model_bundle.joblib using `yubi-val run`.",
                        context={"bundle_path": str(path), "estimator": est_name},
                    )
    max_q_hat = 100_000.0
    if (
        not is_real_number(loaded.matrix_baseline.global_median)
        or not math.isfinite(float(loaded.matrix_baseline.global_median))
        or not isinstance(loaded.matrix_baseline.cell_medians, dict)
        or not all(
            is_real_number(v) and math.isfinite(float(v)) for v in loaded.matrix_baseline.cell_medians.values()
        )
        or not isinstance(loaded.matrix_baseline.rating_medians, dict)
        or not all(
            is_real_number(v) and math.isfinite(float(v)) for v in loaded.matrix_baseline.rating_medians.values()
        )
        or not is_real_number(loaded.global_calibrator.q_hat_bps)
        or not math.isfinite(float(loaded.global_calibrator.q_hat_bps))
        or abs(float(loaded.global_calibrator.q_hat_bps)) > max_q_hat
        or not is_integral_number(loaded.global_calibrator.n_calib)
        or int(loaded.global_calibrator.n_calib) < 1
        or not is_real_number(loaded.mondrian_calibrator.global_q_hat_bps)
        or not math.isfinite(float(loaded.mondrian_calibrator.global_q_hat_bps))
        or abs(float(loaded.mondrian_calibrator.global_q_hat_bps)) > max_q_hat
        or not is_integral_number(loaded.mondrian_calibrator.global_n_calib)
        or int(loaded.mondrian_calibrator.global_n_calib) < 1
        or not isinstance(loaded.mondrian_calibrator.bucket_stats, dict)
        or not loaded.mondrian_calibrator.bucket_stats
    ):
        raise ValuationError(
            what=f"ModelBundle conformal calibration state is invalid or empty in {path}.",
            fix="Regenerate model_bundle.joblib using `yubi-val run`.",
            context={"bundle_path": str(path)},
        )
    for bucket_name, stats in loaded.mondrian_calibrator.bucket_stats.items():
        if (
            not isinstance(stats, BucketCalibrationStats)
            or stats.bucket != bucket_name
            or not is_real_number(stats.q_hat_bps)
            or not math.isfinite(float(stats.q_hat_bps))
            or abs(float(stats.q_hat_bps)) > max_q_hat
            or not is_integral_number(stats.n_calib)
            or int(stats.n_calib) < 0
            or (stats.calibration_scope == "mondrian_bucket" and int(stats.n_calib) < 1)
            or stats.calibration_scope not in ("mondrian_bucket", "global_fallback")
        ):
            raise ValuationError(
                what=f"Invalid BucketCalibrationStats for '{bucket_name}' in {path}.",
                fix="Regenerate model_bundle.joblib using `yubi-val run`.",
                context={"bundle_path": str(path), "bucket": str(bucket_name)},
            )


def load_bundle(path: Path, max_bytes: int = MAX_BUNDLE_BYTES) -> ModelBundle:
    if "\x00" in str(path):
        raise SchemaValidationError(
            what="NUL byte detected in model bundle path.",
            fix="Provide a clean directory path via --model-dir.",
        )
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
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as exc:
        raise ValuationError(
            what=f"Cannot open model bundle {path}: {exc}",
            fix="Verify permissions and ensure model_bundle.joblib is a regular non-symlink file.",
            context={"bundle_path": str(path)},
        ) from exc

    try:
        with os.fdopen(fd, "rb") as handle:
            st = os.fstat(handle.fileno())
            if not stat.S_ISREG(st.st_mode):
                raise ValuationError(
                    what=f"Model bundle is not a regular file: {path}",
                    fix="Provide a regular model_bundle.joblib file generated by `yubi-val run`.",
                    context={"bundle_path": str(path)},
                )
            if st.st_size == 0 or st.st_size > max_bytes:
                raise ValuationError(
                    what=f"Model bundle size ({st.st_size} bytes) out of bounds [1, {max_bytes}].",
                    fix="Regenerate model_bundle.joblib using `yubi-val run`.",
                    context={"bundle_path": str(path), "size_bytes": st.st_size},
                )
            raw_bytes = handle.read(max_bytes + 1)
    except ValuationError:
        raise
    except OSError as exc:
        raise ValuationError(
            what=f"Failed reading model bundle {path}: {exc}",
            fix="Verify permissions on model_bundle.joblib and retry.",
            context={"bundle_path": str(path)},
        ) from exc

    if len(raw_bytes) == 0 or len(raw_bytes) > max_bytes:
        raise ValuationError(
            what=f"Model bundle payload size ({len(raw_bytes)} bytes) out of bounds [1, {max_bytes}].",
            fix="Regenerate model_bundle.joblib using `yubi-val run`.",
            context={"bundle_path": str(path), "size_bytes": len(raw_bytes)},
        )

    try:
        loaded: Any = _RestrictedNumpyUnpickler(str(path), io.BytesIO(raw_bytes), max_bytes=max_bytes).load()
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
    try:
        _validate_loaded_bundle(loaded, path)
    except ValuationError:
        raise
    except Exception as exc:
        raise ValuationError(
            what=f"Invalid or corrupt ModelBundle invariants in {path}: {exc}",
            fix="Regenerate model_bundle.joblib using `yubi-val run`.",
            context={"bundle_path": str(path)},
        ) from exc
    return loaded
