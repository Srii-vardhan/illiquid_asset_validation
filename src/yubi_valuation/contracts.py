"""Typed domain contracts and agent-ready error definitions."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ErrorCode(str, Enum):
    """Stable error codes paired with exit codes and README doc anchors."""

    EVAL_CSV_SCHEMA = "ERR_EVAL_CSV_SCHEMA"
    UNSUPPORTED_INSTRUMENT = "ERR_UNSUPPORTED_INSTRUMENT"
    CALIBRATION_BUCKET = "ERR_CALIBRATION_BUCKET"
    RUNTIME = "ERR_RUNTIME"


ERROR_DOC_ANCHOR = "README.md"

MAX_MATURITY_YEARS = 100.0
MAX_COUPON_RATE = 1.0
MAX_FACE_VALUE = 1e9
SUPPORTED_FREQUENCIES = (1, 2, 4, 12)


def _sanitize_json_value(value: Any) -> Any:
    """Convert non-finite floats so stderr/stdout JSON strictly conforms to RFC 8259."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(v) for v in value]
    return value


def _require_finite_float(name: str, value: Any, bond_id: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SchemaValidationError(
            what=f"Invalid non-numeric type for '{name}' on bond '{bond_id}': {type(value).__name__}.",
            fix=f"Provide a finite numeric value for '{name}'.",
            context={"bond_id": bond_id, "field": name},
        )
    fval = float(value)
    if not math.isfinite(fval):
        raise SchemaValidationError(
            what=f"Non-finite value for '{name}' on bond '{bond_id}'.",
            fix=f"Ensure '{name}' is a finite numeric value.",
            context={"bond_id": bond_id, "field": name, "value": fval},
        )
    return fval


class ValuationError(Exception):
    """Base error following the agent-ready stderr contract."""

    code: ErrorCode = ErrorCode.RUNTIME
    exit_code: int = 1

    def __init__(
        self,
        what: str,
        fix: str,
        recovery: str = "Fix the input or configuration and retry (side_effects=none).",
        context: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(what)
        self.what = what
        self.fix = fix
        self.recovery = recovery
        self.context = context or {}

    def to_dict(self, debug_trace: str | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "status": "error",
            "code": self.code.value,
            "doc": f"{ERROR_DOC_ANCHOR}#{self.code.value.lower().replace('_', '-')}",
            "what": self.what,
            "fix": self.fix,
            "recovery": self.recovery,
            "context": _sanitize_json_value(self.context),
        }
        if debug_trace is not None:
            payload["trace"] = debug_trace
        return payload


class SchemaValidationError(ValuationError):
    """Raised on malformed, empty, or out-of-domain evaluation CSV input."""

    code = ErrorCode.EVAL_CSV_SCHEMA
    exit_code = 2


class UnsupportedInstrumentError(ValuationError):
    """Raised fail-closed on callable, floating-rate, or distressed instruments."""

    code = ErrorCode.UNSUPPORTED_INSTRUMENT
    exit_code = 3


class CalibrationBucketError(ValuationError):
    """Raised when --require-bucket-calibration is enabled and a bucket falls back."""

    code = ErrorCode.CALIBRATION_BUCKET
    exit_code = 4


@dataclass(frozen=True)
class BondTerms:
    """Canonical terms for a non-callable fixed-rate bullet corporate bond (regular-period 30/360)."""

    bond_id: str
    coupon_rate: float
    maturity_years: float
    rating: str
    sector: str
    days_since_last_trade: float
    issue_size_mm: float
    bid_ask_proxy: float
    benchmark_yield: float
    coupon_type: str = "fixed"
    is_callable: bool = False
    is_distressed: bool = False
    frequency: int = 2
    face_value: float = 100.0

    def __post_init__(self) -> None:
        if not isinstance(self.bond_id, str) or not self.bond_id.strip():
            raise SchemaValidationError(
                what="bond_id must be a non-empty string.",
                fix="Provide a non-empty string identifier for bond_id.",
            )
        if not isinstance(self.coupon_type, str) or not self.coupon_type.strip():
            raise SchemaValidationError(
                what=f"Invalid coupon_type on bond '{self.bond_id}': must be string 'fixed'.",
                fix="Set coupon_type='fixed' for fixed-rate bullet bonds.",
                context={"bond_id": self.bond_id},
            )
        if not isinstance(self.is_callable, bool) or not isinstance(self.is_distressed, bool):
            raise SchemaValidationError(
                what=f"Invalid boolean flag type on bond '{self.bond_id}'.",
                fix="Ensure is_callable and is_distressed are booleans.",
                context={"bond_id": self.bond_id},
            )
        if self.coupon_type.strip().lower() != "fixed" or self.is_callable or self.is_distressed:
            raise UnsupportedInstrumentError(
                what=f"Unsupported instrument '{self.bond_id}': only non-callable fixed-rate non-distressed bullet bonds are supported.",
                fix="Filter input rows to coupon_type='fixed', is_callable='false', is_distressed='false'.",
                context={
                    "bond_id": self.bond_id,
                    "coupon_type": self.coupon_type,
                    "is_callable": self.is_callable,
                    "is_distressed": self.is_distressed,
                },
            )
        if isinstance(self.frequency, bool) or not isinstance(self.frequency, int) or self.frequency not in SUPPORTED_FREQUENCIES:
            raise SchemaValidationError(
                what=f"Invalid frequency={self.frequency!r} on bond '{self.bond_id}'.",
                fix=f"Provide integer coupon frequency in {SUPPORTED_FREQUENCIES}.",
                context={"bond_id": self.bond_id, "frequency": str(self.frequency)},
            )

        c = _require_finite_float("coupon_rate", self.coupon_rate, self.bond_id)
        t = _require_finite_float("maturity_years", self.maturity_years, self.bond_id)
        d = _require_finite_float("days_since_last_trade", self.days_since_last_trade, self.bond_id)
        s = _require_finite_float("issue_size_mm", self.issue_size_mm, self.bond_id)
        ba = _require_finite_float("bid_ask_proxy", self.bid_ask_proxy, self.bond_id)
        by = _require_finite_float("benchmark_yield", self.benchmark_yield, self.bond_id)
        fv = _require_finite_float("face_value", self.face_value, self.bond_id)

        if (
            not (0.0 <= c <= MAX_COUPON_RATE)
            or not (0.0 < t <= MAX_MATURITY_YEARS)
            or d < 0.0
            or s <= 0.0
            or ba < 0.0
            or not (-0.10 <= by <= 2.0)
            or not (0.0 < fv <= MAX_FACE_VALUE)
        ):
            raise SchemaValidationError(
                what=f"Out-of-domain bond terms on '{self.bond_id}'.",
                fix=(
                    f"Ensure 0 <= coupon_rate <= {MAX_COUPON_RATE}, 0 < maturity_years <= {MAX_MATURITY_YEARS}, "
                    "days_since_last_trade >= 0, issue_size_mm > 0, bid_ask_proxy >= 0, "
                    f"-0.10 <= benchmark_yield <= 2.0, and 0 < face_value <= {MAX_FACE_VALUE:g}."
                ),
                context={"bond_id": self.bond_id},
            )


@dataclass(frozen=True)
class FeatureFrame:
    """Validated model feature frame aligned with BondTerms rows."""

    bond_ids: tuple[str, ...]
    feature_names: tuple[str, ...]
    rows: tuple[tuple[float, ...], ...]
    mondrian_buckets: tuple[str, ...]

    def __post_init__(self) -> None:
        if not (len(self.bond_ids) == len(self.rows) == len(self.mondrian_buckets)):
            raise ValuationError(
                what="FeatureFrame row count mismatch across bond_ids, rows, and mondrian_buckets.",
                fix="Construct FeatureFrame with equal-length sequences.",
            )


@dataclass(frozen=True)
class SpreadPrediction:
    """Sorted quantile spread predictions in basis points (bps)."""

    q_lower_bps: float
    q_point_bps: float
    q_upper_bps: float

    def __post_init__(self) -> None:
        vals = (self.q_lower_bps, self.q_point_bps, self.q_upper_bps)
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in vals):
            raise SchemaValidationError(
                what="Non-finite spread prediction values.",
                fix="Ensure q_lower_bps, q_point_bps, and q_upper_bps are finite floats.",
            )
        if not (self.q_lower_bps <= self.q_point_bps <= self.q_upper_bps):
            raise ValuationError(
                what="SpreadPrediction ordering violated (expected q_lower_bps <= q_point_bps <= q_upper_bps).",
                fix="Sort raw quantile predictions before constructing SpreadPrediction.",
            )


@dataclass(frozen=True)
class CalibratedSpreadInterval:
    """Conformalized spread interval in bps with bucket provenance."""

    spread_lower_bps: float
    spread_estimate_bps: float
    spread_upper_bps: float
    bucket: str
    calibration_scope: str  # "mondrian_bucket" | "global_fallback"
    n_calib: int

    def __post_init__(self) -> None:
        vals = (self.spread_lower_bps, self.spread_estimate_bps, self.spread_upper_bps)
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in vals):
            raise SchemaValidationError(
                what="Non-finite calibrated spread interval values.",
                fix="Ensure spread bounds and estimate are finite floats.",
            )
        if not (self.spread_lower_bps <= self.spread_estimate_bps <= self.spread_upper_bps):
            raise ValuationError(
                what="CalibratedSpreadInterval ordering violated.",
                fix="Clamp spread_estimate_bps inside [spread_lower_bps, spread_upper_bps].",
            )


@dataclass(frozen=True)
class PriceInterval:
    """Calibrated clean/dirty price interval enforcing price_lower <= price_estimate <= price_upper."""

    bond_id: str
    price_lower: float
    price_estimate: float
    price_upper: float
    dirty_price_estimate: float
    accrued_interest: float
    modified_duration: float
    alpha: float
    bucket: str
    calibration_scope: str

    def __post_init__(self) -> None:
        vals = (
            self.price_lower,
            self.price_estimate,
            self.price_upper,
            self.dirty_price_estimate,
            self.accrued_interest,
            self.modified_duration,
            self.alpha,
        )
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in vals):
            raise SchemaValidationError(
                what=f"Non-finite price interval field for '{self.bond_id}'.",
                fix="Ensure all price, duration, and alpha fields are finite floats.",
                context={"bond_id": self.bond_id},
            )
        if not (0.0 < self.alpha < 1.0):
            raise SchemaValidationError(
                what=f"Invalid alpha={self.alpha} in PriceInterval for '{self.bond_id}'.",
                fix="Provide alpha strictly in (0, 1).",
                context={"bond_id": self.bond_id},
            )
        if self.price_lower <= 0.0:
            raise SchemaValidationError(
                what=f"Non-positive clean price lower bound ({self.price_lower:.4f}) for '{self.bond_id}'.",
                fix="Verify yield and coupon terms stay within positive clean-price valuation bounds.",
                context={"bond_id": self.bond_id, "price_lower": self.price_lower},
            )
        if not (self.price_lower <= self.price_estimate <= self.price_upper):
            raise ValuationError(
                what=f"PriceInterval ordering violated for '{self.bond_id}'.",
                fix="Verify spread-to-price inversion mapping in pricer.",
            )


@dataclass(frozen=True)
class EvaluationConfig:
    """Runtime hyperparameters and escape hatches."""

    alpha: float = 0.10
    min_bucket_size: int = 100
    seed: int = 42
    output_dir: str = "./out"
    require_bucket_calibration: bool = False
    debug: bool = False
    extra: dict[str, Any] = field(default_factory=dict)
