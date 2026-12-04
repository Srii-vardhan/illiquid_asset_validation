"""O(1)-memory closed-form vectorized 30/360 DCF pricer for fixed-rate bullet corporate bonds."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from yubi_valuation.contracts import (
    MAX_COUPON_RATE,
    MAX_FACE_VALUE,
    MAX_MATURITY_YEARS,
    SUPPORTED_FREQUENCIES,
    BondTerms,
    CalibratedSpreadInterval,
    PriceInterval,
    SchemaValidationError,
    UnsupportedInstrumentError,
    ValuationError,
)

MIN_ANNUAL_YIELD = -0.10
MAX_ANNUAL_YIELD = 2.00
BPS_PER_UNIT = 10_000.0


@dataclass(frozen=True)
class PricedBatch:
    """Vectorized bond pricing outputs aligned by row index."""

    clean_price: np.ndarray
    dirty_price: np.ndarray
    accrued_interest: np.ndarray
    macaulay_duration: np.ndarray
    modified_duration: np.ndarray


def _coerce_1d_float(name: str, values: Sequence[float] | np.ndarray) -> np.ndarray:
    try:
        raw = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise SchemaValidationError(
            what=f"Cannot convert '{name}' to a numeric array: {exc}",
            fix=f"Provide a 1D sequence of finite numbers for '{name}'.",
            context={"field": name},
        ) from exc

    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number):
        raise SchemaValidationError(
            what=f"Invalid non-numeric dtype '{raw.dtype}' for '{name}' (booleans/strings/objects rejected).",
            fix=f"Provide real numeric values for '{name}'.",
            context={"field": name},
        )
    if raw.ndim != 1:
        raise SchemaValidationError(
            what=f"Expected 1D array for '{name}', got shape {raw.shape}.",
            fix=f"Pass a 1D sequence/array for '{name}'.",
            context={"field": name, "ndim": raw.ndim},
        )
    arr = raw.astype(np.float64, copy=False)
    if arr.size == 0:
        raise SchemaValidationError(
            what=f"Cannot price empty bond batch ('{name}' has 0 rows).",
            fix="Provide at least one bond row for pricing.",
            context={"field": name},
        )
    if not np.all(np.isfinite(arr)):
        raise SchemaValidationError(
            what=f"Non-finite value detected in '{name}' during pricing.",
            fix=f"Ensure all '{name}' entries are finite numbers.",
            context={"field": name},
        )
    return arr


def _coerce_1d_frequency(
    frequency: Sequence[int] | np.ndarray | int,
    n_rows: int,
) -> np.ndarray:
    if isinstance(frequency, bool):
        raise SchemaValidationError(
            what="Boolean frequency is not permitted.",
            fix=f"Provide integer coupon frequency in {SUPPORTED_FREQUENCIES}.",
        )
    if isinstance(frequency, int):
        if frequency not in SUPPORTED_FREQUENCIES:
            raise SchemaValidationError(
                what=f"Unsupported coupon frequency={frequency}.",
                fix=f"Provide integer coupon frequency in {SUPPORTED_FREQUENCIES}.",
                context={"frequency": frequency},
            )
        return np.full(n_rows, float(frequency), dtype=np.float64)

    arr = _coerce_1d_float("frequency", frequency)
    if arr.shape != (n_rows,):
        raise SchemaValidationError(
            what=f"Length mismatch for 'frequency': expected {n_rows}, got {arr.shape[0]}.",
            fix="Ensure all input sequences have identical length.",
        )
    if not np.all(np.floor(arr) == arr):
        raise SchemaValidationError(
            what="Non-integer coupon frequency encountered.",
            fix=f"Provide exact integer frequency in {SUPPORTED_FREQUENCIES}.",
        )
    int_freq = arr.astype(np.int64)
    allowed = np.isin(int_freq, SUPPORTED_FREQUENCIES)
    if not np.all(allowed):
        bad_val = int(int_freq[int(np.argmax(~allowed))])
        raise SchemaValidationError(
            what=f"Unsupported coupon frequency={bad_val}.",
            fix=f"Provide integer coupon frequency in {SUPPORTED_FREQUENCIES}.",
            context={"frequency": bad_val},
        )
    return arr


def _coerce_1d_face(face_value: Sequence[float] | np.ndarray | float, n_rows: int) -> np.ndarray:
    if isinstance(face_value, bool):
        raise SchemaValidationError(
            what="Boolean face_value is not permitted.",
            fix="Provide positive numeric face_value (default: 100.0).",
        )
    if isinstance(face_value, (int, float)):
        fv = float(face_value)
        if not math.isfinite(fv) or not (0.0 < fv <= MAX_FACE_VALUE):
            raise SchemaValidationError(
                what=f"Out-of-domain face_value={fv}.",
                fix=f"Provide finite 0 < face_value <= {MAX_FACE_VALUE:g}.",
            )
        return np.full(n_rows, fv, dtype=np.float64)

    arr = _coerce_1d_float("face_value", face_value)
    if arr.shape != (n_rows,):
        raise SchemaValidationError(
            what=f"Length mismatch for 'face_value': expected {n_rows}, got {arr.shape[0]}.",
            fix="Ensure all input sequences have identical length.",
        )
    return arr


def _validate_domain(
    c_rate: np.ndarray,
    mat: np.ndarray,
    yld: np.ndarray,
    freq: np.ndarray,
    face: np.ndarray,
) -> None:
    if np.any((c_rate < 0.0) | (c_rate > MAX_COUPON_RATE)):
        raise SchemaValidationError(
            what=f"coupon_rate out of bounds (must satisfy 0 <= coupon_rate <= {MAX_COUPON_RATE}).",
            fix=f"Provide decimal coupon_rate in [0, {MAX_COUPON_RATE}].",
        )
    if np.any((mat <= 0.0) | (mat > MAX_MATURITY_YEARS)):
        raise SchemaValidationError(
            what=f"maturity_years out of bounds (must satisfy 0 < maturity_years <= {MAX_MATURITY_YEARS}).",
            fix=f"Provide maturity_years strictly in (0, {MAX_MATURITY_YEARS}].",
        )
    if np.any((face <= 0.0) | (face > MAX_FACE_VALUE)):
        raise SchemaValidationError(
            what=f"face_value out of bounds (must satisfy 0 < face_value <= {MAX_FACE_VALUE:g}).",
            fix=f"Provide face_value in (0, {MAX_FACE_VALUE:g}].",
        )
    if np.any((yld < MIN_ANNUAL_YIELD) | (yld > MAX_ANNUAL_YIELD)):
        bad_idx = int(np.argmax((yld < MIN_ANNUAL_YIELD) | (yld > MAX_ANNUAL_YIELD)))
        raise SchemaValidationError(
            what=(
                f"Yield out of operational domain at row {bad_idx}: "
                f"annual_yield={float(yld[bad_idx]):.6g} not in [{MIN_ANNUAL_YIELD}, {MAX_ANNUAL_YIELD}]."
            ),
            fix=f"Ensure benchmark_yield + spread lies within [{MIN_ANNUAL_YIELD}, {MAX_ANNUAL_YIELD}].",
            context={"row_index": bad_idx, "annual_yield": float(yld[bad_idx])},
        )
    discount_base = 1.0 + yld / freq
    if np.any(discount_base <= 0.5):
        bad_idx = int(np.argmax(discount_base <= 0.5))
        raise SchemaValidationError(
            what=f"Discount base 1 + y/freq <= 0.5 at row {bad_idx}.",
            fix="Ensure 1 + annual_yield / frequency > 0.5.",
            context={"row_index": bad_idx},
        )


def price_bullet_bonds_batch(
    coupon_rate: Sequence[float] | np.ndarray,
    maturity_years: Sequence[float] | np.ndarray,
    annual_yield: Sequence[float] | np.ndarray,
    frequency: Sequence[int] | np.ndarray | int = 2,
    face_value: Sequence[float] | np.ndarray | float = 100.0,
) -> PricedBatch:
    """Price fixed-rate bullet bonds via O(1)-memory closed-form regular-period 30/360 DCF.

    Conventions (regular equal-period schedule inferred from maturity_years):
    - Periodic coupon c = (coupon_rate * face_value) / frequency.
    - Periodic discount rate r = annual_yield / frequency, discount factor a = 1 / (1 + r).
    - Total remaining periods P = maturity_years * frequency.
    - On coupon dates (nearest_int >= 1 and |P - nearest_int| < 1e-9):
      w = 1.0, N = round(P), accrued = 0.
    - Off coupon dates: N = floor(P) + 1, first coupon in w = P - floor(P) periods,
      and linear accrued interest = c * (1 - w).
    - Closed-form PV and Macaulay duration avoid O(B * max_N) dense allocation.
    """
    c_rate = _coerce_1d_float("coupon_rate", coupon_rate)
    mat = _coerce_1d_float("maturity_years", maturity_years)
    yld = _coerce_1d_float("annual_yield", annual_yield)

    n_rows = c_rate.shape[0]
    if mat.shape != (n_rows,) or yld.shape != (n_rows,):
        raise SchemaValidationError(
            what=f"Shape mismatch across bond inputs: coupon_rate={c_rate.shape}, maturity_years={mat.shape}, annual_yield={yld.shape}.",
            fix="Ensure coupon_rate, maturity_years, and annual_yield are 1D sequences of identical length.",
        )

    freq = _coerce_1d_frequency(frequency, n_rows)
    face = _coerce_1d_face(face_value, n_rows)
    _validate_domain(c_rate, mat, yld, freq, face)

    total_periods = mat * freq
    nearest_int = np.rint(total_periods)
    on_coupon_date = (nearest_int >= 1.0) & (np.abs(total_periods - nearest_int) < 1e-9)

    n_periods = np.where(on_coupon_date, nearest_int, np.floor(total_periods) + 1.0)
    n_periods = np.maximum(n_periods, 1.0)
    rem = total_periods - np.floor(total_periods)
    w = np.where(on_coupon_date, 1.0, rem)

    periodic_coupon = (c_rate * face) / freq
    r = yld / freq
    one_plus_r = 1.0 + r
    a = 1.0 / one_plus_r
    a_w = np.power(one_plus_r, -w)
    a_n = np.power(one_plus_r, -n_periods)
    a_final = np.power(one_plus_r, -(w + n_periods - 1.0))

    # Geometric series S0 = sum_{k=0}^{N-1} a^k and S1 = sum_{k=0}^{N-1} k * a^k.
    # For |r| <= 1e-5 use exact low-order Taylor series to prevent 0/0 cancellation.
    small_r = np.abs(r) <= 1e-5
    safe_r = np.where(small_r, 1.0, r)
    one_minus_a = safe_r / (1.0 + safe_r)  # 1 - a = r / (1 + r)
    a_safe = 1.0 / (1.0 + safe_r)

    s0_geom = (1.0 - a_n) / one_minus_a
    s0_taylor = (
        n_periods
        - 0.5 * n_periods * (n_periods - 1.0) * r
        + (n_periods * (n_periods - 1.0) * (2.0 * n_periods - 1.0) / 6.0) * (r * r)
    )
    s0 = np.where(small_r, s0_taylor, s0_geom)

    s1_geom = (a_safe - n_periods * a_n + (n_periods - 1.0) * a_n * a_safe) / (one_minus_a * one_minus_a)
    # At r -> 0: sum_{k=0}^{N-1} k * (1 - k*r + k(k+1)/2 * r^2)
    sum_k = 0.5 * (n_periods - 1.0) * n_periods
    sum_k2 = (n_periods - 1.0) * n_periods * (2.0 * n_periods - 1.0) / 6.0
    sum_k3 = sum_k * sum_k
    s1_taylor = sum_k - r * sum_k2 + 0.5 * (r * r) * (sum_k3 + sum_k2)
    s1 = np.where(small_r, s1_taylor, s1_geom)

    coupon_pv = periodic_coupon * a_w * s0
    principal_pv = face * a_final
    dirty_price = coupon_pv + principal_pv
    accrued_interest = periodic_coupon * (1.0 - w)
    clean_price = dirty_price - accrued_interest

    weighted_pv = periodic_coupon * a_w * (w * s0 + s1) + (w + n_periods - 1.0) * principal_pv
    macaulay_duration = weighted_pv / (freq * dirty_price)
    modified_duration = macaulay_duration / one_plus_r

    for name, out_arr in (
        ("dirty_price", dirty_price),
        ("clean_price", clean_price),
        ("accrued_interest", accrued_interest),
        ("macaulay_duration", macaulay_duration),
        ("modified_duration", modified_duration),
    ):
        if not np.all(np.isfinite(out_arr)):
            raise ValuationError(
                what=f"Non-finite '{name}' encountered during DCF computation.",
                fix="Verify input yields and bond terms stay within operational bounds.",
                context={"field": name},
            )

    if np.any(clean_price <= 0.0):
        bad_idx = int(np.argmax(clean_price <= 0.0))
        raise SchemaValidationError(
            what=f"Computed non-positive clean price ({float(clean_price[bad_idx]):.4f}) at row {bad_idx}.",
            fix="Ensure coupon_rate, maturity_years, and yield yield a strictly positive clean price.",
            context={"row_index": bad_idx, "clean_price": float(clean_price[bad_idx])},
        )

    return PricedBatch(
        clean_price=clean_price,
        dirty_price=dirty_price,
        accrued_interest=accrued_interest,
        macaulay_duration=macaulay_duration,
        modified_duration=modified_duration,
    )


def price_bond_terms(terms: BondTerms, spread_bps: float) -> PricedBatch:
    """Price a single BondTerms object at a given spread over benchmark (bps)."""
    if terms.coupon_type.strip().lower() != "fixed" or terms.is_callable or terms.is_distressed:
        raise UnsupportedInstrumentError(
            what=f"Unsupported instrument '{terms.bond_id}'.",
            fix="Only non-callable fixed-rate non-distressed bullet bonds are supported.",
            context={"bond_id": terms.bond_id},
        )
    if isinstance(spread_bps, bool) or not isinstance(spread_bps, (int, float)) or not math.isfinite(float(spread_bps)):
        raise SchemaValidationError(
            what=f"Non-finite or invalid spread_bps={spread_bps!r} for '{terms.bond_id}'.",
            fix="Provide a finite numeric credit+illiquidity spread in basis points.",
            context={"bond_id": terms.bond_id},
        )
    annual_yield = terms.benchmark_yield + float(spread_bps) / BPS_PER_UNIT
    return price_bullet_bonds_batch(
        coupon_rate=[terms.coupon_rate],
        maturity_years=[terms.maturity_years],
        annual_yield=[annual_yield],
        frequency=[terms.frequency],
        face_value=[terms.face_value],
    )


def price_spread_intervals(
    bonds: Sequence[BondTerms],
    spread_intervals: Sequence[CalibratedSpreadInterval],
    alpha: float,
) -> list[PriceInterval]:
    """Map calibrated spread intervals (bps) to price intervals, enforcing price_lower <= price_estimate <= price_upper."""
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(float(alpha)) or not (0.0 < float(alpha) < 1.0):
        raise SchemaValidationError(
            what=f"Invalid alpha={alpha!r}; must be finite and in (0, 1).",
            fix="Provide alpha strictly between 0 and 1 (e.g., 0.10).",
        )
    if len(bonds) == 0:
        raise SchemaValidationError(
            what="Cannot price empty bond list (0 rows).",
            fix="Provide at least one BondTerms and CalibratedSpreadInterval.",
        )
    if len(bonds) != len(spread_intervals):
        raise SchemaValidationError(
            what=f"Length mismatch: {len(bonds)} bonds vs {len(spread_intervals)} spread intervals.",
            fix="Pass equal-length sequences of BondTerms and CalibratedSpreadInterval.",
        )

    for b in bonds:
        if b.coupon_type.strip().lower() != "fixed" or b.is_callable or b.is_distressed:
            raise UnsupportedInstrumentError(
                what=f"Unsupported instrument '{b.bond_id}'.",
                fix="Only non-callable fixed-rate non-distressed bullet bonds are supported.",
                context={"bond_id": b.bond_id},
            )

    coupon_rate = np.array([b.coupon_rate for b in bonds], dtype=np.float64)
    maturity_years = np.array([b.maturity_years for b in bonds], dtype=np.float64)
    benchmark_yield = np.array([b.benchmark_yield for b in bonds], dtype=np.float64)
    frequency = np.array([b.frequency for b in bonds], dtype=np.int64)
    face_value = np.array([b.face_value for b in bonds], dtype=np.float64)

    spread_low = np.array([s.spread_lower_bps for s in spread_intervals], dtype=np.float64)
    spread_est = np.array([s.spread_estimate_bps for s in spread_intervals], dtype=np.float64)
    spread_high = np.array([s.spread_upper_bps for s in spread_intervals], dtype=np.float64)

    # Higher spread => higher yield => lower price (inverse monotone mapping).
    y_for_price_low = benchmark_yield + spread_high / BPS_PER_UNIT
    y_for_price_est = benchmark_yield + spread_est / BPS_PER_UNIT
    y_for_price_high = benchmark_yield + spread_low / BPS_PER_UNIT

    batch_low = price_bullet_bonds_batch(coupon_rate, maturity_years, y_for_price_low, frequency, face_value)
    batch_est = price_bullet_bonds_batch(coupon_rate, maturity_years, y_for_price_est, frequency, face_value)
    batch_high = price_bullet_bonds_batch(coupon_rate, maturity_years, y_for_price_high, frequency, face_value)

    results: list[PriceInterval] = []
    for i, (bond, sp) in enumerate(zip(bonds, spread_intervals)):
        p_low = float(batch_low.clean_price[i])
        p_est = float(batch_est.clean_price[i])
        p_high = float(batch_high.clean_price[i])
        if not (p_low <= p_est + 1e-9 and p_est <= p_high + 1e-9):
            raise ValuationError(
                what=f"Price monotonicity invariant violated on '{bond.bond_id}'.",
                fix="Check spread ordering and yield domain bounds.",
                context={"bond_id": bond.bond_id, "p_low": p_low, "p_est": p_est, "p_high": p_high},
            )
        p_low_c = min(p_low, p_est)
        p_high_c = max(p_high, p_est)
        results.append(
            PriceInterval(
                bond_id=bond.bond_id,
                price_lower=p_low_c,
                price_estimate=p_est,
                price_upper=p_high_c,
                dirty_price_estimate=float(batch_est.dirty_price[i]),
                accrued_interest=float(batch_est.accrued_interest[i]),
                modified_duration=float(batch_est.modified_duration[i]),
                alpha=float(alpha),
                bucket=sp.bucket,
                calibration_scope=sp.calibration_scope,
            )
        )
    return results
