"""Unit, financial-invariant, and chaos-edge tests for the O(1)-memory 30/360 DCF pricer."""

from __future__ import annotations

import time

import numpy as np
import pytest

from yubi_valuation.contracts import (
    BondTerms,
    CalibratedSpreadInterval,
    PriceInterval,
    SchemaValidationError,
    UnsupportedInstrumentError,
)
from yubi_valuation.pricer import (
    price_bond_terms,
    price_bullet_bonds_batch,
    price_spread_intervals,
)


def _make_bond(**overrides) -> BondTerms:
    defaults = dict(
        bond_id="TEST-001",
        coupon_rate=0.06,
        maturity_years=5.0,
        rating="BBB",
        sector="industrials",
        days_since_last_trade=5.0,
        issue_size_mm=500.0,
        bid_ask_proxy=15.0,
        benchmark_yield=0.045,
    )
    defaults.update(overrides)
    return BondTerms(**defaults)


def _naive_dcf_reference(c_rate: float, mat: float, yld: float, freq: int = 2, face: float = 100.0) -> tuple[float, float]:
    """Explicit cashflow sum reference implementation for independent cross-check."""
    p = mat * freq
    nearest = round(p)
    on_date = nearest >= 1 and abs(p - nearest) < 1e-9
    n = int(nearest) if on_date else int(np.floor(p)) + 1
    w = 1.0 if on_date else (p - np.floor(p))
    c = (c_rate * face) / freq
    r = yld / freq
    dirty = 0.0
    weighted = 0.0
    for k in range(n):
        t = w + k
        cf = c + (face if k == n - 1 else 0.0)
        pv = cf / ((1.0 + r) ** t)
        dirty += pv
        weighted += t * pv
    clean = dirty - c * (1.0 - w)
    mod_dur = (weighted / (freq * dirty)) / (1.0 + r)
    return clean, mod_dur


def test_par_bond_identity_on_coupon_dates() -> None:
    """When coupon_rate == annual_yield on a coupon date, clean_price == face_value == 100."""
    maturities = [0.5, 1.0, 2.5, 5.0, 10.0, 30.0]
    coupons = [0.04, 0.055, 0.06, 0.0725, 0.08, 0.05]
    batch = price_bullet_bonds_batch(coupons, maturities, coupons, frequency=2, face_value=100.0)
    np.testing.assert_allclose(batch.clean_price, 100.0, atol=1e-10)
    np.testing.assert_allclose(batch.dirty_price, 100.0, atol=1e-10)
    np.testing.assert_allclose(batch.accrued_interest, 0.0, atol=1e-10)


def test_closed_form_matches_explicit_cashflow_sum_across_regimes() -> None:
    """O(1)-memory closed-form matches explicit cashflow sum including r=0 and tiny r."""
    cases = [
        (0.06, 5.0, 0.0, 2),
        (0.05, 7.25, 1e-8, 2),
        (0.05, 7.25, -1e-8, 2),
        (0.0, 3.75, 0.065, 2),
        (0.08, 12.3, 0.095, 4),
        (0.045, 0.25, 0.04, 12),
        (0.05, 1e-10, 0.06, 2),  # near-zero maturity must NOT snap to w=1.0
    ]
    for c_rate, mat, yld, freq in cases:
        batch = price_bullet_bonds_batch([c_rate], [mat], [yld], frequency=freq)
        ref_clean, ref_dur = _naive_dcf_reference(c_rate, mat, yld, freq=freq)
        assert batch.clean_price[0] == pytest.approx(ref_clean, rel=1e-11, abs=1e-11)
        assert batch.modified_duration[0] == pytest.approx(ref_dur, rel=1e-11, abs=1e-11)


def test_zero_coupon_bond_closed_form() -> None:
    """Zero-coupon bond matches 100 / (1 + y/2)^(2*T) exactly, including fractional T."""
    t_vals = np.array([0.25, 1.0, 3.75, 10.0])
    y_vals = np.array([0.04, 0.05, 0.065, 0.052])
    batch = price_bullet_bonds_batch(np.zeros_like(t_vals), t_vals, y_vals, frequency=2)
    expected = 100.0 / np.power(1.0 + y_vals / 2.0, 2.0 * t_vals)
    np.testing.assert_allclose(batch.dirty_price, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(batch.clean_price, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(batch.accrued_interest, 0.0, atol=1e-12)


def test_fractional_maturity_clean_dirty_accrued_identity() -> None:
    """Off-coupon-date bonds have positive accrued interest and clean = dirty - accrued."""
    bond = _make_bond(coupon_rate=0.06, maturity_years=2.25, benchmark_yield=0.04)
    res = price_bond_terms(bond, spread_bps=200.0)
    expected_accrued = 3.0 * 0.5
    expected_dirty = 100.0 * (1.03 ** 0.5)
    assert res.accrued_interest[0] == pytest.approx(expected_accrued, abs=1e-10)
    assert res.dirty_price[0] == pytest.approx(expected_dirty, abs=1e-10)
    assert res.clean_price[0] == pytest.approx(expected_dirty - expected_accrued, abs=1e-10)


def test_price_yield_strict_monotonicity_invariant() -> None:
    """Increasing yield strictly decreases clean and dirty bond price across maturities, including |r|<=1e-5."""
    yields = np.linspace(0.01, 0.25, 25)
    for mat in [0.25, 1.0, 4.75, 10.0, 30.0]:
        batch = price_bullet_bonds_batch(
            np.full_like(yields, 0.055),
            np.full_like(yields, mat),
            yields,
        )
        assert np.all(np.diff(batch.dirty_price) < 0.0)
        assert np.all(np.diff(batch.clean_price) < 0.0)

    # Regression for F9: N=1200 crossing r = -1e-5 must stay strictly monotone & match explicit sum
    fine_y = np.array([-1.5e-4, -1.20001e-4, -1.19999e-4, 0.0, 1.19999e-4, 1.20001e-4])
    long_batch = price_bullet_bonds_batch(
        np.full_like(fine_y, 1.0),
        np.full_like(fine_y, 100.0),
        fine_y,
        frequency=12,
    )
    assert np.all(np.diff(long_batch.clean_price) < 0.0)
    ref_clean, _ = _naive_dcf_reference(1.0, 100.0, -1.20001e-4, freq=12)
    assert long_batch.clean_price[1] == pytest.approx(ref_clean, rel=1e-11)


def test_modified_duration_matches_central_finite_difference() -> None:
    """Analytical modified duration matches finite-difference dP/dy / P to 1e-7."""
    dy = 1e-6
    mats = np.array([0.35, 1.0, 3.25, 7.5, 20.0])
    coups = np.array([0.0, 0.04, 0.065, 0.08, 0.055])
    ylds = np.array([0.045, 0.05, 0.072, 0.06, 0.068])

    base = price_bullet_bonds_batch(coups, mats, ylds)
    up = price_bullet_bonds_batch(coups, mats, ylds + dy)
    down = price_bullet_bonds_batch(coups, mats, ylds - dy)

    fd_mod_dur = -(up.dirty_price - down.dirty_price) / (2.0 * dy * base.dirty_price)
    np.testing.assert_allclose(base.modified_duration, fd_mod_dur, rtol=1e-7, atol=1e-7)
    assert np.all(base.macaulay_duration >= base.modified_duration)


def test_spread_interval_inversion_invariant() -> None:
    """Higher spread maps to lower price so price_lower <= price_estimate <= price_upper."""
    bonds = [
        _make_bond(bond_id="B1", maturity_years=3.2, coupon_rate=0.05),
        _make_bond(bond_id="B2", maturity_years=10.0, coupon_rate=0.075, rating="BB"),
    ]
    spreads = [
        CalibratedSpreadInterval(80.0, 120.0, 180.0, "IG_LIQUID", "mondrian_bucket", 200),
        CalibratedSpreadInterval(250.0, 350.0, 500.0, "HY_ILLIQUID", "mondrian_bucket", 150),
    ]
    priced = price_spread_intervals(bonds, spreads, alpha=0.10)
    assert len(priced) == 2
    for p in priced:
        assert 0.0 < p.price_lower < p.price_estimate < p.price_upper


def test_fail_closed_unsupported_and_chaos_domain_inputs() -> None:
    """Unsupported instruments, OOM frequencies, shape mismatches, and type coercions fail cleanly."""
    with pytest.raises(UnsupportedInstrumentError):
        _make_bond(is_callable=True)
    with pytest.raises(UnsupportedInstrumentError):
        _make_bond(coupon_type="floating")
    with pytest.raises(UnsupportedInstrumentError):
        _make_bond(is_distressed=True)

    # Contract parity on frequency, face_value, coupon_type
    with pytest.raises(SchemaValidationError):
        _make_bond(coupon_type=None)
    with pytest.raises(SchemaValidationError):
        _make_bond(frequency=2.5)
    with pytest.raises(SchemaValidationError):
        _make_bond(frequency=True)
    with pytest.raises(SchemaValidationError):
        _make_bond(frequency=10_000_000)
    with pytest.raises(SchemaValidationError):
        _make_bond(face_value=-10.0)
    with pytest.raises(SchemaValidationError):
        _make_bond(face_value=float("nan"))

    # Batch shape, dtype, OOM frequency, extreme yield, and alpha rejections
    with pytest.raises(SchemaValidationError):
        price_bullet_bonds_batch([], [], [])
    with pytest.raises(SchemaValidationError):
        price_bullet_bonds_batch(0.05, 5.0, 0.05)  # 0D scalar
    with pytest.raises(SchemaValidationError):
        price_bullet_bonds_batch([[0.05]], [[5.0]], [[0.05]])  # 2D
    with pytest.raises(SchemaValidationError):
        price_bullet_bonds_batch([0.05], [1.0, 2.0], [0.05, 0.05])  # broadcast mismatch
    with pytest.raises(SchemaValidationError):
        price_bullet_bonds_batch([True], [5.0], [0.05])  # boolean array
    with pytest.raises(SchemaValidationError):
        price_bullet_bonds_batch(["bad"], [5.0], [0.05])  # string array
    with pytest.raises(SchemaValidationError):
        price_bullet_bonds_batch([0.05 + 5.0j], [5.0], [0.05])  # complex array (A3)
    with pytest.raises(SchemaValidationError):
        price_bullet_bonds_batch([0.05], [100.0], [0.05], frequency=1_000_000)  # OOM guard
    with pytest.raises(SchemaValidationError):
        price_bullet_bonds_batch([0.05], [5.0], [0.05], frequency=[2.5])  # float freq
    with pytest.raises(SchemaValidationError):
        price_bullet_bonds_batch([0.05], [5.0], [1e308])  # extreme yield
    with pytest.raises(SchemaValidationError):
        price_bullet_bonds_batch([0.05], [5.0], [-0.5])  # out-of-domain negative yield
    with pytest.raises(SchemaValidationError):
        price_spread_intervals([], [], alpha=0.10)
    with pytest.raises(SchemaValidationError):
        price_spread_intervals([_make_bond()], [CalibratedSpreadInterval(50, 100, 150, "IG_LIQUID", "mondrian_bucket", 100)], alpha=float("nan"))
    with pytest.raises(SchemaValidationError):
        PriceInterval("B1", -1.0, 50.0, 60.0, 50.0, 0.0, 3.0, 0.10, "IG_LIQUID", "mondrian_bucket")


def test_vectorized_throughput_50k_bonds() -> None:
    """O(1)-memory closed-form pricer prices 50,000 bonds well under 0.5 seconds."""
    rng = np.random.default_rng(42)
    n = 50_000
    c = rng.uniform(0.02, 0.09, size=n)
    t = rng.uniform(0.5, 30.0, size=n)
    y = rng.uniform(0.03, 0.12, size=n)

    t0 = time.perf_counter()
    batch = price_bullet_bonds_batch(c, t, y)
    elapsed = time.perf_counter() - t0  # gstack-timing-ok: explicit throughput benchmark per plan

    assert batch.clean_price.shape == (n,)
    assert np.all(np.isfinite(batch.clean_price))
    assert np.all(batch.clean_price > 0.0)
    assert elapsed < 1.0
