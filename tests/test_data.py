"""Tests for macro anchors, Mondrian bucketing, strict --eval-csv schema, and DGP splits."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from yubi_valuation.contracts import SchemaValidationError, UnsupportedInstrumentError
from yubi_valuation.data import (
    REQUIRED_EVAL_COLUMNS,
    assign_mondrian_bucket,
    extract_features,
    generate_benchmark_dataset,
    load_eval_csv,
    load_macro_anchors,
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _write_csv(path: Path, header: list[str], rows: list[list[str]], bom: bool = False) -> Path:
    lines = [",".join(header)] + [",".join(r) for r in rows]
    encoding = "utf-8-sig" if bom else "utf-8"
    path.write_text("\n".join(lines) + "\n", encoding=encoding)
    return path


def test_load_macro_anchors_and_curve_interpolation() -> None:
    anchors = load_macro_anchors(_repo_root())
    assert anchors.snapshot_date == "2026-12-04"
    assert anchors.oas_by_rating_bps["BBB"] == pytest.approx(122.0)
    assert anchors.curve_tenors[0] == pytest.approx(0.25)


def test_assign_mondrian_bucket_canonical_partitions_and_nan_rejection() -> None:
    assert assign_mondrian_bucket("AAA", 2.0, 10.0, 500.0) == "IG_LIQUID"
    assert assign_mondrian_bucket("BBB-", 20.0, 10.0, 500.0) == "IG_ILLIQUID"
    assert assign_mondrian_bucket("BB+", 3.0, 40.0, 500.0) == "HY_ILLIQUID"
    assert assign_mondrian_bucket("B", 2.0, 15.0, 150.0) == "HY_ILLIQUID"
    assert assign_mondrian_bucket("BB", 2.0, 15.0, 500.0) == "HY_LIQUID"
    with pytest.raises(SchemaValidationError):
        assign_mondrian_bucket("AAA", float("nan"), 10.0, 500.0)


def test_eval_csv_valid_bom_and_na_rejection(tmp_path: Path) -> None:
    """Valid UTF-8 and UTF-8-BOM CSVs load cleanly; literal 'NA' and underscore floats fail closed."""
    valid_row = ["BOND-1", "0.055", "5.0", "BBB+", "industrials", "10", "500", "18.5", "0.049", "fixed", "false", "false"]
    csv_file = _write_csv(tmp_path / "valid_bom.csv", list(REQUIRED_EVAL_COLUMNS), [valid_row], bom=True)
    bonds = load_eval_csv(csv_file)
    assert len(bonds) == 1
    assert bonds[0].rating == "BBB"

    na_row = ["BOND-2", "0.055", "5.0", "NA", "industrials", "10", "500", "18.5", "0.049", "fixed", "false", "false"]
    with pytest.raises(SchemaValidationError):
        load_eval_csv(_write_csv(tmp_path / "na_rating.csv", list(REQUIRED_EVAL_COLUMNS), [na_row]))

    underscore_row = ["BOND-3", "0.05_5", "5.0", "BBB", "industrials", "10", "500", "18.5", "0.049", "fixed", "false", "false"]
    with pytest.raises(SchemaValidationError):
        load_eval_csv(_write_csv(tmp_path / "under.csv", list(REQUIRED_EVAL_COLUMNS), [underscore_row]))


def test_eval_csv_rejects_nul_bytes_ragged_rows_duplicates_and_unsupported(tmp_path: Path) -> None:
    base = ["BOND-1", "0.055", "5.0", "BBB", "industrials", "10", "500", "18.5", "0.049", "fixed", "false", "false"]

    # NUL byte injection attempt (must never reach C parser)
    nul_path = tmp_path / "nul.csv"
    nul_path.write_bytes((",".join(REQUIRED_EVAL_COLUMNS) + "\n" + ",".join(base[:-3] + ["fixed\x00floating", "false", "false"]) + "\n").encode("utf-8"))
    with pytest.raises(SchemaValidationError):
        load_eval_csv(nul_path)

    # Extra field in row (ragged row) -> SchemaValidationError
    ragged = tmp_path / "ragged.csv"
    ragged.write_text(",".join(REQUIRED_EVAL_COLUMNS) + "\n" + ",".join(base + ["EXTRA"]) + "\n", encoding="utf-8")
    with pytest.raises(SchemaValidationError):
        load_eval_csv(ragged)

    # Duplicate bond_id -> SchemaValidationError
    with pytest.raises(SchemaValidationError):
        load_eval_csv(_write_csv(tmp_path / "dup_id.csv", list(REQUIRED_EVAL_COLUMNS), [base, base]))

    # Extra column (e.g. frequency/day_count) -> SchemaValidationError fail-closed (F5)
    extra_col = _write_csv(tmp_path / "extra.csv", list(REQUIRED_EVAL_COLUMNS) + ["frequency"], [base + ["4"]])
    with pytest.raises(SchemaValidationError):
        load_eval_csv(extra_col)

    # Quoted multiline sector without formula prefix is valid CSV (F4)
    multi_row = list(base)
    multi_row[4] = '"utilities"'
    assert len(load_eval_csv(_write_csv(tmp_path / "quoted.csv", list(REQUIRED_EVAL_COLUMNS), [multi_row]))) == 1

    # Formula-prefix sector / control char -> SchemaValidationError (F7)
    formula_row = list(base)
    formula_row[4] = "=CMD|calc"
    with pytest.raises(SchemaValidationError):
        load_eval_csv(_write_csv(tmp_path / "formula.csv", list(REQUIRED_EVAL_COLUMNS), [formula_row]))

    # Header-only -> SchemaValidationError
    with pytest.raises(SchemaValidationError):
        load_eval_csv(_write_csv(tmp_path / "empty_rows.csv", list(REQUIRED_EVAL_COLUMNS), []))

    # Missing column -> SchemaValidationError
    with pytest.raises(SchemaValidationError):
        load_eval_csv(_write_csv(tmp_path / "missing_col.csv", list(REQUIRED_EVAL_COLUMNS[:-1]), [base[:-1]]))

    # Duplicate header -> SchemaValidationError
    with pytest.raises(SchemaValidationError):
        load_eval_csv(_write_csv(tmp_path / "dup_hdr.csv", list(REQUIRED_EVAL_COLUMNS) + ["rating"], [base + ["BBB"]]))

    # Empty coupon_type -> SchemaValidationError (parity with BondTerms)
    empty_ct = list(base)
    empty_ct[9] = ""
    with pytest.raises(SchemaValidationError):
        load_eval_csv(_write_csv(tmp_path / "empty_ct.csv", list(REQUIRED_EVAL_COLUMNS), [empty_ct]))

    # Ambiguous boolean -> SchemaValidationError
    ambig_bool = list(base)
    ambig_bool[10] = "0"
    with pytest.raises(SchemaValidationError):
        load_eval_csv(_write_csv(tmp_path / "ambig_bool.csv", list(REQUIRED_EVAL_COLUMNS), [ambig_bool]))

    # Callable, Floating, Distressed -> UnsupportedInstrumentError
    for idx, val, name in [(10, "true", "callable"), (9, "floating", "floating"), (11, "true", "distressed")]:
        bad = list(base)
        bad[idx] = val
        with pytest.raises(UnsupportedInstrumentError):
            load_eval_csv(_write_csv(tmp_path / f"{name}.csv", list(REQUIRED_EVAL_COLUMNS), [bad]))


def test_benchmark_dgp_splits_bucket_counts_and_no_coupon_leakage() -> None:
    anchors = load_macro_anchors(_repo_root())
    d1 = generate_benchmark_dataset(anchors, seed=42, n_total=4000)
    d2 = generate_benchmark_dataset(anchors, seed=42, n_total=4000)

    np.testing.assert_array_equal(d1.true_spread_bps, d2.true_spread_bps)
    np.testing.assert_array_equal(d1.true_clean_price, d2.true_clean_price)
    assert np.all(np.diff(d1.time_index) == 1)

    in_reg = d1.true_spread_bps[d1.splits == "holdout_in_regime"]
    shifted = d1.true_spread_bps[d1.splits == "holdout_shifted"]
    assert np.mean(shifted) > np.mean(in_reg)

    # All 4 calibration buckets must be well-populated (>= 100) at default n_total=4000
    feats = extract_features(d1.bonds)
    calib_mask = d1.splits == "calib"
    calib_buckets = [b for b, m in zip(feats.mondrian_buckets, calib_mask) if m]
    counts = Counter(calib_buckets)
    assert len(counts) == 4
    assert all(c >= 100 for c in counts.values()), f"Underpopulated calib bucket: {counts}"

    # Verify coupon_rate - benchmark_yield does not leak residual/regime spread beyond rating OAS
    sh_mask = d1.splits == "holdout_shifted"
    sh_bonds = [b for b, m in zip(d1.bonds, sh_mask) if m]
    sh_coupons = np.array([b.coupon_rate for b in sh_bonds])
    sh_bench = np.array([b.benchmark_yield for b in sh_bonds])
    sh_oas = np.array([anchors.oas_by_rating_bps[b.rating] for b in sh_bonds])
    residual_spread = d1.true_spread_bps[sh_mask] - sh_oas
    corr = abs(np.corrcoef((sh_coupons - sh_bench), residual_spread)[0, 1])
    assert corr < 0.15, f"Suspicious coupon-residual-spread leakage correlation: {corr:.3f}"
