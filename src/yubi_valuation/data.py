"""Data layer: frozen macro anchors, strict --eval-csv schema, DGP, and features."""

from __future__ import annotations

import csv
import json
import math
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from yubi_valuation.contracts import (
    CANONICAL_RATING_ALIASES,
    MAX_STRING_LEN,
    BondTerms,
    FeatureFrame,
    SchemaValidationError,
    UnsupportedInstrumentError,
    ValuationError,
    has_control_chars,
    is_integral_number,
    is_real_number,
)
from yubi_valuation.pricer import BPS_PER_UNIT, price_bullet_bonds_batch

REQUIRED_EVAL_COLUMNS: tuple[str, ...] = (
    "bond_id",
    "coupon_rate",
    "maturity_years",
    "rating",
    "sector",
    "days_since_last_trade",
    "issue_size_mm",
    "bid_ask_proxy",
    "benchmark_yield",
    "coupon_type",
    "is_callable",
    "is_distressed",
)

RATING_ORDER: dict[str, int] = {
    "AAA": 0,
    "AA": 1,
    "A": 2,
    "BBB": 3,
    "BB": 4,
    "B": 5,
}

IG_RATINGS = frozenset({"AAA", "AA", "A", "BBB"})

SECTOR_SPREAD_PREMIUM_BPS: dict[str, float] = {
    "utilities": -8.0,
    "healthcare": -4.0,
    "consumer": 4.0,
    "industrials": 8.0,
    "tech": 10.0,
    "financials": 16.0,
    "energy": 24.0,
}

SECTOR_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(sorted(SECTOR_SPREAD_PREMIUM_BPS))}
UNKNOWN_SECTOR_CODE = len(SECTOR_INDEX)

MAX_EVAL_ROWS = 200_000
MAX_EVAL_COLUMNS = 64
MAX_EVAL_FILE_BYTES = 64 * 1024 * 1024  # 64 MB cap before parsing

# Observable illiquidity thresholds shared identically across train, calib, and eval
ILLIQUID_DAYS_THRESHOLD = 14.0
ILLIQUID_BID_ASK_THRESHOLD_BPS = 35.0
ILLIQUID_ISSUE_SIZE_THRESHOLD_MM = 250.0


@dataclass(frozen=True)
class MacroAnchors:
    """Dated macro anchor snapshot loaded from data/anchors/."""

    snapshot_date: str
    schema_version: str
    oas_by_rating_bps: dict[str, float]
    curve_tenors: np.ndarray
    curve_yields: np.ndarray


@dataclass(frozen=True)
class BenchmarkDataset:
    """Chronological + regime-shifted dataset for training, calibration, and evaluation."""

    bonds: tuple[BondTerms, ...]
    true_spread_bps: np.ndarray
    true_clean_price: np.ndarray
    splits: np.ndarray  # "train" | "calib" | "holdout_in_regime" | "holdout_shifted"
    time_index: np.ndarray


# ---------------------------------------------------------------------------
# 1. Anchors
# ---------------------------------------------------------------------------

def _parse_anchor_float(raw: str | None, field: str, path: Path, row_num: int) -> float:
    if raw is None or not raw.strip() or "_" in raw:
        raise ValuationError(
            what=f"Missing or invalid float '{raw}' for '{field}' in anchor {path.name} row {row_num}.",
            fix=f"Ensure anchor CSV {path.name} has finite numeric values in '{field}'.",
        )
    try:
        val = float(raw.strip())
    except ValueError as exc:
        raise ValuationError(
            what=f"Non-numeric '{raw}' for '{field}' in anchor {path.name} row {row_num}.",
            fix=f"Fix numeric formatting in {path.name}.",
        ) from exc
    if not math.isfinite(val):
        raise ValuationError(
            what=f"Non-finite '{raw}' for '{field}' in anchor {path.name} row {row_num}.",
            fix=f"Replace NaN/Inf in {path.name} with finite market quotes.",
        )
    return val


def load_macro_anchors(project_root: Path) -> MacroAnchors:
    """Load and validate frozen FRED OAS and US Treasury curve anchor CSVs."""
    anchors_dir = (project_root / "data" / "anchors").resolve()
    manifest_path = (anchors_dir / "manifest.json").resolve()
    if not manifest_path.is_relative_to(anchors_dir) or not manifest_path.is_file():
        raise ValuationError(
            what=f"Anchor manifest missing or escapes directory at {manifest_path}.",
            fix="Ensure data/anchors/manifest.json exists inside data/anchors/.",
        )

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValuationError(
            what=f"Invalid anchor manifest JSON: {exc}",
            fix="Restore valid JSON in data/anchors/manifest.json.",
        ) from exc

    if not isinstance(manifest, dict):
        raise ValuationError(
            what="Anchor manifest root must be a JSON object.",
            fix="Restore valid manifest object in data/anchors/manifest.json.",
        )

    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ValuationError(
            what="Anchor manifest missing 'files' mapping.",
            fix="Restore 'files' mapping in data/anchors/manifest.json.",
        )

    oas_name = files.get("fred_oas_by_rating")
    curve_name = files.get("ust_par_curve")
    if not isinstance(oas_name, str) or not isinstance(curve_name, str) or Path(oas_name).is_absolute() or Path(curve_name).is_absolute():
        raise ValuationError(
            what="Anchor manifest missing valid relative 'fred_oas_by_rating' or 'ust_par_curve'.",
            fix="Restore valid relative filenames in data/anchors/manifest.json.",
        )

    oas_path = (anchors_dir / oas_name).resolve()
    curve_path = (anchors_dir / curve_name).resolve()
    for path in (oas_path, curve_path):
        if not path.is_relative_to(anchors_dir) or not path.is_file():
            raise ValuationError(
                what=f"Invalid or missing anchor file: {path}",
                fix="Keep valid anchor CSVs strictly inside data/anchors/.",
            )

    oas_by_rating: dict[str, float] = {}
    try:
        with oas_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or "rating" not in reader.fieldnames or "oas_bps" not in reader.fieldnames:
                raise ValuationError(
                    what=f"Anchor {oas_path.name} missing required 'rating'/'oas_bps' headers.",
                    fix="Ensure fred_oas_by_rating CSV includes rating and oas_bps columns.",
                )
            for idx, row in enumerate(reader, start=2):
                if None in row:
                    raise ValuationError(
                        what=f"Malformed extra column in {oas_path.name} row {idx}.",
                        fix="Fix CSV column alignment in fred_oas_by_rating.",
                    )
                raw_rating = row["rating"]
                if not isinstance(raw_rating, str) or not raw_rating.strip():
                    raise ValuationError(what=f"Empty rating in {oas_path.name} row {idx}.", fix="Fill rating column.")
                rating = raw_rating.strip().upper()
                if rating in oas_by_rating:
                    raise ValuationError(
                        what=f"Duplicate rating '{rating}' in {oas_path.name}.",
                        fix="Keep exactly one row per rating AAA..B.",
                    )
                oas_val = _parse_anchor_float(row["oas_bps"], "oas_bps", oas_path, idx)
                if oas_val < 0.0 or oas_val > 5000.0:
                    raise ValuationError(
                        what=f"Out-of-domain oas_bps={oas_val} in {oas_path.name} row {idx}.",
                        fix="Provide OAS spread in [0, 5000] bps.",
                    )
                oas_by_rating[rating] = oas_val
    except ValuationError:
        raise
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise ValuationError(what=f"Failed reading {oas_path.name}: {exc}", fix="Ensure valid UTF-8 CSV.") from exc

    missing_ratings = set(RATING_ORDER) - set(oas_by_rating)
    if missing_ratings:
        raise ValuationError(
            what=f"FRED OAS anchor missing ratings: {sorted(missing_ratings)}",
            fix="Ensure fred_oas_by_rating CSV contains AAA, AA, A, BBB, BB, B.",
        )

    tenors: list[float] = []
    yields: list[float] = []
    seen_tenors: set[float] = set()
    try:
        with curve_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or "tenor_years" not in reader.fieldnames or "par_yield_decimal" not in reader.fieldnames:
                raise ValuationError(
                    what=f"Anchor {curve_path.name} missing required 'tenor_years'/'par_yield_decimal' headers.",
                    fix="Ensure ust_par_curve CSV includes tenor_years and par_yield_decimal columns.",
                )
            for idx, row in enumerate(reader, start=2):
                if None in row:
                    raise ValuationError(
                        what=f"Malformed extra column in {curve_path.name} row {idx}.",
                        fix="Fix CSV column alignment in ust_par_curve.",
                    )
                tenor = _parse_anchor_float(row["tenor_years"], "tenor_years", curve_path, idx)
                yld = _parse_anchor_float(row["par_yield_decimal"], "par_yield_decimal", curve_path, idx)
                if tenor <= 0.0 or tenor > 100.0:
                    raise ValuationError(
                        what=f"Invalid tenor_years={tenor} in {curve_path.name} row {idx}.",
                        fix="Ensure 0 < tenor_years <= 100.",
                    )
                if tenor in seen_tenors:
                    raise ValuationError(
                        what=f"Duplicate tenor_years={tenor} in {curve_path.name}.",
                        fix="Provide unique tenor_years rows.",
                    )
                if not (-0.05 <= yld <= 0.50):
                    raise ValuationError(
                        what=f"Out-of-domain par_yield_decimal={yld} in {curve_path.name} row {idx}.",
                        fix="Provide par yield decimal in [-0.05, 0.50].",
                    )
                seen_tenors.add(tenor)
                tenors.append(tenor)
                yields.append(yld)
    except ValuationError:
        raise
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise ValuationError(what=f"Failed reading {curve_path.name}: {exc}", fix="Ensure valid UTF-8 CSV.") from exc

    if len(tenors) < 2:
        raise ValuationError(
            what="Treasury curve anchor must have at least 2 tenors.",
            fix="Ensure ust_par_curve CSV contains >= 2 tenor rows.",
        )

    order = np.argsort(tenors)
    return MacroAnchors(
        snapshot_date=str(manifest.get("snapshot_date", "unknown")),
        schema_version=str(manifest.get("schema_version", "1.0.0")),
        oas_by_rating_bps=oas_by_rating,
        curve_tenors=np.array(tenors, dtype=np.float64)[order],
        curve_yields=np.array(yields, dtype=np.float64)[order],
    )


def interpolate_benchmark_yield(maturity_years: np.ndarray | float, anchors: MacroAnchors) -> np.ndarray:
    """Piecewise-linear interpolation on the frozen US Treasury curve (clamped at ends)."""
    mat = np.asarray(maturity_years, dtype=np.float64)
    return np.interp(mat, anchors.curve_tenors, anchors.curve_yields)


# ---------------------------------------------------------------------------
# 2. Canonical Bucketing & Features
# ---------------------------------------------------------------------------

def canonicalize_rating(raw_rating: str, row_idx: int | None = None) -> str:
    """Normalize rating notch (e.g. BBB+ -> BBB) or fail closed on unsupported/NR."""
    if not isinstance(raw_rating, str):
        raise SchemaValidationError(
            what=f"Invalid rating type: {type(raw_rating).__name__}.",
            fix="Provide string rating in AAA, AA(+/-), A(+/-), BBB(+/-), BB(+/-), B(+/-).",
        )
    cleaned = raw_rating.strip().upper()
    if cleaned not in CANONICAL_RATING_ALIASES:
        ctx = {"rating": raw_rating}
        if row_idx is not None:
            ctx["row_number"] = row_idx
        raise SchemaValidationError(
            what=f"Unsupported or unknown credit rating '{raw_rating}'.",
            fix="Use standard rating in AAA, AA(+/-), A(+/-), BBB(+/-), BB(+/-), B(+/-).",
            context=ctx,
        )
    return CANONICAL_RATING_ALIASES[cleaned]


def assign_mondrian_bucket(
    rating: str,
    days_since_last_trade: float,
    bid_ask_proxy: float,
    issue_size_mm: float,
) -> str:
    """Single canonical Mondrian partition shared across train, calib, and eval."""
    canon = canonicalize_rating(rating)
    for name, val in (
        ("days_since_last_trade", days_since_last_trade),
        ("bid_ask_proxy", bid_ask_proxy),
        ("issue_size_mm", issue_size_mm),
    ):
        if not is_real_number(val) or not math.isfinite(float(val)):
            raise SchemaValidationError(
                what=f"Non-finite or invalid '{name}' in assign_mondrian_bucket.",
                fix=f"Provide finite numeric '{name}'.",
            )
    if days_since_last_trade < 0.0 or bid_ask_proxy < 0.0 or issue_size_mm <= 0.0:
        raise SchemaValidationError(
            what="Out-of-domain liquidity proxy passed to assign_mondrian_bucket.",
            fix="Ensure days_since_last_trade >= 0, bid_ask_proxy >= 0, and issue_size_mm > 0.",
        )

    tier = "IG" if canon in IG_RATINGS else "HY"
    is_illiquid = (
        days_since_last_trade >= ILLIQUID_DAYS_THRESHOLD
        or bid_ask_proxy >= ILLIQUID_BID_ASK_THRESHOLD_BPS
        or issue_size_mm < ILLIQUID_ISSUE_SIZE_THRESHOLD_MM
    )
    return f"{tier}_{'ILLIQUID' if is_illiquid else 'LIQUID'}"


FEATURE_NAMES: tuple[str, ...] = (
    "coupon_rate",
    "maturity_years",
    "rating_ordinal",
    "sector_code",
    "log_days_since_last_trade",
    "log_issue_size_mm",
    "bid_ask_proxy",
    "benchmark_yield",
    "is_hy",
    "illiquidity_score",
)


def extract_features(bonds: Sequence[BondTerms]) -> FeatureFrame:
    """Convert validated BondTerms into a leak-free FeatureFrame."""
    bond_ids: list[str] = []
    rows: list[tuple[float, ...]] = []
    buckets: list[str] = []

    for b in bonds:
        canon_rating = canonicalize_rating(b.rating)
        rating_ord = float(RATING_ORDER[canon_rating])
        is_hy = 0.0 if canon_rating in IG_RATINGS else 1.0
        sector_code = float(SECTOR_INDEX.get(b.sector.strip().lower(), UNKNOWN_SECTOR_CODE))
        log_days = math.log1p(b.days_since_last_trade)
        log_size = math.log1p(b.issue_size_mm)
        illiq_score = (
            0.45 * min(b.days_since_last_trade / 30.0, 3.0)
            + 0.35 * min(b.bid_ask_proxy / 50.0, 3.0)
            + 0.20 * min(300.0 / max(b.issue_size_mm, 25.0), 3.0)
        )
        bucket = assign_mondrian_bucket(
            canon_rating,
            b.days_since_last_trade,
            b.bid_ask_proxy,
            b.issue_size_mm,
        )
        bond_ids.append(b.bond_id)
        buckets.append(bucket)
        rows.append(
            (
                b.coupon_rate,
                b.maturity_years,
                rating_ord,
                sector_code,
                log_days,
                log_size,
                b.bid_ask_proxy,
                b.benchmark_yield,
                is_hy,
                illiq_score,
            )
        )

    return FeatureFrame(
        bond_ids=tuple(bond_ids),
        feature_names=FEATURE_NAMES,
        rows=tuple(rows),
        mondrian_buckets=tuple(buckets),
    )


# ---------------------------------------------------------------------------
# 3. Strict Versioned --eval-csv Schema Parser (Streaming, NUL-safe, BOM-safe)
# ---------------------------------------------------------------------------

def _parse_strict_bool(raw: str, field: str, row_num: int) -> bool:
    val = raw.strip().lower()
    if val == "false":
        return False
    if val == "true":
        return True
    raise SchemaValidationError(
        what=f"Invalid boolean '{raw}' for '{field}' at CSV row {row_num}.",
        fix=f"Set '{field}' to exact 'false' (or 'true' for unsupported flags).",
        context={"row_number": row_num, "field": field, "value": raw},
    )


def _parse_strict_float(raw: str, field: str, row_num: int) -> float:
    cleaned = raw.strip()
    if (
        not cleaned
        or "_" in cleaned
        or len(cleaned) > 64
        or cleaned.lower() in {"na", "n/a", "nan", "null", "none", "inf", "-inf", "+inf"}
    ):
        raise SchemaValidationError(
            what=f"Missing or invalid numeric value '{raw}' for '{field}' at CSV row {row_num}.",
            fix=f"Provide a finite decimal number for '{field}' at row {row_num}.",
            context={"row_number": row_num, "field": field},
        )
    try:
        val = float(cleaned)
    except ValueError as exc:
        raise SchemaValidationError(
            what=f"Non-numeric value '{raw}' for '{field}' at CSV row {row_num}.",
            fix=f"Provide a valid numeric value for '{field}'.",
            context={"row_number": row_num, "field": field},
        ) from exc
    if not math.isfinite(val):
        raise SchemaValidationError(
            what=f"Non-finite value '{raw}' for '{field}' at CSV row {row_num}.",
            fix=f"Ensure '{field}' is finite.",
            context={"row_number": row_num, "field": field},
        )
    return val


def load_eval_csv(
    csv_path: Path,
    max_rows: int = MAX_EVAL_ROWS,
    max_file_bytes: int = MAX_EVAL_FILE_BYTES,
) -> list[BondTerms]:
    """Load and strictly validate an external evaluation CSV via true streaming csv.reader."""
    if "\x00" in str(csv_path):
        raise SchemaValidationError(
            what="NUL byte detected in --eval-csv path.",
            fix="Provide a clean CSV file path without control characters.",
        )
    if csv_path.is_symlink():
        raise SchemaValidationError(
            what=f"Refusing to read evaluation CSV from symlink: {csv_path}",
            fix="Provide a regular CSV file path via --eval-csv <path>.",
            context={"eval_csv": str(csv_path)},
        )
    if not csv_path.exists() or not csv_path.is_file():
        raise SchemaValidationError(
            what=f"Evaluation CSV not found: {csv_path}",
            fix="Provide a valid CSV path via --eval-csv <path>.",
            context={"eval_csv": str(csv_path)},
        )
    try:
        fd = os.open(csv_path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as exc:
        raise SchemaValidationError(
            what=f"Cannot open evaluation CSV {csv_path}: {exc}",
            fix="Check file permissions and ensure --eval-csv points to a readable regular file.",
            context={"eval_csv": str(csv_path)},
        ) from exc

    bonds: list[BondTerms] = []
    seen_bond_ids: set[str] = set()

    try:
        with os.fdopen(fd, "r", encoding="utf-8-sig", newline="") as handle:
            st = os.fstat(handle.fileno())
            if not stat.S_ISREG(st.st_mode):
                raise SchemaValidationError(
                    what=f"Evaluation CSV must be a regular file: {csv_path}",
                    fix="Provide a regular UTF-8 CSV file via --eval-csv <path>.",
                    context={"eval_csv": str(csv_path)},
                )
            if st.st_size == 0:
                raise SchemaValidationError(
                    what=f"Evaluation CSV is empty (0 bytes): {csv_path}",
                    fix="Provide a non-empty CSV with the required schema header and >= 1 row.",
                    context={"eval_csv": str(csv_path)},
                )
            if st.st_size > max_file_bytes:
                raise SchemaValidationError(
                    what=f"Evaluation CSV exceeds maximum allowed size ({max_file_bytes} bytes).",
                    fix=f"Split the evaluation CSV into files <= {max_file_bytes // (1024 * 1024)} MB.",
                    context={"file_bytes": st.st_size, "max_file_bytes": max_file_bytes},
                )
            reader = csv.reader(handle)
            raw_header = next(reader, None)
            if not raw_header:
                raise SchemaValidationError(
                    what=f"Evaluation CSV has no header row: {csv_path}",
                    fix=f"Include exact schema columns: {', '.join(REQUIRED_EVAL_COLUMNS)}.",
                )
            if len(raw_header) > MAX_EVAL_COLUMNS:
                raise SchemaValidationError(
                    what=f"Evaluation CSV header exceeds {MAX_EVAL_COLUMNS} columns ({len(raw_header)}).",
                    fix=f"Provide exact 12-column schema: {', '.join(REQUIRED_EVAL_COLUMNS)}.",
                )
            header = [col.strip() for col in raw_header]
            if any(not col for col in header):
                raise SchemaValidationError(
                    what="Blank column name found in evaluation CSV header.",
                    fix="Name all columns cleanly and remove trailing empty columns.",
                )
            if len(header) != len(set(header)):
                raise SchemaValidationError(
                    what="Duplicate column names found in evaluation CSV header.",
                    fix="Remove duplicate column headers and retry.",
                )

            missing_cols = [col for col in REQUIRED_EVAL_COLUMNS if col not in header]
            if missing_cols:
                raise SchemaValidationError(
                    what=f"Evaluation CSV missing required columns: {missing_cols}",
                    fix=f"Include exact schema columns: {', '.join(REQUIRED_EVAL_COLUMNS)}.",
                    context={"missing_columns": missing_cols},
                )
            extra_cols = [col for col in header if col not in REQUIRED_EVAL_COLUMNS]
            if extra_cols:
                raise SchemaValidationError(
                    what=f"Unexpected columns in evaluation CSV: {extra_cols} (fail-closed to avoid silent feature/convention loss).",
                    fix=f"Provide exact 12-column schema: {', '.join(REQUIRED_EVAL_COLUMNS)}.",
                    context={"unexpected_columns": extra_cols},
                )

            col_idx = {col: header.index(col) for col in REQUIRED_EVAL_COLUMNS}
            expected_len = len(header)

            for row_num, row in enumerate(reader, start=2):
                if len(bonds) >= max_rows:
                    raise SchemaValidationError(
                        what=f"Evaluation CSV exceeds maximum allowed rows ({max_rows}).",
                        fix=f"Split the evaluation CSV into batches of <= {max_rows} rows.",
                        context={"max_rows": max_rows},
                    )
                if len(row) != expected_len:
                    raise SchemaValidationError(
                        what=f"Malformed CSV row {row_num}: expected {expected_len} fields, got {len(row)}.",
                        fix="Ensure every CSV row has the exact same number of columns as the header.",
                        context={"row_number": row_num, "expected_cols": expected_len, "actual_cols": len(row)},
                    )
                if any("\x00" in cell for cell in row):
                    raise SchemaValidationError(
                        what=f"NUL byte detected at CSV row {row_num}.",
                        fix="Remove NUL bytes and provide a clean UTF-8 CSV.",
                        context={"row_number": row_num},
                    )

                raw_bond_id = row[col_idx["bond_id"]]
                bond_id = raw_bond_id.strip()
                if not bond_id or len(raw_bond_id) > MAX_STRING_LEN or has_control_chars(raw_bond_id):
                    raise SchemaValidationError(
                        what=f"Invalid bond_id at CSV row {row_num} (empty, control chars, or > {MAX_STRING_LEN} chars).",
                        fix="Provide a clean non-empty bond_id <= 128 characters without control characters.",
                        context={"row_number": row_num},
                    )
                if bond_id in seen_bond_ids:
                    raise SchemaValidationError(
                        what=f"Duplicate bond_id '{bond_id}' at CSV row {row_num}.",
                        fix="Ensure every row has a unique bond_id.",
                        context={"row_number": row_num, "bond_id": bond_id},
                    )
                seen_bond_ids.add(bond_id)

                raw_sector = row[col_idx["sector"]]
                sector = raw_sector.strip()
                if (
                    not sector
                    or len(raw_sector) > MAX_STRING_LEN
                    or has_control_chars(raw_sector)
                    or sector[0] in ("=", "+", "@")
                ):
                    raise SchemaValidationError(
                        what=f"Invalid sector at CSV row {row_num}.",
                        fix="Provide a clean non-empty sector name <= 128 characters.",
                        context={"row_number": row_num},
                    )

                coupon_type = row[col_idx["coupon_type"]].strip()
                if not coupon_type:
                    raise SchemaValidationError(
                        what=f"Empty coupon_type at CSV row {row_num}.",
                        fix="Set coupon_type='fixed' for fixed-rate bullet bonds.",
                        context={"row_number": row_num, "bond_id": bond_id},
                    )

                is_callable = _parse_strict_bool(row[col_idx["is_callable"]], "is_callable", row_num)
                is_distressed = _parse_strict_bool(row[col_idx["is_distressed"]], "is_distressed", row_num)
                if coupon_type.lower() != "fixed" or is_callable or is_distressed:
                    raise UnsupportedInstrumentError(
                        what=(
                            f"Unsupported instrument at CSV row {row_num} ('{bond_id}'): "
                            f"coupon_type={coupon_type}, is_callable={is_callable}, is_distressed={is_distressed}."
                        ),
                        fix="Filter evaluation CSV to coupon_type='fixed', is_callable='false', is_distressed='false'.",
                        context={"row_number": row_num, "bond_id": bond_id},
                    )

                rating = canonicalize_rating(row[col_idx["rating"]], row_idx=row_num)
                coupon_rate = _parse_strict_float(row[col_idx["coupon_rate"]], "coupon_rate", row_num)
                maturity_years = _parse_strict_float(row[col_idx["maturity_years"]], "maturity_years", row_num)
                days_since = _parse_strict_float(row[col_idx["days_since_last_trade"]], "days_since_last_trade", row_num)
                issue_size = _parse_strict_float(row[col_idx["issue_size_mm"]], "issue_size_mm", row_num)
                bid_ask = _parse_strict_float(row[col_idx["bid_ask_proxy"]], "bid_ask_proxy", row_num)
                bench_yield = _parse_strict_float(row[col_idx["benchmark_yield"]], "benchmark_yield", row_num)

                bonds.append(
                    BondTerms(
                        bond_id=bond_id,
                        coupon_rate=coupon_rate,
                        maturity_years=maturity_years,
                        rating=rating,
                        sector=sector,
                        days_since_last_trade=days_since,
                        issue_size_mm=issue_size,
                        bid_ask_proxy=bid_ask,
                        benchmark_yield=bench_yield,
                        coupon_type="fixed",
                        is_callable=False,
                        is_distressed=False,
                    )
                )
    except ValuationError:
        raise
    except UnicodeDecodeError as exc:
        raise SchemaValidationError(
            what=f"Invalid UTF-8 encoding in evaluation CSV {csv_path}: {exc}",
            fix="Save the evaluation file as UTF-8 (with or without BOM).",
            context={"eval_csv": str(csv_path)},
        ) from exc
    except csv.Error as exc:
        raise SchemaValidationError(
            what=f"Malformed CSV or NUL byte in {csv_path}: {exc}",
            fix="Remove NUL bytes and verify standard comma-separated UTF-8 CSV formatting.",
            context={"eval_csv": str(csv_path)},
        ) from exc
    except OSError as exc:
        raise SchemaValidationError(
            what=f"I/O failure reading evaluation CSV {csv_path}: {exc}",
            fix="Verify file permissions and retry.",
            context={"eval_csv": str(csv_path)},
        ) from exc

    if not bonds:
        raise SchemaValidationError(
            what=f"Evaluation CSV contains header only (0 data rows): {csv_path}",
            fix="Add at least one bond row matching the versioned schema.",
            context={"eval_csv": str(csv_path)},
        )
    return bonds


# ---------------------------------------------------------------------------
# 4. FRED-Anchored Non-Linear Heteroscedastic Benchmark Generator
# ---------------------------------------------------------------------------

def _generate_partition(
    n_samples: int,
    rng: np.random.Generator,
    anchors: MacroAnchors,
    split_name: str,
    time_offset: int,
    vol_multiplier: float,
    staleness_shift: float,
) -> tuple[list[BondTerms], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate one chronological/regime partition with an independent RNG stream."""
    ratings_list = ["AAA", "AA", "A", "BBB", "BB", "B"]
    # Balanced IG/HY shares so all 4 Mondrian calibration buckets meet min_bucket_size=100 at n_total=4000
    rating_probs = [0.06, 0.11, 0.21, 0.28, 0.21, 0.13]
    sectors_list = list(SECTOR_SPREAD_PREMIUM_BPS.keys())

    chosen_ratings = rng.choice(ratings_list, size=n_samples, p=rating_probs)
    chosen_sectors = rng.choice(sectors_list, size=n_samples)

    maturities = np.round(np.clip(rng.gamma(shape=2.6, scale=2.5, size=n_samples) + 0.5, 0.5, 30.0), 2)
    bench_yields = interpolate_benchmark_yield(maturities, anchors)
    time_idx = np.arange(time_offset, time_offset + n_samples, dtype=np.int64)
    rate_drift = 0.0025 * np.sin(time_idx / 450.0) + (0.0035 if vol_multiplier > 1.0 else 0.0)
    bench_yields = np.clip(bench_yields + rate_drift, 0.01, 0.15)

    issue_sizes = np.round(np.exp(rng.normal(np.log(430.0), 0.72, size=n_samples)), 1)
    issue_sizes = np.clip(issue_sizes, 40.0, 4000.0)

    is_hy = np.isin(chosen_ratings, ["BB", "B"]).astype(np.float64)
    small_issue = (issue_sizes < ILLIQUID_ISSUE_SIZE_THRESHOLD_MM).astype(np.float64)
    # Balance liquidity regimes so all 4 Mondrian calibration buckets meet min_bucket_size=100
    stale_rate = 4.2 + 12.0 * small_issue + 6.5 * is_hy + staleness_shift
    days_since = np.round(rng.exponential(scale=stale_rate), 1)
    days_since = np.clip(days_since, 0.0, 180.0)

    bid_ask = (
        7.0
        + 10.0 * is_hy
        + 0.62 * days_since
        + 12.0 * small_issue
        + rng.gamma(shape=2.0, scale=3.5 * vol_multiplier, size=n_samples)
    )
    bid_ask = np.round(np.clip(bid_ask, 2.0, 220.0), 2)

    base_oas = np.array([anchors.oas_by_rating_bps[r] for r in chosen_ratings], dtype=np.float64)
    sector_prem = np.array([SECTOR_SPREAD_PREMIUM_BPS[s] for s in chosen_sectors], dtype=np.float64)

    tenor_term = 14.0 * np.log1p(maturities) * (1.0 + 0.55 * is_hy)
    illiq_prem = (
        1.15 * np.power(days_since + 1.0, 0.72)
        + 0.42 * bid_ask
        + 180.0 / np.sqrt(issue_sizes)
        + 0.30 * is_hy * days_since
    )
    latent_regime_factor = (22.0 if vol_multiplier > 1.0 else 0.0) * (0.5 + is_hy)
    mu_spread = base_oas + sector_prem + tenor_term + illiq_prem + latent_regime_factor

    sigma_bps = (
        7.5
        + 18.0 * is_hy
        + 0.55 * days_since
        + 0.35 * bid_ask
        + 6.0 * np.sqrt(maturities) * (0.4 + 0.6 * is_hy)
    ) * vol_multiplier
    t_noise = rng.standard_t(df=5, size=n_samples)
    true_spread = np.maximum(mu_spread + sigma_bps * (t_noise / math.sqrt(5.0 / 3.0)), 10.0)
    true_spread = np.minimum(true_spread, 3500.0)

    # Coupons reflect historical issuance conditions (independent of current illiquidity/latent_regime_factor)
    hist_treasury_at_issue = rng.uniform(0.015, 0.065, size=n_samples)
    coupons = np.round(
        np.clip(hist_treasury_at_issue + base_oas / BPS_PER_UNIT + rng.normal(0.0, 0.008, size=n_samples), 0.005, 0.16),
        4,
    )

    annual_yields = bench_yields + true_spread / BPS_PER_UNIT
    priced = price_bullet_bonds_batch(coupons, maturities, annual_yields, frequency=2, face_value=100.0)

    bonds: list[BondTerms] = []
    for i in range(n_samples):
        bonds.append(
            BondTerms(
                bond_id=f"{split_name.upper()}-{time_offset + i:05d}",
                coupon_rate=float(coupons[i]),
                maturity_years=float(maturities[i]),
                rating=str(chosen_ratings[i]),
                sector=str(chosen_sectors[i]),
                days_since_last_trade=float(days_since[i]),
                issue_size_mm=float(issue_sizes[i]),
                bid_ask_proxy=float(bid_ask[i]),
                benchmark_yield=float(bench_yields[i]),
            )
        )

    split_arr = np.full(n_samples, split_name, dtype=object)
    return bonds, true_spread, priced.clean_price, split_arr, time_idx


def generate_benchmark_dataset(
    anchors: MacroAnchors,
    seed: int = 42,
    n_total: int = 4000,
) -> BenchmarkDataset:
    """Generate chronological + shifted-volatility holdout dataset with independent RNG streams."""
    if not is_integral_number(seed) or not (0 <= int(seed) < 2**32):
        raise SchemaValidationError(
            what=f"Invalid seed={seed!r}; must be integer in [0, 2^32).",
            fix="Provide a non-negative 32-bit integer seed.",
        )
    if not is_integral_number(n_total) or int(n_total) < 400:
        raise SchemaValidationError(
            what=f"Invalid n_total={n_total!r}; must be integer >= 400.",
            fix="Provide integer n_total >= 400.",
        )

    n_train = int(0.55 * n_total)
    n_calib = int(0.20 * n_total)
    n_in = int(0.15 * n_total)
    n_shifted = n_total - n_train - n_calib - n_in

    root_ss = np.random.SeedSequence(seed)
    children = root_ss.spawn(4)

    part_specs = [
        ("train", n_train, children[0], 0, 1.0, 0.0),
        ("calib", n_calib, children[1], n_train, 1.0, 0.0),
        ("holdout_in_regime", n_in, children[2], n_train + n_calib, 1.0, 0.0),
        ("holdout_shifted", n_shifted, children[3], n_train + n_calib + n_in, 1.35, 12.0),
    ]

    all_bonds: list[BondTerms] = []
    spreads: list[np.ndarray] = []
    prices: list[np.ndarray] = []
    splits: list[np.ndarray] = []
    times: list[np.ndarray] = []

    for name, count, ss, offset, vol_mult, stale_shift in part_specs:
        b, sp, pr, sl, ti = _generate_partition(
            n_samples=count,
            rng=np.random.default_rng(ss),
            anchors=anchors,
            split_name=name,
            time_offset=offset,
            vol_multiplier=vol_mult,
            staleness_shift=stale_shift,
        )
        all_bonds.extend(b)
        spreads.append(sp)
        prices.append(pr)
        splits.append(sl)
        times.append(ti)

    return BenchmarkDataset(
        bonds=tuple(all_bonds),
        true_spread_bps=np.concatenate(spreads),
        true_clean_price=np.concatenate(prices),
        splits=np.concatenate(splits),
        time_index=np.concatenate(times),
    )
