"""CLI entrypoint for Illiquid Fixed-Income Valuation & Uncertainty Calibration."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import tempfile
import traceback
from pathlib import Path
from typing import NoReturn, Sequence

import pytest

from yubi_valuation import __anchor_version__, __schema_version__, __version__
from yubi_valuation.contracts import SchemaValidationError, ValuationError


class JsonArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that raises SchemaValidationError instead of plain-text SystemExit."""

    def error(self, message: str) -> NoReturn:  # noqa: D401
        raise SchemaValidationError(
            what=f"Invalid CLI arguments: {message}",
            fix="Run `yubi-val --help` or `yubi-val <command> --help` to inspect valid flags.",
            context={"cli_error": message},
        )


def _project_root() -> Path:
    """Resolve repository root containing data/anchors/ cleanly (fail-closed if env var invalid)."""
    env_dir = os.environ.get("YUBI_PROJECT_ROOT")
    if env_dir:
        p = Path(env_dir).resolve()
        if (p / "data" / "anchors").is_dir():
            return p
        raise ValuationError(
            what=f"YUBI_PROJECT_ROOT does not contain data/anchors/: {p}",
            fix="Set YUBI_PROJECT_ROOT to a valid repository root containing data/anchors/, or unset it.",
            context={"YUBI_PROJECT_ROOT": str(p)},
        )
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "data" / "anchors").is_dir():
        return candidate
    cwd = Path.cwd()
    if (cwd / "data" / "anchors").is_dir():
        return cwd
    raise ValuationError(
        what="Could not locate data/anchors/ directory.",
        fix="Run yubi-val from the repository root or set YUBI_PROJECT_ROOT to a directory containing data/anchors/.",
        context={"cwd": str(cwd)},
    )


def _validate_anchors(root: Path) -> dict[str, str]:
    anchors_dir = (root / "data" / "anchors").resolve()
    manifest_path = anchors_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ValuationError(
            what=f"Missing anchor manifest at {manifest_path}.",
            fix="Ensure data/anchors/manifest.json is present in the workspace or Docker image.",
            context={"manifest_path": str(manifest_path)},
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValuationError(
            what=f"Invalid anchor manifest JSON: {exc}",
            fix="Restore a valid JSON object in data/anchors/manifest.json.",
            context={"manifest_path": str(manifest_path)},
        ) from exc

    files = manifest.get("files") if isinstance(manifest, dict) else None
    if not isinstance(files, dict) or not files:
        raise ValuationError(
            what="Anchor manifest 'files' mapping is missing or empty.",
            fix="Ensure data/anchors/manifest.json defines a non-empty 'files' dictionary.",
            context={"manifest_path": str(manifest_path)},
        )

    for key, filename in files.items():
        if not isinstance(filename, str) or not filename.strip() or Path(filename).is_absolute():
            raise ValuationError(
                what=f"Invalid anchor filename for '{key}' in manifest.json.",
                fix="Use relative filenames confined inside data/anchors/.",
                context={"anchor_key": str(key), "filename": str(filename)},
            )
        fpath = (anchors_dir / filename).resolve()
        if not fpath.is_relative_to(anchors_dir):
            raise ValuationError(
                what=f"Anchor path escapes data/anchors/: '{filename}'.",
                fix="Keep all anchor assets strictly inside data/anchors/.",
                context={"anchor_key": str(key)},
            )
        if not fpath.is_file() or fpath.stat().st_size == 0:
            raise ValuationError(
                what=f"Missing or empty anchor asset '{key}' at {fpath}.",
                fix="Restore the frozen anchor CSVs under data/anchors/.",
                context={"anchor_key": str(key), "expected_path": str(fpath)},
            )
        try:
            with fpath.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.reader(handle)
                header = next(reader, None)
                first_row = next(reader, None)
                if not header or not first_row:
                    raise ValueError("missing header or data row")
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            raise ValuationError(
                what=f"Unreadable or empty CSV anchor '{key}': {exc}",
                fix="Ensure each anchor CSV has a valid UTF-8 header and at least one data row.",
                context={"anchor_key": str(key)},
            ) from exc

    return {
        "anchor_version": str(manifest.get("snapshot_date", __anchor_version__)),
        "schema_version": str(manifest.get("schema_version", __schema_version__)),
    }


def _resolve_output_dir(output_dir: str) -> Path:
    if not output_dir or not output_dir.strip():
        raise SchemaValidationError(
            what="--output-dir cannot be empty.",
            fix="Provide a writable directory path via --output-dir (e.g., --output-dir ./out).",
        )
    out_path = Path(output_dir).resolve()
    if out_path.exists() and not out_path.is_dir():
        raise SchemaValidationError(
            what=f"--output-dir points to an existing non-directory file: {out_path}",
            fix="Pass a directory path for --output-dir instead of a file path.",
            context={"output_dir": str(out_path)},
        )
    try:
        out_path.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=out_path, prefix=".probe_", delete=True, encoding="utf-8") as handle:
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


def _emit_stdout(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    sys.stdout.flush()


def _emit_stderr_error(err: ValuationError, debug: bool = False) -> None:
    trace = traceback.format_exc() if debug else None
    sys.stderr.write(json.dumps(err.to_dict(debug_trace=trace), indent=2, allow_nan=False) + "\n")
    sys.stderr.flush()


def build_parser() -> JsonArgumentParser:
    parser = JsonArgumentParser(
        prog="yubi-val",
        description="Illiquid Fixed-Income Valuation & Mondrian Conformal Calibration Engine",
    )
    parser.add_argument("--debug", action="store_true", help="Include traceback on stderr errors.")

    subparsers = parser.add_subparsers(dest="command", required=True)

    run_p = subparsers.add_parser("run", help="Run end-to-end benchmark training, calibration, and reporting.")
    run_p.add_argument("--alpha", type=float, default=0.10, help="Miscoverage rate (default: 0.10 for 90%% CI).")
    run_p.add_argument("--min-bucket-size", type=int, default=100, help="Minimum Mondrian calibration bucket size.")
    run_p.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (0 <= seed < 2^32).")
    run_p.add_argument("--output-dir", type=str, default="./out", help="Directory for output artifacts.")
    run_p.add_argument(
        "--require-bucket-calibration",
        action="store_true",
        help="Fail closed if any Mondrian bucket falls back to global calibration.",
    )
    run_p.add_argument("--debug", action="store_true", default=argparse.SUPPRESS, help="Include traceback on stderr errors.")

    eval_p = subparsers.add_parser("evaluate", help="Evaluate an unseen bond CSV against a calibrated bundle.")
    eval_p.add_argument("--eval-csv", required=True, help="Path to versioned input CSV.")
    eval_p.add_argument("--model-dir", type=str, default="./out", help="Directory containing persisted model bundle.")
    eval_p.add_argument("--alpha", type=float, default=0.10, help="Miscoverage rate (default: 0.10).")
    eval_p.add_argument("--min-bucket-size", type=int, default=100, help="Minimum Mondrian calibration bucket size.")
    eval_p.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (0 <= seed < 2^32).")
    eval_p.add_argument("--output-dir", type=str, default="./out", help="Directory for output predictions.")
    eval_p.add_argument(
        "--require-bucket-calibration",
        action="store_true",
        help="Fail closed if any Mondrian bucket falls back to global calibration.",
    )
    eval_p.add_argument("--debug", action="store_true", default=argparse.SUPPRESS, help="Include traceback on stderr errors.")

    check_p = subparsers.add_parser("self-check", help="Run automated pytest invariant and contract suite.")
    check_p.add_argument("--debug", action="store_true", default=argparse.SUPPRESS, help="Include traceback on stderr errors.")

    return parser


def _validate_common_args(args: argparse.Namespace) -> None:
    if hasattr(args, "alpha") and (not math.isfinite(args.alpha) or not (0.01 <= args.alpha <= 0.50)):
        raise SchemaValidationError(
            what=f"Invalid --alpha={args.alpha}; must be finite and in [0.01, 0.50].",
            fix="Pass --alpha between 0.01 and 0.50 (e.g., --alpha 0.10 for 90% coverage).",
            context={"alpha": args.alpha},
        )
    if hasattr(args, "min_bucket_size") and args.min_bucket_size < 1:
        raise SchemaValidationError(
            what=f"Invalid --min-bucket-size={args.min_bucket_size}; must be >= 1.",
            fix="Pass --min-bucket-size >= 1 (recommended: 100).",
            context={"min_bucket_size": args.min_bucket_size},
        )
    if hasattr(args, "seed") and not (0 <= args.seed < 2**32):
        raise SchemaValidationError(
            what=f"Invalid --seed={args.seed}; must satisfy 0 <= seed < 2^32.",
            fix="Pass a non-negative 32-bit integer seed (e.g., --seed 42).",
            context={"seed": args.seed},
        )


def _cmd_run(args: argparse.Namespace) -> int:
    _validate_common_args(args)
    root = _project_root()
    meta = _validate_anchors(root)
    out_dir = _resolve_output_dir(args.output_dir)

    summary = {
        "status": "ok",
        "command": "run",
        "stage": "hour1_scaffold",
        "implemented": False,
        "version": __version__,
        "schema_version": meta["schema_version"],
        "anchor_version": meta["anchor_version"],
        "alpha": args.alpha,
        "min_bucket_size": args.min_bucket_size,
        "seed": args.seed,
        "output_dir": str(out_dir),
    }
    summary_path = out_dir / "run_summary.json"
    if summary_path.is_symlink():
        raise ValuationError(
            what=f"Refusing to write run_summary.json through symlink: {summary_path}",
            fix="Remove the symlink at run_summary.json and retry.",
        )
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _emit_stdout(summary)
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    _validate_common_args(args)
    eval_path = Path(args.eval_csv)
    if not eval_path.exists() or not eval_path.is_file():
        raise SchemaValidationError(
            what=f"Evaluation CSV not found: {eval_path}",
            fix="Provide an existing CSV path via --eval-csv <path> (see README.md#--eval-csv-schema-contract-schema_version100).",
            context={"eval_csv": str(eval_path)},
        )
    if eval_path.stat().st_size == 0:
        raise SchemaValidationError(
            what=f"Evaluation CSV is empty (0 bytes): {eval_path}",
            fix="Provide a non-empty CSV with the required header and at least 1 bond row.",
            context={"eval_csv": str(eval_path)},
        )
    raise ValuationError(
        what="Evaluation inference pipeline is not implemented yet in Hour-1 scaffold (scheduled for Hours 2-4).",
        fix="Complete Hours 2-4 (pricer, data schema validator, model, conformal calibrator) before running `evaluate`.",
        context={"eval_csv": str(eval_path), "stage": "hour1_scaffold"},
    )


def _cmd_self_check() -> int:
    root = _project_root()
    tests_dir = root / "tests"
    if not tests_dir.is_dir():
        raise ValuationError(
            what=f"Test directory not found: {tests_dir}",
            fix="Run `self-check` from the repository root or container `/app` directory.",
            context={"tests_dir": str(tests_dir)},
        )
    orig_stdout = sys.stdout
    try:
        sys.stdout = sys.stderr
        rc = pytest.main(["-p", "no:cacheprovider", str(tests_dir)])
    finally:
        sys.stdout = orig_stdout

    if rc != 0:
        raise ValuationError(
            what=f"Automated self-check failed with pytest exit code {rc}.",
            fix="Inspect pytest diagnostics on stderr and fix failing invariants before submission.",
            context={"pytest_exit_code": rc, "tests_dir": str(tests_dir)},
        )
    _emit_stdout({"status": "ok", "command": "self-check", "pytest_exit_code": 0})
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    debug_hint = "--debug" in (argv if argv is not None else sys.argv[1:])
    try:
        args = parser.parse_args(argv)
    except ValuationError as err:
        _emit_stderr_error(err, debug=debug_hint)
        return err.exit_code
    except SystemExit as exc:
        if exc.code is None:
            return 0
        if isinstance(exc.code, int) and not isinstance(exc.code, bool):
            return exc.code
        return 1

    debug = bool(getattr(args, "debug", False))
    try:
        if args.command == "run":
            return _cmd_run(args)
        if args.command == "evaluate":
            return _cmd_evaluate(args)
        if args.command == "self-check":
            return _cmd_self_check()
        raise ValuationError(
            what=f"Unknown command: {args.command}",
            fix="Run `yubi-val --help` to see supported subcommands: run, evaluate, self-check.",
        )
    except ValuationError as err:
        _emit_stderr_error(err, debug=debug)
        return err.exit_code
    except Exception as exc:
        wrapped = ValuationError(
            what=f"Unexpected runtime error ({type(exc).__name__}): {exc}",
            fix="Re-run with --debug to inspect the full stack trace.",
            context={"version": __version__, "error_type": type(exc).__name__},
        )
        _emit_stderr_error(wrapped, debug=debug)
        return wrapped.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
