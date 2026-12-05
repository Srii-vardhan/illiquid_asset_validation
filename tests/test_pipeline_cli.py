"""End-to-end CLI pipeline, 3-way ablation, security, and failure-mode tests."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from yubi_valuation.cli import main


def _write_sample_eval_csv(path: Path, rows: list[dict[str, str]]) -> Path:
    fieldnames = [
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
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    return path


def test_cli_run_ablation_and_determinism(tmp_path: Path, capsys) -> None:
    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"

    rc_a = main(["run", "--alpha", "0.10", "--min-bucket-size", "100", "--seed", "42", "--output-dir", str(out_a)])
    assert rc_a == 0
    payload_a = json.loads(capsys.readouterr().out)

    rc_b = main(["run", "--alpha", "0.10", "--min-bucket-size", "100", "--seed", "42", "--output-dir", str(out_b)])
    assert rc_b == 0
    payload_b = json.loads(capsys.readouterr().out)

    assert payload_a["split_sizes"]["train"] > 0
    assert payload_a["split_sizes"]["calib"] > 0
    assert payload_a["split_sizes"]["holdout_in_regime"] > 0
    assert payload_a["split_sizes"]["holdout_shifted"] > 0
    assert (out_a / "model_bundle.joblib").is_file()
    assert (out_a / "run_summary.json").is_file()
    assert (out_a / "calibration_coverage.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert (out_a / "interval_widths.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    report_md = (out_a / "benchmark_report.md").read_text(encoding="utf-8")
    assert "Mondrian Calibration Strata" in report_md
    assert "Holdout: Shifted Volatility Stress" in report_md
    assert "total_pipeline=0.0" not in report_md
    expected_lat = f"total_pipeline={payload_a['latency_ms']['total_pipeline']}"
    assert expected_lat in report_md
    assert set(payload_a["artifacts"].keys()) == {
        "calibration_coverage_png",
        "interval_widths_png",
        "benchmark_report_md",
    }

    # Exact reproducibility across fixed-seed runs
    assert payload_a["global_q_hat_bps"] == payload_b["global_q_hat_bps"]
    assert payload_a["calibration_buckets"] == payload_b["calibration_buckets"]
    assert payload_a["ablation"]["holdout_in_regime"]["intervals"] == payload_b["ablation"]["holdout_in_regime"]["intervals"]
    assert payload_a["ablation"]["holdout_shifted"]["intervals"] == payload_b["ablation"]["holdout_shifted"]["intervals"]

    # Check 3-way ablation structure and Mondrian advantage under regime shift
    shifted = payload_a["ablation"]["holdout_shifted"]
    intervals = shifted["intervals"]
    assert set(intervals.keys()) == {"uncalibrated_quantile", "global_cqr", "mondrian_cqr"}
    mondrian_sh = intervals["mondrian_cqr"]
    uncal_sh = intervals["uncalibrated_quantile"]
    global_sh = intervals["global_cqr"]

    assert 0.80 <= mondrian_sh["achieved_coverage"] <= 1.0
    assert mondrian_sh["achieved_coverage"] >= uncal_sh["achieved_coverage"] - 0.02
    assert mondrian_sh["worst_bucket_undercoverage"] <= global_sh["worst_bucket_undercoverage"] + 0.05

    # Every canonical bucket should appear in calibration stats with accurate per-method n_calib
    for b_name in ("IG_LIQUID", "IG_ILLIQUID", "HY_LIQUID", "HY_ILLIQUID"):
        assert b_name in payload_a["calibration_buckets"]
        assert payload_a["calibration_buckets"][b_name]["n_calib"] >= 100
        assert payload_a["calibration_buckets"][b_name]["calibration_scope"] == "mondrian_bucket"
        assert intervals["uncalibrated_quantile"]["by_bucket"][b_name]["n_calib"] == 0
        assert intervals["global_cqr"]["by_bucket"][b_name]["n_calib"] == payload_a["split_sizes"]["calib"]
        assert mondrian_sh["by_bucket"][b_name]["n_calib"] == payload_a["calibration_buckets"][b_name]["n_calib"]


def test_cli_run_require_bucket_calibration_fails_4_when_bucket_too_small(tmp_path: Path, capsys) -> None:
    strict_dir = tmp_path / "strict"
    rc = main(
        [
            "run",
            "--min-bucket-size",
            "5000",
            "--require-bucket-calibration",
            "--output-dir",
            str(strict_dir),
        ]
    )
    assert rc == 4
    assert not strict_dir.exists()
    captured = capsys.readouterr()
    assert captured.out == ""
    err = json.loads(captured.err)
    assert err["code"] == "ERR_CALIBRATION_BUCKET"


def test_cli_run_then_evaluate_roundtrip_and_csv_sanitization(tmp_path: Path, capsys) -> None:
    model_dir = tmp_path / "model"
    eval_out = tmp_path / "eval_out"
    assert main(["run", "--output-dir", str(model_dir)]) == 0
    capsys.readouterr()

    eval_csv = _write_sample_eval_csv(
        tmp_path / "eval.csv",
        [
            {
                "bond_id": "-BOND_FORMULA",
                "coupon_rate": "0.055",
                "maturity_years": "5.0",
                "rating": "BBB",
                "sector": "industrials",
                "days_since_last_trade": "3",
                "issue_size_mm": "600",
                "bid_ask_proxy": "14",
                "benchmark_yield": "0.041",
                "coupon_type": "fixed",
                "is_callable": "false",
                "is_distressed": "false",
            },
            {
                "bond_id": "HY_ILLIQ_01",
                "coupon_rate": "0.082",
                "maturity_years": "7.0",
                "rating": "B+",
                "sector": "energy",
                "days_since_last_trade": "45",
                "issue_size_mm": "120",
                "bid_ask_proxy": "78",
                "benchmark_yield": "0.0425",
                "coupon_type": "fixed",
                "is_callable": "false",
                "is_distressed": "false",
            },
        ],
    )

    rc = main(["evaluate", "--eval-csv", str(eval_csv), "--model-dir", str(model_dir), "--output-dir", str(eval_out)])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == "ok"
    assert summary["command"] == "evaluate"
    assert summary["n_bonds"] == 2
    assert summary["bucket_counts"] == {"HY_ILLIQUID": 1, "IG_LIQUID": 1}

    pred_json = json.loads((eval_out / "predictions.json").read_text(encoding="utf-8"))
    assert len(pred_json["predictions"]) == 2
    for row in pred_json["predictions"]:
        assert 0.0 < row["price_lower"] <= row["price_estimate"] <= row["price_upper"]
        assert row["spread_lower_bps"] <= row["spread_estimate_bps"] <= row["spread_upper_bps"]

    with (eval_out / "predictions.csv").open("r", encoding="utf-8", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) == 2
    # Formula injection prefix '-' neutralized in exported CSV
    assert csv_rows[0]["bond_id"] == "'-BOND_FORMULA"


def test_cli_evaluate_rejects_alpha_mismatch_and_unsupported_bond(tmp_path: Path, capsys) -> None:
    model_dir = tmp_path / "model"
    assert main(["run", "--alpha", "0.10", "--output-dir", str(model_dir)]) == 0
    capsys.readouterr()

    valid_csv = _write_sample_eval_csv(
        tmp_path / "valid.csv",
        [
            {
                "bond_id": "B1",
                "coupon_rate": "0.05",
                "maturity_years": "5.0",
                "rating": "A",
                "sector": "tech",
                "days_since_last_trade": "4",
                "issue_size_mm": "500",
                "bid_ask_proxy": "12",
                "benchmark_yield": "0.041",
                "coupon_type": "fixed",
                "is_callable": "false",
                "is_distressed": "false",
            }
        ],
    )

    # Mismatched alpha exits 2 with ERR_EVAL_CSV_SCHEMA and creates no output_dir side effects
    bad_alpha_dir = tmp_path / "out_bad_alpha"
    rc_mismatch = main(
        [
            "evaluate",
            "--eval-csv",
            str(valid_csv),
            "--model-dir",
            str(model_dir),
            "--alpha",
            "0.20",
            "--output-dir",
            str(bad_alpha_dir),
        ]
    )
    assert rc_mismatch == 2
    assert json.loads(capsys.readouterr().err)["code"] == "ERR_EVAL_CSV_SCHEMA"
    assert not bad_alpha_dir.exists()

    # Unsupported callable instrument exits 3 with ERR_UNSUPPORTED_INSTRUMENT
    callable_csv = _write_sample_eval_csv(
        tmp_path / "callable.csv",
        [
            {
                "bond_id": "CALL1",
                "coupon_rate": "0.05",
                "maturity_years": "5.0",
                "rating": "A",
                "sector": "tech",
                "days_since_last_trade": "4",
                "issue_size_mm": "500",
                "bid_ask_proxy": "12",
                "benchmark_yield": "0.041",
                "coupon_type": "fixed",
                "is_callable": "true",
                "is_distressed": "false",
            }
        ],
    )
    rc_unsup = main(
        [
            "evaluate",
            "--eval-csv",
            str(callable_csv),
            "--model-dir",
            str(model_dir),
            "--output-dir",
            str(tmp_path / "out_unsup"),
        ]
    )
    assert rc_unsup == 3
    assert json.loads(capsys.readouterr().err)["code"] == "ERR_UNSUPPORTED_INSTRUMENT"


def test_cli_evaluate_missing_bundle_exits_1(tmp_path: Path, capsys) -> None:
    valid_csv = _write_sample_eval_csv(
        tmp_path / "valid.csv",
        [
            {
                "bond_id": "B1",
                "coupon_rate": "0.05",
                "maturity_years": "5.0",
                "rating": "A",
                "sector": "tech",
                "days_since_last_trade": "4",
                "issue_size_mm": "500",
                "bid_ask_proxy": "12",
                "benchmark_yield": "0.041",
                "coupon_type": "fixed",
                "is_callable": "false",
                "is_distressed": "false",
            }
        ],
    )
    rc = main(
        [
            "evaluate",
            "--eval-csv",
            str(valid_csv),
            "--model-dir",
            str(tmp_path / "no_model_here"),
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )
    assert rc == 1
    assert json.loads(capsys.readouterr().err)["code"] == "ERR_RUNTIME"


def test_cli_evaluate_rejects_seed_flag_with_exit_2(tmp_path: Path, capsys) -> None:
    valid_csv = _write_sample_eval_csv(
        tmp_path / "valid.csv",
        [
            {
                "bond_id": "B1",
                "coupon_rate": "0.05",
                "maturity_years": "5.0",
                "rating": "A",
                "sector": "tech",
                "days_since_last_trade": "4",
                "issue_size_mm": "500",
                "bid_ask_proxy": "12",
                "benchmark_yield": "0.041",
                "coupon_type": "fixed",
                "is_callable": "false",
                "is_distressed": "false",
            }
        ],
    )
    rc = main(["evaluate", "--eval-csv", str(valid_csv), "--seed", "7", "--output-dir", str(tmp_path / "out")])
    assert rc == 2
    assert json.loads(capsys.readouterr().err)["code"] == "ERR_EVAL_CSV_SCHEMA"


def test_cli_nul_output_dir_exits_2_and_sanitize_leading_whitespace(capsys) -> None:
    from yubi_valuation.contracts import sanitize_csv_cell

    rc = main(["run", "--output-dir", "bad\x00dir"])
    assert rc == 2
    assert json.loads(capsys.readouterr().err)["code"] == "ERR_EVAL_CSV_SCHEMA"

    assert sanitize_csv_cell(" =CMD()") == "' =CMD()"
    assert sanitize_csv_cell("\t+1") == "'\t+1"
