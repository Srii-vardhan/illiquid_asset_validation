"""Hour-1 smoke & contract tests for package structure, anchor integrity, and CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from yubi_valuation import __version__
from yubi_valuation.cli import main


def test_anchors_present_and_valid() -> None:
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "data" / "anchors" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["snapshot_date"] == "2026-12-04"
    for filename in manifest["files"].values():
        fpath = root / "data" / "anchors" / filename
        assert fpath.is_file()
        first_line = fpath.read_text(encoding="utf-8").splitlines()[0]
        assert not first_line.startswith("#")


def test_cli_run_creates_summary_and_bundle(tmp_path: Path, capsys) -> None:
    rc = main(["run", "--output-dir", str(tmp_path)])
    assert rc == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["status"] == "ok"
    assert payload["command"] == "run"
    assert payload["version"] == __version__
    assert "ablation" in payload
    assert (tmp_path / "run_summary.json").is_file()
    assert (tmp_path / "model_bundle.joblib").is_file()


def test_cli_evaluate_missing_csv_exits_2_exact_code(capsys) -> None:
    rc = main(["evaluate", "--eval-csv", "nonexistent_file.csv"])
    assert rc == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    err = json.loads(captured.err)
    assert err["code"] == "ERR_EVAL_CSV_SCHEMA"


def test_cli_evaluate_invalid_schema_exits_2(tmp_path: Path, capsys) -> None:
    dummy = tmp_path / "dummy.csv"
    dummy.write_text("col1\nval1\n", encoding="utf-8")
    rc = main(["evaluate", "--eval-csv", str(dummy), "--output-dir", str(tmp_path)])
    assert rc == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    err = json.loads(captured.err)
    assert err["code"] == "ERR_EVAL_CSV_SCHEMA"


def test_cli_debug_before_subcommand_preserves_trace(capsys) -> None:
    rc = main(["--debug", "evaluate", "--eval-csv", "nonexistent_file.csv"])
    assert rc == 2
    err = json.loads(capsys.readouterr().err)
    assert "trace" in err and "SchemaValidationError" in err["trace"]


def test_cli_nan_alpha_emits_valid_rfc8259_json(capsys) -> None:
    rc = main(["run", "--alpha", "nan"])
    assert rc == 2
    captured = capsys.readouterr()
    err = json.loads(captured.err, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    assert err["code"] == "ERR_EVAL_CSV_SCHEMA"


def test_cli_argparse_error_emits_json_and_exits_2(capsys) -> None:
    rc = main(["evaluate"])
    assert rc == 2
    err = json.loads(capsys.readouterr().err)
    assert err["code"] == "ERR_EVAL_CSV_SCHEMA"


def test_matplotlib_headless_agg_backend() -> None:
    proc = subprocess.run(
        [sys.executable, "-c", "import os; os.environ['MPLBACKEND']='Agg'; import matplotlib.pyplot as plt; fig = plt.figure(); plt.close(fig)"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_submission_word_count_under_800() -> None:
    root = Path(__file__).resolve().parents[1]
    sub = (root / "SUBMISSION.md").read_text(encoding="utf-8")
    word_count = len(sub.split())
    assert 200 <= word_count <= 800, f"SUBMISSION.md word count {word_count} exceeds 800-word limit"
