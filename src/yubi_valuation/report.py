"""Headless calibration plot rendering and Markdown benchmark reporting."""

from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

BUCKET_ORDER: tuple[str, ...] = ("IG_LIQUID", "IG_ILLIQUID", "HY_LIQUID", "HY_ILLIQUID")
METHOD_SPECS: tuple[tuple[str, str, str], ...] = (
    ("uncalibrated_quantile", "Uncalibrated Quantile", "#94A3B8"),
    ("global_cqr", "Global CQR", "#0284C7"),
    ("mondrian_cqr", "Mondrian CQR", "#0F766E"),
)


def _ordered_buckets(by_bucket: dict[str, Any]) -> list[str]:
    ordered = [b for b in BUCKET_ORDER if b in by_bucket]
    extras = sorted(b for b in by_bucket if b not in BUCKET_ORDER)
    return ordered + extras


def _render_figure_png_bytes(fig: Figure) -> bytes:
    buf = io.BytesIO()
    FigureCanvasAgg(fig)
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    fig.clear()
    return buf.getvalue()


def render_calibration_coverage_png(summary: dict[str, Any]) -> bytes:
    """Render 3-way coverage ablation chart across in-regime and shifted holdouts."""
    ablation = summary["ablation"]
    target_pct = float(summary["target_coverage"]) * 100.0
    splits = (
        ("holdout_in_regime", "Holdout: In-Regime"),
        ("holdout_shifted", "Holdout: Shifted Volatility Stress"),
    )

    fig = Figure(figsize=(12.5, 4.8))
    axes = fig.subplots(1, 2, sharey=True)
    for ax, (split_key, title) in zip(axes, splits, strict=True):
        intervals = ablation[split_key]["intervals"]
        buckets = _ordered_buckets(intervals["mondrian_cqr"]["by_bucket"])
        x = np.arange(len(buckets), dtype=np.float64)
        width = 0.25

        for idx, (method_key, label, color) in enumerate(METHOD_SPECS):
            by_b = intervals[method_key]["by_bucket"]
            vals = [float(by_b[b]["achieved_coverage"]) * 100.0 if b in by_b else 0.0 for b in buckets]
            offset = (idx - 1) * width
            bars = ax.bar(x + offset, vals, width=width, label=label, color=color, alpha=0.92)
            for bar, v in zip(bars, vals, strict=True):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + 1.0,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    color="#1E293B",
                )

        ax.axhline(target_pct, color="#DC2626", linestyle="--", linewidth=1.4, label=f"Target ({target_pct:.0f}%)")
        n_split = ablation[split_key]["n_bonds"]
        ax.set_title(f"{title} (n={n_split})", fontsize=10.5, fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels([b.replace("_", "\n") for b in buckets], fontsize=8.5)
        ax.set_ylim(0.0, 108.0)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Empirical Clean-Price Coverage (%)", fontsize=9.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.03), fontsize=8.8)
    fig.suptitle(
        f"Mondrian CQR vs. Global CQR vs. Uncalibrated Quantile GBDT (alpha={summary['alpha']:.2f})",
        fontsize=12.0,
        fontweight="bold",
        y=1.10,
    )
    fig.tight_layout()
    return _render_figure_png_bytes(fig)


def render_interval_widths_png(summary: dict[str, Any]) -> bytes:
    """Render regime-adaptive Mondrian interval widths and baseline point MAE comparison."""
    ablation = summary["ablation"]
    in_reg = ablation["holdout_in_regime"]
    shifted = ablation["holdout_shifted"]

    in_by_b = in_reg["intervals"]["mondrian_cqr"]["by_bucket"]
    sh_by_b = shifted["intervals"]["mondrian_cqr"]["by_bucket"]
    buckets = _ordered_buckets({**in_by_b, **sh_by_b})
    x = np.arange(len(buckets), dtype=np.float64)
    w = 0.34

    fig = Figure(figsize=(12.2, 4.6))
    ax_w, ax_mae = fig.subplots(1, 2)

    in_widths = [float(in_by_b[b]["avg_width_price"]) if b in in_by_b else 0.0 for b in buckets]
    sh_widths = [float(sh_by_b[b]["avg_width_price"]) if b in sh_by_b else 0.0 for b in buckets]
    w_ylim_top = max(1.0, max(in_widths + sh_widths, default=0.0) * 1.18)
    b1 = ax_w.bar(x - w / 2.0, in_widths, width=w, label="In-Regime Holdout", color="#0F766E")
    b2 = ax_w.bar(x + w / 2.0, sh_widths, width=w, label="Shifted Volatility Holdout", color="#D97706")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax_w.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + w_ylim_top * 0.015,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.0,
            )

    ax_w.set_title("Mondrian CQR Mean Clean-Price Interval Width", fontsize=10.5, fontweight="bold")
    ax_w.set_ylabel("Mean Interval Width ($ per 100 face)", fontsize=9.5)
    ax_w.set_xticks(x)
    ax_w.set_xticklabels([b.replace("_", "\n") for b in buckets], fontsize=8.5)
    ax_w.set_ylim(0.0, w_ylim_top)
    ax_w.legend(frameon=False, fontsize=8.5)
    ax_w.grid(axis="y", linestyle=":", alpha=0.5)
    ax_w.spines["top"].set_visible(False)
    ax_w.spines["right"].set_visible(False)

    split_labels = ["In-Regime\nHoldout", "Shifted Stress\nHoldout"]
    sx = np.arange(len(split_labels), dtype=np.float64)
    matrix_mae = [
        float(in_reg["point_accuracy"]["matrix_pricing"]["price_mae"]),
        float(shifted["point_accuracy"]["matrix_pricing"]["price_mae"]),
    ]
    gbdt_mae = [
        float(in_reg["point_accuracy"]["quantile_gbdt_median"]["price_mae"]),
        float(shifted["point_accuracy"]["quantile_gbdt_median"]["price_mae"]),
    ]
    mae_ylim_top = max(0.5, max(matrix_mae + gbdt_mae, default=0.0) * 1.22)
    m_bars = ax_mae.bar(sx - w / 2.0, matrix_mae, width=w, label="Matrix Pricing (Rating x Tenor)", color="#64748B")
    g_bars = ax_mae.bar(sx + w / 2.0, gbdt_mae, width=w, label="Quantile GBDT Median (Ours)", color="#0284C7")
    for bars in (m_bars, g_bars):
        for bar in bars:
            h = bar.get_height()
            ax_mae.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + mae_ylim_top * 0.015,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    ax_mae.set_title("Point Clean-Price MAE vs. Matrix Pricing Baseline", fontsize=10.5, fontweight="bold")
    ax_mae.set_ylabel("Clean-Price MAE ($ per 100 face)", fontsize=9.5)
    ax_mae.set_xticks(sx)
    ax_mae.set_xticklabels(split_labels, fontsize=9.0)
    ax_mae.set_ylim(0.0, mae_ylim_top)
    ax_mae.legend(frameon=False, fontsize=8.5)
    ax_mae.grid(axis="y", linestyle=":", alpha=0.5)
    ax_mae.spines["top"].set_visible(False)
    ax_mae.spines["right"].set_visible(False)

    fig.tight_layout()
    return _render_figure_png_bytes(fig)


def render_benchmark_markdown(summary: dict[str, Any]) -> str:
    """Render concise Markdown benchmark and calibration report from run_summary dict."""
    splits = summary["split_sizes"]
    lat = summary["latency_ms"]
    ablation = summary["ablation"]
    target_pct = float(summary["target_coverage"]) * 100.0

    lines: list[str] = [
        "# Benchmark & Uncertainty Calibration Report",
        "",
        f"- **Engine Version:** `{summary['version']}` | **Schema:** `{summary['schema_version']}` | **Anchor Snapshot:** `{summary['anchor_version']}`",
        f"- **Config:** `alpha={summary['alpha']}` (target coverage `{target_pct:.1f}%`), `min_bucket_size={summary['min_bucket_size']}`, `seed={summary['seed']}`",
        f"- **Splits:** `train={splits['train']}`, `calib={splits['calib']}`, `holdout_in_regime={splits['holdout_in_regime']}`, `holdout_shifted={splits['holdout_shifted']}`",
        f"- **Latency (ms):** `fit={lat['fit']}`, `calibrate={lat['calibrate']}`, `dcf_batch_all={lat['dcf_batch_all']}`, `report={lat['report']}`, `total_pipeline={lat['total_pipeline']}`",
        "",
        "## Mondrian Calibration Strata",
        "",
        f"Global CQR adjustment quantile `q_hat`: **{summary['global_q_hat_bps']:.3f} bps** (`n_calib={splits['calib']}`).",
        "",
        "| Bucket | `n_calib` | `q_hat` (bps) | Calibration Scope |",
        "|---|---:|---:|---|",
    ]
    for b_name in _ordered_buckets(summary["calibration_buckets"]):
        st = summary["calibration_buckets"][b_name]
        lines.append(f"| `{b_name}` | {st['n_calib']} | {st['q_hat_bps']:.3f} | `{st['calibration_scope']}` |")

    for split_key, heading in (
        ("holdout_in_regime", "Holdout: In-Regime"),
        ("holdout_shifted", "Holdout: Shifted Volatility Stress"),
    ):
        split_data = ablation[split_key]
        pt = split_data["point_accuracy"]
        iv = split_data["intervals"]
        lines.extend(
            [
                "",
                f"## {heading} (`n={split_data['n_bonds']}`)",
                "",
                f"- **Point MAE:** Matrix Pricing `{pt['matrix_pricing']['spread_mae_bps']:.2f} bps` (`${pt['matrix_pricing']['price_mae']:.3f}`) vs. Quantile GBDT Median `{pt['quantile_gbdt_median']['spread_mae_bps']:.2f} bps` (`${pt['quantile_gbdt_median']['price_mae']:.3f}`)",
                "",
                "| Method | Coverage | Worst-Bucket Undercov. | Mean Width ($) | Mean Width (bps) | Point Price MAE |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for m_key, m_label, _ in METHOD_SPECS:
            m = iv[m_key]
            lines.append(
                f"| {m_label} | {m['achieved_coverage'] * 100:.2f}% | "
                f"{m['worst_bucket_undercoverage'] * 100:.2f}% | "
                f"${m['avg_width_price']:.3f} | {m['avg_width_spread_bps']:.2f} | ${m['point_price_mae']:.3f} |"
            )

        lines.extend(
            [
                "",
                "### Per-Bucket Mondrian CQR Breakdown",
                "",
                "| Bucket | `n_eval` | `n_calib` | Scope | Coverage | Mean Width ($) | Mean Width (bps) |",
                "|---|---:|---:|---|---:|---:|---:|",
            ]
        )
        m_buckets = iv["mondrian_cqr"]["by_bucket"]
        for b_name in _ordered_buckets(m_buckets):
            b = m_buckets[b_name]
            lines.append(
                f"| `{b_name}` | {b['n_eval']} | {b['n_calib']} | `{b['calibration_scope']}` | "
                f"{b['achieved_coverage'] * 100:.2f}% | ${b['avg_width_price']:.3f} | {b['avg_width_spread_bps']:.2f} |"
            )

    lines.extend(
        [
            "",
            "## Generated Artifacts",
            "",
            "- `calibration_coverage.png` — 3-way empirical coverage ablation across credit x liquidity strata",
            "- `interval_widths.png` — regime-adaptive price interval widths & baseline MAE comparison",
            "- `run_summary.json` — machine-readable training, calibration, and ablation metrics",
            "- `model_bundle.joblib` — persisted model + conformal bundle for `yubi-val evaluate`",
            "",
        ]
    )
    return "\n".join(lines)


def generate_run_artifacts(
    summary: dict[str, Any],
    output_dir: Path,
    check_symlink_fn: Callable[[Path], None],
    write_bytes_fn: Callable[[Path, bytes], Path],
    write_text_fn: Callable[[Path, str], Path],
    t_start: float | None = None,
) -> dict[str, str]:
    """Render and atomically write calibration plots and Markdown report into output_dir."""
    cov_path = output_dir / "calibration_coverage.png"
    width_path = output_dir / "interval_widths.png"
    md_path = output_dir / "benchmark_report.md"

    for p in (cov_path, width_path, md_path):
        check_symlink_fn(p)

    t0 = time.perf_counter()
    cov_bytes = render_calibration_coverage_png(summary)
    width_bytes = render_interval_widths_png(summary)
    write_bytes_fn(cov_path, cov_bytes)
    write_bytes_fn(width_path, width_bytes)

    now = time.perf_counter()
    summary["latency_ms"]["report"] = round((now - t0) * 1000.0, 3)
    if t_start is not None:
        summary["latency_ms"]["total_pipeline"] = round((now - t_start) * 1000.0, 3)

    md_text = render_benchmark_markdown(summary)
    write_text_fn(md_path, md_text)

    return {
        "calibration_coverage_png": str(cov_path),
        "interval_widths_png": str(width_path),
        "benchmark_report_md": str(md_path),
    }
