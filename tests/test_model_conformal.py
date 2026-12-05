"""Tests for QuantileSpreadModel, MatrixPricingBaseline, MondrianCQRCalibrator, and bundle persistence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import pickle

from yubi_valuation import __anchor_version__, __schema_version__, __version__
from yubi_valuation.contracts import CalibrationBucketError, SchemaValidationError, SpreadPrediction, ValuationError
from yubi_valuation.conformal import (
    GlobalCQRCalibrator,
    ModelBundle,
    MondrianCQRCalibrator,
    _conformal_quantile,
    load_bundle,
    save_bundle,
)
from yubi_valuation.data import extract_features, generate_benchmark_dataset, load_macro_anchors
from yubi_valuation.model import MatrixPricingBaseline, QuantileSpreadModel
from yubi_valuation.pricer import price_spread_intervals


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def test_quantile_model_sorts_crossing_quantiles_and_is_deterministic() -> None:
    anchors = load_macro_anchors(_repo_root())
    data = generate_benchmark_dataset(anchors, seed=42, n_total=1200)
    train_mask = data.splits == "train"
    eval_mask = data.splits == "holdout_in_regime"

    train_bonds = [b for b, m in zip(data.bonds, train_mask) if m]
    eval_bonds = [b for b, m in zip(data.bonds, eval_mask) if m]

    m1 = QuantileSpreadModel(alpha=0.10, seed=42).fit(extract_features(train_bonds), data.true_spread_bps[train_mask])
    m2 = QuantileSpreadModel(alpha=0.10, seed=42).fit(extract_features(train_bonds), data.true_spread_bps[train_mask])

    p1 = m1.predict(extract_features(eval_bonds))
    p2 = m2.predict(extract_features(eval_bonds))
    assert p1 == p2
    for sp in p1:
        assert 0.0 <= sp.q_lower_bps <= sp.q_point_bps <= sp.q_upper_bps <= 4500.0


def test_mondrian_cqr_global_fallback_and_strict_mode_exit() -> None:
    preds = [SpreadPrediction(90.0, 110.0, 130.0) for _ in range(25)]
    y_true = np.full(25, 115.0)
    buckets = ["IG_LIQUID"] * 20 + ["HY_ILLIQUID"] * 5

    cal = MondrianCQRCalibrator(alpha=0.10, min_bucket_size=10)
    cal.fit(preds, y_true, buckets, require_bucket_calibration=False)
    assert cal.bucket_stats["IG_LIQUID"].calibration_scope == "mondrian_bucket"
    assert cal.bucket_stats["HY_ILLIQUID"].calibration_scope == "global_fallback"

    out = cal.calibrate(preds[:2] + preds[-1:], ["IG_LIQUID", "UNKNOWN_BUCKET", "HY_ILLIQUID"])
    assert out[0].calibration_scope == "mondrian_bucket"
    assert out[1].calibration_scope == "global_fallback"
    assert out[2].calibration_scope == "global_fallback"

    # Strict mode fails closed with CalibrationBucketError (exit code 4)
    strict_cal = MondrianCQRCalibrator(alpha=0.10, min_bucket_size=10)
    with pytest.raises(CalibrationBucketError):
        strict_cal.fit(preds, y_true, buckets, require_bucket_calibration=True)
    with pytest.raises(CalibrationBucketError):
        cal.calibrate(preds[:1], ["HY_ILLIQUID"], require_bucket_calibration=True)


def test_negative_q_hat_clamping_preserves_interval_ordering() -> None:
    # Over-covering raw intervals produce negative q_hat; ordering must still hold
    preds = [SpreadPrediction(50.0, 100.0, 150.0) for _ in range(15)]
    y_true = np.full(15, 100.0)  # E_i = -50.0 => q_hat = -50.0 => width collapses cleanly to 0 at 100.0
    cal = MondrianCQRCalibrator(alpha=0.10, min_bucket_size=10).fit(preds, y_true, ["IG_LIQUID"] * 15)
    res = cal.calibrate([SpreadPrediction(80.0, 100.0, 120.0)], ["IG_LIQUID"])
    assert res[0].spread_lower_bps <= res[0].spread_estimate_bps <= res[0].spread_upper_bps


def test_end_to_end_pipeline_coverage_ablation_and_bundle_roundtrip(tmp_path: Path) -> None:
    anchors = load_macro_anchors(_repo_root())
    data = generate_benchmark_dataset(anchors, seed=42, n_total=4000)

    tr = data.splits == "train"
    ca = data.splits == "calib"
    ho = data.splits == "holdout_in_regime"

    tr_bonds = [b for b, m in zip(data.bonds, tr) if m]
    ca_bonds = [b for b, m in zip(data.bonds, ca) if m]
    ho_bonds = [b for b, m in zip(data.bonds, ho) if m]

    tr_feats = extract_features(tr_bonds)
    ca_feats = extract_features(ca_bonds)
    ho_feats = extract_features(ho_bonds)

    matrix = MatrixPricingBaseline().fit(tr_bonds, data.true_spread_bps[tr])
    qmodel = QuantileSpreadModel(alpha=0.10, seed=42).fit(tr_feats, data.true_spread_bps[tr])

    ca_preds = qmodel.predict(ca_feats)
    m_cal = MondrianCQRCalibrator(alpha=0.10, min_bucket_size=100).fit(
        ca_preds, data.true_spread_bps[ca], ca_feats.mondrian_buckets, require_bucket_calibration=True
    )
    g_cal = GlobalCQRCalibrator(alpha=0.10).fit(ca_preds, data.true_spread_bps[ca])

    # Evaluate on holdout_in_regime
    ho_preds = qmodel.predict(ho_feats)
    ho_intervals = m_cal.calibrate(ho_preds, ho_feats.mondrian_buckets, require_bucket_calibration=True)
    priced = price_spread_intervals(ho_bonds, ho_intervals, alpha=0.10)

    y_ho_price = data.true_clean_price[ho]
    p_low = np.array([p.price_lower for p in priced])
    p_est = np.array([p.price_estimate for p in priced])
    p_high = np.array([p.price_upper for p in priced])

    # Every bond obeys price_lower <= price_estimate <= price_upper
    assert np.all(p_low <= p_est)
    assert np.all(p_est <= p_high)

    # Empirical coverage in-regime should be near 90% (within [0.85, 0.95])
    coverage = float(np.mean((y_ho_price >= p_low) & (y_ho_price <= p_high)))
    assert 0.85 <= coverage <= 0.95, f"Out-of-range empirical coverage: {coverage:.3f}"

    # Quantile GBDT beats Matrix-Pricing baseline on holdout MAE
    y_ho_sp = data.true_spread_bps[ho]
    matrix_mae = float(np.mean(np.abs(matrix.predict(ho_bonds) - y_ho_sp)))
    gbdt_mae = float(np.mean(np.abs(np.array([p.q_point_bps for p in ho_preds]) - y_ho_sp)))
    assert gbdt_mae < matrix_mae, f"Expected GBDT MAE ({gbdt_mae:.2f}) < Matrix MAE ({matrix_mae:.2f})"

    # Illiquid bonds have wider average price intervals than liquid bonds
    buckets_ho = np.array(ho_feats.mondrian_buckets)
    illiq_mask = np.char.endswith(buckets_ho.astype(str), "ILLIQUID")
    liq_mask = ~illiq_mask
    assert np.mean(p_high[illiq_mask] - p_low[illiq_mask]) > np.mean(p_high[liq_mask] - p_low[liq_mask])

    # Bundle save + load roundtrip preserves predictions
    bundle_path = save_bundle(
        ModelBundle(
            quantile_model=qmodel,
            mondrian_calibrator=m_cal,
            global_calibrator=g_cal,
            matrix_baseline=matrix,
            version=__version__,
            schema_version=__schema_version__,
            anchor_version=__anchor_version__,
            seed=42,
            alpha=0.10,
            min_bucket_size=100,
        ),
        tmp_path / "model_bundle.joblib",
    )
    loaded = load_bundle(bundle_path)
    assert loaded.quantile_model.predict(extract_features(ho_bonds[:5])) == ho_preds[:5]


def test_security_and_conformal_regressions(tmp_path: Path) -> None:
    """Regressions for F1 (malicious pickle blocked), F10 (2D y / NaN), F11 (exact rank), F12 (fallback n_calib)."""
    # F11: exact k = ceil((n+1)*(1-alpha)) order statistic
    scores = np.arange(1.0, 20.0)  # n=19, alpha=0.10 => ceil(20*0.9)=18 => 18.0
    assert _conformal_quantile(scores, 0.10) == pytest.approx(18.0)

    # F10: reject 2D (N, 1) targets and NaN in GlobalCQRCalibrator
    preds = [SpreadPrediction(90.0, 110.0, 130.0) for _ in range(15)]
    with pytest.raises(SchemaValidationError):
        MondrianCQRCalibrator().fit(preds, np.ones((15, 1)), ["IG_LIQUID"] * 15)
    with pytest.raises(SchemaValidationError):
        GlobalCQRCalibrator().fit(preds, np.ones((15, 1)))
    bad_y = np.ones(15)
    bad_y[0] = float("nan")
    with pytest.raises(SchemaValidationError):
        GlobalCQRCalibrator().fit(preds, bad_y)

    # F12: underpopulated fallback reports global_n_calib
    cal = MondrianCQRCalibrator(alpha=0.10, min_bucket_size=10).fit(
        preds, np.full(15, 110.0), ["IG_LIQUID"] * 12 + ["HY_ILLIQUID"] * 3
    )
    assert cal.calibrate(preds[:1], ["HY_ILLIQUID"])[0].n_calib == 15

    # F1: malicious pickle payload attempting builtins.eval is blocked before execution
    class _Evil:
        def __reduce__(self):
            return (eval, ("1+1",))

    evil_path = tmp_path / "evil.joblib"
    with evil_path.open("wb") as handle:
        pickle.dump(_Evil(), handle)
    with pytest.raises(ValuationError, match="Blocked disallowed pickle global"):
        load_bundle(evil_path)

    # Unpickled ModelBundle invariant checks: reject sub-component alpha mismatch or unfitted model
    from yubi_valuation import __anchor_version__, __schema_version__, __version__
    from yubi_valuation.conformal import GlobalCQRCalibrator as _GCQR, ModelBundle, save_bundle
    from yubi_valuation.data import generate_benchmark_dataset, load_macro_anchors, extract_features
    from yubi_valuation.model import MatrixPricingBaseline, QuantileSpreadModel

    root = Path(__file__).resolve().parents[1]
    anchors = load_macro_anchors(root)
    ds = generate_benchmark_dataset(anchors=anchors, seed=42, n_total=400)
    tr_idx = [i for i, s in enumerate(ds.splits) if s == "train"]
    ca_idx = [i for i, s in enumerate(ds.splits) if s == "calib"]
    tr_bonds = [ds.bonds[i] for i in tr_idx]
    ca_bonds = [ds.bonds[i] for i in ca_idx]
    tr_feats = extract_features(tr_bonds)
    ca_feats = extract_features(ca_bonds)
    qm = QuantileSpreadModel(alpha=0.20, seed=42).fit(tr_feats, ds.true_spread_bps[tr_idx])
    ca_preds = qm.predict(ca_feats)
    m_cal = MondrianCQRCalibrator(alpha=0.10, min_bucket_size=10).fit(
        ca_preds, ds.true_spread_bps[ca_idx], ca_feats.mondrian_buckets
    )
    g_cal = _GCQR(alpha=0.10).fit(ca_preds, ds.true_spread_bps[ca_idx])
    mb = MatrixPricingBaseline().fit(tr_bonds, ds.true_spread_bps[tr_idx])

    tampered = ModelBundle(
        quantile_model=qm,  # alpha=0.20 vs bundle alpha=0.10
        mondrian_calibrator=m_cal,
        global_calibrator=g_cal,
        matrix_baseline=mb,
        version=__version__,
        schema_version=__schema_version__,
        anchor_version=__anchor_version__,
        seed=42,
        alpha=0.10,
        min_bucket_size=10,
    )
    tampered_path = save_bundle(tampered, tmp_path / "tampered_alpha.joblib")
    with pytest.raises(ValuationError, match="alpha mismatch|invariant"):
        load_bundle(tampered_path)

    # Object-dtype NumpyArrayWrapper RCE bypass (joblib internal pickle.load) must be blocked
    import collections
    import io
    import joblib
    from joblib.numpy_pickle import NumpyArrayWrapper

    obj_arr_path = tmp_path / "evil_obj_array.joblib"
    joblib.dump(np.array([collections.OrderedDict([("pwn", 1)])], dtype=object), obj_arr_path, compress=0)
    with pytest.raises(ValuationError, match="object-dtype|Disallowed"):
        load_bundle(obj_arr_path)

    # Oversized NumpyArrayWrapper shape OOM DoS must be blocked before numpy allocation
    oom_path = tmp_path / "evil_oom.joblib"
    buf = io.BytesIO()
    wrapper = NumpyArrayWrapper(np.ndarray, (10**12,), "C", np.dtype("float64"))
    with oom_path.open("wb") as handle:
        pickle.dump(wrapper, handle)
    with pytest.raises(ValuationError, match="exceeds|size"):
        load_bundle(oom_path)

    # Direct np.ndarray invocation via pickle REDUCE bypasses NumpyArrayWrapper and must be blocked
    class _DirectNdarrayReduce:
        def __reduce__(self):
            return (np.ndarray, ((2,), np.dtype("O")))

    direct_nd_path = tmp_path / "evil_direct_ndarray.joblib"
    with direct_nd_path.open("wb") as handle:
        pickle.dump(_DirectNdarrayReduce(), handle)
    with pytest.raises(ValuationError, match="Blocked direct ndarray"):
        load_bundle(direct_nd_path)

    # Crafted cyclic TreePredictor nodes array must fail _validate_loaded_bundle before predict()
    from sklearn.ensemble._hist_gradient_boosting.predictor import PREDICTOR_RECORD_DTYPE, TreePredictor

    bad_nodes = np.zeros(2, dtype=PREDICTOR_RECORD_DTYPE)
    bad_nodes[0]["is_leaf"] = 0
    bad_nodes[0]["feature_idx"] = 0
    bad_nodes[0]["left"] = 0  # cyclic self-loop
    bad_nodes[0]["right"] = 1
    bad_nodes[1]["is_leaf"] = 1
    bad_qm = QuantileSpreadModel(alpha=0.10, seed=42).fit(tr_feats, ds.true_spread_bps[tr_idx])
    ca_preds_valid = bad_qm.predict(ca_feats)
    bad_qm.model_low._predictors = [[TreePredictor(bad_nodes, np.zeros((0, 8), dtype=np.uint32), np.zeros((0, 8), dtype=np.uint32))]]
    bad_m_cal = MondrianCQRCalibrator(alpha=0.10, min_bucket_size=10).fit(
        ca_preds_valid, ds.true_spread_bps[ca_idx], ca_feats.mondrian_buckets
    )
    bad_g_cal = _GCQR(alpha=0.10).fit(ca_preds_valid, ds.true_spread_bps[ca_idx])
    cyclic_bundle = ModelBundle(
        quantile_model=bad_qm,
        mondrian_calibrator=bad_m_cal,
        global_calibrator=bad_g_cal,
        matrix_baseline=mb,
        version=__version__,
        schema_version=__schema_version__,
        anchor_version=__anchor_version__,
        seed=42,
        alpha=0.10,
        min_bucket_size=10,
    )
    cyclic_path = save_bundle(cyclic_bundle, tmp_path / "evil_cyclic_tree.joblib")
    with pytest.raises(ValuationError, match="TreePredictor|cyclic|bounds"):
        load_bundle(cyclic_path)

    # Pickle INST/OBJ opcodes must not bypass direct ndarray / RNG guards
    inst_payload = b"(I5\ncnumpy\ndtype\n(S'O'\ntRinumpy\nndarray\n."
    inst_path = tmp_path / "evil_inst.joblib"
    inst_path.write_bytes(inst_payload)
    with pytest.raises(ValuationError, match="Blocked"):
        load_bundle(inst_path)

    # Crafted TreePredictor categorical bitset node while _bin_mapper has no categorical bins must fail
    cat_nodes_2 = np.zeros(2, dtype=PREDICTOR_RECORD_DTYPE)
    cat_nodes_2[0]["is_leaf"] = 0
    cat_nodes_2[0]["feature_idx"] = 0
    cat_nodes_2[0]["is_categorical"] = 1
    cat_nodes_2[0]["bitset_idx"] = 0
    cat_nodes_2[0]["left"] = 1
    cat_nodes_2[0]["right"] = 1
    cat_nodes_2[1]["is_leaf"] = 1
    bad_cat_qm = QuantileSpreadModel(alpha=0.10, seed=42).fit(tr_feats, ds.true_spread_bps[tr_idx])
    bad_cat_qm.model_low._predictors = [[TreePredictor(cat_nodes_2, np.zeros((1, 8), dtype=np.uint32), np.zeros((1, 8), dtype=np.uint32))]]
    cat_bundle = ModelBundle(
        quantile_model=bad_cat_qm,
        mondrian_calibrator=bad_m_cal,
        global_calibrator=bad_g_cal,
        matrix_baseline=mb,
        version=__version__,
        schema_version=__schema_version__,
        anchor_version=__anchor_version__,
        seed=42,
        alpha=0.10,
        min_bucket_size=10,
    )
    cat_path = save_bundle(cat_bundle, tmp_path / "evil_cat_oob.joblib")
    with pytest.raises(ValuationError, match="categorical|TreePredictor"):
        load_bundle(cat_path)

    # A1: Direct SeedSequence/PCG64 REDUCE calls must be blocked (prevents quadratic big-int CPU DoS)
    class _EvilSeedSeqReduce:
        def __reduce__(self):
            return (np.random.SeedSequence, (42,))

    ss_path = tmp_path / "evil_seedseq.joblib"
    with ss_path.open("wb") as handle:
        pickle.dump(_EvilSeedSeqReduce(), handle)
    with pytest.raises(ValuationError, match="Blocked"):
        load_bundle(ss_path)

    # A5: Non-float64 baseline prediction dtype must be rejected
    f16_qm = QuantileSpreadModel(alpha=0.10, seed=42).fit(tr_feats, ds.true_spread_bps[tr_idx])
    f16_qm.model_low._baseline_prediction = np.array([[100.0]], dtype=np.float16)
    f16_bundle = ModelBundle(
        quantile_model=f16_qm,
        mondrian_calibrator=bad_m_cal,
        global_calibrator=bad_g_cal,
        matrix_baseline=mb,
        version=__version__,
        schema_version=__schema_version__,
        anchor_version=__anchor_version__,
        seed=42,
        alpha=0.10,
        min_bucket_size=10,
    )
    f16_path = save_bundle(f16_bundle, tmp_path / "evil_float16_baseline.joblib")
    with pytest.raises(ValuationError, match="fitted state|schema"):
        load_bundle(f16_path)
