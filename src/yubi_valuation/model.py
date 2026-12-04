"""Spread-space Matrix-Pricing baseline and Quantile GBDT models."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from yubi_valuation.contracts import (
    BondTerms,
    FeatureFrame,
    SchemaValidationError,
    SpreadPrediction,
    ValuationError,
    is_integral_number,
    is_real_number,
)
from yubi_valuation.data import canonicalize_rating

MAX_PREDICTED_SPREAD_BPS = 4500.0
MIN_PREDICTED_SPREAD_BPS = 0.0


def _tenor_bucket(maturity_years: float) -> str:
    if maturity_years <= 3.0:
        return "short"
    if maturity_years <= 7.0:
        return "medium"
    if maturity_years <= 15.0:
        return "long"
    return "ultra"


class MatrixPricingBaseline:
    """Transparent fixed-income matrix pricer using (rating, tenor_bucket) medians."""

    def __init__(self) -> None:
        self.cell_medians: dict[tuple[str, str], float] = {}
        self.rating_medians: dict[str, float] = {}
        self.global_median: float = 120.0
        self.is_fitted: bool = False

    def fit(self, bonds: Sequence[BondTerms], y_spread_bps: np.ndarray) -> MatrixPricingBaseline:
        y = np.asarray(y_spread_bps, dtype=np.float64)
        if y.ndim != 1 or len(bonds) == 0 or len(bonds) != y.shape[0]:
            raise SchemaValidationError(
                what="MatrixPricingBaseline.fit requires non-empty 1D aligned bonds and spreads.",
                fix="Pass non-empty equal-length bonds and 1D y_spread_bps.",
            )
        if not np.all(np.isfinite(y)):
            raise SchemaValidationError(
                what="Non-finite spread targets passed to MatrixPricingBaseline.fit.",
                fix="Ensure all training spread targets are finite floats.",
            )

        by_cell: dict[tuple[str, str], list[float]] = {}
        by_rating: dict[str, list[float]] = {}
        for bond, sp in zip(bonds, y):
            r = canonicalize_rating(bond.rating)
            tb = _tenor_bucket(bond.maturity_years)
            by_cell.setdefault((r, tb), []).append(float(sp))
            by_rating.setdefault(r, []).append(float(sp))

        self.cell_medians = {k: float(np.median(v)) for k, v in by_cell.items()}
        self.rating_medians = {k: float(np.median(v)) for k, v in by_rating.items()}
        self.global_median = float(np.median(y))
        self.is_fitted = True
        return self

    def predict(self, bonds: Sequence[BondTerms]) -> np.ndarray:
        if not self.is_fitted:
            raise ValuationError(
                what="MatrixPricingBaseline.predict called before fit.",
                fix="Fit MatrixPricingBaseline on training data before predicting.",
            )
        preds = np.empty(len(bonds), dtype=np.float64)
        for i, bond in enumerate(bonds):
            r = canonicalize_rating(bond.rating)
            tb = _tenor_bucket(bond.maturity_years)
            preds[i] = self.cell_medians.get(
                (r, tb),
                self.rating_medians.get(r, self.global_median),
            )
        return preds


@dataclass
class QuantileSpreadModel:
    """Three HistGradientBoostingRegressor quantile models (alpha/2, 0.50, 1 - alpha/2)."""

    alpha: float = 0.10
    seed: int = 42
    max_iter: int = 200
    max_leaf_nodes: int = 31
    min_samples_leaf: int = 20
    learning_rate: float = 0.06
    is_fitted: bool = False
    feature_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not is_real_number(self.alpha) or not math.isfinite(float(self.alpha)) or not (0.01 <= float(self.alpha) <= 0.50):
            raise SchemaValidationError(
                what=f"Invalid alpha={self.alpha!r} for QuantileSpreadModel.",
                fix="Provide alpha in [0.01, 0.50].",
            )
        if not is_integral_number(self.seed) or not (0 <= int(self.seed) < 2**32):
            raise SchemaValidationError(what=f"Invalid seed={self.seed!r}.", fix="Provide seed in [0, 2^32).")
        if not is_integral_number(self.max_iter) or int(self.max_iter) < 1:
            raise SchemaValidationError(what=f"Invalid max_iter={self.max_iter!r}.", fix="Provide max_iter >= 1.")
        if not is_integral_number(self.max_leaf_nodes) or int(self.max_leaf_nodes) < 2:
            raise SchemaValidationError(what=f"Invalid max_leaf_nodes={self.max_leaf_nodes!r}.", fix="Provide max_leaf_nodes >= 2.")
        if not is_integral_number(self.min_samples_leaf) or int(self.min_samples_leaf) < 1:
            raise SchemaValidationError(what=f"Invalid min_samples_leaf={self.min_samples_leaf!r}.", fix="Provide min_samples_leaf >= 1.")
        if not is_real_number(self.learning_rate) or not math.isfinite(float(self.learning_rate)) or not (0.0 < float(self.learning_rate) <= 1.0):
            raise SchemaValidationError(what=f"Invalid learning_rate={self.learning_rate!r}.", fix="Provide learning_rate in (0, 1].")
        self.alpha = float(self.alpha)
        q_low = self.alpha / 2.0
        q_high = 1.0 - self.alpha / 2.0
        common_kwargs = dict(
            loss="quantile",
            max_iter=int(self.max_iter),
            max_leaf_nodes=int(self.max_leaf_nodes),
            min_samples_leaf=int(self.min_samples_leaf),
            learning_rate=float(self.learning_rate),
            random_state=int(self.seed),
        )
        self.model_low = HistGradientBoostingRegressor(quantile=q_low, **common_kwargs)
        self.model_point = HistGradientBoostingRegressor(quantile=0.50, **common_kwargs)
        self.model_high = HistGradientBoostingRegressor(quantile=q_high, **common_kwargs)

    def fit(self, features: FeatureFrame, y_spread_bps: np.ndarray) -> QuantileSpreadModel:
        X = np.asarray(features.rows, dtype=np.float64)
        y = np.asarray(y_spread_bps, dtype=np.float64)
        if X.ndim != 2 or y.ndim != 1 or X.shape[0] == 0 or X.shape[0] != y.shape[0]:
            raise SchemaValidationError(
                what="QuantileSpreadModel.fit requires non-empty aligned 2D FeatureFrame and 1D targets.",
                fix="Provide non-empty FeatureFrame and matching 1D spread target array.",
            )
        if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
            raise SchemaValidationError(
                what="Non-finite values in training features or spread targets.",
                fix="Ensure all training inputs and targets are finite.",
            )

        self.model_low.fit(X, y)
        self.model_point.fit(X, y)
        self.model_high.fit(X, y)
        self.feature_names = features.feature_names
        self.is_fitted = True
        return self

    def predict(self, features: FeatureFrame) -> list[SpreadPrediction]:
        if not self.is_fitted:
            raise ValuationError(
                what="QuantileSpreadModel.predict called before fit.",
                fix="Fit QuantileSpreadModel or load a trained bundle before predicting.",
            )
        if features.feature_names != self.feature_names:
            raise SchemaValidationError(
                what=f"Feature schema mismatch: expected {self.feature_names}, got {features.feature_names}.",
                fix="Extract features using the matching schema version.",
            )
        if len(features.rows) == 0:
            raise SchemaValidationError(
                what="Cannot predict on empty FeatureFrame (0 rows).",
                fix="Provide at least one row in FeatureFrame.",
            )

        X = np.asarray(features.rows, dtype=np.float64)
        raw = np.column_stack(
            [
                self.model_low.predict(X),
                self.model_point.predict(X),
                self.model_high.predict(X),
            ]
        )
        # Anti-crossing isotonic sort & operational yield-domain clipping
        sorted_q = np.sort(raw, axis=1)
        clipped = np.clip(sorted_q, MIN_PREDICTED_SPREAD_BPS, MAX_PREDICTED_SPREAD_BPS)

        return [
            SpreadPrediction(
                q_lower_bps=float(row[0]),
                q_point_bps=float(row[1]),
                q_upper_bps=float(row[2]),
            )
            for row in clipped
        ]
