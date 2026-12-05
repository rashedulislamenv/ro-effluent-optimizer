"""Machine-learning surrogate of RO performance fitted to operating data.

One scikit-learn ``GradientBoostingRegressor`` is fitted per target:

* features: ``feed_tds_mg_l`` (mg/L), ``temperature_c`` (C),
  ``pressure_bar`` (bar), ``feed_flow_m3_h`` (m3/h)
* targets: ``permeate_tds_mg_l`` (mg/L), ``recovery`` (fraction 0-1),
  ``sec_kwh_m3`` (kWh per m3 of permeate)

Model skill is reported from shuffled K-fold cross-validation using
out-of-fold predictions::

    R2  = 1 - sum((y - y_hat)^2) / sum((y - mean(y))^2)
    MAE = mean(|y - y_hat|)

The surrogate only knows the plant that produced the training data (its
membrane area, membrane type and equipment) and is only meaningful inside
the range of operating conditions present in that data.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict

FEATURES: tuple[str, ...] = (
    "feed_tds_mg_l",
    "temperature_c",
    "pressure_bar",
    "feed_flow_m3_h",
)
TARGETS: tuple[str, ...] = ("permeate_tds_mg_l", "recovery", "sec_kwh_m3")

_FORMAT_VERSION = 1
_MIN_TRAINING_ROWS = 20


def _numeric_matrix(data: pd.DataFrame, columns: tuple[str, ...]) -> np.ndarray:
    """Return ``data[columns]`` as a finite float array or raise ``ValueError``."""
    missing = [c for c in columns if c not in data.columns]
    if missing:
        raise ValueError(f"missing required column(s): {', '.join(missing)}")
    try:
        matrix = data[list(columns)].to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"columns {list(columns)} must be numeric: {exc}") from exc
    if not np.isfinite(matrix).all():
        bad = [c for i, c in enumerate(columns) if not np.isfinite(matrix[:, i]).all()]
        raise ValueError(
            f"missing or non-finite values in column(s): {', '.join(bad)}"
        )
    return matrix


@dataclass
class SurrogateModel:
    """Fitted surrogate: one gradient-boosting regressor per target.

    Attributes
    ----------
    estimators : mapping target name -> fitted regressor.
    feature_ranges : mapping feature name -> (min, max) seen in training.
    cv_metrics : mapping target name -> {"r2": ..., "mae": ...} from
        cross-validation.
    n_samples : number of training rows.
    cv_folds : number of cross-validation folds used for ``cv_metrics``.
    sklearn_version : scikit-learn version the estimators were fitted with.
    """

    estimators: dict[str, GradientBoostingRegressor]
    feature_ranges: dict[str, tuple[float, float]]
    cv_metrics: dict[str, dict[str, float]]
    n_samples: int
    cv_folds: int
    sklearn_version: str

    def predict(self, data: pd.DataFrame) -> pd.DataFrame:
        """Predict the targets for new operating points.

        Parameters
        ----------
        data : DataFrame containing the four feature columns.

        Returns
        -------
        DataFrame
            Feature columns, one column per target, and a boolean column
            ``within_training_range`` that is False where any feature lies
            outside the range seen in training (extrapolation).
        """
        if len(data) == 0:
            raise ValueError("no operating points to predict")
        x = _numeric_matrix(data, FEATURES)
        out = pd.DataFrame(x, columns=list(FEATURES), index=data.index)
        for target in TARGETS:
            out[target] = self.estimators[target].predict(x)
        lows = np.array([self.feature_ranges[f][0] for f in FEATURES])
        highs = np.array([self.feature_ranges[f][1] for f in FEATURES])
        out["within_training_range"] = ((x >= lows) & (x <= highs)).all(axis=1)
        return out

    def predict_point(
        self,
        feed_tds_mg_l: float,
        temperature_c: float,
        pressure_bar: float,
        feed_flow_m3_h: float,
    ) -> tuple[float, float, float]:
        """Predict ``(permeate_tds_mg_l, recovery, sec_kwh_m3)`` for one point."""
        x = np.array([[feed_tds_mg_l, temperature_c, pressure_bar, feed_flow_m3_h]])
        if not np.isfinite(x).all():
            raise ValueError("operating point values must be finite numbers")
        values = [float(self.estimators[t].predict(x)[0]) for t in TARGETS]
        return values[0], values[1], values[2]

    def range_warnings(self, **values: float | tuple[float, float]) -> list[str]:
        """Describe which supplied feature values fall outside the training range.

        Each keyword is a feature name mapped to a single value or a
        ``(low, high)`` interval. Returns one message per offending feature.
        """
        messages = []
        for name, value in values.items():
            if name not in self.feature_ranges:
                raise ValueError(f"unknown feature {name!r}")
            low, high = self.feature_ranges[name]
            lo, hi = value if isinstance(value, tuple) else (value, value)
            if lo < low or hi > high:
                messages.append(
                    f"{name} [{lo:g}, {hi:g}] extends outside the training range "
                    f"[{low:g}, {high:g}]; surrogate predictions there are "
                    "extrapolations"
                )
        return messages

    def save(self, path: str | Path) -> None:
        """Save the model to ``path`` with joblib."""
        payload = {
            "format_version": _FORMAT_VERSION,
            "features": list(FEATURES),
            "targets": list(TARGETS),
            "estimators": self.estimators,
            "feature_ranges": self.feature_ranges,
            "cv_metrics": self.cv_metrics,
            "n_samples": self.n_samples,
            "cv_folds": self.cv_folds,
            "sklearn_version": self.sklearn_version,
        }
        joblib.dump(payload, path)

    @classmethod
    def load(cls, path: str | Path) -> "SurrogateModel":
        """Load a model written by :meth:`save`.

        joblib files are pickles: only load model files you created yourself
        or obtained from a source you trust.
        """
        if not Path(path).is_file():
            raise FileNotFoundError(f"model file not found: {path}")
        payload = joblib.load(path)
        if (
            not isinstance(payload, dict)
            or payload.get("format_version") != _FORMAT_VERSION
            or payload.get("features") != list(FEATURES)
            or payload.get("targets") != list(TARGETS)
        ):
            raise ValueError(f"{path} is not a roopt surrogate model file")
        return cls(
            estimators=payload["estimators"],
            feature_ranges={
                k: (float(v[0]), float(v[1]))
                for k, v in payload["feature_ranges"].items()
            },
            cv_metrics=payload["cv_metrics"],
            n_samples=int(payload["n_samples"]),
            cv_folds=int(payload["cv_folds"]),
            sklearn_version=str(payload["sklearn_version"]),
        )

    def summary(self) -> dict[str, Any]:
        """Return training metadata and cross-validation metrics as a dict."""
        return {
            "n_samples": self.n_samples,
            "cv_folds": self.cv_folds,
            "cv_metrics": self.cv_metrics,
            "feature_ranges": {k: list(v) for k, v in self.feature_ranges.items()},
            "sklearn_version": self.sklearn_version,
        }


def train_surrogate(
    data: pd.DataFrame,
    n_estimators: int = 300,
    learning_rate: float = 0.05,
    max_depth: int = 3,
    cv_folds: int = 5,
    random_state: int = 0,
) -> SurrogateModel:
    """Fit the surrogate on historical operating data.

    Parameters
    ----------
    data : DataFrame with the feature and target columns listed in
        :data:`FEATURES` and :data:`TARGETS`; no missing values.
    n_estimators, learning_rate, max_depth : gradient-boosting
        hyper-parameters, shared by the three regressors.
    cv_folds : number of shuffled K-fold splits (>= 2) used for the reported
        R2 and MAE.
    random_state : seed for the fold shuffling and the regressors.

    Returns
    -------
    SurrogateModel
        Regressors refitted on all rows, with cross-validation metrics.
    """
    if n_estimators < 1:
        raise ValueError(f"n_estimators must be >= 1, got {n_estimators}")
    if learning_rate <= 0:
        raise ValueError(f"learning_rate must be > 0, got {learning_rate}")
    if max_depth < 1:
        raise ValueError(f"max_depth must be >= 1, got {max_depth}")
    if cv_folds < 2:
        raise ValueError(f"cv_folds must be >= 2, got {cv_folds}")
    x = _numeric_matrix(data, FEATURES)
    y = _numeric_matrix(data, TARGETS)
    n_rows = x.shape[0]
    if n_rows < max(_MIN_TRAINING_ROWS, cv_folds):
        raise ValueError(
            f"at least {max(_MIN_TRAINING_ROWS, cv_folds)} training rows are "
            f"required, got {n_rows}"
        )

    folds = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    estimators: dict[str, GradientBoostingRegressor] = {}
    metrics: dict[str, dict[str, float]] = {}
    for column, target in enumerate(TARGETS):
        estimator = GradientBoostingRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            random_state=random_state,
        )
        out_of_fold = cross_val_predict(estimator, x, y[:, column], cv=folds)
        metrics[target] = {
            "r2": float(r2_score(y[:, column], out_of_fold)),
            "mae": float(mean_absolute_error(y[:, column], out_of_fold)),
        }
        estimators[target] = estimator.fit(x, y[:, column])

    return SurrogateModel(
        estimators=estimators,
        feature_ranges={
            f: (float(x[:, i].min()), float(x[:, i].max()))
            for i, f in enumerate(FEATURES)
        },
        cv_metrics=metrics,
        n_samples=n_rows,
        cv_folds=cv_folds,
        sklearn_version=sklearn.__version__,
    )
