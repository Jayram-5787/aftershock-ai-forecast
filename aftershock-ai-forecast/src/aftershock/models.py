"""M0 distance baseline and M1 logistic regression, stored as plain JSON (no pickle)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .features import FEATURES

M0_FEATURES = ["log_dist_epi"]


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


class LogitModel:
    """Standardise, then logistic regression. Fit with scikit-learn, predict with numpy."""

    def __init__(self, features, mean=None, std=None, coef=None, intercept=0.0, name="M1"):
        self.features, self.name = list(features), name
        self.mean, self.std, self.coef = mean, std, coef
        self.intercept = intercept

    def fit(self, df: pd.DataFrame, y, c: float = 1.0, seed: int = 42) -> LogitModel:
        from sklearn.linear_model import LogisticRegression

        x = df[self.features].to_numpy(float)
        self.mean, self.std = x.mean(0), x.std(0) + 1e-9
        lr = LogisticRegression(C=c, max_iter=1000, random_state=seed)
        lr.fit((x - self.mean) / self.std, np.asarray(y))
        self.coef, self.intercept = lr.coef_[0], float(lr.intercept_[0])
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Probability of at least one labelled aftershock per row; empty input -> empty array."""
        if len(df) == 0:
            return np.array([])
        x = (df[self.features].to_numpy(float) - self.mean) / self.std
        return _sigmoid(x @ self.coef + self.intercept)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "features": self.features,
            "mean": np.asarray(self.mean).tolist(),
            "std": np.asarray(self.std).tolist(),
            "coef": np.asarray(self.coef).tolist(),
            "intercept": self.intercept,
        }

    @classmethod
    def from_dict(cls, d: dict) -> LogitModel:
        return cls(
            d["features"],
            np.array(d["mean"]),
            np.array(d["std"]),
            np.array(d["coef"]),
            d["intercept"],
            d.get("name", "M1"),
        )


def new_m0() -> LogitModel:
    return LogitModel(M0_FEATURES, name="M0")


def new_m1() -> LogitModel:
    return LogitModel(FEATURES, name="M1")


def save_models(path: Path, models: dict[str, LogitModel], meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = {"meta": meta, "models": {k: m.to_dict() for k, m in models.items()}}
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")


def load_models(path: Path) -> dict[str, LogitModel]:
    d = json.loads(path.read_text(encoding="utf-8"))
    return {k: LogitModel.from_dict(v) for k, v in d["models"].items()}
