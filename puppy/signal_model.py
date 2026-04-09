import os
import pickle
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List

import numpy as np
from sklearn.linear_model import LinearRegression, Ridge


FEATURE_COLUMNS = [
    "bullishness",
    "confidence",
    "risk",
    "bullishness_x_confidence",
    "bullishness_x_one_minus_risk",
    "confidence_x_one_minus_risk",
]


def compute_signal_score(signal: Dict[str, Any]) -> float:
    bullishness = float(signal.get("bullishness", 0.0))
    confidence = float(signal.get("confidence", 0.0))
    risk = float(signal.get("risk", 1.0))
    return bullishness * confidence * (1.0 - risk)


def build_feature_row(signal: Dict[str, Any]) -> Dict[str, float]:
    bullishness = float(signal.get("bullishness", 0.0))
    confidence = float(signal.get("confidence", 0.0))
    risk = float(signal.get("risk", 1.0))
    return {
        "bullishness": bullishness,
        "confidence": confidence,
        "risk": risk,
        "bullishness_x_confidence": bullishness * confidence,
        "bullishness_x_one_minus_risk": bullishness * (1.0 - risk),
        "confidence_x_one_minus_risk": confidence * (1.0 - risk),
    }


def baseline_policy_decision(
    signal: Dict[str, Any],
    buy_threshold: float = 0.20,
    sell_threshold: float = -0.20,
    risk_veto_threshold: float = 0.80,
) -> Dict[str, float | str]:
    signal_score = compute_signal_score(signal)
    risk = float(signal.get("risk", 1.0))
    if risk >= risk_veto_threshold:
        decision = "hold"
    elif signal_score >= buy_threshold:
        decision = "buy"
    elif signal_score <= sell_threshold:
        decision = "sell"
    else:
        decision = "hold"
    return {
        "signal_score": signal_score,
        "investment_decision": decision,
    }


@dataclass
class SignalDecisionModel:
    estimator: Any
    target_horizon_days: int
    buy_threshold: float = 0.01
    sell_threshold: float = -0.01
    risk_veto_threshold: float = 0.80
    feature_columns: List[str] = None

    def __post_init__(self) -> None:
        if self.feature_columns is None:
            self.feature_columns = list(FEATURE_COLUMNS)

    def _matrix(self, rows: Iterable[Dict[str, Any]]) -> np.ndarray:
        feature_rows = []
        for row in rows:
            features = build_feature_row(row)
            feature_rows.append([features[name] for name in self.feature_columns])
        return np.asarray(feature_rows, dtype=float)

    def fit(self, rows: List[Dict[str, Any]], targets: List[float]) -> "SignalDecisionModel":
        x = self._matrix(rows)
        y = np.asarray(targets, dtype=float)
        self.estimator.fit(x, y)
        return self

    def predict_return(self, row: Dict[str, Any]) -> float:
        x = self._matrix([row])
        return float(self.estimator.predict(x)[0])

    def predict_action(self, row: Dict[str, Any]) -> Dict[str, float | str]:
        predicted_excess_return = self.predict_return(row)
        risk = float(row.get("risk", 1.0))
        if risk >= self.risk_veto_threshold:
            decision = "hold"
        elif predicted_excess_return >= self.buy_threshold:
            decision = "buy"
        elif predicted_excess_return <= self.sell_threshold:
            decision = "sell"
        else:
            decision = "hold"
        return {
            "predicted_excess_return": predicted_excess_return,
            "investment_decision": decision,
        }

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str) -> "SignalDecisionModel":
        with open(path, "rb") as f:
            return pickle.load(f)


def make_signal_model(
    model_type: str,
    target_horizon_days: int,
    buy_threshold: float = 0.01,
    sell_threshold: float = -0.01,
    risk_veto_threshold: float = 0.80,
    alpha: float = 1.0,
) -> SignalDecisionModel:
    model_type = model_type.strip().lower()
    if model_type == "linear":
        estimator = LinearRegression()
    elif model_type == "ridge":
        estimator = Ridge(alpha=alpha)
    else:
        raise ValueError(f"Unsupported model_type={model_type}")
    return SignalDecisionModel(
        estimator=estimator,
        target_horizon_days=target_horizon_days,
        buy_threshold=buy_threshold,
        sell_threshold=sell_threshold,
        risk_veto_threshold=risk_veto_threshold,
    )
