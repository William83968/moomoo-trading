from __future__ import annotations

FILTER_REQUIRED_COLUMNS = [
    "ticker",
    "score",
    "vol",
    "avg_volume",
    "regime_fit_score",
    "expected_regime_exposure",
]

HEDGING_REQUIRED_COLUMNS = [
    "ticker",
    "capital_weight",
    "compute_priority",
    "final_hedge_score",
    "max_risk",
    "hedge_ratio",
    "risk_score",
    "aggressiveness",
    "heston_multiplier",
]

