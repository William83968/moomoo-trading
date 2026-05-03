from __future__ import annotations

import hashlib
import json
import pickle
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.integrate import quad

from pipeline_schema import FILTER_REQUIRED_COLUMNS, HEDGING_REQUIRED_COLUMNS

# ---------------------------------------------------------------------------
# HMM Constants
# ---------------------------------------------------------------------------
HMM_TRAINING_BASKET = ["SPY", "QQQ", "IWM"]
HMM_MODEL_PATH = Path("outputs/hmm_model.pkl")
HMM_METADATA_PATH = Path("outputs/hmm_metadata.json")

BOOTSTRAP_LOOKBACK_YEARS = 8
IDEAL_LOOKBACK_YEARS = 10
ROLLING_WINDOW_YEARS = 3
RETRAIN_INTERVAL_DAYS = 7
INFERENCE_WARMUP_DAYS = 45


@dataclass
class HMMResult:
    """Result of HMM regime inference."""
    regime: str
    confidence: float
    regime_probs: Dict[str, float] = field(default_factory=dict)


class RegimeHMM:
    """
    Hidden Markov Model for market regime detection.
    
    Trains on a basket of ETFs (SPY, QQQ, IWM) and detects Bull, Range, Bear regimes.
    Outputs regime + confidence (posterior probability).
    """
    
    def __init__(self, n_states: int = 3, random_state: int = 42):
        self.n_states = n_states
        self.random_state = random_state
        self.model = None
        self.state_to_regime: Dict[int, str] = {}
        self._trained_at: Optional[datetime] = None
        self._data_hash: Optional[str] = None
    
    def _fetch_basket_returns(
        self,
        lookback_years: float,
        data_source: str = "yfinance",
    ) -> pd.Series:
        """Fetch and aggregate returns from the training basket."""
        from data import fetch_ohlcv
        
        end_date = datetime.now()
        all_returns = []
        
        for ticker in HMM_TRAINING_BASKET:
            period = f"{int(lookback_years)}y"
            df = fetch_ohlcv(ticker, period=period, source=data_source)
            if df.empty or "Close" not in df.columns:
                print(f"[HMM] Warning: No data for {ticker}, skipping")
                continue
            close = df["Close"].dropna()
            if len(close) < 100:
                print(f"[HMM] Warning: Insufficient data for {ticker} ({len(close)} bars)")
                continue
            returns = close.pct_change().dropna()
            returns.name = ticker
            all_returns.append(returns)
        
        if not all_returns:
            raise RuntimeError("No data available for HMM training basket")
        
        combined = pd.concat(all_returns, axis=1).dropna()
        aggregated = combined.mean(axis=1)
        return aggregated
    
    def _map_states_to_regimes(self, returns: pd.Series, states: np.ndarray) -> None:
        """Map HMM states to regime names based on mean return per state."""
        state_means = []
        for state in range(self.n_states):
            mask = states == state
            if mask.sum() > 0:
                mean_ret = returns.iloc[mask].mean()
            else:
                mean_ret = 0.0
            state_means.append((state, mean_ret))
        
        sorted_states = sorted(state_means, key=lambda x: x[1], reverse=True)
        regime_names = ["bull", "range", "bear"]
        
        self.state_to_regime = {}
        for i, (state, _) in enumerate(sorted_states):
            if i < len(regime_names):
                self.state_to_regime[state] = regime_names[i]
            else:
                self.state_to_regime[state] = "range"
    
    def train(
        self,
        lookback_years: Optional[float] = None,
        data_source: str = "yfinance",
        force: bool = False,
    ) -> bool:
        """
        Train the HMM model.
        
        Args:
            lookback_years: Years of data to use. If None, uses bootstrap settings.
            data_source: Data source for fetching returns.
            force: Force retraining even if model exists.
        
        Returns:
            True if training succeeded, False otherwise.
        """
        try:
            from hmmlearn.hmm import GaussianHMM
        except ImportError:
            print("[HMM] hmmlearn not installed. Run: pip install hmmlearn")
            return False
        
        if lookback_years is None:
            lookback_years = BOOTSTRAP_LOOKBACK_YEARS
        
        print(f"[HMM] Training on {lookback_years} years of data from {HMM_TRAINING_BASKET}...")
        
        try:
            returns = self._fetch_basket_returns(lookback_years, data_source)
        except Exception as e:
            print(f"[HMM] Failed to fetch training data: {e}")
            return False
        
        if len(returns) < 252:
            print(f"[HMM] Insufficient data for training: {len(returns)} samples")
            return False
        
        X = returns.values.reshape(-1, 1)
        data_hash = hashlib.md5(X.tobytes()).hexdigest()[:12]
        
        self.model = GaussianHMM(
            n_components=self.n_states,
            covariance_type="diag",
            n_iter=200,
            random_state=self.random_state,
            init_params="stmc",
        )
        
        try:
            self.model.fit(X)
        except Exception as e:
            print(f"[HMM] Training failed: {e}")
            return False
        
        states = self.model.predict(X)
        self._map_states_to_regimes(returns, states)
        
        self._trained_at = datetime.now(timezone.utc)
        self._data_hash = data_hash
        
        state_counts = {self.state_to_regime.get(i, "?"): (states == i).sum() for i in range(self.n_states)}
        print(f"[HMM] Training complete. Samples={len(returns)}, State distribution={state_counts}")
        
        return True
    
    def infer(
        self,
        recent_returns: pd.Series,
        warmup_days: int = INFERENCE_WARMUP_DAYS,
    ) -> HMMResult:
        """
        Infer current regime from recent returns.
        
        Args:
            recent_returns: Series of recent daily returns.
            warmup_days: Number of recent days to use for inference.
        
        Returns:
            HMMResult with regime, confidence, and probabilities.
        """
        if self.model is None:
            print("[HMM] Model not trained, returning default NEUTRAL")
            return HMMResult(regime="range", confidence=0.5, regime_probs={"bull": 0.33, "range": 0.34, "bear": 0.33})
        
        returns = recent_returns.dropna().tail(warmup_days)
        if len(returns) < 10:
            print("[HMM] Insufficient recent data for inference")
            return HMMResult(regime="range", confidence=0.5, regime_probs={"bull": 0.33, "range": 0.34, "bear": 0.33})
        
        X = returns.values.reshape(-1, 1)
        
        try:
            posteriors = self.model.predict_proba(X)
            current_probs = posteriors[-1]
            current_state = int(np.argmax(current_probs))
            confidence = float(current_probs[current_state])
            
            regime_probs = {}
            for state, regime in self.state_to_regime.items():
                if state < len(current_probs):
                    regime_probs[regime] = float(current_probs[state])
            
            for r in ["bull", "range", "bear"]:
                if r not in regime_probs:
                    regime_probs[r] = 0.0
            
            regime = self.state_to_regime.get(current_state, "range")
            
            return HMMResult(regime=regime, confidence=confidence, regime_probs=regime_probs)
        
        except Exception as e:
            print(f"[HMM] Inference failed: {e}")
            return HMMResult(regime="range", confidence=0.5, regime_probs={"bull": 0.33, "range": 0.34, "bear": 0.33})
    
    def save(self) -> bool:
        """Save model and metadata to disk."""
        if self.model is None:
            print("[HMM] No model to save")
            return False
        
        HMM_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            with open(HMM_MODEL_PATH, "wb") as f:
                pickle.dump({
                    "model": self.model,
                    "state_to_regime": self.state_to_regime,
                    "n_states": self.n_states,
                }, f)
            
            metadata = {
                "trained_at": self._trained_at.isoformat() if self._trained_at else None,
                "basket": HMM_TRAINING_BASKET,
                "n_states": self.n_states,
                "data_hash": self._data_hash,
            }
            with open(HMM_METADATA_PATH, "w") as f:
                json.dump(metadata, f, indent=2)
            
            print(f"[HMM] Model saved to {HMM_MODEL_PATH}")
            return True
        
        except Exception as e:
            print(f"[HMM] Failed to save model: {e}")
            return False
    
    def load(self) -> bool:
        """Load model from disk."""
        if not HMM_MODEL_PATH.exists():
            return False
        
        try:
            with open(HMM_MODEL_PATH, "rb") as f:
                data = pickle.load(f)
            
            self.model = data["model"]
            self.state_to_regime = data["state_to_regime"]
            self.n_states = data.get("n_states", 3)
            
            if HMM_METADATA_PATH.exists():
                with open(HMM_METADATA_PATH, "r") as f:
                    metadata = json.load(f)
                if metadata.get("trained_at"):
                    self._trained_at = datetime.fromisoformat(metadata["trained_at"])
                self._data_hash = metadata.get("data_hash")
            
            print(f"[HMM] Model loaded from {HMM_MODEL_PATH}")
            return True
        
        except Exception as e:
            print(f"[HMM] Failed to load model: {e}")
            return False
    
    def is_stale(self, max_age_days: int = RETRAIN_INTERVAL_DAYS) -> bool:
        """Check if model needs retraining."""
        if self._trained_at is None:
            return True
        age = datetime.now(timezone.utc) - self._trained_at
        return age.days >= max_age_days
    
    def ensure_ready(
        self,
        force_retrain: bool = False,
        max_age_days: int = RETRAIN_INTERVAL_DAYS,
        window_years: float = ROLLING_WINDOW_YEARS,
        data_source: str = "yfinance",
    ) -> bool:
        """
        Ensure model is trained and ready for inference.
        
        Loads from disk if available, retrains if stale or missing.
        """
        if not force_retrain and self.load():
            if not self.is_stale(max_age_days):
                return True
            print(f"[HMM] Model is stale (>{max_age_days} days), retraining...")
        
        lookback = BOOTSTRAP_LOOKBACK_YEARS if not HMM_MODEL_PATH.exists() else window_years
        
        if self.train(lookback_years=lookback, data_source=data_source):
            self.save()
            return True
        
        return self.model is not None


# Global HMM instance
_hmm_instance: Optional[RegimeHMM] = None


def get_hmm_instance() -> RegimeHMM:
    """Get or create the global HMM instance."""
    global _hmm_instance
    if _hmm_instance is None:
        _hmm_instance = RegimeHMM()
    return _hmm_instance


# ---------------------------------------------------------------------------
# Heston Risk Metrics
# ---------------------------------------------------------------------------
HESTON_PARAMS_PATH = Path("outputs/heston_params.json")
HESTON_CALIBRATION_INTERVAL_DAYS = 14


@dataclass
class HestonRiskMetrics:
    """Simplified Heston metrics for risk assessment."""
    vol_of_vol: float
    long_term_var: float
    current_var: float
    correlation: float
    variance_premium: float = 1.0
    
    @classmethod
    def from_heston_params(cls, params: "HestonParams") -> "HestonRiskMetrics":
        """Create risk metrics from HestonParams."""
        variance_premium = params.v0 / max(params.theta, 1e-6)
        return cls(
            vol_of_vol=params.xi,
            long_term_var=params.theta,
            current_var=params.v0,
            correlation=params.rho,
            variance_premium=variance_premium,
        )


def compute_heston_danger(metrics: HestonRiskMetrics) -> float:
    """
    Compute Heston's contribution to danger (0-100).
    
    Combines vol-of-vol and variance premium into a single danger signal.
    """
    vov_danger = min(100.0, (metrics.vol_of_vol / 0.5) * 100.0)
    premium_danger = min(100.0, max(0.0, (metrics.variance_premium - 0.8) / 0.7) * 100.0)
    return 0.65 * vov_danger + 0.35 * premium_danger


def compute_heston_multiplier(metrics: HestonRiskMetrics) -> float:
    """
    Compute Heston-derived aggressiveness multiplier.
    
    Returns a multiplier in range [0.8, 1.2]:
    - > 1.0 shifts more conservative (increases risk score)
    - < 1.0 allows more aggression (decreases risk score)
    """
    vol_stress = 0.0
    
    if metrics.vol_of_vol > 0.45:
        vol_stress += 0.15
    elif metrics.vol_of_vol > 0.35:
        vol_stress += 0.08
    elif metrics.vol_of_vol < 0.20:
        vol_stress -= 0.05
    
    if metrics.variance_premium > 1.5:
        vol_stress += 0.10
    elif metrics.variance_premium > 1.2:
        vol_stress += 0.05
    elif metrics.variance_premium < 0.9:
        vol_stress -= 0.05
    
    if metrics.correlation < -0.75:
        vol_stress += 0.05
    
    return max(0.8, min(1.2, 1.0 + vol_stress))


# ---------------------------------------------------------------------------
# Heston Calibration & Persistence
# ---------------------------------------------------------------------------
_calibrated_heston_params: Optional[Dict[str, "HestonParams"]] = None
_heston_calibrated_at: Optional[datetime] = None


def _load_heston_params() -> bool:
    """Load calibrated Heston parameters from disk."""
    global _calibrated_heston_params, _heston_calibrated_at
    
    if not HESTON_PARAMS_PATH.exists():
        return False
    
    try:
        with open(HESTON_PARAMS_PATH, "r") as f:
            data = json.load(f)
        
        if data.get("calibrated_at"):
            _heston_calibrated_at = datetime.fromisoformat(data["calibrated_at"])
        
        params = data.get("params", {})
        _calibrated_heston_params = {}
        for regime, p in params.items():
            _calibrated_heston_params[regime] = HestonParams(
                v0=p["v0"],
                theta=p["theta"],
                kappa=p["kappa"],
                xi=p["xi"],
                rho=p["rho"],
            )
        
        print(f"[Heston] Loaded calibrated params from {HESTON_PARAMS_PATH}")
        return True
    except Exception as e:
        print(f"[Heston] Failed to load params: {e}")
        return False


def _save_heston_params() -> bool:
    """Save calibrated Heston parameters to disk."""
    global _calibrated_heston_params, _heston_calibrated_at
    
    if _calibrated_heston_params is None:
        return False
    
    HESTON_PARAMS_PATH.parent.mkdir(parents=True, exist_ok=True)
    
    try:
        params_dict = {}
        for regime, p in _calibrated_heston_params.items():
            params_dict[regime] = {
                "v0": p.v0,
                "theta": p.theta,
                "kappa": p.kappa,
                "xi": p.xi,
                "rho": p.rho,
            }
        
        data = {
            "calibrated_at": _heston_calibrated_at.isoformat() if _heston_calibrated_at else None,
            "params": params_dict,
        }
        
        with open(HESTON_PARAMS_PATH, "w") as f:
            json.dump(data, f, indent=2)
        
        print(f"[Heston] Saved calibrated params to {HESTON_PARAMS_PATH}")
        return True
    except Exception as e:
        print(f"[Heston] Failed to save params: {e}")
        return False


def calibrate_heston_params(
    hmm: RegimeHMM,
    lookback_days: int = 90,
    data_source: str = "yfinance",
    force: bool = False,
) -> bool:
    """
    Calibrate Heston parameters per regime using recent market data.
    
    Uses HMM to identify regime windows, then fits Heston params to realized variance.
    """
    global _calibrated_heston_params, _heston_calibrated_at
    
    if not force and _calibrated_heston_params is not None:
        if _heston_calibrated_at is not None:
            age = datetime.now(timezone.utc) - _heston_calibrated_at
            if age.days < HESTON_CALIBRATION_INTERVAL_DAYS:
                return True
    
    if hmm.model is None:
        print("[Heston] HMM not trained, using default params")
        return False
    
    print(f"[Heston] Calibrating params using {lookback_days} days of data...")
    
    try:
        from data import fetch_ohlcv
        
        returns_list = []
        for ticker in HMM_TRAINING_BASKET:
            period = f"{max(1, lookback_days // 252 + 1)}y"
            df = fetch_ohlcv(ticker, period=period, source=data_source)
            if df.empty or "Close" not in df.columns:
                continue
            close = df["Close"].dropna().tail(lookback_days)
            if len(close) < 30:
                continue
            rets = close.pct_change().dropna()
            rets.name = ticker
            returns_list.append(rets)
        
        if not returns_list:
            print("[Heston] No data for calibration")
            return False
        
        combined = pd.concat(returns_list, axis=1).dropna()
        aggregated = combined.mean(axis=1)
        
        if len(aggregated) < 30:
            print("[Heston] Insufficient data for calibration")
            return False
        
        X = aggregated.values.reshape(-1, 1)
        states = hmm.model.predict(X)
        
        regime_stats = {}
        for state in range(hmm.n_states):
            regime = hmm.state_to_regime.get(state, "range")
            mask = states == state
            if mask.sum() < 5:
                continue
            
            regime_returns = aggregated.iloc[mask]
            realized_var = float(regime_returns.var() * 252)
            realized_vol = float(regime_returns.std() * np.sqrt(252))
            
            vol_of_returns = regime_returns.rolling(5).std().dropna()
            if len(vol_of_returns) > 0:
                vol_of_vol = float(vol_of_returns.std() * np.sqrt(252))
            else:
                vol_of_vol = realized_vol * 0.5
            
            regime_stats[regime] = {
                "realized_var": realized_var,
                "realized_vol": realized_vol,
                "vol_of_vol": vol_of_vol,
                "count": int(mask.sum()),
            }
        
        new_params = {}
        for regime in ["bull", "range", "bear"]:
            base = REGIME_TO_HESTON.get(regime, REGIME_TO_HESTON["range"])
            
            if regime in regime_stats:
                stats = regime_stats[regime]
                v0 = max(0.01, min(0.15, stats["realized_var"]))
                theta = max(0.01, min(0.12, stats["realized_var"] * 0.9))
                xi = max(0.15, min(0.60, stats["vol_of_vol"]))
                
                new_params[regime] = HestonParams(
                    v0=round(v0, 4),
                    theta=round(theta, 4),
                    kappa=base.kappa,
                    xi=round(xi, 4),
                    rho=base.rho,
                )
            else:
                new_params[regime] = base
        
        _calibrated_heston_params = new_params
        _heston_calibrated_at = datetime.now(timezone.utc)
        
        print(f"[Heston] Calibration complete: {list(regime_stats.keys())}")
        _save_heston_params()
        return True
        
    except Exception as e:
        print(f"[Heston] Calibration failed: {e}")
        return False


def get_heston_params_for_regime(regime: str) -> "HestonParams":
    """Get Heston parameters for a regime, using calibrated if available."""
    global _calibrated_heston_params
    
    if _calibrated_heston_params is None:
        _load_heston_params()
    
    if _calibrated_heston_params is not None and regime in _calibrated_heston_params:
        return _calibrated_heston_params[regime]
    
    return REGIME_TO_HESTON.get(regime, REGIME_TO_HESTON["range"])


def ensure_heston_calibrated(
    hmm: RegimeHMM,
    force: bool = False,
    data_source: str = "yfinance",
) -> bool:
    """Ensure Heston params are calibrated and fresh."""
    global _calibrated_heston_params, _heston_calibrated_at
    
    if not force and _load_heston_params():
        if _heston_calibrated_at is not None:
            age = datetime.now(timezone.utc) - _heston_calibrated_at
            if age.days < HESTON_CALIBRATION_INTERVAL_DAYS:
                return True
    
    return calibrate_heston_params(hmm, force=force, data_source=data_source)


# ---------------------------------------------------------------------------
# Unified Risk Score
# ---------------------------------------------------------------------------
def compute_risk_score(
    hmm_result: HMMResult,
    heston_metrics: HestonRiskMetrics,
    drawdown_pct: float,
    momentum_1d: float,
    liquidity_score: float,
) -> float:
    """
    Compute unified risk score (0-100, higher = more dangerous).
    
    Weights:
    - HMM regime: 30%
    - HMM confidence: 10%
    - Regime-confidence interaction: 8%
    - Heston composite danger: 18%
    - Drawdown: 14%
    - Momentum: 10%
    - Liquidity: 10%
    """
    regime_danger = {"bull": 15.0, "range": 50.0, "bear": 85.0}.get(hmm_result.regime, 50.0)
    confidence_danger = (1.0 - hmm_result.confidence) * 100.0
    
    bear_uncertainty_amplifier = 0.0
    if hmm_result.regime == "bear":
        bear_uncertainty_amplifier = (1.0 - hmm_result.confidence) * 100.0
    elif hmm_result.regime == "range":
        bear_uncertainty_amplifier = (1.0 - hmm_result.confidence) * 50.0
    
    heston_danger = compute_heston_danger(heston_metrics)
    drawdown_danger = min(100.0, abs(drawdown_pct) / 0.15 * 100.0)
    momentum_danger = max(0.0, min(100.0, 50.0 - momentum_1d * 500.0))
    liquidity_danger = (1.0 - min(1.0, max(0.0, liquidity_score))) * 100.0
    
    base_score = (
        0.30 * regime_danger
        + 0.10 * confidence_danger
        + 0.08 * bear_uncertainty_amplifier
        + 0.18 * heston_danger
        + 0.14 * drawdown_danger
        + 0.10 * momentum_danger
        + 0.10 * liquidity_danger
    )
    
    heston_mult = compute_heston_multiplier(heston_metrics)
    adjusted_score = base_score * heston_mult
    
    return max(0.0, min(100.0, adjusted_score))


# ---------------------------------------------------------------------------
# Aggressiveness Levels
# ---------------------------------------------------------------------------
class Aggressiveness(Enum):
    VERY_AGGRESSIVE = "very_aggressive"
    AGGRESSIVE = "aggressive"
    NEUTRAL = "neutral"
    CONSERVATIVE = "conservative"
    VERY_CONSERVATIVE = "very_conservative"


AGGRESSIVENESS_THRESHOLDS: List[Tuple[float, Aggressiveness]] = [
    (25.0, Aggressiveness.VERY_AGGRESSIVE),
    (40.0, Aggressiveness.AGGRESSIVE),
    (60.0, Aggressiveness.NEUTRAL),
    (75.0, Aggressiveness.CONSERVATIVE),
    (100.0, Aggressiveness.VERY_CONSERVATIVE),
]

HYSTERESIS_BUFFER = 3.0

_previous_aggressiveness: Optional[Aggressiveness] = None


def risk_score_to_aggressiveness(
    score: float,
    hmm_confidence: float,
    previous_level: Optional[Aggressiveness] = None,
) -> Aggressiveness:
    """
    Map risk score to aggressiveness level with hysteresis.
    
    Edge cases:
    - Extremely low confidence (< 0.25): Default to CONSERVATIVE
    - Low confidence (< 0.4): Floor at NEUTRAL minimum
    
    Hysteresis:
    - Only change level if score crosses threshold by HYSTERESIS_BUFFER points
    """
    if hmm_confidence < 0.25:
        return Aggressiveness.CONSERVATIVE
    
    if hmm_confidence < 0.4:
        score = max(score, 41.0)
    
    raw_level = Aggressiveness.VERY_CONSERVATIVE
    for threshold, level in AGGRESSIVENESS_THRESHOLDS:
        if score <= threshold:
            raw_level = level
            break
    
    if previous_level is None:
        return raw_level
    
    level_order = list(Aggressiveness)
    prev_idx = level_order.index(previous_level)
    raw_idx = level_order.index(raw_level)
    
    if raw_idx == prev_idx:
        return raw_level
    
    if abs(prev_idx - raw_idx) == 1:
        for threshold, level in AGGRESSIVENESS_THRESHOLDS:
            if level == raw_level:
                if raw_idx < prev_idx:
                    if score > threshold - HYSTERESIS_BUFFER:
                        return previous_level
                else:
                    prev_threshold_idx = level_order.index(previous_level)
                    prev_threshold = AGGRESSIVENESS_THRESHOLDS[prev_threshold_idx][0] if prev_threshold_idx < len(AGGRESSIVENESS_THRESHOLDS) else 100.0
                    if score < prev_threshold + HYSTERESIS_BUFFER:
                        return previous_level
                break
    
    return raw_level


def get_aggressiveness_with_tracking(
    score: float,
    hmm_confidence: float,
) -> Aggressiveness:
    """Get aggressiveness level using global tracking for hysteresis."""
    global _previous_aggressiveness
    level = risk_score_to_aggressiveness(score, hmm_confidence, _previous_aggressiveness)
    _previous_aggressiveness = level
    return level


def reset_aggressiveness_tracking() -> None:
    """Reset the global aggressiveness tracking (for tests or restarts)."""
    global _previous_aggressiveness
    _previous_aggressiveness = None


# ---------------------------------------------------------------------------
# Original Heston Model (kept for backward compatibility)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class HestonParams:
    v0: float
    theta: float
    kappa: float
    xi: float
    rho: float


REGIME_TO_HESTON = {
    "bull": HestonParams(v0=0.03, theta=0.03, kappa=1.6, xi=0.22, rho=-0.7),
    "range": HestonParams(v0=0.04, theta=0.04, kappa=2.3, xi=0.30, rho=-0.6),
    "bear": HestonParams(v0=0.06, theta=0.055, kappa=3.2, xi=0.45, rho=-0.45),
}

REGIME_BIAS = {
    "bull": {"trend": 1.25, "range": 0.85, "bear": 0.70},
    "range": {"trend": 0.90, "range": 1.20, "bear": 0.85},
    "bear": {"trend": 0.70, "range": 0.85, "bear": 1.25},
}


def _heston_char_func(u: complex, t: float, p: HestonParams, r: float) -> complex:
    d = np.sqrt((p.rho * p.xi * u * 1j - p.kappa) ** 2 + p.xi**2 * (u**2 + u * 1j))
    g = (p.kappa - p.rho * p.xi * u * 1j - d) / (p.kappa - p.rho * p.xi * u * 1j + d)
    c_term = r * u * 1j * t + (p.kappa * p.theta / p.xi**2) * (
        (p.kappa - p.rho * p.xi * u * 1j - d) * t - 2 * np.log((1 - g * np.exp(-d * t)) / (1 - g))
    )
    d_term = ((p.kappa - p.rho * p.xi * u * 1j - d) / p.xi**2) * (
        (1 - np.exp(-d * t)) / (1 - g * np.exp(-d * t))
    )
    return np.exp(c_term + d_term * p.v0)


def heston_call_price(s: float, k: float, t: float, r: float, p: HestonParams) -> float:
    if s <= 0 or k <= 0 or t <= 0:
        return 0.0

    def integrand1(u: float) -> float:
        value = np.exp(-1j * u * np.log(k)) * _heston_char_func(u, t, p, r) / (1j * u)
        return float(np.real(value))

    def integrand2(u: float) -> float:
        value = np.exp(-1j * u * np.log(k)) * _heston_char_func(u - 1j, t, p, r) / (1j * u)
        return float(np.real(value))

    p1 = 0.5 + (1 / np.pi) * quad(integrand1, 1e-8, 200, limit=120)[0]
    p2 = 0.5 + (1 / np.pi) * quad(integrand2, 1e-8, 200, limit=120)[0]
    return float(s * p1 - k * np.exp(-r * t) * p2)


def _normalize(series: pd.Series) -> pd.Series:
    span = series.max() - series.min()
    if span <= 1e-12:
        return pd.Series(0.5, index=series.index)
    return (series - series.min()) / span


def _validate_filter_input(df: pd.DataFrame) -> None:
    missing = [c for c in FILTER_REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"filter_stock output missing required columns: {missing}")


def allocate_attention(
    ranked_stocks: pd.DataFrame,
    global_regime: str = "range",
    max_position_pct: float = 0.20,
    risk_budget_total: float = 0.12,
    risk_free_rate: float = 0.04,
    drawdown_pct: float = 0.0,
    hmm_result: Optional[HMMResult] = None,
    data_source: str = "yfinance",
) -> pd.DataFrame:
    """
    Allocate attention/capital across ranked stocks.
    
    Now includes:
    - HMM-based regime detection with confidence
    - Unified risk score computation
    - Aggressiveness level with hysteresis
    - Heston multiplier for volatility-adjusted risk
    """
    _validate_filter_input(ranked_stocks)
    if ranked_stocks.empty:
        return pd.DataFrame(columns=HEDGING_REQUIRED_COLUMNS)

    df = ranked_stocks.copy()
    df["vol"] = df["vol"].clip(lower=1e-6)
    df["score"] = df["score"].clip(lower=0.0)
    
    # ---------------------------------------------------------------------------
    # HMM Regime Detection
    # ---------------------------------------------------------------------------
    if hmm_result is None:
        hmm = get_hmm_instance()
        hmm.ensure_ready(data_source=data_source)
        
        try:
            from data import fetch_ohlcv
            spy_df = fetch_ohlcv("SPY", period="3mo", source=data_source)
            if not spy_df.empty and "Close" in spy_df.columns:
                recent_returns = spy_df["Close"].pct_change().dropna()
                hmm_result = hmm.infer(recent_returns)
                global_regime = hmm_result.regime
            else:
                hmm_result = HMMResult(regime=global_regime, confidence=0.5, regime_probs={})
        except Exception as e:
            print(f"[hedging] HMM inference failed: {e}")
            hmm_result = HMMResult(regime=global_regime, confidence=0.5, regime_probs={})
    else:
        global_regime = hmm_result.regime
    
    # ---------------------------------------------------------------------------
    # Get Heston Parameters for Current Regime
    # ---------------------------------------------------------------------------
    heston_params = get_heston_params_for_regime(global_regime)
    heston_metrics = HestonRiskMetrics.from_heston_params(heston_params)
    heston_mult = compute_heston_multiplier(heston_metrics)

    regime_map = REGIME_BIAS.get(global_regime, REGIME_BIAS["range"])
    df["style_tag"] = np.where(
        df["expected_regime_exposure"] == "bull",
        "trend",
        np.where(df["expected_regime_exposure"] == "range", "range", "bear"),
    )
    df["regime_alignment"] = df["style_tag"].map(regime_map).fillna(1.0)

    heston_bias = []
    heston_vol_regime = []
    for _, row in df.iterrows():
        ticker_regime = str(row["expected_regime_exposure"])
        params = get_heston_params_for_regime(ticker_regime)
        call_price = heston_call_price(s=100.0, k=100.0, t=0.25, r=risk_free_rate, p=params)
        normalized_bias = min(1.0, max(0.0, call_price / 100.0))
        heston_bias.append(normalized_bias)
        heston_vol_regime.append(params.xi)

    df["heston_price_bias"] = heston_bias
    df["heston_vol_regime"] = heston_vol_regime
    if "live_volatility" in df.columns:
        df["live_volatility"] = pd.to_numeric(df["live_volatility"], errors="coerce").fillna(df["vol"])
    else:
        df["live_volatility"] = df["vol"]
    df["blended_volatility"] = (0.65 * df["vol"] + 0.35 * df["live_volatility"]).clip(lower=1e-6)
    df["inv_vol_norm"] = _normalize(1.0 / df["vol"])
    df["live_inv_vol_norm"] = _normalize(1.0 / df["blended_volatility"])
    df["heston_norm"] = _normalize(df["heston_price_bias"])
    df["regime_fit_norm"] = _normalize(df["regime_fit_score"])
    df["score_norm"] = _normalize(df["score"])

    df["final_hedge_score"] = (
        0.36 * df["score_norm"]
        + 0.24 * df["regime_fit_norm"]
        + 0.12 * df["inv_vol_norm"]
        + 0.08 * df["live_inv_vol_norm"]
        + 0.20 * (1.0 - df["heston_norm"])
    ) * df["regime_alignment"]

    raw_weights = np.clip(df["final_hedge_score"], 0.0, None)
    if raw_weights.sum() <= 1e-9:
        raw_weights = np.ones(len(df))
    df["capital_weight"] = raw_weights / raw_weights.sum()
    df["capital_weight"] = df["capital_weight"].clip(upper=max_position_pct)
    df["capital_weight"] = df["capital_weight"] / df["capital_weight"].sum()

    df["compute_priority"] = _normalize(df["capital_weight"] * (1.0 + df["regime_alignment"])).clip(0.0, 1.0)
    vol_scale = np.sqrt(df["vol"] / df["blended_volatility"]).clip(0.75, 1.25)
    df["max_risk"] = np.clip(df["capital_weight"] * risk_budget_total * vol_scale, 0.002, 0.03).round(4)
    live_vol_pressure = _normalize(df["blended_volatility"])
    df["hedge_ratio"] = np.clip(
        0.22
        + 0.45 * df["heston_norm"]
        + 0.20 * live_vol_pressure
        + (0.15 if global_regime == "bear" else 0.0),
        0.1,
        0.95,
    ).round(4)
    
    # ---------------------------------------------------------------------------
    # Compute Risk Score and Aggressiveness per Stock
    # ---------------------------------------------------------------------------
    risk_scores = []
    aggressiveness_levels = []
    
    avg_vol = df["vol"].mean() if len(df) > 0 else 0.02
    
    for _, row in df.iterrows():
        ticker_vol = row.get("vol", avg_vol)
        liquidity = row.get("liquidity", 0.5)
        if isinstance(liquidity, str):
            liquidity = 0.5
        liquidity = min(1.0, max(0.0, float(liquidity)))
        
        recent_return = row.get("momentum_1d", 0.0)
        if pd.isna(recent_return):
            recent_return = 0.0
        
        ticker_heston_metrics = HestonRiskMetrics(
            vol_of_vol=row.get("heston_vol_regime", heston_metrics.vol_of_vol),
            long_term_var=heston_params.theta,
            current_var=ticker_vol ** 2,
            correlation=heston_params.rho,
            variance_premium=(ticker_vol ** 2) / max(heston_params.theta, 1e-6),
        )
        
        risk = compute_risk_score(
            hmm_result=hmm_result,
            heston_metrics=ticker_heston_metrics,
            drawdown_pct=drawdown_pct,
            momentum_1d=recent_return,
            liquidity_score=liquidity,
        )
        risk_scores.append(round(risk, 2))
        
        agg = get_aggressiveness_with_tracking(risk, hmm_result.confidence)
        aggressiveness_levels.append(agg.value)
    
    df["risk_score"] = risk_scores
    df["aggressiveness"] = aggressiveness_levels
    df["heston_multiplier"] = heston_mult
    
    df["hmm_regime"] = hmm_result.regime
    df["hmm_confidence"] = round(hmm_result.confidence, 3)

    for col in HEDGING_REQUIRED_COLUMNS:
        if col not in df.columns:
            df[col] = 0.0
    extra_cols = ["heston_price_bias", "heston_vol_regime", "blended_volatility", "live_volatility"]
    passthrough_cols = ["live_source_used", "live_asof_utc", "live_fallback_reason", "base_score", "live_boost", "final_score"]
    for c in passthrough_cols:
        if c in df.columns:
            extra_cols.append(c)
    return df[HEDGING_REQUIRED_COLUMNS + extra_cols].sort_values("capital_weight", ascending=False)


def validate_hedging_output(df: pd.DataFrame) -> None:
    missing = [c for c in HEDGING_REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"hedging output missing required columns: {missing}")
    if df.empty:
        return
    if not np.isclose(df["capital_weight"].sum(), 1.0, atol=1e-6):
        raise ValueError("capital_weight must sum to 1.0")
    if (df["capital_weight"] < 0).any():
        raise ValueError("capital_weight must be non-negative")
    if ((df["compute_priority"] < 0) | (df["compute_priority"] > 1)).any():
        raise ValueError("compute_priority must be in [0,1]")
