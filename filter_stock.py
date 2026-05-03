from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import linregress
try:
    from tqdm.auto import tqdm
except Exception:
    tqdm = None

from data import compute_live_features, fetch_ohlcv, get_tickers, infer_average_volume
from pipeline_schema import FILTER_REQUIRED_COLUMNS


def _bounded(value: float, floor: float = 0.0, ceil: float = 1.0) -> float:
    return float(min(max(value, floor), ceil))


def _normalize(series: pd.Series) -> pd.Series:
    if series.empty:
        return series
    span = series.max() - series.min()
    if span <= 1e-12:
        return pd.Series(0.5, index=series.index)
    return (series - series.min()) / span


def _walk_forward_score(closes: pd.Series, window: int = 252, step: int = 21) -> float:
    if len(closes) < window + step:
        return 0.0

    closes = closes.sort_index()
    closes = closes[~closes.index.duplicated(keep="last")]
    returns = closes.pct_change().dropna()
    scores: List[float] = []
    for end in range(window, len(closes), step):
        chunk = closes.iloc[end - window : end]
        # Use reindex instead of loc to avoid KeyError when indices are not perfectly aligned.
        chunk_ret = returns.reindex(chunk.index).dropna()
        if len(chunk_ret) < 60:
            continue
        x = np.arange(len(chunk))
        slope, _, r_value, _, _ = linregress(x, chunk.values)
        trend = abs(slope) * (r_value ** 2)
        sharpe = chunk_ret.mean() / (chunk_ret.std() + 1e-9) * np.sqrt(252)
        drawdown = (chunk / chunk.cummax() - 1.0).min()
        scores.append(float(0.5 * trend + 0.35 * sharpe + 0.15 * (1.0 + drawdown)))
    return float(np.mean(scores)) if scores else 0.0


def _hmm_regime_stability_proxy(returns: pd.Series) -> float:
    if len(returns) < 200:
        return 0.0
    q1 = returns.quantile(1 / 3)
    q2 = returns.quantile(2 / 3)
    states = np.where(returns < q1, 0, np.where(returns > q2, 2, 1))
    switches = np.abs(np.diff(states)).sum()
    normalized_switch_rate = switches / max(len(states), 1)
    return _bounded(1.0 - normalized_switch_rate)


def score_stock(
    ticker: str,
    period: str = "5y",
    min_history: int = 800,
    min_avg_volume: float = 1_000_000,
    walk_forward: bool = True,
    data_source: str = "moomoo",
    debug: bool = False,
) -> Optional[Dict[str, float]]:
    if data_source == "yfinance":
        min_history = min(min_history, 500)
        min_avg_volume = min(min_avg_volume, 300_000)
    elif data_source == "moomoo":
        # Some moomoo environments return shorter history windows; keep a robust floor.
        min_history = min(min_history, 500)

    raw = fetch_ohlcv(ticker, period=period, source=data_source)
    if raw.empty:
        if debug:
            print(f"[rank-debug] {ticker}: rejected reason=empty_data period={period}")
        return None
    closes = raw["Close"].dropna()
    effective_min_history = max(120, int(min_history * 0.6))
    if len(closes) < effective_min_history:
        if debug:
            print(f"[rank-debug] {ticker}: rejected reason=short_history bars={len(closes)} need>={effective_min_history}")
        return None
    history_coverage = _bounded(len(closes) / max(min_history, 1), 0.0, 1.0)

    returns = closes.pct_change().dropna()
    vol = float(returns.std() * np.sqrt(252))
    if not np.isfinite(vol) or vol <= 1e-9:
        if debug:
            print(f"[rank-debug] {ticker}: rejected reason=invalid_vol vol={vol}")
        return None

    avg_volume = infer_average_volume(raw)
    if avg_volume < min_avg_volume:
        if debug:
            print(f"[rank-debug] {ticker}: rejected reason=low_volume avg={avg_volume:.0f} min={min_avg_volume:.0f}")
        return None

    x = np.arange(len(closes))
    slope, _, r_value, _, _ = linregress(x, closes.values)
    trend_score = abs(slope) * (r_value ** 2)
    sma = closes.rolling(50).mean()
    crosses = (closes > sma).astype(int).diff().abs().sum()
    mean_reversion_score = float(crosses / len(closes))
    max_drawdown = float((closes / closes.cummax() - 1.0).min())
    drawdown_score = 1.0 + max_drawdown
    heston_suitability = float(np.exp(-abs(vol - 0.28)))
    regime_stability = _hmm_regime_stability_proxy(returns)
    walk_score = _walk_forward_score(closes) if walk_forward else 0.0

    expected_regime_exposure = (
        "bull"
        if trend_score >= mean_reversion_score
        else "range"
        if mean_reversion_score >= 0.15
        else "bear"
    )

    live = compute_live_features(ticker=ticker, source=data_source)
    live_momentum = np.tanh(float(live.get("live_momentum_intraday", 0.0)) * 10)
    live_volume_boost = np.tanh(float(live.get("live_volume_ratio", 1.0)) - 1.0)
    live_vol_penalty = np.tanh(float(live.get("live_volatility", 0.0)) * 5)
    live_boost = _bounded(0.5 + 0.30 * live_momentum + 0.20 * live_volume_boost - 0.12 * live_vol_penalty, 0.0, 1.0)

    return {
        "ticker": ticker,
        "trend_strength": float(trend_score),
        "mean_reversion_freq": mean_reversion_score,
        "vol": vol,
        "avg_volume": avg_volume,
        "drawdown_score": drawdown_score,
        "heston_suitability": heston_suitability,
        "regime_stability": regime_stability,
        "walk_forward_score": walk_score,
        "expected_regime_exposure": expected_regime_exposure,
        "history_coverage": history_coverage,
        "live_boost": float(live_boost),
        "live_momentum_intraday": float(live.get("live_momentum_intraday", 0.0)),
        "live_volume_ratio": float(live.get("live_volume_ratio", 1.0)),
        "live_volatility": float(live.get("live_volatility", 0.0)),
        "live_source_used": str(live.get("source_used", "none")),
        "live_asof_utc": str(live.get("asof_utc", "")),
        "live_fallback_reason": str(live.get("fallback_reason", "")),
    }


def _dedupe_high_corr(stocks: pd.DataFrame, corr_limit: float = 0.95, data_source: str = "moomoo") -> pd.DataFrame:
    if stocks.empty:
        return stocks
    selected: List[str] = []
    series_map: Dict[str, pd.Series] = {}
    for ticker in stocks["ticker"]:
        hist = fetch_ohlcv(ticker, period="2y", source=data_source)["Close"].dropna()
        series_map[ticker] = hist

    for ticker in stocks["ticker"]:
        keep = True
        for chosen in selected:
            aligned = pd.concat([series_map[ticker], series_map[chosen]], axis=1).dropna()
            if len(aligned) < 120:
                continue
            corr = aligned.iloc[:, 0].pct_change().corr(aligned.iloc[:, 1].pct_change())
            if pd.notna(corr) and corr >= corr_limit:
                keep = False
                break
        if keep:
            selected.append(ticker)
    return stocks[stocks["ticker"].isin(selected)].copy()


def rank_stocks(
    ticker_list: Iterable[str],
    top_n: int = 12,
    walk_forward: bool = True,
    correlation_dedup: bool = True,
    data_source: str = "moomoo",
    show_progress: bool = True,
    live_boost_weight: float = 0.20,
    debug: bool = False,
) -> pd.DataFrame:
    tickers = list(ticker_list)
    iterator = tickers
    if show_progress and tqdm is not None:
        iterator = tqdm(tickers, desc="Scoring universe", leave=False)
    rows = [score_stock(ticker, walk_forward=walk_forward, data_source=data_source, debug=debug) for ticker in iterator]
    rows = [row for row in rows if row is not None]
    if debug:
        print(f"[rank-debug] strict_pass={len(rows)} of {len(tickers)} (data_source={data_source})")
    if not rows and data_source == "moomoo":
        if debug:
            print("[rank-debug] strict scan empty -> entering relaxed moomoo fallback")
        rows = [
            score_stock(
                ticker,
                period="1y",
                min_history=120,
                min_avg_volume=0,
                walk_forward=False,
                data_source=data_source,
                debug=debug,
            )
            for ticker in tickers
        ]
        rows = [row for row in rows if row is not None]
        if debug:
            print(f"[rank-debug] fallback_pass={len(rows)}")
    if not rows:
        if debug:
            print("[rank-debug] no rows after fallback -> returning empty universe")
        return pd.DataFrame(columns=FILTER_REQUIRED_COLUMNS)

    df = pd.DataFrame(rows)
    df["trend_norm"] = _normalize(df["trend_strength"])
    df["mr_norm"] = _normalize(df["mean_reversion_freq"])
    df["dd_norm"] = _normalize(df["drawdown_score"])
    df["liq_norm"] = _normalize(np.log1p(df["avg_volume"]))
    df["wf_norm"] = _normalize(df["walk_forward_score"])
    df["heston_norm"] = _normalize(df["heston_suitability"])
    df["regime_norm"] = _normalize(df["regime_stability"])

    df["regime_fit_score"] = (
        0.28 * df["trend_norm"]
        + 0.22 * df["mr_norm"]
        + 0.16 * df["dd_norm"]
        + 0.14 * df["heston_norm"]
        + 0.10 * df["regime_norm"]
        + 0.10 * df["wf_norm"]
    )
    if "history_coverage" in df.columns:
        df["regime_fit_score"] = df["regime_fit_score"] * (0.75 + 0.25 * df["history_coverage"].clip(0.0, 1.0))
    df["liquidity_score"] = df["liq_norm"]
    df["base_score"] = 0.75 * df["regime_fit_score"] + 0.25 * df["liquidity_score"]
    df["live_boost"] = df["live_boost"].fillna(0.5).clip(0.0, 1.0)
    live_boost_weight = float(min(max(live_boost_weight, 0.0), 0.5))
    # Keep historical score dominant while letting live signal shift ranking at margin.
    df["final_score"] = (1.0 - live_boost_weight) * df["base_score"] + live_boost_weight * df["live_boost"]
    df["score"] = df["final_score"]
    df = df.sort_values("score", ascending=False)

    if correlation_dedup:
        df = _dedupe_high_corr(df, data_source=data_source)
    df = df.head(top_n).reset_index(drop=True)

    for col in FILTER_REQUIRED_COLUMNS:
        if col not in df.columns:
            df[col] = 0.0 if col != "expected_regime_exposure" else "range"
    return df[
        FILTER_REQUIRED_COLUMNS
        + [
            "liquidity_score",
            "base_score",
            "live_boost",
            "final_score",
            "live_volatility",
            "live_source_used",
            "live_asof_utc",
            "live_fallback_reason",
        ]
    ]


def run_universe_scan(
    ticker_list: Iterable[str],
    top_n: int = 12,
    frequency: str = "daily",
    output_dir: str = "outputs",
    data_source: str = "moomoo",
) -> pd.DataFrame:
    ranked = rank_stocks(
        ticker_list,
        top_n=top_n,
        walk_forward=True,
        correlation_dedup=True,
        data_source=data_source,
    )
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"universe_scan_{frequency}_{timestamp}.csv"
    ranked.to_csv(out_file, index=False)
    print(f"[filter_stock] saved {len(ranked)} rows -> {out_file}")
    return ranked


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Universe scan for strategy-compatible stocks.")
    parser.add_argument("--top-n", type=int, default=12)
    parser.add_argument("--frequency", choices=["daily", "weekly"], default="daily")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--data-source", choices=["moomoo", "yfinance"], default="moomoo")
    parser.add_argument("--universe", choices=["core", "extended"], default="core")
    return parser


if __name__ == "__main__":
    args = _build_parser().parse_args()
    ranked_stocks = run_universe_scan(
        ticker_list=get_tickers(args.universe),
        top_n=args.top_n,
        frequency=args.frequency,
        output_dir=args.output_dir,
        data_source=args.data_source,
    )
    print(ranked_stocks.to_string(index=False))
