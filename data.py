from __future__ import annotations

from datetime import datetime, time as dtime, timezone
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import pytz
from universe import CORE_TICKERS, EXTENDED_TICKERS

# Core runtime constants
DEFAULT_TOP_N = 12
DEFAULT_GLOBAL_REGIME = "range"
DEFAULT_CAPITAL = 100000.0
DEFAULT_MAX_TOTAL_EXPOSURE = 0.90
DEFAULT_MAX_POSITION_PCT = 0.20
DEFAULT_RISK_BUDGET_TOTAL = 0.12
DEFAULT_RISK_FREE_RATE = 0.04

# Data-source config (moomoo first for upcoming paper trading)
DEFAULT_DATA_SOURCE = "moomoo"
ALLOW_YFINANCE_FALLBACK = True
MOOMOO_HOST = "127.0.0.1"
MOOMOO_PORT = 11111
DEFAULT_KTYPE = "K_DAY"
DEFAULT_AU_TYPE = "QFQ"
DEFAULT_LIVE_INTERVAL = "5m"

PERIOD_TO_BARS: Dict[str, int] = {
    "6mo": 126,
    "1y": 252,
    "2y": 504,
    "5y": 1260,
}


def get_tickers(universe: str = "core") -> list[str]:
    if universe == "core":
        return list(CORE_TICKERS)
    if universe == "extended":
        return list(EXTENDED_TICKERS)
    raise ValueError(f"Unsupported universe: {universe}")


def is_us_market_open() -> bool:
    """Check if US stock market is currently in regular trading hours (RTH).
    
    Returns True if it's a weekday between 9:30 AM and 4:00 PM Eastern Time.
    """
    try:
        et = pytz.timezone("America/New_York")
        now = datetime.now(et)
        if now.weekday() >= 5:
            return False
        return dtime(9, 30) <= now.time() <= dtime(16, 0)
    except Exception:
        return True


def to_moomoo_code(ticker: str) -> str:
    return f"US.{ticker.replace('-', '.')}"


def _moomoo_ktype_from_interval(ft, interval: str | None):
    if not interval:
        return getattr(ft.KLType, DEFAULT_KTYPE, ft.KLType.K_DAY)
    key = interval.strip().lower()
    mapping = {
        "1m": "K_1M",
        "3m": "K_3M",
        "5m": "K_5M",
        "15m": "K_15M",
        "30m": "K_30M",
        "60m": "K_60M",
        "1h": "K_60M",
        "day": "K_DAY",
        "1d": "K_DAY",
        "week": "K_WEEK",
        "1w": "K_WEEK",
        "month": "K_MON",
        "1mo": "K_MON",
    }
    attr = mapping.get(key, DEFAULT_KTYPE)
    return getattr(ft.KLType, attr, getattr(ft.KLType, DEFAULT_KTYPE, ft.KLType.K_DAY))


def fetch_ohlcv_yfinance(ticker: str, period: str = "1y", interval: str | None = None) -> pd.DataFrame:
    import yfinance as yf

    kwargs = {
        "period": period,
        "progress": False,
        "auto_adjust": True,
    }
    if interval:
        kwargs["interval"] = interval
    raw = yf.download(ticker, **kwargs)
    if raw.empty:
        return pd.DataFrame()

    # Normalize shape: yfinance can return Series / DataFrame / MultiIndex columns.
    if isinstance(raw, pd.Series):
        raw = raw.to_frame(name="Close")
    elif isinstance(raw.columns, pd.MultiIndex):
        raw = raw.copy()
        raw.columns = ["_".join(map(str, c)).lower() for c in raw.columns]
    else:
        raw = raw.copy()
        raw.columns = [str(c).lower().strip() for c in raw.columns]

    def pick_col(candidates: list[str]):
        for col in raw.columns:
            for key in candidates:
                if key in str(col):
                    return col
        return None

    open_col = pick_col(["open"])
    high_col = pick_col(["high"])
    low_col = pick_col(["low"])
    close_col = pick_col(["adj close", "close"])
    volume_col = pick_col(["volume"])

    if close_col is None:
        return pd.DataFrame()

    index = raw.index
    nan_series = pd.Series([pd.NA] * len(index), index=index)
    zero_series = pd.Series([0.0] * len(index), index=index)

    out = pd.DataFrame(
        {
            "Open": raw[open_col] if open_col is not None else raw[close_col],
            "High": raw[high_col] if high_col is not None else raw[close_col],
            "Low": raw[low_col] if low_col is not None else raw[close_col],
            "Close": raw[close_col] if close_col is not None else nan_series,
            "Volume": raw[volume_col] if volume_col is not None else zero_series,
        },
        index=index,
    ).dropna(subset=["Close"])

    return out


def _snapshot_from_ohlcv(df: pd.DataFrame) -> Dict[str, float]:
    if df.empty or "Close" not in df.columns:
        return {}
    close = df["Close"].dropna()
    if close.empty:
        return {}
    last_price = float(close.iloc[-1])
    prev_price = float(close.iloc[-2]) if len(close) >= 2 else last_price
    volume = float(df["Volume"].iloc[-1]) if "Volume" in df.columns and len(df) > 0 else 0.0
    return {
        "last_price": last_price,
        "prev_close_price": prev_price,
        "volume": volume,
    }


def fetch_live_snapshot_yfinance(ticker: str) -> Tuple[Dict[str, float], Optional[str]]:
    try:
        import yfinance as yf
        t = yf.Ticker(ticker)
        fast_info = getattr(t, "fast_info", None)
        if fast_info is not None:
            last_price = float(fast_info.get("lastPrice") or fast_info.get("last_price") or 0.0)
            prev_close = float(fast_info.get("previousClose") or fast_info.get("previous_close") or 0.0)
            volume = float(fast_info.get("lastVolume") or fast_info.get("last_volume") or 0.0)
            if last_price > 0:
                if prev_close <= 0:
                    prev_close = last_price
                return {"last_price": last_price, "prev_close_price": prev_close, "volume": volume}, None
    except Exception as e:
        return {}, f"yfinance fast snapshot error: {e}"

    try:
        bars = fetch_ohlcv_yfinance(ticker, period="5d", interval=DEFAULT_LIVE_INTERVAL)
        snap = _snapshot_from_ohlcv(bars)
        if snap:
            return snap, None
    except Exception as e:
        return {}, f"yfinance bar snapshot error: {e}"
    return {}, "yfinance returned no live snapshot"


def fetch_ohlcv_moomoo(ticker: str, period: str = "1y", interval: str | None = None) -> pd.DataFrame:
    try:
        import moomoo as ft  # type: ignore
    except Exception:
        return pd.DataFrame()

    bars = PERIOD_TO_BARS.get(period, 252)
    quote_ctx = ft.OpenQuoteContext(host=MOOMOO_HOST, port=MOOMOO_PORT)
    try:
        code = to_moomoo_code(ticker)
        ktype = _moomoo_ktype_from_interval(ft, interval)
        autype = getattr(ft.AuType, DEFAULT_AU_TYPE, ft.AuType.QFQ)

        def _normalize_frame(raw_frame: pd.DataFrame) -> pd.DataFrame:
            frame = raw_frame.rename(
                columns={
                    "open": "Open",
                    "high": "High",
                    "low": "Low",
                    "close": "Close",
                    "volume": "Volume",
                }
            )
            if "time_key" in frame.columns:
                frame["time_key"] = pd.to_datetime(frame["time_key"], errors="coerce", utc=True)
                frame = frame.set_index("time_key")
            keep = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in frame.columns]
            return frame[keep].dropna()

        # API compatibility across moomoo versions:
        # newer SDKs expose request_history_kline(ret, data, page_req_key),
        # older ones expose get_history_kline(ret, data).
        if hasattr(quote_ctx, "request_history_kline"):
            page_key = None
            frames = []
            page_count = 0
            while True:
                result = quote_ctx.request_history_kline(
                    code,
                    ktype=ktype,
                    autype=autype,
                    max_count=bars,
                    page_req_key=page_key,
                )
                if not isinstance(result, tuple) or len(result) < 2:
                    return pd.DataFrame()
                ret, data = result[0], result[1]
                next_page_key = result[2] if len(result) >= 3 else None
                if ret != ft.RET_OK or data is None or len(data) == 0:
                    break
                frames.append(data)
                page_count += 1
                if next_page_key is None:
                    break
                total_rows = sum(len(x) for x in frames)
                if total_rows >= bars:
                    break
                page_key = next_page_key
            if not frames:
                return pd.DataFrame()
            frame = pd.concat(frames, ignore_index=True)
            if "time_key" in frame.columns:
                frame = frame.drop_duplicates(subset=["time_key"], keep="last")
            frame = _normalize_frame(frame)
            if len(frame) > bars:
                frame = frame.tail(bars)
            print(f"[moomoo] history {code}: pages={page_count} rows={len(frame)} ktype={ktype}")
            return frame
        elif hasattr(quote_ctx, "get_history_kline"):
            ret, data = quote_ctx.get_history_kline(
                code,
                ktype=ktype,
                autype=autype,
                max_count=bars,
            )
        else:
            return pd.DataFrame()
        if ret != ft.RET_OK or data is None or len(data) == 0:
            return pd.DataFrame()
        frame = _normalize_frame(data)
        if len(frame) > bars:
            frame = frame.tail(bars)
        print(f"[moomoo] history {code}: pages=1 rows={len(frame)} ktype={ktype}")
        return frame
    finally:
        quote_ctx.close()


def fetch_live_snapshot_moomoo(ticker: str) -> Tuple[Dict[str, float], Optional[str]]:
    try:
        import moomoo as ft  # type: ignore
    except Exception as e:
        return {}, f"moomoo import error: {e}"

    quote_ctx = ft.OpenQuoteContext(host=MOOMOO_HOST, port=MOOMOO_PORT)
    try:
        ret, snap = quote_ctx.get_market_snapshot([to_moomoo_code(ticker)])
        if ret != ft.RET_OK or snap is None or snap.empty:
            return {}, f"moomoo snapshot failed ret={ret}"
        first = snap.iloc[0]
        last_price = float(first.get("last_price", 0.0) or 0.0)
        prev_close = float(first.get("prev_close_price", 0.0) or last_price)
        volume = float(first.get("volume", 0.0) or 0.0)
        if last_price <= 0:
            return {}, "moomoo snapshot missing positive last_price"
        return {"last_price": last_price, "prev_close_price": prev_close, "volume": volume}, None
    except Exception as e:
        return {}, f"moomoo snapshot exception: {e}"
    finally:
        quote_ctx.close()


def fetch_ohlcv(
    ticker: str,
    period: str = "1y",
    source: str | None = None,
    interval: str | None = None,
) -> pd.DataFrame:
    source = source or DEFAULT_DATA_SOURCE
    if source == "moomoo":
        df = fetch_ohlcv_moomoo(ticker, period=period, interval=interval)
        if not df.empty:
            return df
        if not ALLOW_YFINANCE_FALLBACK:
            return df
        return fetch_ohlcv_yfinance(ticker, period=period, interval=interval)
    if source == "yfinance":
        return fetch_ohlcv_yfinance(ticker, period=period, interval=interval)
    raise ValueError(f"Unsupported data source: {source}")


def fetch_live_snapshot(
    ticker: str,
    source: str | None = None,
) -> Dict[str, object]:
    source = source or DEFAULT_DATA_SOURCE
    asof = datetime.now(timezone.utc).isoformat()

    if source == "moomoo":
        snap, err = fetch_live_snapshot_moomoo(ticker)
        if snap:
            return {**snap, "source_used": "moomoo", "fallback_reason": "", "asof_utc": asof}
        if not ALLOW_YFINANCE_FALLBACK:
            return {"source_used": "moomoo", "fallback_reason": err or "no snapshot", "asof_utc": asof}
        fallback, fb_err = fetch_live_snapshot_yfinance(ticker)
        if fallback:
            return {
                **fallback,
                "source_used": "yfinance_fallback",
                "fallback_reason": err or "",
                "asof_utc": asof,
            }
        return {
            "source_used": "none",
            "fallback_reason": f"{err or ''}; {fb_err or ''}".strip("; "),
            "asof_utc": asof,
        }

    if source == "yfinance":
        snap, err = fetch_live_snapshot_yfinance(ticker)
        if snap:
            return {**snap, "source_used": "yfinance", "fallback_reason": "", "asof_utc": asof}
        return {"source_used": "none", "fallback_reason": err or "no snapshot", "asof_utc": asof}

    return {"source_used": "none", "fallback_reason": f"unsupported source {source}", "asof_utc": asof}


def compute_live_features(
    ticker: str,
    source: str | None = None,
    bars_period: str = "5d",
    bars_interval: str = DEFAULT_LIVE_INTERVAL,
) -> Dict[str, object]:
    source = source or DEFAULT_DATA_SOURCE
    bars = fetch_ohlcv(ticker, period=bars_period, source=source, interval=bars_interval)
    snapshot = fetch_live_snapshot(ticker, source=source)

    if bars.empty or "Close" not in bars.columns:
        return {
            "live_momentum_intraday": 0.0,
            "live_momentum_1d": 0.0,
            "live_volume_ratio": 1.0,
            "live_volatility": 0.0,
            "live_spread_proxy": 0.0,
            **snapshot,
        }

    close = bars["Close"].dropna()
    ret = close.pct_change().dropna()
    intraday_mom = float(ret.tail(min(12, len(ret))).sum()) if len(ret) else 0.0
    one_day_mom = float(ret.tail(min(78, len(ret))).sum()) if len(ret) else 0.0
    live_vol = float(ret.tail(min(78, len(ret))).std() * np.sqrt(252)) if len(ret) > 2 else 0.0

    if "Volume" in bars.columns and len(bars["Volume"].dropna()) > 2:
        vol_s = bars["Volume"].dropna().astype(float)
        recent = float(vol_s.tail(min(12, len(vol_s))).mean())
        base = float(vol_s.tail(min(120, len(vol_s))).mean())
        vol_ratio = recent / max(base, 1e-6)
    else:
        vol_ratio = 1.0

    last_price = float(snapshot.get("last_price", close.iloc[-1]))
    prev_close = float(snapshot.get("prev_close_price", close.iloc[-2] if len(close) > 1 else close.iloc[-1]))
    spread_proxy = abs(last_price - prev_close) / max(prev_close, 1e-6)

    return {
        "live_momentum_intraday": intraday_mom,
        "live_momentum_1d": one_day_mom,
        "live_volume_ratio": float(vol_ratio),
        "live_volatility": live_vol,
        "live_spread_proxy": float(spread_proxy),
        **snapshot,
    }


def infer_average_volume(df: pd.DataFrame) -> float:
    if df.empty or "Volume" not in df.columns:
        return 0.0
    return float(df["Volume"].tail(min(60, len(df))).mean())


def latest_bar_timestamp_utc(df: pd.DataFrame) -> Optional[datetime]:
    if df.empty:
        return None
    idx = df.index
    if isinstance(idx, pd.DatetimeIndex) and len(idx) > 0:
        ts = idx[-1]
        if ts.tzinfo is None:
            return ts.tz_localize("UTC").to_pydatetime()
        return ts.tz_convert("UTC").to_pydatetime()
    return None
