from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
try:
    from tqdm.auto import tqdm
except Exception:
    tqdm = None

from data import (
    DEFAULT_CAPITAL,
    DEFAULT_DATA_SOURCE,
    DEFAULT_GLOBAL_REGIME,
    DEFAULT_MAX_TOTAL_EXPOSURE,
    fetch_ohlcv,
    get_tickers,
    is_us_market_open,
    latest_bar_timestamp_utc,
)
from filter_stock import rank_stocks
from hedging import allocate_attention, validate_hedging_output, Aggressiveness
from pipeline_schema import HEDGING_REQUIRED_COLUMNS


# ---------------------------------------------------------------------------
# Aggressiveness-Based Execution Parameters
# ---------------------------------------------------------------------------
EXECUTION_PARAMS = {
    Aggressiveness.VERY_AGGRESSIVE: {
        "stop_loss_pct": 0.08,
        "entry_rsi_max": 72,
        "max_hold_bars": 180,
        "atr_multiplier": 3.5,
        "size_multiplier": 1.3,
    },
    Aggressiveness.AGGRESSIVE: {
        "stop_loss_pct": 0.07,
        "entry_rsi_max": 70,
        "max_hold_bars": 150,
        "atr_multiplier": 3.0,
        "size_multiplier": 1.15,
    },
    Aggressiveness.NEUTRAL: {
        "stop_loss_pct": 0.06,
        "entry_rsi_max": 68,
        "max_hold_bars": 120,
        "atr_multiplier": 2.8,
        "size_multiplier": 1.0,
    },
    Aggressiveness.CONSERVATIVE: {
        "stop_loss_pct": 0.05,
        "entry_rsi_max": 65,
        "max_hold_bars": 90,
        "atr_multiplier": 2.5,
        "size_multiplier": 0.85,
    },
    Aggressiveness.VERY_CONSERVATIVE: {
        "stop_loss_pct": 0.04,
        "entry_rsi_max": 60,
        "max_hold_bars": 60,
        "atr_multiplier": 2.0,
        "size_multiplier": 0.7,
    },
}

DEFAULT_EXEC_PARAMS = EXECUTION_PARAMS[Aggressiveness.NEUTRAL]


def get_exec_params(aggressiveness_str: Optional[str]) -> dict:
    """Get execution parameters for the given aggressiveness level."""
    if aggressiveness_str is None:
        return DEFAULT_EXEC_PARAMS
    
    try:
        agg = Aggressiveness(aggressiveness_str)
        return EXECUTION_PARAMS.get(agg, DEFAULT_EXEC_PARAMS)
    except ValueError:
        return DEFAULT_EXEC_PARAMS


def _has_us_market_auth(value: object) -> bool:
    if value is None:
        return False
    if isinstance(value, (list, tuple, set)):
        return any(_has_us_market_auth(v) for v in value)
    text = str(value).upper()
    return "US" in text


def _is_simulate_env(value: object) -> bool:
    if value is None:
        return False
    text = str(value).upper()
    return "SIMULATE" in text


def _to_float_safe(value: object, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        text = str(value).strip()
        if not text or text.upper() in {"N/A", "NA", "NONE", "--"}:
            return default
        return float(text)
    except Exception:
        return default


def _safe_rsi(close: pd.Series, period: int = 14) -> float:
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0).rolling(period).mean()
    loss = -delta.where(delta < 0, 0.0).rolling(period).mean()
    rs = gain / (loss + 1e-9)
    rsi = 100 - (100 / (1 + rs))
    return float(rsi.iloc[-1]) if len(rsi.dropna()) else 50.0


def _estimate_atr(df: pd.DataFrame, period: int = 14) -> float:
    high = df["High"].dropna()
    low = df["Low"].dropna()
    close = df["Close"].dropna()
    if len(close) < period + 1:
        return float(close.std() * 0.015) if not close.empty else 1.0

    tr1 = high - low
    tr2 = (high - close.shift()).abs()
    tr3 = (low - close.shift()).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(period).mean().iloc[-1]
    return float(atr) if np.isfinite(atr) else 1.0


@dataclass
class SymbolState:
    position_qty: int = 0
    entry_price: float = 0.0
    peak_price: float = 0.0
    bars_held: int = 0
    entry_timestamp_utc: Optional[str] = None
    total_cost_basis: float = 0.0


@dataclass
class OrderIntent:
    ticker: str
    action: str
    quantity: int
    reason: str
    target_weight: float
    max_risk: float
    hedge_ratio: float


@dataclass
class CyclePerformance:
    timestamp_utc: str
    cycle_index: int
    starting_capital: float
    portfolio_value: float
    invested_value: float
    cash_estimate: float
    unrealized_pnl: float
    unrealized_pnl_pct: float
    exposure_pct: float
    positions_count: int
    buy_orders: int
    sell_orders: int
    hold_orders: int
    avg_hedge_ratio: float
    avg_compute_priority: float
    full_rescan: bool
    mean_abs_move_pct: float
    stale_skips: int
    min_data_age_seconds: float
    max_data_age_seconds: float


@dataclass
class OrderLog:
    timestamp_utc: str
    ticker: str
    action: str
    intended_qty: int
    intended_price: float
    reason: str
    target_weight: float
    max_risk: float
    hedge_ratio: float
    order_status: str


STATE_FILE = Path("outputs/state.json")
ORDER_LOG_FILE = Path("outputs/order_log.csv")


def _signal_for_symbol(
    df: pd.DataFrame,
    row: pd.Series,
    st: SymbolState,
    aggressiveness: Optional[str] = None,
) -> tuple[str, str]:
    """
    Generate trading signal for a symbol based on price action and aggressiveness level.
    
    Uses dynamic parameters from EXECUTION_PARAMS table based on aggressiveness:
    - stop_loss_pct: Fixed stop loss percentage
    - max_hold_bars: Maximum bars to hold a position
    - atr_multiplier: Trailing stop ATR multiplier
    - entry_rsi_max: Maximum RSI for entry signals
    """
    exec_params = get_exec_params(aggressiveness)
    stop_loss_pct = exec_params["stop_loss_pct"]
    max_hold_bars = exec_params["max_hold_bars"]
    atr_multiplier = exec_params["atr_multiplier"]
    entry_rsi_max = exec_params["entry_rsi_max"]
    
    close = df["Close"].dropna()
    if len(close) < 80:
        return "hold", "insufficient_bars"

    fast_ma = close.rolling(10).mean().iloc[-1]
    slow_ma = close.rolling(30).mean().iloc[-1]
    rsi = _safe_rsi(close)
    regime = str(row.get("expected_regime_exposure", "range")).lower()
    px = float(close.iloc[-1])

    # Bear regime forced exit
    if regime == "bear" and st.position_qty > 0:
        return "sell", "bear_forced_exit"

    # Risk exits have priority (using dynamic parameters)
    if st.position_qty > 0:
        if st.entry_price > 0 and px < st.entry_price * (1 - stop_loss_pct):
            return "sell", f"fixed_stop_{stop_loss_pct:.0%}"
        if st.bars_held >= max_hold_bars:
            return "sell", f"time_exit_{max_hold_bars}bars"
        atr = _estimate_atr(df)
        trailing_stop = st.peak_price - atr_multiplier * atr
        if px < trailing_stop:
            return "sell", f"atr_trailing_stop_{atr_multiplier}x"

    # Regime-aware entries/exits (using dynamic RSI threshold)
    exit_rsi_threshold = entry_rsi_max + 4
    if regime in ("bull", "range"):
        if fast_ma > slow_ma and rsi < entry_rsi_max and st.position_qty <= 0:
            return "buy", f"regime_trend_entry_rsi{rsi:.0f}"
        if (fast_ma < slow_ma or rsi > exit_rsi_threshold) and st.position_qty > 0:
            return "sell", "signal_exit"

    return "hold", "no_action"


class MoomooExecutor:
    def __init__(self, dry_run: bool = True) -> None:
        self.dry_run = dry_run
        self.ready = False
        self.ft = None
        self.trade_ctx = None
        self.quote_ctx = None
        self.selected_acc_id: Optional[int] = None
        self.selected_acc_env: str = ""
        if dry_run:
            return
        try:
            import moomoo as ft  # type: ignore
            self.ft = ft
            self.quote_ctx = ft.OpenQuoteContext(host="127.0.0.1", port=11111)
            self.trade_ctx = ft.OpenSecTradeContext(
                filter_trdmarket=ft.TrdMarket.US,
                host="127.0.0.1",
                port=11111,
            )
            ret, acc_list = self.trade_ctx.get_acc_list()
            if ret != ft.RET_OK or acc_list is None or len(acc_list) == 0:
                raise RuntimeError(f"get_acc_list failed: ret={ret}, acc_list={acc_list}")

            chosen = None
            for _, row in acc_list.iterrows():
                is_sim = _is_simulate_env(row.get("trd_env"))
                has_us = _has_us_market_auth(row.get("trdmarket_auth"))
                if is_sim and has_us:
                    chosen = row
                    break
            if chosen is None:
                raise RuntimeError("no US SIMULATE account found in get_acc_list()")

            self.selected_acc_id = int(chosen.get("acc_id"))
            self.selected_acc_env = str(chosen.get("trd_env"))
            print(
                f"[MOOMOO] selected account acc_id={self.selected_acc_id} "
                f"trd_env={self.selected_acc_env} trdmarket_auth={chosen.get('trdmarket_auth')}"
            )
            self.ready = True
        except Exception as e:
            print(f"[MOOMOO] init failed, fallback to dry-run: {e}")
            self.dry_run = True

    def _to_us_code(self, ticker: str) -> str:
        return f"US.{ticker.replace('-', '.')}"

    def _resolve_limit_price(self, code: str, action: str) -> float:
        ret, snap = self.quote_ctx.get_market_snapshot([code])
        if ret != self.ft.RET_OK or snap is None or snap.empty:
            raise RuntimeError(f"snapshot fetch failed for {code}: ret={ret}, snap={snap}")

        price_col = None
        for col in ("last_price", "nominal_price", "open_price", "prev_close_price"):
            if col in snap.columns:
                price_col = col
                break
        if price_col is None:
            raise RuntimeError(f"no usable price column for {code}")

        raw = float(snap.iloc[0][price_col])
        if not math.isfinite(raw) or raw <= 0:
            raise RuntimeError(f"invalid {price_col}={raw} for {code}")

        buffer = 1.001 if action == "buy" else 0.999
        price = round(raw * buffer, 2)
        if price <= 0:
            raise RuntimeError(f"computed non-positive limit price {price} for {code}")
        return price

    def place_order(self, intent: OrderIntent) -> None:
        if self.dry_run or not self.ready:
            print(f"[DRY-RUN] {intent.action.upper()} {intent.quantity} {intent.ticker} ({intent.reason})")
            return
        if intent.action not in {"buy", "sell"} or intent.quantity <= 0:
            return

        code = self._to_us_code(intent.ticker)
        trd_side = self.ft.TrdSide.BUY if intent.action == "buy" else self.ft.TrdSide.SELL
        try:
            price = self._resolve_limit_price(code, intent.action)
            ret, data = self.trade_ctx.place_order(
                price=price,
                qty=int(intent.quantity),
                code=code,
                trd_side=trd_side,
                trd_env=self.ft.TrdEnv.SIMULATE,
                order_type=self.ft.OrderType.NORMAL,
                acc_id=self.selected_acc_id,
                remark=f"pipeline:{intent.reason}",
            )
            if ret != self.ft.RET_OK:
                print(f"[MOOMOO] order failed for {code}: ret={ret}, data={data}")
            else:
                print(
                    f"[MOOMOO] order ok {intent.action.upper()} {intent.quantity} {code} "
                    f"@ {price} ({intent.reason})"
                )
        except Exception as e:
            print(f"[MOOMOO] order exception for {code}: {e}")

    def fetch_sim_positions(self) -> pd.DataFrame:
        if self.dry_run or not self.ready:
            return pd.DataFrame()
        try:
            ret, positions = self.trade_ctx.position_list_query(
                trd_env=self.ft.TrdEnv.SIMULATE,
                acc_id=self.selected_acc_id,
            )
            if ret != self.ft.RET_OK or positions is None:
                print(f"[MOOMOO] position_list_query failed: ret={ret}, data={positions}")
                return pd.DataFrame()
            return positions
        except Exception as e:
            print(f"[MOOMOO] position_list_query exception: {e}")
            return pd.DataFrame()

    def flatten_all_positions(self) -> int:
        if self.dry_run or not self.ready:
            print("[MOOMOO] flatten_all_positions skipped (dry-run or not ready)")
            return 0
        positions = self.fetch_sim_positions()
        if positions.empty:
            print("[MOOMOO] no SIMULATE positions to flatten")
            return 0

        flattened = 0
        for _, row in positions.iterrows():
            code = str(row.get("code", "")).strip()
            qty = int(float(row.get("can_sell_qty", row.get("qty", 0)) or 0))
            if not code or qty <= 0:
                continue
            try:
                price = self._resolve_limit_price(code, "sell")
                ret, data = self.trade_ctx.place_order(
                    price=price,
                    qty=qty,
                    code=code,
                    trd_side=self.ft.TrdSide.SELL,
                    trd_env=self.ft.TrdEnv.SIMULATE,
                    order_type=self.ft.OrderType.NORMAL,
                    acc_id=self.selected_acc_id,
                    remark="pipeline:flatten_all",
                )
                if ret == self.ft.RET_OK:
                    flattened += 1
                    print(f"[MOOMOO] flatten ok SELL {qty} {code} @ {price}")
                else:
                    print(f"[MOOMOO] flatten failed for {code}: ret={ret}, data={data}")
            except Exception as e:
                print(f"[MOOMOO] flatten exception for {code}: {e}")
        print(f"[MOOMOO] flatten completed symbols={flattened}")
        return flattened

    def check_recent_fill(self, code: str, expected_qty: int) -> Tuple[int, float, str]:
        """Query order_list_query to verify fill status for a recent order.
        
        Returns: (filled_qty, avg_fill_price, status_string)
        """
        if self.dry_run or not self.ready:
            return (expected_qty, 0.0, "dry_run")
        try:
            ret, order_list = self.trade_ctx.order_list_query(
                trd_env=self.ft.TrdEnv.SIMULATE,
                acc_id=self.selected_acc_id,
            )
            if ret != self.ft.RET_OK or order_list is None or order_list.empty:
                return (0, 0.0, "query_failed")

            for _, row in order_list.iterrows():
                order_code = str(row.get("code", "")).strip()
                if order_code != code:
                    continue
                order_qty = int(_to_float_safe(row.get("qty"), 0))
                if abs(order_qty - expected_qty) > expected_qty * 0.1:
                    continue
                filled_qty = int(_to_float_safe(row.get("dealt_qty"), 0))
                avg_price = _to_float_safe(row.get("dealt_avg_price"), 0.0)
                status = str(row.get("order_status", "UNKNOWN"))
                return (filled_qty, avg_price, status)

            return (0, 0.0, "not_found")
        except Exception as e:
            print(f"[MOOMOO] check_recent_fill exception: {e}")
            return (0, 0.0, f"exception:{e}")


class MultiStageStrategyRunner:
    def __init__(
        self,
        capital: float = DEFAULT_CAPITAL,
        global_regime: str = DEFAULT_GLOBAL_REGIME,
        dry_run: bool = True,
        max_total_exposure: float = DEFAULT_MAX_TOTAL_EXPOSURE,
        data_source: str = DEFAULT_DATA_SOURCE,
        universe: str = "core",
        fast_mode: bool = False,
        data_period: str | None = None,
        data_interval: str | None = None,
        change_threshold_pct: float = 0.0,
        rank_interval_seconds: float = 0.0,
        max_data_staleness_seconds: float = 900.0,
        live_boost_weight: float = 0.20,
        debug_rank: bool = False,
    ) -> None:
        self.capital = capital
        self.global_regime = global_regime
        self.dry_run = dry_run
        self.max_total_exposure = max_total_exposure
        self.data_source = data_source
        self.universe = universe
        self.fast_mode = fast_mode
        self.data_period = data_period
        self.data_interval = data_interval
        if self.data_source == "yfinance" and self.dry_run:
            if self.data_period is None:
                self.data_period = "5d"
            if self.data_interval is None:
                self.data_interval = "5m"
        self.change_threshold_pct = max(0.0, float(change_threshold_pct))
        self.rank_interval_seconds = max(0.0, float(rank_interval_seconds))
        self.max_data_staleness_seconds = max(0.0, float(max_data_staleness_seconds))
        self.live_boost_weight = float(min(max(live_boost_weight, 0.0), 0.5))
        self.debug_rank = bool(debug_rank)
        self._cached_hedged: Optional[pd.DataFrame] = None
        self._last_book_closes: Dict[str, float] = {}
        self._last_full_rank_time: Optional[float] = None
        self._last_reconnect_attempt: Optional[float] = None
        self.state: Dict[str, SymbolState] = {}
        self._load_state_from_disk()
        self.executor = MoomooExecutor(dry_run=dry_run)
        self._sync_state_from_broker()
        self.cycle_index = 0

    def _sync_state_from_broker(self) -> None:
        if self.dry_run or not self.executor.ready:
            return
        positions = self.executor.fetch_sim_positions()
        if positions.empty:
            return
        synced = 0
        for _, row in positions.iterrows():
            code = str(row.get("code", "")).strip()
            if not code or "." not in code:
                continue
            ticker = code.split(".", 1)[1].replace(".", "-")
            qty = int(_to_float_safe(row.get("qty"), 0.0))
            if qty <= 0:
                continue
            avg_cost_raw = row.get("average_cost", row.get("cost_price", 0.0))
            avg_cost = _to_float_safe(avg_cost_raw, 0.0)
            st = self.state.setdefault(ticker, SymbolState())
            st.position_qty = qty
            st.entry_price = avg_cost if avg_cost > 0 else st.entry_price
            st.peak_price = max(st.peak_price, st.entry_price)
            st.bars_held = max(st.bars_held, 1)
            synced += 1
        if synced > 0:
            print(f"[runner] synced {synced} open position(s) from broker")

    def _load_state_from_disk(self) -> None:
        """Load state from JSON file if it exists."""
        if not STATE_FILE.exists():
            return
        try:
            with open(STATE_FILE, "r") as f:
                data = json.load(f)
            for ticker, vals in data.items():
                self.state[ticker] = SymbolState(
                    position_qty=int(vals.get("position_qty", 0)),
                    entry_price=float(vals.get("entry_price", 0.0)),
                    peak_price=float(vals.get("peak_price", 0.0)),
                    bars_held=int(vals.get("bars_held", 0)),
                    entry_timestamp_utc=vals.get("entry_timestamp_utc"),
                    total_cost_basis=float(vals.get("total_cost_basis", 0.0)),
                )
            print(f"[runner] loaded {len(self.state)} symbol state(s) from {STATE_FILE}")
        except Exception as e:
            print(f"[runner] failed to load state from {STATE_FILE}: {e}")

    def _save_state_to_disk(self) -> None:
        """Save current state to JSON file."""
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        try:
            data = {
                ticker: asdict(st)
                for ticker, st in self.state.items()
                if st.position_qty > 0
            }
            with open(STATE_FILE, "w") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            print(f"[runner] failed to save state to {STATE_FILE}: {e}")

    def _compute_current_exposure(self, latest_prices: Dict[str, float]) -> float:
        """Compute total invested value across all positions."""
        return sum(
            st.position_qty * latest_prices.get(ticker, st.entry_price)
            for ticker, st in self.state.items()
            if st.position_qty > 0
        )

    def _append_order_log(self, log: OrderLog) -> None:
        """Append an order log entry to the order_log.csv file."""
        ORDER_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        file_exists = ORDER_LOG_FILE.exists()
        try:
            with open(ORDER_LOG_FILE, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(asdict(log).keys()))
                if not file_exists:
                    writer.writeheader()
                writer.writerow(asdict(log))
        except Exception as e:
            print(f"[runner] failed to write order log: {e}")

    def flatten_all_positions(self) -> int:
        flattened = self.executor.flatten_all_positions()
        if flattened > 0:
            self.state.clear()
        return flattened

    def _load_symbol_data(self, ticker: str) -> pd.DataFrame:
        period = self.data_period or ("6mo" if self.fast_mode else "1y")
        return fetch_ohlcv(
            ticker,
            period=period,
            source=self.data_source,
            interval=self.data_interval,
        )

    def _validate_hedging_schema(self, df: pd.DataFrame) -> None:
        missing = [c for c in HEDGING_REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing hedging columns: {missing}")
        validate_hedging_output(df)

    def _bar_age_seconds(self, df: pd.DataFrame) -> Optional[float]:
        ts = latest_bar_timestamp_utc(df)
        if ts is None:
            return None
        return max(0.0, (datetime.now(timezone.utc) - ts).total_seconds())

    def _mean_abs_move_vs_cache(self, tickers: List[str]) -> float:
        moves: List[float] = []
        for ticker in tickers:
            df = self._load_symbol_data(ticker)
            if df.empty or "Close" not in df.columns:
                continue
            close = df["Close"].dropna()
            if close.empty:
                continue
            px = float(close.iloc[-1])
            old = self._last_book_closes.get(ticker)
            if old is not None and old > 0:
                moves.append(abs(px - old) / old)
        return float(sum(moves) / len(moves)) if moves else 0.0

    def _make_order_intent(
        self,
        ticker: str,
        row: pd.Series,
        px: float,
        signal: str,
        reason: str,
        aggressiveness: Optional[str] = None,
    ) -> OrderIntent:
        """
        Create an order intent based on signal and aggressiveness level.
        
        Applies size_multiplier from EXECUTION_PARAMS to scale position sizing
        based on current market aggressiveness.
        """
        st = self.state.setdefault(ticker, SymbolState())
        exec_params = get_exec_params(aggressiveness)
        size_multiplier = exec_params["size_multiplier"]
        
        target_notional = self.capital * float(row["capital_weight"]) * self.max_total_exposure
        target_notional_scaled = target_notional * size_multiplier
        target_qty = int(target_notional_scaled / max(px, 1e-6))

        if signal == "sell" and st.position_qty > 0:
            return OrderIntent(
                ticker=ticker,
                action="sell",
                quantity=st.position_qty,
                reason=reason,
                target_weight=float(row["capital_weight"]),
                max_risk=float(row["max_risk"]),
                hedge_ratio=float(row["hedge_ratio"]),
            )

        if signal == "buy" and st.position_qty <= 0:
            qty = max(target_qty - st.position_qty, 1)
            return OrderIntent(
                ticker=ticker,
                action="buy",
                quantity=qty,
                reason=f"{reason}|size_mult={size_multiplier}",
                target_weight=float(row["capital_weight"]),
                max_risk=float(row["max_risk"]),
                hedge_ratio=float(row["hedge_ratio"]),
            )

        return OrderIntent(
            ticker=ticker,
            action="hold",
            quantity=0,
            reason=reason,
            target_weight=float(row["capital_weight"]),
            max_risk=float(row["max_risk"]),
            hedge_ratio=float(row["hedge_ratio"]),
        )

    def _apply_fill(
        self,
        intent: OrderIntent,
        fill_price: float,
        filled_qty: Optional[int] = None,
    ) -> None:
        """Apply a fill to internal state, handling partial fills with weighted avg cost."""
        st = self.state.setdefault(intent.ticker, SymbolState())
        actual_qty = filled_qty if filled_qty is not None else intent.quantity

        if intent.action == "buy" and actual_qty > 0:
            # Item 8: Weighted average cost for partial/multiple buys
            old_qty = st.position_qty
            old_cost_basis = st.total_cost_basis
            new_cost = actual_qty * fill_price
            st.position_qty = old_qty + actual_qty
            st.total_cost_basis = old_cost_basis + new_cost
            st.entry_price = st.total_cost_basis / max(st.position_qty, 1)
            st.peak_price = max(st.peak_price, fill_price)
            if old_qty == 0:
                st.bars_held = 0
                st.entry_timestamp_utc = datetime.now(timezone.utc).isoformat()

        elif intent.action == "sell" and actual_qty > 0:
            sold_qty = min(actual_qty, st.position_qty)
            st.position_qty = max(0, st.position_qty - sold_qty)
            if st.position_qty == 0:
                st.entry_price = 0.0
                st.peak_price = 0.0
                st.bars_held = 0
                st.total_cost_basis = 0.0
                st.entry_timestamp_utc = None
            elif st.position_qty > 0 and st.entry_price > 0:
                st.total_cost_basis = st.position_qty * st.entry_price

    def run_cycle(self, top_n: int = 10) -> List[OrderIntent]:
        intents, _ = self.run_cycle_with_report(top_n=top_n)
        return intents

    def run_cycle_with_report(
        self,
        top_n: int = 10,
        allow_extended_hours: bool = False,
    ) -> tuple[List[OrderIntent], CyclePerformance]:
        now = time.time()

        # Item 6: Reconnection logic
        if not self.executor.ready and not self.dry_run:
            should_reconnect = (
                self._last_reconnect_attempt is None
                or (now - self._last_reconnect_attempt) >= 60.0
            )
            if should_reconnect:
                print("[runner] Attempting Moomoo reconnection...")
                self._last_reconnect_attempt = now
                self.executor = MoomooExecutor(dry_run=False)
                if self.executor.ready:
                    self._sync_state_from_broker()
                    print("[runner] Reconnected successfully")

        full_rescan = True
        mean_abs_move = 0.0

        if self._cached_hedged is not None and not self._cached_hedged.empty:
            tickers = [str(x) for x in self._cached_hedged["ticker"].tolist()]
            mean_abs_move = self._mean_abs_move_vs_cache(tickers)
            force_by_time = (
                self.rank_interval_seconds > 0
                and self._last_full_rank_time is not None
                and (now - self._last_full_rank_time) >= self.rank_interval_seconds
            )
            quiet_book = (
                self.change_threshold_pct > 0
                and self._last_book_closes
                and mean_abs_move < self.change_threshold_pct
            )
            if quiet_book and not force_by_time:
                full_rescan = False

        if full_rescan:
            ranked = rank_stocks(
                get_tickers(self.universe),
                top_n=top_n,
                walk_forward=not self.fast_mode,
                correlation_dedup=not self.fast_mode,
                data_source=self.data_source,
                show_progress=True,
                live_boost_weight=self.live_boost_weight,
                debug=self.debug_rank,
            )
            hedged = allocate_attention(ranked_stocks=ranked, global_regime=self.global_regime)
            self._validate_hedging_schema(hedged)
            self._cached_hedged = hedged.copy()
            self._last_full_rank_time = now
        else:
            hedged = self._cached_hedged.copy()
            self._validate_hedging_schema(hedged)

        hedged = hedged.sort_values("compute_priority", ascending=False).reset_index(drop=True)
        intents: List[OrderIntent] = []
        latest_prices: Dict[str, float] = {}
        data_ages: List[float] = []
        stale_skips = 0

        rows = hedged.iterrows()
        if tqdm is not None:
            rows = tqdm(rows, total=len(hedged), desc="Evaluating symbols", leave=False)
        for _, row in rows:
            ticker = str(row["ticker"])
            market_data = self._load_symbol_data(ticker)
            if market_data.empty:
                continue
            age_s = self._bar_age_seconds(market_data)
            if age_s is not None:
                data_ages.append(age_s)
                if self.max_data_staleness_seconds > 0 and age_s > self.max_data_staleness_seconds:
                    intents.append(
                        OrderIntent(
                            ticker=ticker,
                            action="hold",
                            quantity=0,
                            reason=f"stale_data_{int(age_s)}s",
                            target_weight=float(row["capital_weight"]),
                            max_risk=float(row["max_risk"]),
                            hedge_ratio=float(row["hedge_ratio"]),
                        )
                    )
                    stale_skips += 1
                    continue
            px = float(market_data["Close"].dropna().iloc[-1])
            latest_prices[ticker] = px

            st = self.state.setdefault(ticker, SymbolState())
            if st.position_qty > 0:
                st.bars_held += 1
                st.peak_price = max(st.peak_price, px)

            aggressiveness = row.get("aggressiveness")
            signal, reason = _signal_for_symbol(market_data, row, st, aggressiveness)
            intent = self._make_order_intent(ticker, row, px, signal, reason, aggressiveness)
            intents.append(intent)

            if intent.action in {"buy", "sell"} and intent.quantity > 0:
                order_status = "submitted"

                # Item 7: Market hours check
                market_open = is_us_market_open()
                if not market_open and not allow_extended_hours:
                    order_status = "skipped_market_closed"
                    print(f"[runner] skipping {intent.action} {intent.ticker}: US market closed")
                else:
                    # Item 1: Pre-order exposure check for buys
                    if intent.action == "buy":
                        current_exposure = self._compute_current_exposure(latest_prices)
                        max_exposure_value = self.capital * self.max_total_exposure
                        available_budget = max_exposure_value - current_exposure
                        order_cost = intent.quantity * px

                        if order_cost > available_budget:
                            if available_budget > px:
                                adjusted_qty = int(available_budget / px)
                                print(
                                    f"[runner] exposure gate: reducing {intent.ticker} qty "
                                    f"from {intent.quantity} to {adjusted_qty}"
                                )
                                intent.quantity = adjusted_qty
                            else:
                                order_status = "skipped_exposure_limit"
                                print(
                                    f"[runner] skipping buy {intent.ticker}: would exceed "
                                    f"exposure limit ({current_exposure:.0f}/{max_exposure_value:.0f})"
                                )

                    if order_status == "submitted":
                        self.executor.place_order(intent)

                        # Item 5: Fill reconciliation (optional verification)
                        if not self.dry_run and self.executor.ready:
                            code = self.executor._to_us_code(intent.ticker)
                            filled_qty, fill_price, fill_status = self.executor.check_recent_fill(
                                code, intent.quantity
                            )
                            if filled_qty > 0 and fill_price > 0:
                                self._apply_fill(intent, fill_price, filled_qty)
                            else:
                                self._apply_fill(intent, px, intent.quantity)
                        else:
                            self._apply_fill(intent, px, intent.quantity)

                # Item 4: Order logging
                log_entry = OrderLog(
                    timestamp_utc=datetime.now(timezone.utc).isoformat(),
                    ticker=intent.ticker,
                    action=intent.action,
                    intended_qty=intent.quantity,
                    intended_price=px,
                    reason=intent.reason,
                    target_weight=intent.target_weight,
                    max_risk=intent.max_risk,
                    hedge_ratio=intent.hedge_ratio,
                    order_status=order_status,
                )
                self._append_order_log(log_entry)

        moves_after: List[float] = []
        for ticker, px in latest_prices.items():
            old = self._last_book_closes.get(ticker)
            if old is not None and old > 0:
                moves_after.append(abs(px - old) / old)
        if moves_after:
            mean_abs_move = float(sum(moves_after) / len(moves_after))

        if not full_rescan:
            print(
                f"[runner] skipped universe rescan (mean_abs_move_pct={mean_abs_move:.6f}, "
                f"threshold={self.change_threshold_pct})"
            )

        report = self._build_cycle_report(
            intents=intents,
            latest_prices=latest_prices,
            hedged=hedged,
            full_rescan=full_rescan,
            mean_abs_move_pct=mean_abs_move,
            stale_skips=stale_skips,
            data_ages=data_ages,
        )
        self._last_book_closes.update(latest_prices)
        self.cycle_index += 1

        # Item 2: Save state to disk after each cycle
        self._save_state_to_disk()

        return intents, report

    def _build_cycle_report(
        self,
        intents: List[OrderIntent],
        latest_prices: Dict[str, float],
        hedged: pd.DataFrame,
        full_rescan: bool,
        mean_abs_move_pct: float,
        stale_skips: int,
        data_ages: List[float],
    ) -> CyclePerformance:
        invested_value = 0.0
        unrealized_pnl = 0.0
        positions_count = 0
        for ticker, st in self.state.items():
            if st.position_qty <= 0:
                continue
            px = latest_prices.get(ticker)
            if px is None:
                continue
            invested_value += st.position_qty * px
            positions_count += 1
            if st.entry_price > 0:
                unrealized_pnl += st.position_qty * (px - st.entry_price)

        portfolio_value = self.capital + unrealized_pnl
        cash_estimate = portfolio_value - invested_value
        exposure_pct = invested_value / max(portfolio_value, 1e-6)
        unrealized_pnl_pct = unrealized_pnl / max(self.capital, 1e-6)

        buy_orders = sum(1 for i in intents if i.action == "buy" and i.quantity > 0)
        sell_orders = sum(1 for i in intents if i.action == "sell" and i.quantity > 0)
        hold_orders = sum(1 for i in intents if i.action == "hold")
        avg_hedge_ratio = float(hedged["hedge_ratio"].mean()) if not hedged.empty else 0.0
        avg_compute_priority = float(hedged["compute_priority"].mean()) if not hedged.empty else 0.0
        min_data_age_seconds = float(min(data_ages)) if data_ages else -1.0
        max_data_age_seconds = float(max(data_ages)) if data_ages else -1.0

        return CyclePerformance(
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            cycle_index=self.cycle_index,
            starting_capital=self.capital,
            portfolio_value=portfolio_value,
            invested_value=invested_value,
            cash_estimate=cash_estimate,
            unrealized_pnl=unrealized_pnl,
            unrealized_pnl_pct=unrealized_pnl_pct,
            exposure_pct=exposure_pct,
            positions_count=positions_count,
            buy_orders=buy_orders,
            sell_orders=sell_orders,
            hold_orders=hold_orders,
            avg_hedge_ratio=avg_hedge_ratio,
            avg_compute_priority=avg_compute_priority,
            full_rescan=full_rescan,
            mean_abs_move_pct=mean_abs_move_pct,
            stale_skips=stale_skips,
            min_data_age_seconds=min_data_age_seconds,
            max_data_age_seconds=max_data_age_seconds,
        )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Enhanced multi-stage trading strategy.")
    parser.add_argument("--regime", choices=["bull", "range", "bear"], default=DEFAULT_GLOBAL_REGIME)
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--capital", type=float, default=DEFAULT_CAPITAL)
    parser.add_argument("--data-source", choices=["moomoo", "yfinance"], default=DEFAULT_DATA_SOURCE)
    parser.add_argument("--universe", choices=["core", "extended"], default="core")
    parser.add_argument("--live", action="store_true")
    return parser


if __name__ == "__main__":
    args = _build_parser().parse_args()
    runner = MultiStageStrategyRunner(
        capital=args.capital,
        global_regime=args.regime,
        dry_run=not args.live,
        data_source=args.data_source,
        universe=args.universe,
    )
    orders, report = runner.run_cycle_with_report(top_n=args.top_n)
    order_frame = pd.DataFrame([o.__dict__ for o in orders])
    if order_frame.empty:
        print("No order intents generated.")
    else:
        print(order_frame.to_string(index=False))
    print("\nCycle performance:")
    print(pd.DataFrame([report.__dict__]).to_string(index=False))
