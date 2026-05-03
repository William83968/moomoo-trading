from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from data import DEFAULT_CAPITAL, DEFAULT_DATA_SOURCE, DEFAULT_GLOBAL_REGIME, DEFAULT_TOP_N
from hedging import (
    get_hmm_instance,
    ensure_heston_calibrated,
    RETRAIN_INTERVAL_DAYS,
    ROLLING_WINDOW_YEARS,
)
from strategy import MultiStageStrategyRunner

KILLSWITCH_FILE = Path("PAUSE_TRADING")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="One-command launcher for the full trading pipeline.")
    parser.add_argument("--regime", choices=["bull", "range", "bear"], default=DEFAULT_GLOBAL_REGIME)
    parser.add_argument("--top-n", type=int, default=DEFAULT_TOP_N)
    parser.add_argument("--capital", type=float, default=DEFAULT_CAPITAL)
    parser.add_argument("--data-source", choices=["moomoo", "yfinance"], default=DEFAULT_DATA_SOURCE)
    parser.add_argument("--universe", choices=["core", "extended"], default="core")
    parser.add_argument("--live", action="store_true", help="Send real paper/live orders through moomoo.")
    parser.add_argument("--data-period", type=str, default="", help="Optional market data period override.")
    parser.add_argument("--data-interval", type=str, default="", help="Optional market data interval override.")
    parser.add_argument(
        "--max-cycles",
        type=int,
        default=1,
        help="Number of cycles to run (default: 1). Use 0 for infinite loop.",
    )
    parser.add_argument(
        "--stop-on-stall",
        type=int,
        default=0,
        help="If >0, stop after N consecutive cycles with no trade actions and unchanged unrealized PnL.",
    )
    parser.add_argument(
        "--change-threshold-pct",
        type=float,
        default=0.0,
        help="Skip full universe re-rank when mean abs %% move across current book is below this (e.g. 0.002 = 0.2%%). 0 disables.",
    )
    parser.add_argument(
        "--rank-interval-seconds",
        type=float,
        default=0.0,
        help="Force a full universe re-rank at least this often, even if the book is quiet. 0 disables.",
    )
    parser.add_argument(
        "--stop-on-hold-streak",
        type=int,
        default=0,
        help="If >0, stop after N consecutive cycles with zero buy and zero sell intents (all hold/no trades).",
    )
    parser.add_argument(
        "--live-boost-weight",
        type=float,
        default=0.20,
        help="Blend weight for live boost in ranking [0.0..0.5].",
    )
    parser.add_argument(
        "--max-data-staleness-seconds",
        type=float,
        default=900.0,
        help="Skip symbol decisions when latest bar is older than this threshold. 0 disables freshness gating.",
    )
    parser.add_argument(
        "--show-source-diagnostics",
        action="store_true",
        help="Print live-source usage diagnostics for the hedging universe each cycle.",
    )
    parser.add_argument(
        "--debug-rank",
        action="store_true",
        help="Print per-ticker pass/reject reasons during universe scoring (very verbose).",
    )
    parser.add_argument(
        "--flatten-all",
        action="store_true",
        help="Sell all current paper positions immediately, then exit.",
    )
    parser.add_argument(
        "--max-drawdown-pct",
        type=float,
        default=0.10,
        help="Circuit breaker: flatten all and exit if drawdown exceeds this (e.g., 0.10 = 10%%). Default: 0.10.",
    )
    parser.add_argument(
        "--allow-extended-hours",
        action="store_true",
        help="Allow order execution outside regular US market hours (9:30-16:00 ET).",
    )
    parser.add_argument(
        "--retrain-hmm",
        action="store_true",
        help="Force HMM model retraining on startup, regardless of staleness.",
    )
    parser.add_argument(
        "--retrain-hmm-days",
        type=int,
        default=RETRAIN_INTERVAL_DAYS,
        help=f"HMM staleness threshold in days (default: {RETRAIN_INTERVAL_DAYS}). Retrain if older than this.",
    )
    parser.add_argument(
        "--hmm-window-years",
        type=float,
        default=ROLLING_WINDOW_YEARS,
        help=f"Rolling training window for HMM in years (default: {ROLLING_WINDOW_YEARS}).",
    )
    parser.add_argument(
        "--recalibrate-heston",
        action="store_true",
        help="Force Heston parameter recalibration on startup.",
    )
    return parser


def _run_once(
    runner: MultiStageStrategyRunner,
    top_n: int,
    show_source_diagnostics: bool = False,
    allow_extended_hours: bool = False,
):
    intents, report = runner.run_cycle_with_report(
        top_n=top_n,
        allow_extended_hours=allow_extended_hours,
    )
    if not intents:
        print("No order intents generated.")
    else:
        frame = pd.DataFrame([intent.__dict__ for intent in intents])
        print(frame.to_string(index=False))

    perf = pd.DataFrame([report.__dict__])
    print("\nCycle performance:")
    print(perf.to_string(index=False))
    _append_performance_log(perf)
    if show_source_diagnostics and runner._cached_hedged is not None and not runner._cached_hedged.empty:
        if "live_source_used" in runner._cached_hedged.columns:
            counts = runner._cached_hedged["live_source_used"].fillna("none").value_counts().to_dict()
            print(f"[live diagnostics] source_used={counts}")
        if "live_fallback_reason" in runner._cached_hedged.columns:
            fallback_rows = runner._cached_hedged[
                runner._cached_hedged["live_fallback_reason"].astype(str).str.len() > 0
            ]
            if not fallback_rows.empty:
                print(f"[live diagnostics] fallbacks={len(fallback_rows)} symbol(s)")
    return intents, report


def _append_performance_log(perf: pd.DataFrame) -> None:
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "performance_log.csv"
    if out_file.exists():
        perf.to_csv(out_file, mode="a", index=False, header=False)
    else:
        perf.to_csv(out_file, index=False)
    print(f"[run_pipeline] performance log updated -> {out_file}")


def main() -> None:
    args = _build_parser().parse_args()
    
    # ---------------------------------------------------------------------------
    # Initialize HMM and Heston models
    # ---------------------------------------------------------------------------
    print("[run_pipeline] Initializing HMM model...")
    hmm = get_hmm_instance()
    hmm_ready = hmm.ensure_ready(
        force_retrain=args.retrain_hmm,
        max_age_days=args.retrain_hmm_days,
        window_years=args.hmm_window_years,
        data_source=args.data_source,
    )
    if hmm_ready:
        print(f"[run_pipeline] HMM model ready (regime mapping: {hmm.state_to_regime})")
    else:
        print("[run_pipeline] Warning: HMM model not ready, using defaults")
    
    print("[run_pipeline] Initializing Heston calibration...")
    heston_ready = ensure_heston_calibrated(
        hmm,
        force=args.recalibrate_heston,
        data_source=args.data_source,
    )
    if heston_ready:
        print("[run_pipeline] Heston parameters calibrated")
    else:
        print("[run_pipeline] Warning: Heston calibration failed, using defaults")
    
    runner = MultiStageStrategyRunner(
        capital=args.capital,
        global_regime=args.regime,
        dry_run=not args.live,
        data_source=args.data_source,
        universe=args.universe,
        fast_mode=True,
        data_period=(args.data_period or None),
        data_interval=(args.data_interval or None),
        change_threshold_pct=args.change_threshold_pct,
        rank_interval_seconds=args.rank_interval_seconds,
        max_data_staleness_seconds=args.max_data_staleness_seconds,
        live_boost_weight=args.live_boost_weight,
        debug_rank=args.debug_rank,
    )
    if args.flatten_all:
        flattened = runner.flatten_all_positions()
        print(f"[run_pipeline] flatten-all done, symbols submitted={flattened}")
        return

    cycle_count = 0
    stalled_cycles = 0
    prev_unrealized_pnl = None
    hold_streak = 0
    while True:
        # Item 3: Kill switch file check
        if KILLSWITCH_FILE.exists():
            print("[circuit-breaker] PAUSE_TRADING file detected. Sleeping 60s...")
            time.sleep(60)
            continue

        print("\n=== Pipeline cycle start ===")
        intents, report = _run_once(
            runner,
            top_n=args.top_n,
            show_source_diagnostics=args.show_source_diagnostics,
            allow_extended_hours=args.allow_extended_hours,
        )
        cycle_count += 1

        # Item 3: Drawdown circuit breaker
        if args.max_drawdown_pct > 0 and report.unrealized_pnl_pct < -args.max_drawdown_pct:
            print(
                f"[circuit-breaker] Drawdown {report.unrealized_pnl_pct:.2%} exceeds "
                f"limit -{args.max_drawdown_pct:.2%}. Flattening all positions."
            )
            runner.flatten_all_positions()
            break

        trade_actions = sum(1 for i in intents if i.action in {"buy", "sell"} and i.quantity > 0)
        if prev_unrealized_pnl is not None and trade_actions == 0 and report.unrealized_pnl == prev_unrealized_pnl:
            stalled_cycles += 1
        else:
            stalled_cycles = 0
        prev_unrealized_pnl = report.unrealized_pnl
        if report.buy_orders == 0 and report.sell_orders == 0:
            hold_streak += 1
        else:
            hold_streak = 0
        if args.max_cycles > 0 and cycle_count >= args.max_cycles:
            print(f"=== Reached max cycles ({args.max_cycles}). Exiting. ===")
            break
        if args.stop_on_stall > 0 and stalled_cycles >= args.stop_on_stall:
            print(f"=== Stalled for {stalled_cycles} cycle(s). Exiting early. ===")
            break
        if args.stop_on_hold_streak > 0 and hold_streak >= args.stop_on_hold_streak:
            print(f"=== Hold-only streak ({hold_streak} cycle(s)). Exiting early. ===")
            break
        print("=== Next cycle immediately (no sleep) ===")


if __name__ == "__main__":
    main()

