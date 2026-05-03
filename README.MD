# Moomoo HMM-Driven Dynamic Aggressiveness Trading System

**Vision**

Build a **robust, adaptive equities trading system** that operates on Moomoo, starting with paper trading through SIMULATE accounts. The core strategy is an **HMM-driven dynamic aggressiveness engine, enhanced by Heston volatility intelligence**.

The system does not treat regime detection as just another feature. The HMM is the execution brain: it decides the current market personality and how bold the system should be. Heston then quantifies how dangerous that environment is through volatility, vol-of-vol, and hedging pressure. A unified risk score translates those inputs into an **aggressiveness level**, which the execution layer turns into position size, stop behavior, hold time, hedge ratio, and entry selectivity.

HK markets are planned as a major future addition because their trading hours align far better with Australian local time than US RTH, making monitoring and discretionary intervention much more practical.

**Non-goals (today):** Fully autonomous live capital deployment, institutional compliance tooling, or guaranteed positive returns. The focus is on **observability**, **controlled risk**, and **human-supervised continuous improvement**.

---

## Core Strategy Philosophy

- **HMM as the execution brain**: Hidden Markov Model style regime detection is the star of the system. It identifies Bull, Range, or Bear conditions, estimates confidence, and decides what trading personality the system should express.
- **Heston as the risk quantifier**: Heston is not used as a simple directional predictor. It provides volatility intelligence: expected volatility, vol-of-vol, skew pressure, and hedge intensity.
- **Risk score as the bridge**: The controller combines HMM regime and confidence, Heston volatility metrics, momentum, drawdown, and liquidity into a single risk score.
- **Aggressiveness as the control output**: The risk score maps to an aggressiveness level, from very conservative to very aggressive. That level becomes the shared language between allocation and execution.
- **Execution converts personality into trades**: The execution layer turns aggressiveness into concrete behavior: position size, entry threshold, stop distance, max hold time, hedge ratio, and whether the system should prioritize opportunity or defense.
- **Performance transparency**: Every cycle logs portfolio value, exposure, order intents, unrealized PnL, data freshness, and execution context to `outputs/performance_log.csv`.

The overarching goal is **positive expectancy through adaptive risk-taking**. HMM decides the personality of trading; Heston decides how dangerous the environment is; the risk score decides how much aggression is justified.

---

## How the Strategy Works (Conceptual Flow)

1. **Stock Selection & Ranking (Filter Layer)**
   - Scans a liquid universe (US-focused today; HK planned).
   - Scores opportunity quality: trend strength, mean-reversion potential, drawdown resilience, liquidity, walk-forward robustness, and live market confirmation.
   - Applies a live boost from real-time Moomoo snapshots: momentum, volume ratio, volatility, and freshness.
   - Ranks and selects top-N names while pruning high-correlation duplicates and low-liquidity candidates.
   - Its job is to answer: **which stocks are worth attention?**

2. **Aggressiveness, Risk & Hedging (Hedging Layer)**
   - Uses HMM regime and confidence as the primary behavioral driver.
   - Applies Heston stochastic volatility intelligence to estimate danger: volatility, vol-of-vol, and hedging pressure.
   - Combines HMM, Heston, momentum, drawdown, and liquidity into a risk score.
   - Converts the risk score into aggressiveness, capital weight, maximum risk allowance, hedge ratio, and compute priority.
   - Its job is to answer: **how aggressively should the system trade each stock right now?**

3. **Signal Generation & Order Management (Execution Layer)**
   - Generates entries only when stock-level setup agrees with the current aggressiveness posture.
   - Translates aggressiveness into execution parameters: size, entry selectivity, stop distance, hedge pressure, and max hold time.
   - Prioritizes risk exits over new entries: fixed stop, ATR trailing stop, time-based exit, forced defensive exits, exposure gates, and circuit breakers.
   - Uses Moomoo for live prices, limit orders via market snapshot, explicit SIMULATE account binding, and position synchronization on startup.
   - Logs every order attempt and cycle performance for review.

**Live Data Integration**: When enabled, historical scoring is adjusted by real-time Moomoo market snapshots and bars. This helps the system react to intraday regime shifts, liquidity changes, and volatility expansion.

---

## Key Innovations

- **HMM-driven aggressiveness**: The central output is not simply buy/sell. It is the system’s trading posture: conservative, neutral, or aggressive.
- **Heston as volatility intelligence**: Heston gets proper responsibility as the risk and hedging specialist, especially useful for high-volatility regimes and future protective options logic.
- **Risk score controller**: HMM, Heston, momentum, drawdown, and liquidity are combined into a single control layer that execution can actually use.
- **Live + historical blend**: Historical structure is blended with real-time momentum, volume, volatility, and source diagnostics.
- **Execution bridge hardening**: State persistence, broker sync, exposure gates, market-hours checks, circuit breakers, order logging, reconnection, and fill reconciliation reduce the gap between research logic and broker behavior.
- **Human-in-the-loop evolution**: A CrewAI “trading team” analyzes performance logs and proposes improvements via structured artifacts. Only explicitly approved proposals are applied (`--mode apply --proposal-id ...`).

---

## Human-in-the-Loop Workflow (CrewAI)

- **`--mode propose`**: AI team reviews recent performance, diagnoses issues, and outputs up to N proposals with `summary.md`, `changes.diff`, risk score, and test plan. Only **major** proposals surface by default.
- **`--mode apply`**: Human must explicitly approve via `--proposal-id`. Supports branch creation for easy review and `--no-commit` for safety.
- **Automation Levels**: Starts at Level 0 (manual only). Higher levels allow limited auto-selection of low-risk proposals under strict policy.

This layer is deliberately **conservative** — it never executes live trades itself.

---

## Markets & Time-zone Rationale

**US-first today**: All current examples, SIMULATE account selection, and session logic target US equities.

**HK expansion planned**: HK cash market hours (approximately 10:00–16:00 HKT) align significantly better with **Australian Eastern Time** than US regular trading hours. This reduces the “unfriendly overnight” problem for an AU-based operator and makes real-time monitoring and intervention practical. Adding HK will require:
- HK symbol support (`HK.*`)
- Separate or dual trade contexts
- Calendar-aware logic
- Possibly distinct universe and liquidity filters

---

## Risks & Limitations (Explicit)

- **Data & Model Risk**: Moomoo API behavior (pagination, snapshot limits, account filtering) can change; live data freshness matters.
- **Research Risk**: Regime models and multi-factor scores can degrade; walk-forward and live validation are essential but not foolproof.
- **Execution Risk**: Even in SIMULATE, bugs can generate unintended orders — always verify positions in the Moomoo app and use `--flatten-all` when needed.
- **AI-on-Code Risk**: LLM-generated patches are often not directly applicable (`git apply --check` frequently fails). Treat proposals as **review artifacts** first.
- **Quota & Cost**: OpenAI / xAI API calls for the Crew can become expensive or hit rate limits.

---

## Getting Started (High-Level)

```bash
# Paper trading pipeline (tune flags as needed)
python run_pipeline.py --data-source moomoo --live --max-cycles 5 --show-source-diagnostics

# Reset paper book
python run_pipeline.py --data-source moomoo --live --flatten-all

# Generate strategy improvement proposals
python trading_crew.py --mode propose --max-proposals-per-run 3
```

The CrewAI human-in-the-loop workflow (propose/apply, severity gating, automation levels) is described in the "Human-in-the-Loop Workflow" section below. Detailed CLI flags and recovery steps are in the codebase comments and inline examples.

---

*This document focuses on the **trading strategy logic**, risk philosophy, and evolution process. Technical implementation details (file names, exact function signatures) are intentionally de-emphasized but remain available in the codebase and README. Last updated to reflect US-first + planned HK expansion for Australia-friendly market hours.*

