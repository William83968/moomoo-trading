# P3: Reduce zero-activity cycles by adding a bounded fallback entry filter

- Severity: `medium`
- Risk score: `5.00`
- Confidence: `0.67`
- Target files: `strategy.py`

## Rationale
The logs show sporadic zero-activity cycles with positions_count=0 and orders=0, suggesting the strategy can become too conservative in low-volatility regimes. A bounded fallback rule that allows a small number of high-confidence entries when the book is idle for multiple cycles could improve continuity without relaxing risk controls materially.

## Risk
Moderate. Any fallback entry rule increases trade frequency and could introduce churn if too permissive, so guardrails such as max exposure, minimum compute_priority, and regime constraints are essential.

## Estimated Impact
Medium. Expected to reduce signal droughts and improve participation during quiet markets while preserving current exposure caps.

## Test Plan
['Replay recent low-activity cycles and confirm the fallback only triggers after the configured idle threshold.', 'Verify exposure_pct, positions_count, and hedge_ratio remain within existing limits.', 'Compare turnover and number of non-hold intents before and after the change.']

## Rollback
Remove the fallback branch and return to the current hold-only behavior when no primary signals are present.

## Alternatives
['Loosen the RSI/MA thresholds slightly instead of adding a fallback entry rule.', 'Increase the universe size or rank_n to reduce the chance of empty signal sets.']
