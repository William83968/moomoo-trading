# P1: Add robust cycle persistence and dormancy watchdog logging

- Severity: `major`
- Risk score: `3.00`
- Confidence: `0.86`
- Target files: `strategy.py`

## Rationale
The repo context reports ~24 hours of dormancy with no new log activity, which could indicate a scheduler/runtime halt rather than a strategy issue. The current runner only prints to stdout and has no explicit heartbeat or persisted cycle marker. Adding a lightweight cycle timestamp/heartbeat and a dormancy warning improves operability and makes stalled execution observable without changing trading logic.

## Risk
Low to moderate. The change is operational and should not affect order decisions, but file I/O or logging misconfiguration could create noisy warnings or minor startup overhead.

## Estimated Impact
High for reliability and incident detection; medium for strategy performance because it helps distinguish true signal drought from runtime failure.

## Test Plan
['Run a dry-run cycle and confirm a heartbeat/timestamp record is emitted.', 'Simulate a stale last-run timestamp and verify the dormancy warning triggers.', 'Confirm the cycle report still prints and no order logic changes occur.']

## Rollback
Remove the heartbeat/dormancy logging block and any persistence helper added to strategy.py.

## Alternatives
['Add a separate watchdog script instead of modifying the strategy runner.', 'Persist heartbeat data in a dedicated monitoring module rather than in strategy.py.']
