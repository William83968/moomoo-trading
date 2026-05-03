# P-001-runtime-resilience-supervisor: Add a self-monitoring heartbeat and restart guard to prevent silent cycle resets

- Severity: `major`
- Risk score: `7.80`
- Confidence: `0.76`
- Target files: `trading_crew.py`

## Rationale
The observed repeated cycle_index resets and long inactivity gaps suggest the runtime may be halting or restarting without an explicit failure signal. This proposal adds a lightweight watchdog/heartbeat-oriented safeguard in the orchestration layer so the system can detect stalled progress, emit a clear diagnostic, and fail closed instead of silently idling. While the repo snippet does not include the live strategy loop, hardening the control script is the highest-leverage place to make pause conditions visible and recoverable.

## Risk
Low direct strategy risk because it only affects orchestration and logging, but it may surface latent exceptions that were previously hidden. If implemented too aggressively, it could trigger false-positive restarts or block intended pauses.

## Estimated Impact
High operational impact: improves uptime visibility, reduces silent halts, and makes cycle restarts traceable for follow-up fixes. Indirectly improves strategy continuity and data freshness without changing trading logic.

## Test Plan
1) Run python -m compileall trading_crew.py to verify syntax. 2) Execute trading_crew.py --mode propose --quiet-summary --stall-seconds 1 and confirm heartbeat lines are emitted. 3) Simulate a long pause by inserting a sleep in a local branch and confirm the stalled warning appears. 4) Confirm no trading actions are introduced and apply mode behavior remains unchanged apart from diagnostics.

## Rollback
Revert the trading_crew.py changes if the heartbeat messages are too noisy or if the stall threshold causes false alerts. Since this is isolated to orchestration, rollback is a single-file revert.

## Alternatives
Instead of adding a watchdog to the CLI, wire the heartbeat into the actual strategy loop or the process supervisor if that code is available. Another alternative is exporting the heartbeat to a file/CSV for external monitoring, but that is less immediate than logging-based visibility.
