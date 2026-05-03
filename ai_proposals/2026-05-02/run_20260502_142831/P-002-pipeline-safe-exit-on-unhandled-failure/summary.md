# P-002-pipeline-safe-exit-on-unhandled-failure: Fail closed with explicit error logging when proposal generation or apply steps error

- Severity: `major`
- Risk score: `7.10`
- Confidence: `0.70`
- Target files: `trading_crew.py`

## Rationale
The reported long runtime gaps without visible failure logs are consistent with exceptions being swallowed upstream or process termination happening without enough context. This proposal adds explicit top-level exception handling and structured error output around the propose/apply entry points so the process exits with a clear reason rather than disappearing silently. This does not alter trading behavior; it improves observability and operational safety.

## Risk
Moderate because changing exception handling can alter exit codes and possibly expose previously masked failures. The implementation should preserve non-zero exits and avoid catching KeyboardInterrupt or critical termination signals too broadly.

## Estimated Impact
Medium-to-high operational impact: faster incident diagnosis, clearer alerting, and easier reproduction of the root cause behind resets or halts. It also reduces the chance that a broken run is mistaken for a healthy idle state.

## Test Plan
1) Run python -m compileall trading_crew.py. 2) Trigger a controlled failure such as passing an invalid mode and verify a non-zero exit and explicit error output. 3) Confirm Ctrl-C returns 130 and logs the interruption. 4) Ensure successful propose/apply runs still return 0.

## Rollback
Remove the added try/except wrapper and traceback import if the error handling masks useful exceptions or changes automation expectations.

## Alternatives
A narrower alternative is to wrap only the crew kickoff/apply calls instead of the whole main function. Another option is structured JSON logging, but plain stderr/stdout error reporting is simpler and less invasive.
