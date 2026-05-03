# P-003-review-threshold-tuning-for-latent-alpha: Lower the default review severity gate to surface more medium-risk improvements

- Severity: `medium`
- Risk score: `4.60`
- Confidence: `0.62`
- Target files: `trading_crew.py`

## Rationale
The system is stable but producing negligible PnL, which suggests the current improvement pipeline may be too conservative and only surfaces major changes. Lowering the default review threshold from major to medium would let more incremental, risk-aware changes reach review while still preserving manual approval. This can improve the chance of finding modest alpha enhancements without enabling live trading actions.

## Risk
This increases review volume and may surface more proposals that are not immediately actionable. However, because the workflow is still human-in-the-loop, the direct trading risk remains low.

## Estimated Impact
Medium impact: better visibility into incremental optimizations, more candidate proposals for addressing low returns, and less chance that the pipeline stays stuck in only ultra-conservative changes.

## Test Plan
1) Run python -m compileall trading_crew.py. 2) Execute propose mode with default settings and confirm medium-severity proposals now appear in the surfaced list. 3) Verify manual apply still requires explicit approval and no live trading commands are introduced. 4) Review whether the extra proposal volume remains manageable in practice.

## Rollback
Restore the default back to major if review noise becomes too high or if the team prefers a stricter gate.

## Alternatives
Instead of changing the default, expose a preset like --review-mode balanced that maps to medium. That keeps the existing default intact while making the broader review posture opt-in.
