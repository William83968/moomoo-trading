# P2: Harden CSV/performance log serialization against malformed trailing columns

- Severity: `major`
- Risk score: `4.00`
- Confidence: `0.78`
- Target files: `strategy.py`

## Rationale
The context flags CSV formatting inconsistencies with extra trailing columns that may break monitoring tooling. The current code prints the report to stdout but does not enforce a stable schema or sanitized export path. Adding a strict serialization helper that writes cycle performance with fixed columns and escapes/omits unexpected fields would reduce parsing failures in downstream monitoring.

## Risk
Moderate. Introducing a new export path can affect observability and may require coordination with existing log consumers, but it should not alter trading decisions.

## Estimated Impact
High for monitoring reliability and post-run analytics integrity; indirect benefit for faster diagnosis of strategy health.

## Test Plan
['Generate a cycle report and validate the exported CSV header matches the expected schema exactly.', 'Inject a row with extra/invalid fields and confirm they are excluded or normalized.', 'Open the resulting file with pandas and verify it loads without parser warnings.']

## Rollback
Disable the CSV export helper and revert to stdout-only reporting.

## Alternatives
['Keep stdout output and add a separate log parsing normalization step in monitoring.', 'Use JSONL for cycle telemetry instead of CSV to eliminate column drift.']
