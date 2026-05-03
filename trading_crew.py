from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, List

ROOT = Path(__file__).resolve().parent
PROPOSALS_ROOT = ROOT / "ai_proposals"
CRITICAL_PATH_HINTS = (
    "strategy.py",
    "hedging.py",
    "run_pipeline.py",
    "data.py",
    "moomoo_test.py",
)


def _load_env_file() -> None:
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(ROOT / ".env", override=True)
    except Exception:
        # Keep script runnable even if python-dotenv is unavailable.
        pass


def _build_llms():
    try:
        from crewai import LLM  # type: ignore
    except Exception:
        return None, None

    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    xai_key = os.getenv("XAI_API_KEY", "").strip()

    openai_llm = None
    grok_llm = None

    if openai_key:
        openai_llm = LLM(
            model="gpt-5.4-mini",
            api_key=openai_key,
        )
    if xai_key:
        grok_llm = LLM(
            model="grok-4-1-fast-reasoning",
            api_key=xai_key,
            base_url="https://api.x.ai/v1",
        )
    return openai_llm, grok_llm


def _with_llm_kwargs(llm_obj):
    return {"llm": llm_obj} if llm_obj is not None else {}


@dataclass
class Proposal:
    proposal_id: str
    title: str
    severity: str
    target_files: List[str]
    rationale: str
    risk: str
    estimated_impact: str
    confidence: float
    diff: str
    test_plan: str
    rollback: str
    alternatives: str
    risk_score: float


def _run_readonly_command(command: list[str]) -> tuple[int, str]:
    proc = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    output = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    return proc.returncode, output.strip()


def _slug(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", text.strip().lower()).strip("-")
    return cleaned or "proposal"


def _now_parts() -> tuple[str, str]:
    now = datetime.now(timezone.utc)
    return now.strftime("%Y-%m-%d"), now.strftime("%Y%m%d_%H%M%S")


def _parse_confidence(value: object, default: float = 0.5) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except Exception:
        return default


def _parse_score(value: object, default: float = 5.0) -> float:
    try:
        return max(0.0, min(10.0, float(value)))
    except Exception:
        return default


def _normalize_severity(value: object, target_files: Iterable[str], diff: str) -> str:
    text = str(value or "").strip().lower()
    if text in {"major", "medium", "minor"}:
        return text
    files = [str(x) for x in target_files]
    if any(any(hint in f for hint in CRITICAL_PATH_HINTS) for f in files):
        return "major"
    diff_lines = [line for line in (diff or "").splitlines() if line.startswith("+") or line.startswith("-")]
    if len(diff_lines) >= 120:
        return "major"
    if len(diff_lines) >= 40:
        return "medium"
    return "minor"


def _extract_json_payload(raw: str) -> list[dict]:
    raw = raw.strip()
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            parsed = parsed.get("proposals", [])
        return parsed if isinstance(parsed, list) else []
    except Exception:
        pass

    match = re.search(r"(\[\s*\{.*\}\s*\])", raw, flags=re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(1))
            return parsed if isinstance(parsed, list) else []
        except Exception:
            return []
    return []


def _build_agents(mode: str, enable_e2b_python: bool = False):
    from crewai import Agent
    from crewai_tools import FileReadTool, FileWriterTool

    _load_env_file()
    openai_llm, grok_llm = _build_llms()

    read_tools = [FileReadTool()]
    write_tools = [FileReadTool(), FileWriterTool()]
    if enable_e2b_python:
        e2b_key = os.getenv("E2B_API_KEY", "").strip()
        if e2b_key:
            try:
                from crewai_tools import E2BPythonTool  # type: ignore

                read_tools.append(E2BPythonTool())
                write_tools.append(E2BPythonTool())
            except Exception:
                print("[crew] E2BPythonTool unavailable; continuing without code execution tool.")
        else:
            print("[crew] --enable-e2b-python ignored: E2B_API_KEY is not set.")

    ceo = Agent(
        role="CEO / Trading Strategist",
        goal="Direct the overall direction and prioritize high-impact improvements",
        backstory="You oversee a Moomoo paper-trading system and enforce strict risk-first governance.",
        verbose=True,
        allow_delegation=True,
        **_with_llm_kwargs(grok_llm),
    )

    quant_architect = Agent(
        role="Quant Architect",
        goal="Design robust, high-impact strategy improvements",
        backstory="Expert in HMM regimes, stochastic volatility, and portfolio risk controls.",
        tools=read_tools if mode == "propose" else write_tools,
        verbose=True,
        **_with_llm_kwargs(openai_llm),
    )

    risk_officer = Agent(
        role="Risk & Performance Officer",
        goal="Prevent large drawdowns and flag high-risk modifications",
        backstory="Risk-averse quant focused on fail-safe trading operations.",
        tools=read_tools,
        verbose=True,
        **_with_llm_kwargs(grok_llm),
    )
    data_scientist = Agent(
        role="Market Signal Hunter",
        goal="Discover robust, non-overfit alpha signals from historical and live features.",
        backstory="Data scientist focused on regime shifts, signal stability, and feature robustness.",
        tools=read_tools,
        verbose=True,
        **_with_llm_kwargs(grok_llm),
    )
    programmer = Agent(
        role="Senior Python Engineer",
        goal="Produce precise, production-ready code patches and validations.",
        backstory="Engineer specializing in deterministic patching, tests, and safe rollout.",
        tools=write_tools if mode == "apply" else read_tools,
        verbose=True,
        **_with_llm_kwargs(openai_llm),
    )
    return ceo, quant_architect, risk_officer, data_scientist, programmer


def _build_propose_crew(max_proposals: int, enable_e2b_python: bool):
    from crewai import Crew, Process, Task

    _, quant_architect, risk_officer, _, _ = _build_agents(
        "propose",
        enable_e2b_python=enable_e2b_python,
    )

    task_review = Task(
        description=f"""
Analyze latest outputs/performance_log.csv, recent runtime failures, and the current strategy/risk stack.
Current UTC time: {datetime.now(timezone.utc).isoformat()}
Return concise diagnosis of what is working vs failing.
Do not suggest live order execution commands.
""",
        expected_output="Bullet list diagnosis.",
        agent=risk_officer,
    )

    task_improve = Task(
        description=f"""
Create up to {max_proposals} code-change proposals for this repo.
Output MUST be valid JSON array only (no markdown fences), each object with:
- proposal_id
- title
- severity (major|medium|minor)
- target_files (array)
- rationale
- risk
- estimated_impact
- confidence (0..1)
- risk_score (0..10)
- diff (unified git diff patch text)
- test_plan
- rollback
- alternatives

Constraints:
- No live-trading actions.
- Prefer one logical change per proposal.
- Include only file diffs in this repo.
- The diff field MUST be a valid unified diff that applies cleanly to the CURRENT repo with `git apply --check`.
  Each @@ hunk must use correct line numbers and full context as produced by `git diff` (do not invent or
  compress hunks). If you cannot produce a real patch, set diff to an empty string and describe the change
  in rationale instead.
""",
        expected_output="JSON proposal list.",
        agent=quant_architect,
    )

    return Crew(
        agents=[quant_architect, risk_officer],
        tasks=[task_review, task_improve],
        process=Process.sequential,
        verbose=True,
    )


def _coerce_proposals(raw: str, max_proposals: int) -> list[Proposal]:
    payload = _extract_json_payload(raw)
    out: list[Proposal] = []
    for idx, item in enumerate(payload[: max_proposals]):
        if not isinstance(item, dict):
            continue
        diff = str(item.get("diff", "")).strip()
        files = item.get("target_files", [])
        files = files if isinstance(files, list) else []
        severity = _normalize_severity(item.get("severity"), files, diff)
        title = str(item.get("title", f"Proposal {idx + 1}")).strip()
        pid = str(item.get("proposal_id", "")).strip() or f"P-{idx + 1:03d}-{_slug(title)[:24]}"
        out.append(
            Proposal(
                proposal_id=pid,
                title=title,
                severity=severity,
                target_files=[str(x) for x in files],
                rationale=str(item.get("rationale", "")),
                risk=str(item.get("risk", "")),
                estimated_impact=str(item.get("estimated_impact", "")),
                confidence=_parse_confidence(item.get("confidence")),
                diff=diff,
                test_plan=str(item.get("test_plan", "")),
                rollback=str(item.get("rollback", "")),
                alternatives=str(item.get("alternatives", "")),
                risk_score=_parse_score(item.get("risk_score")),
            )
        )
    return out


def _severity_rank(value: str) -> int:
    return {"minor": 0, "medium": 1, "major": 2}.get(value, 2)


def _major_criteria_hit(p: Proposal) -> bool:
    if p.severity == "major":
        return True
    if p.risk_score >= 7.5:
        return True
    if any(any(hint in f for hint in CRITICAL_PATH_HINTS) for f in p.target_files):
        return True
    diff_changes = sum(1 for line in p.diff.splitlines() if line.startswith("+") or line.startswith("-"))
    return diff_changes >= 120


def _write_proposal_artifacts(proposals: list[Proposal]) -> Path:
    day, stamp = _now_parts()
    base_dir = PROPOSALS_ROOT / day
    run_dir = base_dir / f"run_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    index_lines = [
        "# AI Proposal Index",
        "",
        f"- Generated UTC: `{datetime.now(timezone.utc).isoformat()}`",
        f"- Proposal count: `{len(proposals)}`",
        "",
    ]

    for p in proposals:
        p_dir = run_dir / p.proposal_id
        p_dir.mkdir(parents=True, exist_ok=True)
        summary = p_dir / "summary.md"
        diff_file = p_dir / "changes.diff"
        summary.write_text(
            "\n".join(
                [
                    f"# {p.proposal_id}: {p.title}",
                    "",
                    f"- Severity: `{p.severity}`",
                    f"- Risk score: `{p.risk_score:.2f}`",
                    f"- Confidence: `{p.confidence:.2f}`",
                    f"- Target files: `{', '.join(p.target_files)}`",
                    "",
                    "## Rationale",
                    p.rationale or "(none provided)",
                    "",
                    "## Risk",
                    p.risk or "(none provided)",
                    "",
                    "## Estimated Impact",
                    p.estimated_impact or "(none provided)",
                    "",
                    "## Test Plan",
                    p.test_plan or "(none provided)",
                    "",
                    "## Rollback",
                    p.rollback or "(none provided)",
                    "",
                    "## Alternatives",
                    p.alternatives or "(none provided)",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        diff_file.write_text(p.diff + ("\n" if p.diff and not p.diff.endswith("\n") else ""), encoding="utf-8")
        index_lines.append(
            f"- `{p.proposal_id}` | severity=`{p.severity}` | risk_score=`{p.risk_score:.2f}` | "
            f"[summary]({p.proposal_id}/summary.md) | [diff]({p.proposal_id}/changes.diff)"
        )

    (run_dir / "index.md").write_text("\n".join(index_lines) + "\n", encoding="utf-8")
    return run_dir


def _discover_latest_run_dir() -> Path | None:
    if not PROPOSALS_ROOT.exists():
        return None
    candidates = sorted(PROPOSALS_ROOT.glob("*/run_*"))
    return candidates[-1] if candidates else None


def _resolve_proposal_run_dir(explicit: str | None) -> Path:
    if explicit and explicit.strip():
        p = Path(explicit.strip()).expanduser()
        if not p.is_absolute():
            p = ROOT / p
        p = p.resolve()
        if not p.is_dir():
            raise FileNotFoundError(f"proposal run dir not found: {p}")
        return p
    run_dir = _discover_latest_run_dir()
    if run_dir is None:
        raise FileNotFoundError("no proposal run directory found under ai_proposals/")
    return run_dir


def _git_apply_check(diff_path: Path) -> tuple[int, str]:
    proc = subprocess.run(
        ["git", "apply", "--check", str(diff_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    return proc.returncode, out.strip()


def _warn_invalid_diffs_in_run(run_dir: Path, proposals: list[Proposal]) -> None:
    for p in proposals:
        diff_path = run_dir / p.proposal_id / "changes.diff"
        if not diff_path.exists():
            print(f"[crew] WARNING: missing diff for {p.proposal_id}")
            continue
        rc, out = _git_apply_check(diff_path)
        if rc != 0:
            print(f"[crew] WARNING: {p.proposal_id} diff fails `git apply --check` (will not apply cleanly):\n{out}")


def _load_proposal_diff(run_dir: Path, proposal_id: str) -> Path:
    diff_path = run_dir / proposal_id / "changes.diff"
    if not diff_path.exists():
        raise FileNotFoundError(f"missing proposal diff: {diff_path}")
    return diff_path


def _should_auto_apply_level1(
    proposal_summary_text: str,
    allowlist: list[str],
    denylist: list[str],
    max_auto_risk_score: float,
) -> bool:
    if "Severity: `minor`" not in proposal_summary_text:
        return False
    risk_match = re.search(r"Risk score: `([0-9.]+)`", proposal_summary_text)
    score = float(risk_match.group(1)) if risk_match else 10.0
    if score > max_auto_risk_score:
        return False
    for denied in denylist:
        if denied and denied in proposal_summary_text:
            return False
    if allowlist:
        return any(token and token in proposal_summary_text for token in allowlist)
    return True


def _apply_proposals(
    proposal_ids: list[str],
    create_branch: bool,
    no_commit: bool,
    require_checks_passed: bool,
    checks_cmd: str,
    automation_level: int,
    auto_apply_allowlist: list[str],
    auto_apply_denylist: list[str],
    max_auto_risk_score: float,
    proposal_run_dir: str | None,
) -> int:
    if not proposal_ids and automation_level == 0:
        raise ValueError("apply mode requires at least one --proposal-id")
    run_dir = _resolve_proposal_run_dir(proposal_run_dir)

    selected_ids = list(proposal_ids)
    if automation_level >= 1 and not selected_ids:
        for summary_path in run_dir.glob("*/summary.md"):
            text = summary_path.read_text(encoding="utf-8")
            if _should_auto_apply_level1(
                text,
                allowlist=auto_apply_allowlist,
                denylist=auto_apply_denylist,
                max_auto_risk_score=max_auto_risk_score,
            ):
                selected_ids.append(summary_path.parent.name)

    if not selected_ids:
        print("[crew] no proposals selected for apply")
        return 0

    diff_paths: list[tuple[str, Path]] = []
    for pid in selected_ids:
        diff_paths.append((pid, _load_proposal_diff(run_dir, pid)))

    for pid, diff_path in diff_paths:
        rc, out = _git_apply_check(diff_path)
        if rc != 0:
            raise RuntimeError(
                f"patch for {pid} does not apply to the current tree (`git apply --check` failed).\n"
                "LLM-written diffs often have wrong @@ line numbers or truncated context; "
                "they are not the same as running `git diff` on real edits.\n"
                f"Diff file: {diff_path}\n{out}"
            )

    if create_branch:
        branch_name = f"ai-proposal-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
        rc, out = _run_readonly_command(["git", "switch", "-c", branch_name])
        if rc != 0:
            raise RuntimeError(f"branch creation failed: {out}")
        print(f"[crew] branch created: {branch_name}")

    applied = 0
    for pid, diff_path in diff_paths:
        rc, out = _run_readonly_command(["git", "apply", "--index", str(diff_path)])
        if rc != 0:
            raise RuntimeError(f"failed to apply {pid}: {out}")
        print(f"[crew] applied {pid}")
        applied += 1

    if require_checks_passed and checks_cmd.strip():
        rc, out = _run_readonly_command(["bash", "-lc", checks_cmd])
        if rc != 0:
            raise RuntimeError(f"checks failed:\n{out}")
        print("[crew] checks passed")

    if not no_commit:
        msg = f"Apply approved AI proposals: {', '.join(selected_ids)}"
        rc, out = _run_readonly_command(["git", "commit", "-m", msg])
        if rc != 0:
            raise RuntimeError(f"commit failed: {out}")
        print("[crew] committed applied proposals")
    return applied


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Human-in-the-loop CrewAI workflow for trading code proposals.")
    p.add_argument("--mode", choices=["propose", "apply"], default="propose")
    p.add_argument("--proposal-id", action="append", default=[])
    p.add_argument("--create-branch", action="store_true")
    p.add_argument("--no-commit", action="store_true", help="Do not create commits automatically after apply.")
    p.add_argument("--min-review-severity", choices=["major", "medium", "minor"], default="major")
    p.add_argument("--max-proposals-per-run", type=int, default=5)
    p.add_argument("--quiet-summary", action="store_true")
    p.add_argument("--automation-level", type=int, choices=[0, 1, 2, 3, 4], default=0)
    p.add_argument("--trust-policy-file", type=str, default="")
    p.add_argument("--require-checks-passed", action="store_true")
    p.add_argument("--market-hours-manual-only", action="store_true")
    p.add_argument("--auto-apply-allowlist", type=str, default="")
    p.add_argument("--auto-apply-denylist", type=str, default="")
    p.add_argument("--max-auto-risk-score", type=float, default=3.5)
    p.add_argument("--checks-cmd", type=str, default="python -m compileall trading_crew.py")
    p.add_argument(
        "--proposal-run-dir",
        type=str,
        default="",
        help="Explicit proposal run directory (e.g. ai_proposals/2026-05-02/run_20260502_142831). "
        "Default: latest run under ai_proposals/.",
    )
    p.add_argument(
        "--enable-e2b-python",
        action="store_true",
        help="Enable E2BPythonTool for sandboxed code execution (requires E2B_API_KEY).",
    )
    return p


def run_propose_mode(args: argparse.Namespace) -> int:
    crew = _build_propose_crew(
        max_proposals=max(1, args.max_proposals_per_run),
        enable_e2b_python=args.enable_e2b_python,
    )
    raw = str(crew.kickoff())
    proposals = _coerce_proposals(raw, max_proposals=max(1, args.max_proposals_per_run))
    run_dir = _write_proposal_artifacts(proposals)
    _warn_invalid_diffs_in_run(run_dir, proposals)

    threshold = _severity_rank(args.min_review_severity)
    surfaced = [p for p in proposals if _severity_rank(p.severity) >= threshold]
    major_count = sum(1 for p in proposals if _major_criteria_hit(p))

    if args.quiet_summary:
        print(
            f"[crew] proposals={len(proposals)} surfaced={len(surfaced)} major={major_count} "
            f"path={run_dir/'index.md'}"
        )
        return 0

    print(f"[crew] proposal run saved: {run_dir}")
    print(f"[crew] total proposals={len(proposals)}, surfaced={len(surfaced)}, major={major_count}")
    for p in surfaced:
        print(
            f"- {p.proposal_id} | severity={p.severity} | risk_score={p.risk_score:.2f} "
            f"| confidence={p.confidence:.2f}"
        )
    if args.automation_level == 0:
        print("[crew] automation-level=0 (manual apply only).")
    elif args.automation_level >= 1:
        print("[crew] automation-level>=1 configured. Apply mode may auto-select eligible minor proposals.")
    return 0


def run_apply_mode(args: argparse.Namespace) -> int:
    if args.market_hours_manual_only and args.automation_level >= 2 and not args.proposal_id:
        raise RuntimeError("market-hours-manual-only blocks autonomous apply without explicit --proposal-id")

    allowlist = [x.strip() for x in args.auto_apply_allowlist.split(",") if x.strip()]
    denylist = [x.strip() for x in args.auto_apply_denylist.split(",") if x.strip()]
    applied = _apply_proposals(
        proposal_ids=args.proposal_id,
        create_branch=args.create_branch,
        no_commit=args.no_commit,
        require_checks_passed=args.require_checks_passed,
        checks_cmd=args.checks_cmd,
        automation_level=args.automation_level,
        auto_apply_allowlist=allowlist,
        auto_apply_denylist=denylist,
        max_auto_risk_score=args.max_auto_risk_score,
        proposal_run_dir=args.proposal_run_dir or None,
    )
    print(f"[crew] apply complete. proposals_applied={applied}")
    return 0


def main() -> int:
    args = _build_parser().parse_args()
    if args.mode == "propose":
        return run_propose_mode(args)
    return run_apply_mode(args)


if __name__ == "__main__":
    raise SystemExit(main())
