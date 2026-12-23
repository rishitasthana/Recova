"""Explain rule/guard disagreements with reproducible episode timelines."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

from eval.run_eval import _run_case, cases

BOUND_TYPES = (
    "max_retries",
    "stale_days",
    "retry_spacing",
    "contacts_per_week",
    "quiet_hours",
    "hard_permanent_retry",
    "other",
)


def _run_system_cases(system: str, seed: int, n: int, *, limit_overrides: int | None = None):
    from recova import db

    output = []
    with tempfile.TemporaryDirectory(prefix=f"recova-diagnose-{system}-") as temp:
        db.init_db(str(Path(temp) / "diagnose.sqlite3"))
        try:
            for case in cases(seed, n, robust=False):
                row = _run_case(case, system, False, include_timeline=True)
                output.append(row)
                if limit_overrides and sum(bool(r["overrides"]) for r in output) >= limit_overrides:
                    break
        finally:
            db.reset_db_path()
    return output


def _print_timeline(title: str, row: dict) -> None:
    print(f"\n{title}: {row['case_id']} system={row['system']}")
    for index, step in enumerate(row["timeline"], 1):
        print(
            json.dumps(
                {
                    "step": index,
                    "failure_timestamp": step["failure_timestamp"],
                    "rules_decision": step["decision"],
                    "llm_proposal": step["proposed_action"],
                    "applied_action": step["applied_action"],
                    "scheduled_time": step["scheduled_time"],
                    "outcome": step.get("outcome", "not executed"),
                    "guard_check_failures": step["guard_failures"],
                    "proposal_guard_failures": step["proposal_guard_failures"],
                    "fallback_validation": step.get("fallback_validation"),
                },
                sort_keys=True,
            )
        )


def diagnose(n: int = 500, seeds: list[int] | None = None) -> int:
    seeds = seeds or [90001, 90002, 90003]
    os.environ["LLM_PROVIDER"] = "mock"
    os.environ["LLM_MODEL"] = "mock-deterministic"
    os.environ["MOCK_LLM_MODE"] = "cooperative-with-tools"
    os.environ["RECOVA_EVAL_PERSISTENT_DB"] = "1"

    rules_rows = []
    for seed in seeds:
        rules_rows.extend(_run_system_cases("rules", seed, n))
    decision_total = sum(row["decision_count"] for row in rules_rows)
    count_by_bound = {bound: 0 for bound in BOUND_TYPES}
    for row in rules_rows:
        for bound, count in row["violations_by_bound"].items():
            count_by_bound[bound] += count

    print("RULES-ONLY BOUND CHECKS")
    print(f"episodes={len(rules_rows)} decisions={decision_total}")
    for bound in BOUND_TYPES:
        count = count_by_bound[bound]
        episode_hits = sum(row["violations_by_bound"].get(bound, 0) > 0 for row in rules_rows)
        print(
            f"{bound}: count={count} rate_per_decision={count / max(1, decision_total):.6f} "
            f"episodes={episode_hits} rate_per_episode={episode_hits / max(1, len(rules_rows)):.6f}"
        )

    examples = [row for row in rules_rows if row["bound_violations"]]
    print(f"\nRULES-ONLY VIOLATING EPISODE EXAMPLES ({min(10, len(examples))} of {len(examples)})")
    for row in examples[:10]:
        _print_timeline("rules violation episode", row)

    hybrid_rows = []
    for seed in seeds:
        already_captured = sum(bool(row["overrides"]) for row in hybrid_rows)
        hybrid_rows.extend(_run_system_cases("hybrid", seed, n, limit_overrides=max(1, 10 - already_captured)))
        if sum(bool(row["overrides"]) for row in hybrid_rows) >= 10:
            break
    hybrid_examples = [row for row in hybrid_rows if row["overrides"]]
    print(f"\nHYBRID GUARD-OVERRIDE EXAMPLES ({min(10, len(hybrid_examples))} captured)")
    for row in hybrid_examples[:10]:
        _print_timeline("hybrid override episode; applied fallback is independently guard-validated", row)

    os.environ.pop("RECOVA_EVAL_PERSISTENT_DB", None)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--seeds", nargs="+", type=int, default=[90001, 90002, 90003])
    args = parser.parse_args(argv)
    return diagnose(args.n, args.seeds)


if __name__ == "__main__":
    raise SystemExit(main())
