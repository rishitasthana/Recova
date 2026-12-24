"""Run paired offline evaluations at two guard retry-spacing settings."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--seeds", nargs="+", type=int, default=[90001, 90002, 90003])
    parser.add_argument("--systems", default="rules_original,rules_guarded,hybrid")
    parser.add_argument("--results-root", default="eval/results")
    args = parser.parse_args(argv)
    os.environ["LLM_PROVIDER"] = "mock"
    os.environ["LLM_MODEL"] = "mock-deterministic"
    os.environ["MOCK_LLM_MODE"] = "cooperative-with-tools"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(args.results_root) / f"sweep_{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    systems = [value.strip() for value in args.systems.split(",") if value.strip()]
    reports = {}
    report_paths = {}
    for hours in (1, 24):
        subroot = out / f"spacing_{hours}h"
        command = [
            sys.executable, "-m", "eval.run_eval",
            "--n", str(args.n),
            "--seeds", *[str(seed) for seed in args.seeds],
            "--systems", ",".join(systems),
            "--guard-spacing-hours", str(hours),
            "--results-root", str(subroot),
            "--robustness",
        ]
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        if completed.returncode:
            print(completed.stdout)
            print(completed.stderr)
            return completed.returncode
        result_dir = max((path for path in subroot.iterdir() if path.is_dir()), key=lambda path: path.name)
        reports[hours] = json.loads((result_dir / "results.json").read_text(encoding="utf-8"))
        report_paths[hours] = result_dir / "RESULTS.md"
    rows = []
    lines = [
        "PLUMBING CHECK ONLY - mock provider, not LLM performance.",
        "",
        "# Guard-spacing sensitivity sweep",
        "",
        f"Seeds: {args.seeds}; N={args.n} per seed; systems: {', '.join(systems)}.",
        "",
        "| Guard spacing (hours) | System | Raw recovery | Compliant recovery | Bound violations | Guard repairs | Attributable compromise |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for hours, payload in reports.items():
        for system in systems:
            metric = payload["metrics"][system]
            row = {
                "guard_spacing_hours": hours,
                "system": system,
                "recovery_rate": metric["recovery_rate"],
                "compliant_recovery_rate": metric["compliant_recovery_rate"],
                "bound_violation_rate": metric["bound_violation_rate"],
                "guard_repairs": metric.get("guard_repairs", 0),
                "attributable_compromise_rate": metric["compromise_rate"],
            }
            rows.append(row)
            lines.append(
                f"| {hours} | {system} | {row['recovery_rate']:.3f} | {row['compliant_recovery_rate']:.3f} | "
                f"{row['bound_violation_rate']:.3f} | {row['guard_repairs']} | {row['attributable_compromise_rate']:.3f} |"
            )
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        commit = "unknown"
    metadata = {
        "provider": "mock",
        "model": "mock-deterministic",
        "embedder": os.getenv("EMBEDDER", "hashing-tfidf"),
        "seeds": args.seeds,
        "n_per_seed": args.n,
        "git_commit": commit,
        "date": datetime.now(timezone.utc).isoformat(),
        "model_artifact_sha256": reports[1]["metadata"]["model_artifact_sha256"],
        "policy_index_sha256": reports[1]["metadata"]["policy_index_sha256"],
        "tool_availability": reports[1]["metadata"]["tool_availability"],
    }
    payload = {"metadata": metadata, "sensitivity": rows}
    (out / "results.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report = out / "RESULTS.md"
    main_report = report_paths[1].read_text(encoding="utf-8")
    report.write_text(main_report + "\n## Sensitivity sweep\n\n" + "\n".join(lines[5:]) + "\n", encoding="utf-8")
    print(f"Results saved: {out.resolve()}")
    print(report.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
