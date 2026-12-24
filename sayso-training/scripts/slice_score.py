#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


def load_run(run_dir):
    outcomes = {}
    with (Path(run_dir) / "outcomes.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            outcomes[row["case_id"]] = bool(row["passed"])
    summary = json.loads((Path(run_dir) / "summary.json").read_text(encoding="utf-8"))
    return outcomes, int(summary["summary"]["passed"]), int(summary["summary"]["total"])


def tag_cases(tags, tag):
    return sorted(cid for cid, names in tags.items() if tag in names)


def tag_names(tags):
    return sorted({tag for names in tags.values() for tag in names})


def main():
    parser = argparse.ArgumentParser(
        prog="slice_score.py",
        description="Score eval run dirs against cause tags, with optional deltas.",
    )
    parser.add_argument("--tags", required=True)
    parser.add_argument("run_dirs", nargs="+")
    args = parser.parse_args()
    tags = json.loads(Path(args.tags).read_text(encoding="utf-8"))["tags"]
    runs = [load_run(run_dir) for run_dir in args.run_dirs]

    for run_dir, (outcomes, passed, total) in zip(args.run_dirs, runs):
        print(run_dir)
        print(f"  total {passed}/{total}")
        for tag in tag_names(tags):
            cases = tag_cases(tags, tag)
            hits = sum(1 for cid in cases if outcomes.get(cid))
            print(f"  {tag} {hits}/{len(cases)}")

    if len(runs) < 2:
        return
    base_dir, (base_outcomes, base_passed, base_total) = args.run_dirs[0], runs[0]
    for run_dir, (outcomes, passed, total) in zip(args.run_dirs[1:], runs[1:]):
        print(f"delta {base_dir} -> {run_dir}")
        print(f"  total {passed - base_passed:+d} ({passed}/{total} vs {base_passed}/{base_total})")
        for tag in tag_names(tags):
            cases = tag_cases(tags, tag)
            base_hits = sum(1 for cid in cases if base_outcomes.get(cid))
            hits = sum(1 for cid in cases if outcomes.get(cid))
            print(f"  {tag} {hits - base_hits:+d} ({hits}/{len(cases)} vs {base_hits}/{len(cases)})")
        gained = sum(
            1 for cid, ok in outcomes.items() if ok and not base_outcomes.get(cid)
        )
        lost = sum(
            1 for cid, ok in base_outcomes.items() if ok and not outcomes.get(cid)
        )
        print(f"  paired gained {gained} lost {lost}")


if __name__ == "__main__":
    main()
