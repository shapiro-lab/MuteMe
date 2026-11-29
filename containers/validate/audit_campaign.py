"""Reports what each demo target executed, and what it produced.

Written for a campaign that is explicitly not repaired while it runs: the point
is an accurate account of what finished and what did not, at three levels that
can disagree.

A cell can report success while its jobs died -- the harness waits for jobs to
leave the queue, which a crashed job does as promptly as a successful one. And
every cell can pass while a column is quietly missing, because the master table
is assembled by one cell whose partial failure is not fatal. So this reports
cells, then job stderr, then the files on disk.

Usage
-----
    python validate/audit_campaign.py [--out report.md]
"""
import argparse
import glob
import os
import re
import sys

CELL_OK = re.compile(r"^\[cell (\d+)\] ok in")
CELL_BAD = re.compile(r"^\[cell (\d+)\] (ERROR|FAILED) after \d+s: (.*)$")
DRAINED = re.compile(r"drained after (\d+)s")
FATAL = ("Traceback (most recent call last)", "slurmstepd: error",
         "CANCELLED AT", "oom-kill", "Out Of Memory", "Killed")
EXCEPTION = re.compile(r"^(?:\w+\.)*(\w*(?:Error|Exception))\b.*$")

# What a completed target should have produced.
EXPECTED = ["analysis/raw_master_df.csv",
            "analysis/final_single_mutant_selections.csv",
            "analysis/final_full_mutant_selections.csv"]


def read_cells(log_path):
    """Returns (ok, failures, verdict, total_wait_seconds) from a harness log."""
    ok, failures, verdict, waited = [], [], "NO VERDICT (did it finish?)", 0
    if not os.path.exists(log_path):
        return ok, failures, "NO LOG", waited
    for line in open(log_path, errors="replace"):
        m = CELL_OK.match(line)
        if m:
            ok.append(int(m.group(1)))
            continue
        m = CELL_BAD.match(line)
        if m:
            failures.append((int(m.group(1)), m.group(3).strip()[:120]))
            continue
        m = DRAINED.search(line)
        if m:
            waited += int(m.group(1))
        if "ALL CELLS COMPLETED CLEANLY" in line:
            verdict = "all cells clean"
        elif "COMPLETED WITH" in line:
            verdict = line.strip()
    return ok, failures, verdict, waited


def job_failures(run_dir):
    """Returns (scanned, {arm: [(example_file, message)]}) for a target."""
    root = os.path.join(run_dir, "intermediates")
    scanned, by_arm = 0, {}
    if not os.path.isdir(root):
        return scanned, by_arm
    for folder, _dirs, files in os.walk(root):
        for name in files:
            if not name.endswith(".err"):
                continue
            scanned += 1
            path = os.path.join(folder, name)
            try:
                text = open(path, errors="replace").read()
            except OSError:
                continue
            if not any(marker in text for marker in FATAL):
                continue
            message = "fatal marker"
            for line in reversed(text.splitlines()):
                found = EXCEPTION.match(line.strip())
                if found:
                    message = line.strip()[:120]
                    break
            arm = os.path.relpath(folder, root).split(os.sep)[0]
            by_arm.setdefault(arm, [])
            if message not in [m for _, m in by_arm[arm]]:
                by_arm[arm].append((name, message))
    return scanned, by_arm


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo-dir", default=None)
    parser.add_argument("--logs-dir", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    demo_dir = args.demo_dir or os.path.join(os.path.dirname(here), "demo")
    logs_dir = args.logs_dir or os.path.join(here, "logs")

    targets = sorted(os.path.basename(os.path.dirname(p))
                     for p in glob.glob(os.path.join(demo_dir, "*", "*.ipynb"))
                     if "_executed" not in p)

    lines, summary = [], []
    for target in targets:
        run_dir = os.path.join(demo_dir, target)
        ok, failures, verdict, waited = read_cells(
            os.path.join(logs_dir, f"campaign_{target}.log"))
        scanned, arms = job_failures(run_dir)
        n_jobs_failed = sum(len(v) for v in arms.values())
        produced = [e for e in EXPECTED if os.path.exists(os.path.join(run_dir, e))]

        state = ("complete" if verdict == "all cells clean" and not arms
                 and len(produced) == len(EXPECTED) else "INCOMPLETE")
        summary.append((target, state, len(ok), len(failures),
                        len(arms), f"{len(produced)}/{len(EXPECTED)}",
                        f"{waited // 60}m"))

        lines.append(f"## {target} — {state}\n")
        lines.append(f"- harness verdict: {verdict}")
        lines.append(f"- cells: {len(ok)} ok, {len(failures)} failed")
        for index, message in failures:
            lines.append(f"    - cell {index}: `{message}`")
        lines.append(f"- job stderr: {scanned} `.err` scanned, "
                     f"{len(arms)} arm(s) with failures")
        for arm in sorted(arms):
            for name, message in arms[arm]:
                lines.append(f"    - **{arm}**: `{message}`  (e.g. `{name}`)")
        missing = [e for e in EXPECTED if e not in produced]
        lines.append(f"- outputs: {len(produced)}/{len(EXPECTED)} expected files")
        for item in missing:
            lines.append(f"    - missing `{item}`")
        lines.append(f"- queue wait: {waited // 60} min\n")

    header = ["# Campaign audit\n",
              "Three levels, because they can disagree: cells, then job stderr,",
              "then files on disk. A target is `complete` only when all three agree.\n",
              "| target | state | cells ok | cells failed | arms w/ job failures | outputs | queue wait |",
              "|---|---|---|---|---|---|---|"]
    for row in summary:
        header.append("| " + " | ".join(str(x) for x in row) + " |")
    header.append("")

    report = "\n".join(header + lines)
    if args.out:
        with open(args.out, "w") as handle:
            handle.write(report)
        print(report)
        print(f"\nreport: {args.out}")
    else:
        print(report)
    return 0 if all(r[1] == "complete" for r in summary) else 1


if __name__ == "__main__":
    sys.exit(main())
