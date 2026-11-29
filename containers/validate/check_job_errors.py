"""Scans a run's Slurm .err files for failures the notebook could not see.

The demo harness waits for each cell's jobs to leave the queue, which is a
liveness barrier, not a success check: a job that starts, raises and exits
leaves the queue exactly like one that worked. Run 2 reported ALL CELLS
COMPLETED CLEANLY while five ESM-MSA-1b full-mask jobs died on a NameError, and
the only symptom was five columns quietly missing from the master table.

Reports, per arm, how many .err files contain a Python traceback or a Slurm
kill, with one example line each.

Usage
-----
    python validate/check_job_errors.py --run-dir demo/gvpn
"""
import argparse
import collections
import os
import re
import sys

# A traceback's last line, which is the part worth printing.
EXCEPTION = re.compile(r"^(?:\w+\.)*(\w*(?:Error|Exception|Interrupt))\b.*$")

FATAL_MARKERS = (
    "Traceback (most recent call last)",
    "slurmstepd: error",
    "Killed",
    "CANCELLED AT",
    "oom-kill",
    "Out Of Memory",
)


def failures_in(path):
    """Returns a short description of the failure in an .err file, or None.

    Reads the whole file: these are small, and the traceback is at the end.
    """
    try:
        with open(path, errors="replace") as handle:
            text = handle.read()
    except OSError as err:
        return f"unreadable ({type(err).__name__})"

    if not any(marker in text for marker in FATAL_MARKERS):
        return None

    # The most informative line is the exception itself, searched from the end.
    for line in reversed(text.splitlines()):
        match = EXCEPTION.match(line.strip())
        if match:
            return line.strip()[:160]
    for line in reversed(text.splitlines()):
        if any(marker in line for marker in FATAL_MARKERS):
            return line.strip()[:160]
    return "fatal marker present"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True,
                        help="the demo target directory, e.g. demo/gvpn")
    args = parser.parse_args(argv)

    root = os.path.join(args.run_dir, "intermediates")
    if not os.path.isdir(root):
        print(f"no intermediates/ under {args.run_dir}", file=sys.stderr)
        return 2

    total, by_arm = 0, collections.defaultdict(list)
    for folder, _dirs, files in os.walk(root):
        for name in files:
            if not name.endswith(".err"):
                continue
            total += 1
            problem = failures_in(os.path.join(folder, name))
            if problem:
                arm = os.path.relpath(folder, root).split(os.sep)[0]
                by_arm[arm].append((name, problem))

    print(f"=== scanned {total} .err file(s) under {root} ===")
    if not by_arm:
        print("no job level failures")
        return 0

    for arm in sorted(by_arm):
        entries = by_arm[arm]
        print(f"{arm}: {len(entries)} failing job(s)")
        seen = set()
        for name, problem in entries:
            if problem in seen:
                continue
            seen.add(problem)
            print(f"    {problem}")
            print(f"      e.g. {name}")

    print()
    print(f"{sum(len(v) for v in by_arm.values())} failing job(s) across "
          f"{len(by_arm)} arm(s)")
    return 1


if __name__ == "__main__":
    sys.exit(main())
