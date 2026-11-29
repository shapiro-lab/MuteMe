"""Run the gvpn demo notebook unmodified, with containerized execution on.

The notebook is written for interactive use: it submits Slurm jobs in one cell
and parses their output several cells later, with the user waiting in between.
There is no wait logic in it. So rather than editing the notebook, this harness
drives it one cell at a time and drains the Slurm queue between cells. The
notebook file stays byte-identical to the committed one, which is the whole
point of the exercise.

Usage
-----
    MUTEME_USE_CONTAINERS=1 python run_demo_containerized.py

Notes
-----
Only the user's own jobs are waited on, and only those submitted after the run
starts, so an unrelated job in the queue will not stall the harness.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time

import nbformat
from nbclient import NotebookClient

POLL_SECONDS = 30
CELL_TIMEOUT = 60 * 60 * 6  # a single cell only submits; the barrier does the waiting


def my_job_ids():
    """Returns the set of this user's current Slurm job ids.

    Returns
    -------
    set of str
    """
    try:
        out = subprocess.run(["squeue", "-u", os.environ.get("USER", ""), "-h", "-o", "%i"],
                             capture_output=True, text=True, timeout=60).stdout
    except Exception:
        return set()
    return {line.strip() for line in out.splitlines() if line.strip()}


SUBMITTED = re.compile(r"Submitted batch job (\d+)")


def jobs_from(cell):
    """Returns the job ids this cell's own output reported submitting.

    Taking the ids from the cell's stdout rather than from a before/after
    diff of the queue is what lets several targets run at once. A diff
    attributes every job that appeared during the cell to that cell, so two
    concurrent notebooks each wait on the other's jobs and every cell boundary
    costs as long as the slowest arm anywhere in the campaign.
    """
    ids = set()
    for output in cell.get("outputs", []):
        text = output.get("text") or ""
        if isinstance(text, list):
            text = "".join(text)
        ids |= set(SUBMITTED.findall(text))
        data = output.get("data", {}).get("text/plain", "")
        if isinstance(data, list):
            data = "".join(data)
        ids |= set(SUBMITTED.findall(data))
    return ids


def drain_ids(job_ids, label, log):
    """Waits until every id in `job_ids` has left the queue."""
    if not job_ids:
        return
    waited = 0
    while True:
        remaining = sorted(job_ids & my_job_ids())
        if not remaining:
            log.write(f"[{label}] {len(job_ids)} job(s) drained after {waited}s\n")
            log.flush()
            return
        if waited % 300 == 0:
            shown = ",".join(remaining[:6]) + ("..." if len(remaining) > 6 else "")
            log.write(f"[{label}] waiting on {len(remaining)}/{len(job_ids)} job(s): "
                      f"{shown}  ({waited}s)\n")
            log.flush()
        time.sleep(POLL_SECONDS)
        waited += POLL_SECONDS


def drain(baseline, label, log):
    """Waits until every job submitted since `baseline` has left the queue.

    Parameters
    ----------
    baseline : set of str
        Job ids present before the cell ran.
    label : str
        Tag for the log line.
    log : file object
        Where to write progress.
    """
    waited = 0
    while True:
        new_jobs = my_job_ids() - baseline
        if not new_jobs:
            break
        log.write(f"[{label}] waiting on {len(new_jobs)} job(s): "
                  f"{','.join(sorted(new_jobs))}  ({waited}s)\n")
        log.flush()
        time.sleep(POLL_SECONDS)
        waited += POLL_SECONDS
    if waited:
        log.write(f"[{label}] queue drained after {waited}s\n")
        log.flush()


def main():
    p = argparse.ArgumentParser(description="Run the gvpn demo notebook with containers")

    p.add_argument("--notebook", required=True,
                   help="Path to the notebook to execute. It is not modified.")

    p.add_argument("--log", required=True,
                   help="Path for the run log.")

    p.add_argument("--kernel", default="muteme_env",
                   help="Kernel name to execute with. Default is muteme_env.")

    p.add_argument("--drain-after", default=None,
                   help="Comma separated cell indices after which to wait for "
                        "every job submitted since the last wait. Default is to "
                        "wait after every cell, which is correct but serializes "
                        "arms that have no dependency on each other. Give the "
                        "indices of the real barriers instead: the cell whose "
                        "output a later cell reads, and the cell before a parse "
                        "or analysis step.")

    args = p.parse_args()

    notebook_dir = os.path.dirname(os.path.abspath(args.notebook))
    nb = nbformat.read(args.notebook, as_version=4)

    client = NotebookClient(nb, timeout=CELL_TIMEOUT, kernel_name=args.kernel,
                            resources={"metadata": {"path": notebook_dir}},
                            allow_errors=True)

    code_cells = [i for i, c in enumerate(nb.cells) if c.cell_type == "code"]

    with open(args.log, "w") as log:
        log.write(f"notebook   : {args.notebook}\n")
        log.write(f"cwd        : {notebook_dir}\n")
        log.write(f"containers : {os.environ.get('MUTEME_USE_CONTAINERS', '<unset>')}\n")
        log.write(f"code cells : {len(code_cells)}\n\n")
        log.flush()

        # Jobs already in the queue are not ours to wait on.
        preexisting = my_job_ids()
        failed = []

        barriers = (set(int(x) for x in args.drain_after.split(",") if x.strip())
                    if args.drain_after else None)
        pending = set()
        log.write(f"barriers   : {sorted(barriers) if barriers else 'after every cell'}\n\n")
        log.flush()

        with client.setup_kernel():
            for index in code_cells:
                cell = nb.cells[index]
                head = "".join(cell.source).strip().split("\n")[0][:70]
                before = my_job_ids()
                log.write(f"--- cell {index} --- {head}\n")
                log.flush()

                started = time.time()
                try:
                    client.execute_cell(cell, index)
                except Exception as exc:
                    failed.append(index)
                    log.write(f"[cell {index}] FAILED after {time.time() - started:.0f}s: {exc}\n")
                else:
                    errors = [o for o in cell.get("outputs", [])
                              if o.get("output_type") == "error"]
                    if errors:
                        failed.append(index)
                        log.write(f"[cell {index}] ERROR after {time.time() - started:.0f}s: "
                                  f"{errors[0].get('ename')}: {errors[0].get('evalue')}\n")
                    else:
                        log.write(f"[cell {index}] ok in {time.time() - started:.0f}s\n")
                log.flush()

                # Accumulate this cell's jobs and wait only at a barrier, so
                # independent arms queue together instead of end to end.
                pending |= jobs_from(cell)
                if barriers is None or index in barriers:
                    drain_ids(pending, f"cell {index}", log)
                    pending = set()
                elif pending:
                    log.write(f"[cell {index}] {len(pending)} job(s) in flight, "
                              f"not waiting yet\n")
                    log.flush()

            if pending:
                drain_ids(pending, "end of notebook", log)

        nbformat.write(nb, args.notebook.replace(".ipynb", "_executed.ipynb"))
        if failed:
            log.write(f"\nCOMPLETED WITH {len(failed)} FAILED CELL(S): {failed}\n")
        else:
            log.write("\nALL CELLS COMPLETED CLEANLY\n")

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
