#!/bin/bash
# One clean containerized demo run: archive the previous run, run the notebook,
# scan for job level failures, compare.
#
# The job scan is not optional. The harness's per cell barrier waits for jobs to
# leave the queue, which a crashed job does just as promptly as a successful
# one, so run 2 reported ALL CELLS COMPLETED CLEANLY while five ESM-MSA-1b jobs
# died on a NameError and five columns went quietly missing.
#
#   usage: RUN_LABEL=run2 ./validate/run_demo_once.sh
set -uo pipefail
HERE="${MUTEME_CONTAINERS:-$(cd "$(dirname "$0")/.." && pwd)}"
REPO="$(cd "$HERE/.." && pwd)"
DEMO="$HERE/demo/gvpn"
LABEL="${RUN_LABEL:-prev}"
PY=/resnick/groups/shapirolab/idev/installs/miniconda3/envs/muteme_env/bin/python
cd "$HERE"

echo "=== demo run started $(date) ==="

# ---------------------------------------------------------- 0. bootstrap
# The run directory is a copy of the committed demo, kept separate so a run
# does not clobber demo/<target>/. It is not tracked, so recreate it when
# absent -- a fresh clone has only demo/<target>/.
SOURCE="$REPO/demo/$(basename "$DEMO")"
if [ ! -d "$DEMO" ]; then
    if [ ! -d "$SOURCE" ]; then
        echo "!!! no run directory at $DEMO and no source at $SOURCE"
        exit 1
    fi
    echo "--- creating $DEMO from $SOURCE ---"
    mkdir -p "$(dirname "$DEMO")"
    cp -r "$SOURCE" "$DEMO"
    # Only the inputs and the notebook are wanted; outputs are regenerated.
    rm -rf "$DEMO/intermediates" "$DEMO/analysis" "$DEMO/outputs"
    find "$DEMO" -name '*_executed.ipynb' -delete
    echo "created, $(du -sh "$DEMO" | cut -f1)"
fi

# ---------------------------------------------------------- 1. gate
if ! MUTEME_CONTAINERS="$HERE" ./validate/check_images.sh; then
    echo "!!! image check failed, not starting"
    exit 1
fi

# ---------------------------------------------------------- 2. archive
# cartesian_ddg appends to its .ddg files, so a leftover directory makes
# parse_cart_ddg.py average two runs together.
ARCHIVE="$HERE/validate/${LABEL}_outputs"
if [ -d "$DEMO/intermediates" ]; then
    rm -rf "$ARCHIVE"
    mkdir -p "$ARCHIVE"
    mv "$DEMO/intermediates" "$ARCHIVE/intermediates"
    [ -d "$DEMO/analysis" ] && mv "$DEMO/analysis" "$ARCHIVE/analysis"
    [ -d "$DEMO/outputs" ] && mv "$DEMO/outputs" "$ARCHIVE/outputs"
    echo "previous run archived to $ARCHIVE"
fi

# ---------------------------------------------------------- 3. run
cd "$DEMO"
MUTEME_USE_CONTAINERS=1 "$PY" "$HERE/validate/run_demo_containerized.py" \
    --notebook "$DEMO/demo_gvpn.ipynb" \
    --log "$HERE/logs/demo_${LABEL}_next.log"
echo "demo harness exit: $?"
tail -4 "$HERE/logs/demo_${LABEL}_next.log"
cd "$HERE"

# ---------------------------------------------------------- 4. job level scan
echo "--- scanning job stderr ($(date)) ---"
"$PY" validate/check_job_errors.py --run-dir "$DEMO" || echo "!!! see above"

# ---------------------------------------------------------- 5. comparison
echo "--- comparing against the committed demo outputs ($(date)) ---"
"$PY" validate/compare_runs.py \
    --reference "$REPO/demo/gvpn/analysis" \
    --candidate "$DEMO/analysis" \
    --reference-intermediates "$REPO/demo/gvpn/intermediates" \
    --candidate-intermediates "$DEMO/intermediates" \
    --reference-outputs "$REPO/demo/gvpn/outputs" \
    --candidate-outputs "$DEMO/outputs" \
    --reference-analysis "$REPO/demo/gvpn/analysis" \
    --candidate-analysis "$DEMO/analysis" \
    --out "$REPO/docs/phase_1_comparison.md" > "$HERE/logs/compare_${LABEL}_next.log" 2>&1
tail -3 "$HERE/logs/compare_${LABEL}_next.log"

echo "=== demo run finished $(date) ==="
