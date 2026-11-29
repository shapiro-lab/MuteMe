#!/bin/bash
# Run every demo target's notebook under the containerized runtimes.
#
# Within a notebook, cells run strictly one at a time and the Slurm queue is
# drained before the next cell starts: the notebooks submit jobs in one cell and
# read their output several cells later, with no polling anywhere in them.
#
# Targets run concurrently. That is only safe because each run now waits on the
# job ids parsed from its own cell output rather than on a before/after diff of
# the whole queue -- with a diff, every run attributes every job that appeared
# during a cell to that cell, so each target waits on all the others and every
# cell boundary costs as long as the slowest arm in the campaign.
#
# Nothing here retries or repairs. A target that fails is left failed and the
# audit records it.
set -uo pipefail
HERE="${MUTEME_CONTAINERS:-$(cd "$(dirname "$0")/.." && pwd)}"
REPO="$(cd "$HERE/.." && pwd)"
PY=/resnick/groups/shapirolab/idev/installs/miniconda3/envs/muteme_env/bin/python
STAGGER="${STAGGER:-45}"
cd "$HERE"

TARGETS=(${MUTEME_TARGETS:-gvpn gvpf gvpg gvpj gvpk gvpw gvpn_6mer rluc})

echo "######## CAMPAIGN START $(date) ########"
echo "targets: ${TARGETS[*]}"

# ------------------------------------------------------------------ gate
if ! MUTEME_CONTAINERS="$HERE" ./validate/check_images.sh > logs/campaign_images.log 2>&1; then
    echo "!!! image check failed, not starting"
    tail -5 logs/campaign_images.log
    exit 1
fi
echo "image gate: ALL IMAGES OK"
"$PY" validate/check_notebooks.py > logs/campaign_notebooks.log 2>&1 \
  && echo "notebook gate: 0 findings" \
  || { echo "notebook gate findings (running anyway, as instructed):"; \
       grep -v "    ok$" logs/campaign_notebooks.log | sed 's/^/   /'; }

# ------------------------------------------------------------------ launch
declare -A PIDS
for target in "${TARGETS[@]}"; do
    dir="$REPO/demo/$target"
    nb=$(ls "$dir"/*.ipynb 2>/dev/null | grep -v _executed | head -1)
    if [ -z "$nb" ]; then
        echo "[$target] NO NOTEBOOK, skipped"
        continue
    fi
    echo "[$target] launching $(basename "$nb") at $(date +%H:%M:%S)"
    (
        cd "$dir" || exit 1
        MUTEME_USE_CONTAINERS=1 "$PY" "$HERE/validate/run_demo_containerized.py" \
            --notebook "$nb" \
            --log "$HERE/logs/campaign_${target}.log"
        echo "$?" > "$HERE/logs/campaign_${target}.exit"
    ) > "$HERE/logs/campaign_${target}.stdout" 2>&1 &
    PIDS[$target]=$!
    sleep "$STAGGER"
done

# ------------------------------------------------------------------ wait
echo "--- all launched, waiting ($(date)) ---"
for target in "${!PIDS[@]}"; do
    wait "${PIDS[$target]}"
    echo "[$target] harness exited $(cat "logs/campaign_${target}.exit" 2>/dev/null || echo '?') at $(date +%H:%M:%S)"
done

echo "######## CAMPAIGN RUNS DONE $(date) ########"

# ------------------------------------------------------------------ audit
"$PY" validate/audit_campaign.py --out "$REPO/docs/campaign_audit.md" \
  | tee logs/campaign_audit.log

echo "######## CAMPAIGN DONE $(date) ########"
