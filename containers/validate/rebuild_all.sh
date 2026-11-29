#!/bin/bash
# Rebuild every image from the current Containerfile.yml, then verify.
#
# Two reasons to do this in one pass. It removes the mixed provenance in
# manifest.yaml -- five images were built by the previous Containerfile, which
# let micromamba run the pip section and swallow its failures. And it is the
# "do fresh env and container builds work" test, run against the env files as
# they now stand rather than against a cache.
#
# The five images built by the old file go first, so a problem with them shows
# up early rather than two hours in.
#
# Nothing destructive happens on failure: build_one.sh gates on the smoke
# imports inside the builder stage, this script converts only an image that
# actually exists, and to_sif.sh writes a .partial and moves it into place only
# on success. A failed image therefore leaves its current, validated .sif alone.
set -uo pipefail
HERE="${MUTEME_CONTAINERS:-$(cd "$(dirname "$0")/.." && pwd)}"
PY=/resnick/groups/shapirolab/idev/installs/miniconda3/envs/muteme_env/bin/python
export CONTAINERS_STORAGE_CONF=/dev/null
GR=/tmp/idev-podman-store
PODMAN=(podman --root "$GR/storage" --runroot "$GR/runroot"
        --cgroup-manager=cgroupfs --events-backend=file)
cd "$HERE"

# yml:name, old-Containerfile images first. MUTEME_TARGETS overrides the list,
# space separated, for re-running just the ones that failed.
if [ -n "${MUTEME_TARGETS:-}" ]; then
    read -r -a TARGETS <<< "$MUTEME_TARGETS"
else
    TARGETS=(
      "glm2_env.yml:glm2"
      "esmc_env.yml:esmc"
      "ligandmpnn_env.yml:ligandmpnn"
      "progen_env.yml:progen"
      "rosetta_cml.yml:rosetta"
      "tranception_env.yml:tranception"
      "esmfold.yml:esm-msa-1b"
      "muteme.yml:core"
    )
fi

echo "######## REBUILD ALL started $(date) ########"

# Clear the store of every muteme image before starting. The .sif in images/ is
# the deliverable; the podman copy is a build intermediate and nothing reads it
# after to_sif.sh. Leaving them accumulates fast -- five converted images were
# holding 17.9 GB of a 70 GB node disk, which is what ran the three largest
# builds out of space at the commit step on the pass before this guard existed.
echo "---- clearing the podman store ----"
"${PODMAN[@]}" images --format '{{.Repository}}:{{.Tag}}' 2> /dev/null \
  | grep '^localhost/muteme-' \
  | while read -r image; do "${PODMAN[@]}" rmi -f "$image" > /dev/null 2>&1 || true; done
"${PODMAN[@]}" image prune -f > /dev/null 2>&1 || true
df -h /tmp | tail -1
RESULT="$HERE/logs/rebuild_all_results.txt"
[ -n "${MUTEME_TARGETS:-}" ] || : > "$RESULT" # a subset run appends

for target in "${TARGETS[@]}"; do
    yml="${target%%:*}"
    name="${target##*:}"
    echo "---- $name ($(date)) ----"

    "${PODMAN[@]}" rmi -f "localhost/muteme-$name:1.0" > /dev/null 2>&1 || true
    "${PODMAN[@]}" image prune -f > /dev/null 2>&1 || true

    if ! ./build_one.sh "$yml" "$name" 1.0 > "logs/all_build_${name}.log" 2>&1; then
        echo "  build_one.sh returned non-zero; checking for the image anyway"
    fi

    if ! "${PODMAN[@]}" image exists "localhost/muteme-$name:1.0" 2> /dev/null; then
        echo "$name BUILD-FAIL" >> "$RESULT"
        echo "  BUILD FAILED, existing .sif left in place"
        grep -iE "^\[build\] FATAL|No matching distribution|Could not find a version" \
            "logs/all_build_${name}.log" | tail -3
        continue
    fi
    echo "  build ok, smoke imports passed inside the builder"

    if ./to_sif.sh "muteme-$name" 1.0 > "logs/all_to_sif_${name}.log" 2>&1; then
        sha=$(tail -1 "logs/all_to_sif_${name}.log" | awk '{print $1}')
        echo "$name OK $sha" >> "$RESULT"
        echo "  sif ok $(du -h "images/muteme-${name}_1.0.sif" | cut -f1)  ${sha:0:16}..."
        # The .sif exists now, so the store copy is dead weight. Dropping it here
        # is what keeps the disk flat across a full eight image pass.
        "${PODMAN[@]}" rmi -f "localhost/muteme-$name:1.0" > /dev/null 2>&1 || true
    else
        echo "$name SIF-FAIL" >> "$RESULT"
        echo "  SIF FAILED, previous .sif left in place"
        tail -3 "logs/all_to_sif_${name}.log"
    fi

    "${PODMAN[@]}" image prune -f > /dev/null 2>&1 || true
done

echo "######## REBUILD ALL BUILDS DONE $(date) ########"
cat "$RESULT"

echo "---- image import check ----"
MUTEME_CONTAINERS="$HERE" ./validate/check_images.sh

echo "---- pin check ----"
"$PY" validate/check_pins.py

echo "---- refreshing manifest digests ----"
"$PY" update_manifest.py

echo "######## REBUILD ALL DONE $(date) ########"
