#!/bin/bash
# Build one muteme model image from environments/<yml>.
#   usage: ./build_one.sh glm2_env.yml glm2 [tag]
# Podman storage is node-local because /resnick cannot host an overlay graphroot.
# The build context is a tiny staging dir, NOT the repo root: the repo carries
# ~29 GB of experiments/ and podman would try to send all of it.
set -euo pipefail
YML="$1"; NAME="$2"; TAG="${3:-1.0}"
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
SRC="$REPO/environments/$YML"
[ -f "$SRC" ] || { echo "[build_one] no such yml: $SRC" >&2; exit 2; }
export CONTAINERS_STORAGE_CONF=/dev/null
GR="${MUTEME_PODMAN_STORE:-/tmp/${USER:-$(id -un)}-podman-store}"
mkdir -p "$GR/storage" "$GR/runroot"
CTX="$(mktemp -d "/tmp/${USER:-$(id -un)}-bldctx.XXXXXX")"
trap 'rm -rf "$CTX"' EXIT
# Split the yml on the host: the micromamba base image has no interpreter to do
# it inside the build, and splitting here keeps the step testable.
# Only the stdlib is used, so any python3 on PATH will do.
"${PYTHON:-python3}" "$HERE/split_env_yml.py" "$SRC" "$CTX/conda-env.yml" "$CTX/pip-reqs.txt"
cp "$HERE/Containerfile.yml" "$CTX/"
# What each image must be able to import, checked inside the builder stage. The
# first containerized demo run shipped two images whose pip section had died
# silently, and nothing noticed until a job failed 90 minutes in, so presence of
# the model code is now a build gate rather than something validation discovers.
case "$NAME" in
  esmc)        SMOKE="esm,torch,biotite" ;;
  glm2)        SMOKE="torch,transformers" ;;
  ligandmpnn)  SMOKE="torch,numpy,scipy" ;;
  progen)      SMOKE="torch,transformers,tokenizers" ;;
  tranception) SMOKE="torch,transformers,tokenizers,pandas" ;;
  esm-msa-1b)  SMOKE="esm,torch,pandas" ;;
  # torch is what parse_cart_ddg.py imports for its log_softmax, and the old
  # hand written muteme.yml did not list it.
  core)        SMOKE="pandas,numpy,torch,Bio,sklearn" ;;
  rosetta)     SMOKE="pandas,numpy" ;;
  *)           SMOKE="" ;;
esac

echo "[build_one] yml=$YML env_name=$(sed -n 's/^name: *//p' "$SRC" | head -1) image=muteme-$NAME:$TAG"
echo "[build_one] smoke imports: ${SMOKE:-<none>}"
podman --root "$GR/storage" --runroot "$GR/runroot" \
  --cgroup-manager=cgroupfs --events-backend=file build \
  -f "$CTX/Containerfile.yml" \
  --build-arg ENV_YML="$YML" \
  --build-arg SMOKE_IMPORT="$SMOKE" \
  -t "muteme-$NAME:$TAG" "$CTX"
echo "[build_one] done"

# Drop the dangling builder stage. This is a multi-stage build, so each run
# leaves a 6-9 GB intermediate image behind. Removing only the tagged image
# (which the callers do) is not enough, and the accumulation is what ran the
# node root filesystem out of space twice.
# `|| true` on each, individually. Both of these run after the image is already
# built, under `set -e`, so a transient non-zero from either one failed the whole
# script -- which is what reported a good tranception build as a failure and
# skipped its .sif conversion. Cleanup must not be able to fail a built image.
podman --root "$GR/storage" --runroot "$GR/runroot" \
  --cgroup-manager=cgroupfs --events-backend=file image prune -f >/dev/null 2>&1 || true

podman --root "$GR/storage" --runroot "$GR/runroot" \
  --cgroup-manager=cgroupfs --events-backend=file images "muteme-$NAME" || true
