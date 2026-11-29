#!/bin/bash
# Convert a locally built podman image to a .sif for the Caltech HPC.
#   usage: ./to_sif.sh muteme-esmc 1.0
set -euo pipefail
NAME="$1"; TAG="${2:-1.0}"
HERE="$(cd "$(dirname "$0")" && pwd)"
# Prefer whatever is on PATH; MUTEME_APPTAINER_BIN overrides. The Caltech path
# is the last resort so this cluster keeps working with no configuration.
APPTAINER="${MUTEME_APPTAINER_BIN:-$(command -v apptainer 2>/dev/null || command -v singularity 2>/dev/null || echo /central/software9/spack/opt/spack/linux-rhel9-x86_64/gcc-13.2.0/apptainer-1.3.3-i5n6b74r3cbzfwmoulpqrv6ohvn6j2ml/bin/apptainer)}"
export CONTAINERS_STORAGE_CONF=/dev/null
GR="${MUTEME_PODMAN_STORE:-/tmp/${USER:-$(id -un)}-podman-store}"

# /dev/shm is typically half of RAM, which a multi-GB image can exhaust, so
# both are overridable.
export APPTAINER_TMPDIR="${APPTAINER_TMPDIR:-/dev/shm/${USER:-$(id -un)}-apptainer/tmp}"
export APPTAINER_CACHEDIR="${APPTAINER_CACHEDIR:-/dev/shm/${USER:-$(id -un)}-apptainer/cache}"
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR" "$HERE/images" "$HERE/tmp"
ARCHIVE="$HERE/tmp/${NAME}_${TAG}.oci"
SIF="$HERE/images/${NAME}_${TAG}.sif"

PARTIAL="$SIF.partial"
rm -rf "$ARCHIVE" "$PARTIAL"
echo "[to_sif] exporting $NAME:$TAG -> oci-archive"
podman --root "$GR/storage" --runroot "$GR/runroot" \
  --cgroup-manager=cgroupfs --events-backend=file \
  save --format oci-archive -o "$ARCHIVE" "localhost/$NAME:$TAG"
echo "[to_sif] building sif"
"$APPTAINER" build "$PARTIAL" "oci-archive:$ARCHIVE"
rm -f "$ARCHIVE"
mv -f "$PARTIAL" "$SIF"
echo "[to_sif] $SIF"
ls -la "$SIF"
sha256sum "$SIF"
