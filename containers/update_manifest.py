"""Refreshes the image digests in manifest.yaml from the .sif files on disk.

The manifest is the file the manuscript cites, so a stale digest in it is worse
than a missing one. Two of its entries described images that had been rebuilt,
including one whose recorded 1.70 GB sha256 belonged to a build that was missing
its entire pip section.

Rewrites only the `sif_size_gb` and `sif_sha256` lines inside each model's
block, leaving every other line byte for byte as it was, so the file stays
reviewable as a diff. A model with no .sif on disk is reported and left alone.

Usage
-----
    python update_manifest.py [--manifest manifest.yaml] [--images images] [--check]

`--check` reports what would change and exits non-zero if anything is stale,
without writing. Intended for a pre-submission check.
"""
import argparse
import hashlib
import os
import re
import sys

# manifest key -> image basename, for the images this repo builds. The
# ProteinMPNN-ddG entry is an upstream image recorded by its registry digest and
# is deliberately not here.
IMAGE_FOR_MODEL = {
    "glm2": "muteme-glm2_1.0.sif",
    "esmc": "muteme-esmc_1.0.sif",
    "esm_msa_1b": "muteme-esm-msa-1b_1.0.sif",
    "tranception": "muteme-tranception_1.0.sif",
    "progen2": "muteme-progen_1.0.sif",
    "ligandmpnn": "muteme-ligandmpnn_1.0.sif",
    "rosetta": "muteme-rosetta_1.0.sif",
    "muteme_core": "muteme-core_1.0.sif",
}

MODEL_HEADER = re.compile(r"^  ([A-Za-z_0-9]+):\s*$")


def sha256_of(path):
    """Returns the hex sha256 of a file, read in 8 MB blocks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="manifest.yaml")
    parser.add_argument("--images", default="images")
    parser.add_argument("--check", action="store_true",
                        help="report staleness and exit non-zero, do not write")
    args = parser.parse_args(argv)

    with open(args.manifest) as handle:
        lines = handle.read().splitlines(keepends=True)

    measured = {}
    for model, basename in IMAGE_FOR_MODEL.items():
        path = os.path.join(args.images, basename)
        if os.path.exists(path):
            # GiB, not GB: the recorded values came from du -h and the whole point
            # of this script is that a rerun of it reports no change when nothing
            # changed. A unit mismatch here would flag all eight every time.
            measured[model] = (os.path.getsize(path) / (1 << 30), sha256_of(path))
            print(f"[manifest] {basename}: {measured[model][0]:.2f} GiB "
                  f"{measured[model][1][:16]}...")
        else:
            print(f"[manifest] {basename}: NOT BUILT, leaving its entry alone")

    stale, out, model = [], [], None
    for line in lines:
        header = MODEL_HEADER.match(line)
        if header:
            model = header.group(1)

        if model in measured:
            size, digest = measured[model]
            size_match = re.match(r"^(\s*sif_size_gb:\s*)(\S+)\s*$", line)
            hash_match = re.match(r"^(\s*sif_sha256:\s*)(\S+)\s*$", line)
            if size_match:
                new = f"{size:.2f}"
                if size_match.group(2) != new:
                    stale.append(f"{model}.sif_size_gb {size_match.group(2)} -> {new}")
                out.append(f"{size_match.group(1)}{new}\n")
                continue
            if hash_match:
                if hash_match.group(2) != digest:
                    stale.append(f"{model}.sif_sha256 "
                                 f"{hash_match.group(2)[:16]}... -> {digest[:16]}...")
                out.append(f"{hash_match.group(1)}{digest}\n")
                continue
        out.append(line)

    if not stale:
        print("[manifest] every recorded digest already matches the .sif on disk")
        return 0

    print(f"[manifest] {len(stale)} stale field(s):")
    for item in stale:
        print(f"    {item}")

    if args.check:
        return 1

    with open(args.manifest, "w") as handle:
        handle.writelines(out)
    print(f"[manifest] {args.manifest} updated")
    return 0


if __name__ == "__main__":
    sys.exit(main())
