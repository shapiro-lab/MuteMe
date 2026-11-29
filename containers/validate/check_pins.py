"""Checks that each image holds exactly the pip versions its yml pins.

The manifest's central claim is that an image is reproducible from
`Containerfile.yml` plus `environments/<yml>`. That claim is only as good as the
agreement between the yml and the image actually in use, and five of the eight
images were built before the pip handling was fixed. This compares the two
directly instead of trusting the build log.

Reports, per image: pins satisfied, pins at a DIFFERENT version, and pins
MISSING entirely. A missing pin is the signature of the swallowed pip failure
that shipped two empty images.

Usage
-----
    python validate/check_pins.py [--images images] [--quiet]
"""
import argparse
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from split_env_yml import split

APPTAINER = os.environ.get(
    "MUTEME_APPTAINER_BIN",
    "/central/software9/spack/opt/spack/linux-rhel9-x86_64/gcc-13.2.0/"
    "apptainer-1.3.3-i5n6b74r3cbzfwmoulpqrv6ohvn6j2ml/bin/apptainer")

# yml -> image basename
PAIRS = [
    ("glm2_env.yml", "muteme-glm2_1.0.sif"),
    ("esmc_env.yml", "muteme-esmc_1.0.sif"),
    ("ligandmpnn_env.yml", "muteme-ligandmpnn_1.0.sif"),
    ("progen_env.yml", "muteme-progen_1.0.sif"),
    ("tranception_env.yml", "muteme-tranception_1.0.sif"),
    ("esmfold.yml", "muteme-esm-msa-1b_1.0.sif"),
    ("rosetta_cml.yml", "muteme-rosetta_1.0.sif"),
    ("muteme.yml", "muteme-core_1.0.sif"),
]

PIN = re.compile(r"^([A-Za-z0-9._-]+)\s*==\s*([^\s;]+)$")

PROBE = r"""
import json, sys
try:
    from importlib.metadata import version, PackageNotFoundError
except ImportError:
    from importlib_metadata import version, PackageNotFoundError
out = {}
for name in json.load(sys.stdin):
    try:
        out[name] = version(name)
    except PackageNotFoundError:
        out[name] = None
    except Exception as err:
        out[name] = f"ERR:{type(err).__name__}"
print(json.dumps(out))
"""


def pins_of(yml_path):
    """Returns {distribution name: pinned version} for a yml's pip section.

    Flag lines and non `==` requirements (git URLs, for instance) are skipped:
    a git pin's installed version does not have to equal anything in the file.
    """
    with open(yml_path) as handle:
        _conda, reqs = split(handle.read().splitlines(keepends=True))
    pins = {}
    for req in reqs:
        match = PIN.match(req.strip())
        if match:
            pins[match.group(1)] = match.group(2)
    return pins


def probe(sif, names):
    """Returns {name: installed version or None} as reported inside the image."""
    import json
    result = subprocess.run(
        [APPTAINER, "exec", sif, "python", "-c", PROBE],
        input=json.dumps(names), capture_output=True, text=True)
    for line in reversed(result.stdout.strip().splitlines()):
        try:
            return json.loads(line)
        except ValueError:
            continue
    raise RuntimeError(f"probe failed for {sif}: {result.stderr.strip()[-300:]}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", default="images")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env_dir = os.path.join(os.path.dirname(here), "environments")

    bad = 0
    for yml, basename in PAIRS:
        sif = os.path.join(args.images, basename)
        if not os.path.exists(sif):
            print(f"{basename}: NOT BUILT")
            bad += 1
            continue

        pins = pins_of(os.path.join(env_dir, yml))
        if not pins:
            print(f"{basename}: no == pins in {yml}")
            continue

        found = probe(sif, sorted(pins))
        missing = [n for n, v in found.items() if v is None]
        differing = [(n, pins[n], found[n]) for n in pins
                     if found.get(n) and found[n] != pins[n]
                     and not str(found[n]).startswith("ERR:")]

        status = "OK" if not missing and not differing else "MISMATCH"
        print(f"{basename}: {status} -- {len(pins) - len(missing)}/{len(pins)} "
              f"pins present, {len(differing)} at another version")
        if missing:
            bad += 1
            print(f"    MISSING ({len(missing)}): {', '.join(sorted(missing)[:12])}"
                  + (" ..." if len(missing) > 12 else ""))
        if differing and not args.quiet:
            for name, want, got in sorted(differing)[:12]:
                print(f"    differs: {name} pinned {want}, installed {got}")
            if len(differing) > 12:
                print(f"    ... and {len(differing) - 12} more")

    print()
    print("no image is missing a pinned package" if bad == 0
          else f"{bad} image(s) have missing pins")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
