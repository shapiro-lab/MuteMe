# containers/ — reproducible execution environments for MuteMe

One image per model. Each image is built from the matching `environments/*.yml`
already in this repository, so the image is not a new source of truth — the yml is.

**Nothing in `muteme/` is modified by anything in this directory.** The images are
entered at a single seam (`env_setup_line()` in `muteme/muteme.py`); see
`docs/phase_0.md` §8 for the exact repo changes that seam requires.

## Layout

```
containers/
├── Containerfile.yml        multi-stage build from a conda/mamba yml
├── split_env_yml.py         splits a yml's conda half from its pip half
├── build_one.sh             build one image with podman        (build host)
├── to_sif.sh                convert that image to .sif         (HPC runtime)
├── manifest.yaml            provenance: checkpoint + image sha256, versions
├── update_manifest.py       refresh those digests from the .sif files on disk
├── validate/
│   ├── check_images.sh          imports the model code from every .sif  ← run first
│   ├── check_pins.py            every yml `==` pin vs the installed version
│   ├── check_job_errors.py      scans a run's .err files for failed jobs
│   ├── run_demo_containerized.py  drives the notebook cell by cell
│   ├── run_demo_once.sh         archive → run → scan jobs → compare
│   ├── compare_runs.py          rerun vs committed, three standards
│   └── rebuild_all.sh           rebuild all eight images in one pass
├── demo/<target>/           the run directory — gitignored, created on demand
├── logs/                    written by a run; ships empty
└── images/                  the built .sif files — gitignored build products
```

Fourteen tracked files. Everything else under `containers/` is a build product
or a run artifact:

- `images/` holds the `.sif` files (~21 GB). They rebuild from
  `Containerfile.yml` + `environments/*.yml`, and each one's identity is pinned
  by the sha256 in `manifest.yaml`. **Cite those digests, not tags.**
- `demo/<target>/` is a byte-identical copy of `demo/<target>/` from the
  repository root, kept separate only so a validation run does not overwrite the
  committed demo outputs. `validate/run_demo_once.sh` creates it when absent, so
  a fresh clone needs no setup.
- `logs/` is where a run writes. Every image digest and checkpoint hash lives in
  `manifest.yaml`, which is the citable record, so build logs are not kept;
  `docs/phase_1.md` carries the narrative.

Superseded scaffolding from the build-up of this work (earlier build drivers,
one-shot orchestrators, archived run outputs, intermediate logs) was moved to
`toberm/` at the repository root, which is gitignored. Nothing in the list above
depends on it. `docs/phase_0.md` still refers to a couple of those paths as a
record of what was done at the time.

**Run `validate/check_images.sh` before any demo run.** `micromamba create -f
env.yml` does not propagate a pip failure into its own exit status, so a yml
whose pip section dies still produces an image that builds, tags and routes
correctly while containing no pip package at all. Two images shipped that way
and were not caught until a job failed 90 minutes into a demo run.
`Containerfile.yml` now installs the two halves separately (hence
`split_env_yml.py`) and imports each model package inside the builder stage, so
this should not recur — the standalone check is the belt to that braces.

`images/` is deliberately ignored by git: a full image set is ~40 GB. The images are
reproducible from `Containerfile.yml` + `environments/*.yml`, and each one's identity
is pinned by the sha256 recorded in `manifest.yaml`. Cite those digests, not tags.

## Build host notes (why the flags look unusual)

Rootless podman will not work here with defaults. Five things had to change, all
recorded in `docs/phase_0.md` §2:

1. **graphroot must be node-local.** `/resnick` is VAST/NFS and the overlay driver
   cannot run on it, so every podman call passes `--root/--runroot` under `/tmp`.
2. **`FROM` must be fully qualified** (`docker.io/mambaorg/...`) — short-name
   resolution cannot prompt without a TTY.
3. **`--cgroup-manager=cgroupfs --events-backend=file`** — crun otherwise calls
   systemd over sd-bus and fails with "Interactive authentication required".
4. **`micromamba create -p /opt/env`, not `-n`** — `-n` tries to overwrite the
   image's root prefix, which libmamba refuses.
5. **Multi-stage build.** On Python 3.13 `biotite==0.41.2` and `sentencepiece==0.2.0`
   have no wheel and compile from source, so the toolchain lives in the builder
   stage only and never ships in the runtime image.

No CUDA base layer is used. The torch pip wheels bundle their own `nvidia-*-cu12`
libraries, so GPU access is pure driver passthrough (`apptainer --nv`,
`docker --gpus all`). Only 2 of the 14 submitters request a GPU.

## Usage

```bash
# build (build host, podman)
./build_one.sh esmc_env.yml esmc 1.0

# convert for the cluster
./to_sif.sh muteme-esmc 1.0

# run — identity bind mounts keep every absolute path valid inside the container,
# which is why no job-script f-string in muteme.py needs rewriting
apptainer exec --bind /resnick --bind /central containers/images/muteme-esmc_1.0.sif \
    python muteme/esmc/esmc.py --model_name esmc_600m ...
```

Docker is equivalent: `docker run --rm -v /resnick:/resnick -v /central:/central`.

## Validation standard

An image is accepted when it re-runs a demo target and reproduces the committed CSV
to within float reduction-order noise. It is **not** expected to be bit-identical:
CPU thread count and BLAS reduction order both change the last few digits.

| model | target | max abs diff | verdict |
|---|---|---|---|
| esmc | demo/gvpn, 120 mutants, both strategies | 5.15e-05 | pass |

For reference, that tolerance is ~5e-6 relative on scores whose spread is several
nats, i.e. four orders of magnitude below any effect the paper reports.

## Known non-reproducible inputs — fix before any rerun comparison

These are properties of the pipeline, not of the containers, and a container cannot
paper over them:

- **LigandMPNN / ProteinMPNN use a random seed.** `score.py` never passes `--seed`
  and its default `0` is falsy, so the seed is drawn fresh each run. Pin it first.
- **Rosetta `cartesian_ddg` appends to `.ddg` files.** Re-running into a populated
  directory makes `parse_cart_ddg.py` silently average the old and new runs. Clean
  `raw_predictions/` first.
- **ESM-C's checkpoint cannot be pinned in code.** `ESMC.from_pretrained` exposes no
  `revision=`, so the revision in `manifest.yaml` is enforced by binding a populated
  cache, not by the call.
