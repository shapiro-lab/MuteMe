# Running a demo
The following shell scripts for constructing images to run models were constructed with
Claude Code and reviewed by the authors.

## 0. Constructing images

The images package the **Python environments**. They do not contain the model
code or the weights, which are third-party and must be obtained separately:

`containers/manifest.yaml` records the checkpoint hashes each run used.

**A Slurm cluster is required.** The pipeline submits work with `sbatch`

## 1. Clone and install base environment (if you have not already done so)

```bash
git clone https://github.com/shapiro-lab/MuteMe.git
cd MuteMe
git checkout feature-muteme-submission
conda env create -f environments/muteme.yml # needed to establish a kernel for the jupyter notebook demo
```

Remember to install the required package directories
for Tranception, Progen2, LigandMPNN, and Rosetta and provide the paths in the **config.py** file.

## 2. Build the eight images

On a machine with `podman` (build host). Each image is built from the matching
`environments/*.yml`, which is the source of truth — the image is not.

```bash
cd containers
mkdir -p logs
./validate/rebuild_all.sh          
```

or one at a time:

```bash
./build_one.sh glm2_env.yml        glm2        1.0
./build_one.sh esmc_env.yml        esmc        1.0
./build_one.sh ligandmpnn_env.yml  ligandmpnn  1.0
./build_one.sh progen_env.yml      progen      1.0
./build_one.sh rosetta_cml.yml     rosetta     1.0
./build_one.sh tranception_env.yml tranception 1.0
./build_one.sh esmfold.yml         esm-msa-1b  1.0
./build_one.sh muteme.yml          core        1.0
```

Note two of the names do not match their yml: `esmfold.yml` builds the
**esm-msa-1b** image, and `muteme.yml` builds the **core** image, which is what
runs `parse_cart_ddg.py` and the ProteinMPNN-ddG wrapper.

Convert each to a `.sif` for the cluster and put them in `containers/images/`:

```bash
./to_sif.sh muteme-glm2 1.0        # ... repeat per image
```

A ninth image is pulled, not built — the upstream ProteinMPNN-ddG container:

```bash
apptainer pull containers/images/proteinmpnn_ddg_1.0.0_base.sif \
    docker://ghcr.io/peptoneltd/proteinmpnn_ddg:1.0.0_base
```

### Verify the build before running anything

```bash
./validate/check_images.sh         # check the model package imports inside every image
./validate/check_pins.py           # only checks the pip pins
```

## 3. Point the pipeline at your paths

`muteme/config.py` carries absolute paths from the machine these runs were
produced on. Edit these to match your site (if you haven't already):

```python
LIGAND_MPNN_BIN   = ".../packages/LigandMPNN"
PROGEN_DIR_PATH   = ".../packages/progen/progen2"
TRANCEPTION_DIR   = ".../packages/Tranception"
ROSETTA_BIN_PATH  = ".../rosetta.source.release-371/main/source/bin"
MODEL_CACHE       = ".../MuteMe/model_cache"
CONTAINER_BIND_PATHS = ["/resnick", "/central"]   
APPTAINER_BIN     = "/path/to/apptainer"        
```

## 4. Turn containers on

Containers are on by default. The switch is a literal in `muteme/config.py`:

```python
USE_CONTAINERS = 1    # 0 runs the conda environments instead
```

It is read when the module is imported, so edit it before importing muteme --
in a running notebook, restart the kernel. A missing image falls back to conda
with a warning rather than failing the job.


## 5. Run a demo target

Run the demo notebook at demo/gvpn/demo_gvpn.ipynb

Cells submit Slurm jobs and must be run **in order**. Complete each step and **wait** for all jobs
to complete before moving onto the next step in the notebook.

## 6. Outputs

```
demo/<protein>/intermediates/   raw model output and Slurm logs
demo/<protein>/outputs/<model>/ consolidated output scores for each model
demo/<protein>/analysis/        mutant predictions and normalized scores.
```

## 7. Known sources of run-to-run difference

- **Rosetta `cartesian_ddg` is stochastic.** No `-run:constant_seed`, so repeat
  runs differ
- **MPNN scores are strongly structure-sensitive.**
