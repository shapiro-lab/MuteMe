
"""Configuration file for MuteMe paths and environment variables.
Please update the paths and environment variables below to match your setup."""

import os

CONDA_BASE = "/resnick/groups/shapirolab/idev/installs/miniconda3"
MUTEME_ENV = "/resnick/groups/shapirolab/idev/installs/miniconda3/envs/muteme_env"

ROSETTA_ENV = "/resnick/groups/shapirolab/idev/installs/miniconda3/envs/rosetta_cml"

LIGAND_MPNN_ENV = "/resnick/groups/shapirolab/idev/installs/miniconda3/envs/ligandmpnn_env"

PROTEIN_MPNN_DDG_ENV = "/resnick/groups/shapirolab/idev/installs/miniconda3/envs/proteinmpnn_ddg"

PROGEN_ENV = "/resnick/groups/shapirolab/idev/installs/miniconda3/envs/progen_env"

EMC_ENV = "/resnick/groups/shapirolab/idev/installs/miniconda3/envs/esmc_env"

ESMFOLD_ENV = "/resnick/groups/shapirolab/idev/installs/miniconda3/envs/esmfold" 

TRANCEPTION_ENV = "/resnick/groups/shapirolab/idev/installs/miniconda3/envs/tranception_env"

GLM2_ENV =  "/resnick/groups/shapirolab/idev/installs/miniconda3/envs/glm2_env"



# Package directories
TRANCEPTION_DIR = "/resnick/groups/shapirolab/idev/data/semper_mutate/packages/Tranception" # update this to setup the Tranception directory

PROGEN_DIR_PATH = "/resnick/groups/shapirolab/idev/data/semper_mutate/packages/progen/progen2"

LIGAND_MPNN_BIN = "/resnick/groups/shapirolab/idev/data/semper_mutate/packages/LigandMPNN"

ROSETTA_BIN_PATH = "/central/groups/shapirolab/idev/data/semper_mutate/packages/rosetta.source.release-371/main/source/bin"


# Model Cache
MODEL_CACHE = "/resnick/groups/shapirolab/idev/MuteMe/model_cache" # update this to setup a cache
os.environ.setdefault("HF_HOME", MODEL_CACHE)
# ESM-MSA-1b is loaded by name, so it resolves through torch.hub rather than
# huggingface_hub. Without this it lands in ~/.cache/torch and the checkpoint
# a run used is whatever happened to be in the user's home.
os.environ.setdefault("TORCH_HOME", MODEL_CACHE)

# Environment setup template for activating conda environments
ENV_SETUP_TEMPLATE = (
    "source " + CONDA_BASE + "/etc/profile.d/conda.sh && conda activate {env}"
)

# Allocation/charge account.
SLURM_ACCOUNT = "shapirolab"

# Job notification. Leave as None in version control
SLURM_MAIL_USER = "idev@caltech.edu"

# Partitions. None omits the directive and relies on the cluster default.
SLURM_PARTITION_CPU = None
SLURM_PARTITION_GPU = "gpu"

# GPU resources you will request for GPU based jobs.
SLURM_GRES_GPU = "gpu:p100:1" 

# If there are any specific directives you need to pass to SLURM, add them here. For example:
#   ["--qos=normal", "--constraint=skylake", "--reservation=mine"]
SLURM_EXTRA_DIRECTIVES = []


# ---------------------------------------------------------------------------
# Containerized execution (opt-in).
#
# Off by default: with USE_CONTAINERS False every generated job script is
# byte-identical to what it was before containers existed, so the conda
# workflow is untouched. Turn it on for a run with:
#
#     export MUTEME_USE_CONTAINERS=1
#
# No notebook or call-site change is needed either way. The whole switch is
# implemented inside muteme.env_setup_line(); see containers/README.md.
# ---------------------------------------------------------------------------

USE_CONTAINERS = os.environ.get("MUTEME_USE_CONTAINERS", "").strip().lower() in ("1", "true", "yes", "on")

# Directory holding the .sif images. realpath, not abspath: this file may be
# reached through a symlinked muteme/ directory (as it was during validation),
# and abspath would leave the
# link in the path and put the repo root one level too deep.
CONTAINER_DIR = os.environ.get(
    "MUTEME_CONTAINER_DIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(__file__))), "containers", "images"),
)

# apptainer/singularity executable. The Caltech HPC provides apptainer as a
# module that is not on PATH in a non-login shell, so an absolute path is used.
# Set MUTEME_APPTAINER_BIN to override.
APPTAINER_BIN = os.environ.get(
    "MUTEME_APPTAINER_BIN",
    "/central/software9/spack/opt/spack/linux-rhel9-x86_64/gcc-13.2.0/"
    "apptainer-1.3.3-i5n6b74r3cbzfwmoulpqrv6ohvn6j2ml/bin/apptainer",
)

# Identity bind mounts: the same absolute path inside and outside the image.
# This is what lets every job-script path stay exactly as it is -- no path
# rewriting anywhere in muteme.py, and no notebook edits.
#   /resnick  repo, conda envs, model caches, Tranception/ProGen2/LigandMPNN
#   /central  ROSETTA_BIN_PATH
CONTAINER_BIND_PATHS = ["/resnick", "/central"]

# conda-env path -> (image filename, needs_gpu_passthrough)
# Keyed on the same constants the slurm_* methods already pass as conda_env,
# so no submitter signature changes.
# ProteinMPNN-ddG ships its own upstream container, so it is not built from a
# yml like the others. The tag 1.0.0_base is mutable, so the digest is the pin
# and is what containers/manifest.yaml cites.
PROTEINMPNN_DDG_SIF = "proteinmpnn_ddg_1.0.0_base.sif"
PROTEINMPNN_DDG_DIGEST = "sha256:a4b317b8964d5b778fe7354affa4e11ed8d174ec2edc9569093f109c0c03bc13"

CONTAINER_IMAGES = {
    EMC_ENV:              ("muteme-esmc_1.0.sif",       False),
    GLM2_ENV:             ("muteme-glm2_1.0.sif",       True),
    LIGAND_MPNN_ENV:      ("muteme-ligandmpnn_1.0.sif", False),
    TRANCEPTION_ENV:      ("muteme-tranception_1.0.sif", False),
    PROGEN_ENV:           ("muteme-progen_1.0.sif",     False),
    ESMFOLD_ENV:          ("muteme-esm-msa-1b_1.0.sif", False),
    ROSETTA_ENV:          ("muteme-rosetta_1.0.sif",    False),
    # slurm_post_process_calc_ddg runs parse_cart_ddg.py, which imports torch
    # (log_softmax) and so cannot share the rosetta image -- rosetta_cml.yml has
    # no torch. muteme.yml does, hence a core image rather than a conda fallback.
    MUTEME_ENV:           ("muteme-core_1.0.sif",       False),
    # This arm's real work runs inside the upstream ProteinMPNN-ddG container, so
    # the wrapper only needs some python for its interpreter diagnostic line. The
    # core image supplies that, which keeps the arm from needing a conda env at
    # all -- the proteinmpnn_ddg yml no longer solves.
    PROTEIN_MPNN_DDG_ENV: ("muteme-core_1.0.sif",       False),
}
