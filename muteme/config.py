
"""Configuration file for MuteMe paths and environment variables.
Please update the paths and environment variables below to match your setup."""

import os

CONDA_BASE = "/resnick/groups/shapirolab/idev/installs/miniconda3"

MUTEME_ENV = "/resnick/groups/shapirolab/idev/installs/miniconda3/envs/muteme_env"


ROSETTA_BIN_PATH = "/central/groups/shapirolab/idev/data/semper_mutate/packages/rosetta.source.release-371/main/source/bin"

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

# Model Cache
MODEL_CACHE = "/resnick/groups/shapirolab/idev/MuteMe/model_cache" # update this to setup a cache
os.environ.setdefault("HF_HOME", MODEL_CACHE)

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
