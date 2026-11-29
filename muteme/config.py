
"""Configuration file for MuteMe paths and environment variables.
Please update the paths and environment variables below to match your setup."""

import os
import shutil

# Set to 1 to use containerized execution, 0 to use conda environments.
USE_CONTAINERS = 1

# Base conda environment path. Update it regardless of whether containers are used or not.
CONDA_BASE = "/resnick/groups/shapirolab/idev/installs/miniconda3"

####### IF USING CONDA ENVIRONMENTS AND USE_CONTAINERS = 0, UPDATE THESE VARIABLES TO BE
####### THE PATHS TO THE CONDA ENVIRONMENTS. If USE_CONTAINERS = 1, do not change the values.

MUTEME_ENV = "muteme_env"
ROSETTA_ENV = "rosetta_cml"

LIGAND_MPNN_ENV = "ligandmpnn_env"

PROTEIN_MPNN_DDG_ENV = "proteinmpnn_ddg"

PROGEN_ENV = "progen_env"

ESMC_ENV = "esmc_env"

ESMFOLD_ENV = "esmfold"

TRANCEPTION_ENV = "tranception_env"

GLM2_ENV =  "glm2_env"

# Environment setup template for activating conda environments
ENV_SETUP_TEMPLATE = (
    "source " + CONDA_BASE + "/etc/profile.d/conda.sh && conda activate {env}"
)


######### FOR BOTH EXECUTION STRATEGIES, UPDATE THE INFORMATION BELOW ###############
# Package directories that need to be installed for execution.
TRANCEPTION_DIR = "/resnick/groups/shapirolab/idev/data/semper_mutate/packages/Tranception" # update this to setup the Tranception directory

PROGEN_DIR_PATH = "/resnick/groups/shapirolab/idev/data/semper_mutate/packages/progen/progen2"

LIGAND_MPNN_BIN = "/resnick/groups/shapirolab/idev/data/semper_mutate/packages/LigandMPNN"

ROSETTA_BIN_PATH = "/central/groups/shapirolab/idev/data/semper_mutate/packages/rosetta.source.release-371/main/source/bin"


# Model Cache
MODEL_CACHE = "/resnick/groups/shapirolab/idev/MuteMe/model_cache" # update this to setup a cache
os.environ.setdefault("HF_HOME", MODEL_CACHE)

os.environ.setdefault("TORCH_HOME", MODEL_CACHE)

# Allocation/charge account.
SLURM_ACCOUNT = "CHANGEME"

# Job notification
SLURM_MAIL_USER = "CHANGEME@email.edu"

# Partitions. None omits the directive and relies on the cluster default.
SLURM_PARTITION_CPU = None
SLURM_PARTITION_GPU = "gpu"

# GPU resources you will request for GPU based jobs.
SLURM_GRES_GPU = "gpu:p100:1" 

# If there are any specific directives you need to pass to SLURM, add them here. For example:
#   ["--qos=normal", "--constraint=skylake", "--reservation=mine"]
SLURM_EXTRA_DIRECTIVES = []

##### CONTAINER SPECIFIC ITEMS ########
# Directory holding the .sif images. 
CONTAINER_DIR = os.environ.get(
    "MUTEME_CONTAINER_DIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(__file__))), "containers", "images"),
)

# apptainer/singularity executable. Resolved in this order:
#   1. MUTEME_APPTAINER_BIN, if set
#   2. whatever is on PATH -- `module load apptainer` first, if your site needs it
#   3. the Caltech HPC path, so this cluster works with no configuration
# Every generated job script bakes this value in, so set it here (or load the
# module before importing muteme) rather than exporting it in one shell.
APPTAINER_BIN = (
    os.environ.get("MUTEME_APPTAINER_BIN")
    or shutil.which("apptainer")
    or shutil.which("singularity")
    or "/central/software9/spack/opt/spack/linux-rhel9-x86_64/gcc-13.2.0/"
       "apptainer-1.3.3-i5n6b74r3cbzfwmoulpqrv6ohvn6j2ml/bin/apptainer"
)

# Identity bind mounts: the same absolute path inside and outside the image.
CONTAINER_BIND_PATHS = ["/resnick", "/central"]


# ProteinMPNN-ddG ships its own upstream container, so it is not built from a
# yml like the others.
PROTEINMPNN_DDG_SIF = "proteinmpnn_ddg_1.0.0_base.sif"
PROTEINMPNN_DDG_DIGEST = "sha256:a4b317b8964d5b778fe7354affa4e11ed8d174ec2edc9569093f109c0c03bc13"

CONTAINER_IMAGES = {
    ESMC_ENV:              ("muteme-esmc_1.0.sif",       False),
    GLM2_ENV:             ("muteme-glm2_1.0.sif",       True),
    LIGAND_MPNN_ENV:      ("muteme-ligandmpnn_1.0.sif", False),
    TRANCEPTION_ENV:      ("muteme-tranception_1.0.sif", False),
    PROGEN_ENV:           ("muteme-progen_1.0.sif",     False),
    ESMFOLD_ENV:          ("muteme-esm-msa-1b_1.0.sif", False),
    ROSETTA_ENV:          ("muteme-rosetta_1.0.sif",    False),
    
    MUTEME_ENV:           ("muteme-core_1.0.sif",       False),
    
    PROTEIN_MPNN_DDG_ENV: ("muteme-core_1.0.sif",       False),
}
