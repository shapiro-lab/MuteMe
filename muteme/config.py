
"""Configuration file for MuteMe paths and environment variables.
Please update the paths and environment variables below to match your setup."""

import os

MUTEME_ENV = "path/to/dir/installs/miniconda3/envs/muteme_env"

MODEL_CACHE = "/example/path/to/model_cache" # update this to setup a cache
os.environ.setdefault("HF_HOME", MODEL_CACHE)

TRANCEPTION_DIR = "/example/path/to/tranception" # update this to setup the Tranception directory

ROSETTA_BIN_PATH = "path/to/dir/rosetta.source.release-371/main/source/bin"

LIGAND_MPNN_ENV = "path/to/dir/installs/miniconda3/envs/ligandmpnn_env"
LIGAND_MPNN_BIN = "path/to/dir/LigandMPNN"

PROTEIN_MPNN_DDG_ENV = "path/to/dir/installs/miniconda3/envs/proteinmpnn_ddg"

PROGEN_DIR_PATH = "path/to/dir/progen/progen2"

PROGEN_ENV = "path/to/dir/installs/miniconda3/envs/progen_env"

EMC_ENV = "path/to/dir/installs/miniconda3/envs/esmc_env"

ESMFOLD_ENV = "path/to/dir/installs/miniconda3/envs/esmfold" 

TRANCEPTION_ENV = "path/to/dir/Tranception"

GLM2_ENV =  "path/to/dir/installs/miniconda3/envs/glm2_env"

