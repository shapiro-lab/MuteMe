#!/bin/bash
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=26
#SBATCH --nodes=1
#SBATCH --mem=100G
#SBATCH -J esm1b_trial
#SBATCH --mail-user=jkwon@caltech.edu
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH -o /resnick/groups/shapirolab/jkwon/MuteMe/temp_dev/outputs/esm1b_trial/esm1b_trial.out
#SBATCH -e /resnick/groups/shapirolab/jkwon/MuteMe/temp_dev/outputs/esm1b_trial/esm1b_trial.err

echo "+++ STARTING job $SLURM_JOB_ID at $(date) on $(hostname) +++"
set -x

# Initialize conda
source /resnick/groups/shapirolab/jkwon/installs/miniconda3/etc/profile.d/conda.sh
conda activate esmfold_new

BASE_DIR=/resnick/groups/shapirolab/jkwon/MuteMe/temp_dev/outputs/esm1b_trial
INPUT_FASTA=/resnick/groups/shapirolab/jkwon/MuteMe/tests/data/P27652_renilla_luc_aa.fa
DMS_INPUT=/resnick/groups/shapirolab/jkwon/MuteMe/temp_dev/outputs/esm1b_trial/esm_1b_rluc_dms_input.csv
OUT_DIR=/resnick/groups/shapirolab/jkwon/MuteMe/temp_dev/outputs/esm1b_trial
SCRIPT_PATH=/resnick/groups/shapirolab/jkwon/MuteMe/muteme/esm1b/esm1b.py
MODEL_NAME=esm_msa1b_t12_100M_UR50S
FILES_LIST="/resnick/groups/shapirolab/jkwon/MuteMe/temp_dev/inputs/esm1b_inputs/colabfold_uniref_diverse_1024.a3m,/resnick/groups/shapirolab/jkwon/MuteMe/temp_dev/inputs/esm1b_inputs/dMSA_diverse_1024.a3m"
MASK_OPT=full
EMAIL=jkwon@caltech.edu
CONDA_BASE=/resnick/groups/shapirolab/jkwon/installs/miniconda3/etc/profile.d/conda.sh
CONDA_ENV=esmfold_new

# If you do not intend to use a GPU, disable CUDA:
export CUDA_VISIBLE_DEVICES=""

python /resnick/groups/shapirolab/jkwon/MuteMe/muteme/esm1b/esm1b.py     --base-dir $BASE_DIR     --input-fasta-path $INPUT_FASTA     --dms-input-path $DMS_INPUT     --out-dir $OUT_DIR     --script-path $SCRIPT_PATH     --model-name $MODEL_NAME     --file-paths-list "$FILES_LIST"     --mask-opt $MASK_OPT     --email $EMAIL     --conda-base $CONDA_BASE     --conda-env $CONDA_ENV
