#!/bin/bash
#SBATCH --job-name=protein_mpnn_ddg_protein_mpnn_ddg
#SBATCH --time=2-00:00:00
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=50G
#SBATCH --gres=gpu:p100:1

#SBATCH --output=/resnick/groups/shapirolab/idev/data/semper_mutate/notebooks/20250127_proteinmpnn_ddg_test/chai_P27652_nosubstrate_prediction/protein_mpnn_ddg_protein_mpnn_ddg_%j.out
#SBATCH --error=/resnick/groups/shapirolab/idev/data/semper_mutate/notebooks/20250127_proteinmpnn_ddg_test/chai_P27652_nosubstrate_prediction/protein_mpnn_ddg_protein_mpnn_ddg_%j.err
#SBATCH --mail-user=idev@caltech.edu


source activate proteinmpnn_ddg 

if [ ! -f /resnick/groups/shapirolab/idev/data/semper_mutate/notebooks/20250127_proteinmpnn_ddg_test/chai_P27652_nosubstrate_predictionproteinmpnn_ddg_1.0.0_base.sif ]; then
    singularity pull /resnick/groups/shapirolab/idev/data/semper_mutate/notebooks/20250127_proteinmpnn_ddg_test/chai_P27652_nosubstrate_predictionproteinmpnn_ddg_1.0.0_base.sif docker://ghcr.io/peptoneltd/proteinmpnn_ddg:1.0.0_base
fi

export MPLBACKEND=Agg  # Set Matplotlib to use a non-interactive backend

# singularity exec --nv /resnick/groups/shapirolab/idev/data/semper_mutate/notebooks/20250127_proteinmpnn_ddg_test/chai_P27652_nosubstrate_predictionproteinmpnn_ddg_1.0.0_base.sif # /opt/conda/bin/python3 -c "import jax; print(jax.devices())"


# Run the command
singularity exec --nv --bind /resnick/groups/shapirolab/idev/data/semper_mutate/notebooks/20250127_proteinmpnn_ddg_test/chai_P27652_nosubstrate_prediction:/workspace/input /resnick/groups/shapirolab/idev/data/semper_mutate/notebooks/20250127_proteinmpnn_ddg_test/chai_P27652_nosubstrate_predictionproteinmpnn_ddg_1.0.0_base.sif /opt/conda/bin/python3 /app/proteinmpnn_ddg/predict.py \
    --pdb_path /workspace/input/chai_P27652_nosubstrate_prediction_0001.pdb \
    --chains A \
    --outpath /workspace/input/prediction.csv \
    --seed 42 \
    --model_name v_48_020

