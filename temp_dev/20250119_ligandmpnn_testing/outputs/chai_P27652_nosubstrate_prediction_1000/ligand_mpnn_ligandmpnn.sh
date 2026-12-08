#!/bin/bash
#SBATCH --job-name=ligand_mpnn_ligandmpnn
#SBATCH --time=2-00:00:00
## /SBATCH -p general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G

#SBATCH --output=/resnick/groups/shapirolab/idev/data/semper_mutate/notebooks/20250119_ligandmpnn_testing/outputs/chai_P27652_nosubstrate_prediction_1000/ligand_mpnn_ligandmpnn_%j.out
#SBATCH --error=/resnick/groups/shapirolab/idev/data/semper_mutate/notebooks/20250119_ligandmpnn_testing/outputs/chai_P27652_nosubstrate_prediction_1000/ligand_mpnn_ligandmpnn_%j.err
#SBATCH --mail-user=idev@caltech.edu


source activate ligandmpnn_env  # Load any required modules

#temp_dir=$(mktemp -d)

#cd ${temp_dir}
cd /resnick/groups/shapirolab/idev/data/semper_mutate/notebooks/20250119_ligandmpnn_testing/outputs/chai_P27652_nosubstrate_prediction_1000

# Run the LigandMPNN command
python /central/groups/shapirolab/idev/data/semper_mutate/packages/LigandMPNN/score.py         --model_type ligand_mpnn         --checkpoint_ligand_mpnn /central/groups/shapirolab/idev/data/semper_mutate/packages/LigandMPNN/model_params/ligandmpnn_v_32_020_25.pt         --single_aa_score 1        --pdb_path /resnick/groups/shapirolab/idev/data/semper_mutate/notebooks/20250119_ligandmpnn_testing/inputs/chai_P27652_nosubstrate_prediction_0001.pdb         --out_folder /resnick/groups/shapirolab/idev/data/semper_mutate/notebooks/20250119_ligandmpnn_testing/outputs/chai_P27652_nosubstrate_prediction_1000         --use_sequence 1        --batch_size 1         --number_of_batches 10

# for file in ${temp_dir}/*; do
#     base_name=$(basename "$file")  # Extract the file name
#     mv "$file" "/resnick/groups/shapirolab/idev/data/semper_mutate/notebooks/20250119_ligandmpnn_testing/outputs/chai_P27652_nosubstrate_prediction_1000/${base_name}"  # Move and rename
# done

# if [ -d "${temp_dir}" ]; then
#     rm -rf "${temp_dir}"
# fi
    