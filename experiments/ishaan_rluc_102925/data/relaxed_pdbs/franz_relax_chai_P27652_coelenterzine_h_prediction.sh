#!/bin/bash
#SBATCH --job-name=franz_relax_chai_P27652_coelenterzine_h_prediction
#SBATCH --time=2-00:00:00
## /SBATCH -p general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G

#SBATCH --output=/resnick/groups/shapirolab/idev/data/semper_mutate/MuteMe/experiments/ishaan_rluc_102925/data/relaxed_pdbs/franz_relax_chai_P27652_coelenterzine_h_prediction_%j.out
#SBATCH --error=/resnick/groups/shapirolab/idev/data/semper_mutate/MuteMe/experiments/ishaan_rluc_102925/data/relaxed_pdbs/franz_relax_chai_P27652_coelenterzine_h_prediction_%j.err
#SBATCH --mail-user=idev@caltech.edu


source activate rosetta_cml  # Load any required modules

cd /resnick/groups/shapirolab/idev/data/semper_mutate/MuteMe/experiments/ishaan_rluc_102925/data/relaxed_pdbs

# Run the Rosetta command
/central/groups/shapirolab/idev/data/semper_mutate/packages/rosetta.source.release-371/main/source/bin/rosetta_scripts.default.linuxgccrelease \
            -s /resnick/groups/shapirolab/idev/data/semper_mutate/MuteMe/experiments/ishaan_rluc_102925/data/pdb/chai_P27652_coelenterzine_h_prediction.pdb \
            -parser:protocol /resnick/groups/shapirolab/idev/data/semper_mutate/MuteMe/muteme/vars/rosetta_relax_Frenz2020.xml \
            -default_max_cycles 1000 \
            -missing_density_to_jump \
            -ignore_zero_occupancy false \
            -fa_max_dis 9 \
            > /resnick/groups/shapirolab/idev/data/semper_mutate/MuteMe/experiments/ishaan_rluc_102925/data/relaxed_pdbs/chai_P27652_coelenterzine_h_prediction_franz_relax_log.log
