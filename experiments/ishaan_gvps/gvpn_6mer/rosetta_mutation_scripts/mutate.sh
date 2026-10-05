#!/bin/bash
#SBATCH --job-name=rosetta_mutate
#SBATCH --time=2-00:00:00
## /SBATCH -p general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=6G

#SBATCH --output=/resnick/groups/shapirolab/idev/data/semper_mutate/MuteMe/experiments/ishaan_gvps/gvpj/intermediates/rosetta/raw_predictions/rosetta_mutate_%j.out
#SBATCH --error=/resnick/groups/shapirolab/idev/data/semper_mutate/MuteMe/experiments/ishaan_gvps/gvpj/intermediates/rosetta/raw_predictions/rosetta_mutate_%j.err
#SBATCH --mail-user=idev@caltech.edu


source activate rosetta_cml  # Load any required modules


temp_dir=$(mktemp -d)

cd ${temp_dir}

/resnick/groups/shapirolab/idev/data/semper_mutate/packages/rosetta.source.release-371/main/source/bin/mutate.default.linuxgccrelease 