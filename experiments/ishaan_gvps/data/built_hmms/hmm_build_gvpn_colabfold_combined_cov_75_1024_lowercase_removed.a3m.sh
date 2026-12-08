#!/bin/bash
#SBATCH --job-name=hmm_build_gvpn_colabfold_combined_cov_75_1024_lowercase_removed.a3m
#SBATCH --time=1:00:00
## /SBATCH -p general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G

#SBATCH --output=/resnick/groups/shapirolab/idev/data/semper_mutate/MuteMe/experiments/ishaan_gvps/data/built_hmms/hmm_build_gvpn_colabfold_combined_cov_75_1024_lowercase_removed.a3m_%j.out
#SBATCH --error=/resnick/groups/shapirolab/idev/data/semper_mutate/MuteMe/experiments/ishaan_gvps/data/built_hmms/hmm_build_gvpn_colabfold_combined_cov_75_1024_lowercase_removed.a3m_%j.err
#SBATCH --mail-user=idev@caltech.edu

source activate hmmer_env  # Load any required modules

hmmbuild /resnick/groups/shapirolab/idev/data/semper_mutate/MuteMe/experiments/ishaan_gvps/data/built_hmms/gvpn_colabfold_combined_cov_75_1024_lowercase_removed.hmm /resnick/groups/shapirolab/idev/data/semper_mutate/MuteMe/experiments/ishaan_gvps/data/cleaned_msas/gvpn_colabfold_combined_cov_75_1024_lowercase_removed.a3m

    