#!/bin/bash
#SBATCH --job-name=hmm_build_gvpw_colabfold_combined_cov_75_1024_lowercase_removed.hmm
#SBATCH --time=1:00:00
## /SBATCH -p general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G

#SBATCH --output=/resnick/groups/shapirolab/idev/data/semper_mutate/MuteMe/experiments/ishaan_gvps/data/hmm_scores/hmm_build_gvpw_colabfold_combined_cov_75_1024_lowercase_removed.hmm_%j.out
#SBATCH --error=/resnick/groups/shapirolab/idev/data/semper_mutate/MuteMe/experiments/ishaan_gvps/data/hmm_scores/hmm_build_gvpw_colabfold_combined_cov_75_1024_lowercase_removed.hmm_%j.err
#SBATCH --mail-user=idev@caltech.edu

source activate hmmer_env  # Load any required modules

hmmsearch --tblout /resnick/groups/shapirolab/idev/data/semper_mutate/MuteMe/experiments/ishaan_gvps/data/hmm_scores/gvpw_colabfold_combined_cov_75_1024_lowercase_removed_hmm_seed_score.tsv /resnick/groups/shapirolab/idev/data/semper_mutate/MuteMe/experiments/ishaan_gvps/data/built_hmms/gvpw_colabfold_combined_cov_75_1024_lowercase_removed.hmm /resnick/groups/shapirolab/idev/data/semper_mutate/MuteMe/experiments/ishaan_gvps/data/ana_seeds/tr_K7WYB3_K7WYB3_9NOST_GvpW.fasta 

    