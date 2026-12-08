#!/bin/bash

#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=20
#SBATCH --nodes=1
#SBATCH --mem=100G
#SBATCH --gres=gpu:p100:1
#SBATCH --partition=gpu
#SBATCH -J "DEEP_MSA_Step 1"
#SBATCH --mail-user=idev@caltech.edu
#SBATCH --account=shapirolab

#SBATCH --mail-type=BEGIN
#SBATCH --mail-type=END
#SBATCH --mail-type=FAIL


## /SBATCH -p general # partition (queue)
## /SBATCH -o slurm.%N.%j.out # STDOUT
## /SBATCH -e slurm.%N.%j.err # STDERR

# cd /central/groups/shapirolab/idev/data/semper_mutate/packages/DeepMSA2

# use_anaconda3

# source anaconda3/bin/activate alphafold2nondocker

python DeepMSA2_noIMG.py -i=/central/groups/shapirolab/idev/data/semper_mutate/tests/data/renilla_luc.fa -o=/central/groups/shapirolab/idev/data/semper_mutate/packages/DeepMSA2/rluc_test_100G -run_type=sbatch