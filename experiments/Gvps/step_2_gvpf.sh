#!/bin/bash
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=10
#SBATCH --nodes=1
#SBATCH --mem=16G
#SBATCH --gres=gpu:p100:1
#SBATCH --partition=gpu
#SBATCH -J step_2_gvpf
#SBATCH --mail-user=jkwon@caltech.edu
#SBATCH --account=shapirolab
#SBATCH --mail-type=BEGIN
#SBATCH --mail-type=END
#SBATCH --mail-type=FAIL

source "/resnick/groups/shapirolab/jkwon/installs/DeepMSA2/anaconda3/bin/activate" alphafold2nondocker

python /resnick/groups/shapirolab/jkwon/installs/DeepMSA2/DeepMSA2_IMG.py -i=/resnick/groups/shapirolab/jkwon/MuteMe/experiments/Gvps/step_1_gvpf/seq.fasta -o=/resnick/groups/shapirolab/jkwon/MuteMe/experiments/Gvps/step_2_gvpf -run_type=sbatch
