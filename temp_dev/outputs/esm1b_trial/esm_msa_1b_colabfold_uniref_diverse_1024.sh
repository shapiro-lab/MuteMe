#!/bin/bash
#SBATCH --time=2:00:00
#SBATCH --cpus-per-task=20
#SBATCH --nodes=1
#SBATCH --mem=100G
##SBATCH --gres=gpu:p100:1
##SBATCH --partition=gpu
#SBATCH -J "esm_msa_1b"
#SBATCH --mail-user=jkwon@caltech.edu
#SBATCH --account=shapirolab

#SBATCH --output=/resnick/groups/shapirolab/jkwon/MuteMe/temp_dev/outputs/esm1b_trial/esm_msa_1b_colabfold_uniref_diverse_1024_%j.out
#SBATCH --error=/resnick/groups/shapirolab/jkwon/MuteMe/temp_dev/outputs/esm1b_trial/esm_msa_1b_colabfold_uniref_diverse_1024_%j.err

source /resnick/groups/shapirolab/jkwon/installs/miniconda3/etc/profile.d/conda.sh
conda activate esmfold_new

python /resnick/groups/shapirolab/jkwon/installs/esm_2/examples/variant-prediction/predict_cpu_full_mask.py     --model-location esm_msa1b_t12_100M_UR50S     --sequence  MTSKVYDPEQRKRMITGPQWWARCKQMNVLDSFINYYDSEKHAENAVIFLHGNAASSYLWRHVVPHIEPVARCIIPDLIGMGKSGKSGNGSYRLLDHYKYLTAWFELLNLPKKIIFVGHDWGACLAFHYSYEHQDKIKAIVHAESVVDVIESWDEWPDIEEDIALIKSEEGEKMVLENNFFVETMLPSKIMRKLEPEEFAAYLEPFKEKGEVRRPTLSWPREIPLVKGGKPDVVQIVRNYNAYLRASDDLPKMFIESDPGFFSNAIVEGAKKFPNTEFVKVKGLHFSQEDAPDEMGKYIKSFVERVLKNEQ     --dms-input /resnick/groups/shapirolab/jkwon/MuteMe/temp_dev/outputs/esm1b_trial/esm_1b_rluc_dms_input.csv     --mutation-col mutant     --dms-output /resnick/groups/shapirolab/jkwon/MuteMe/temp_dev/outputs/esm1b_trial/colabfold_uniref_diverse_1024_full_mask.csv     --offset-idx 1     --scoring-strategy masked-marginals     --msa-path /resnick/groups/shapirolab/jkwon/MuteMe/temp_dev/inputs/esm1b_inputs/colabfold_uniref_diverse_1024.a3m     --msa-samples 1024
    