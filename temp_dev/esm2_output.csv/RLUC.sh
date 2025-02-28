#!/bin/bash
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=26
#SBATCH --nodes=1
#SBATCH --mem=100G
#SBATCH -J RLUC
#SBATCH --mail-user=jkwon@caltech.edu
#SBATCH --mail-type=BEGIN
#SBATCH --mail-type=END
#SBATCH --mail-type=FAIL

# /SBATCH -p general # partition (queue)
# /SBATCH -o /resnick/groups/shapirolab/jkwon/MuteMe/temp_dev/esm2_output.csv/RLUC.out # STDOUT
# /SBATCH -e /resnick/groups/shapirolab/jkwon/MuteMe/temp_dev/esm2_output.csv/RLUC.err # STDERR

set -x

source /resnick/groups/shapirolab/jkwon/installs/miniconda3/etc/profile.d/conda.sh
conda activate /resnick/groups/shapirolab/jkwon/installs/miniconda3/envs/esmfold_3

MODEL="esm2_t36_3B_UR50D" 
SEQ=MTSKVYDPEQRKRMITGPQWWARCKQMNVLDSFINYYDSEKHAENAVIFLHGNAASSYLWRHVVPHIEPVARCIIPDLIGMGKSGKSGNGSYRLLDHYKYLTAWFELLNLPKKIIFVGHDWGACLAFHYSYEHQDKIKAIVHAESVVDVIESWDEWPDIEEDIALIKSEEGEKMVLENNFFVETMLPSKIMRKLEPEEFAAYLEPFKEKGEVRRPTLSWPREIPLVKGGKPDVVQIVRNYNAYLRASDDLPKMFIESDPGFFSNAIVEGAKKFPNTEFVKVKGLHFSQEDAPDEMGKYIKSFVERVLKNEQ
DMS_IN=/resnick/groups/shapirolab/jkwon/MuteMe/temp_dev/rluc_dms_input.csv
MUT_COL="mutant"
DMS_OUT=/resnick/groups/shapirolab/jkwon/MuteMe/temp_dev/esm2_output.csv
OFFSET=1
STRATEGY="masked-marginals"

export CUDA_VISIBLE_DEVICES=""
python /resnick/groups/shapirolab/jkwon/installs/esm/examples/variant-prediction/predict_cpu.py     --model-location $MODEL     --sequence $SEQ     --dms-input $DMS_IN     --mutation-col $MUT_COL     --dms-output $DMS_OUT     --offset-idx $OFFSET     --scoring-strategy $STRATEGY     --nogpu
