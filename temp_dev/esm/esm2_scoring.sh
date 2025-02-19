#!/bin/bash

#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=26
#SBATCH --nodes=1
#SBATCH --mem=100G
#SBATCH -J "ESM2_scoring"
#SBATCH --mail-user=idev@caltech.edu

#SBATCH --mail-type=BEGIN
#SBATCH --mail-type=END
#SBATCH --mail-type=FAIL


## /SBATCH -p general # partition (queue)
## /SBATCH -o slurm.%N.%j.out # STDOUT
## /SBATCH -e slurm.%N.%j.err # STDERR

source activate esmfold

MODEL="esm2_t36_3B_UR50D" # esm1v_t33_650M_UR90S_1  esm1v_t33_650M_UR90S_2 esm1v_t33_650M_UR90S_3 esm1v_t33_650M_UR90S_4 esm1v_t33_650M_UR90S_5 esm2_t36_3B_UR50D esm2_t48_15B_UR50D"
SEQ="MEYPYDVPDYAGSAVSVTPIRDTKWLTLEVCREFQRGTCSRPDTECKFAHPSKSCQVENGRVIACFDSLKGRCSRENCKYLHPPPHLKTQLEINGRNNLIQQKNMAMLAQQMQLANAMMPGAPLQPVPMFSVAPSLATNASAAAFNPYLGPVSPSLVPAEILPTAPMLVTGNPGVPVPAAAAAAAQKLMRTDRLEVCREYQRGNCNRGENDCRFAHPADSTMIDTNDNTVTVCMDYIKGRCSREKCKYFHPPAHLQAKIKAAQYQVNQAAAAPKKKRKVE"
DMS_IN="/central/groups/shapirolab/idev/data/semper_mutate/tests/data/mbnl1_mut_esm_score.csv"
MUT_COL="mutant"
DMS_OUT="/central/groups/shapirolab/idev/data/semper_mutate/tests/data/mbnl1_mut_esm_score_masked_marginals.csv"
OFFSET=1
STRATEGY="masked-marginals"

python /central/groups/shapirolab/idev/data/semper_mutate/packages/esm/examples/variant-prediction/predict_cpu.py \
    --model-location $MODEL \
    --sequence  $SEQ\
    --dms-input $DMS_IN \
    --mutation-col mutant \
    --dms-output $DMS_OUT \
    --offset-idx $OFFSET \
    --scoring-strategy $STRATEGY

