#!/bin/bash
#SBATCH --job-name=franz_cartddg_Rluc_DSM_cart_ddg
#SBATCH --time=2-00:00:00
## /SBATCH -p general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=6G

#SBATCH --output=/central/groups/shapirolab/idev/data/semper_mutate/notebooks/20241204_Rosetta_Testing/data_cartddg/outputs/rluc_200_ea_ddg_predictions_dir/franz_cartddg_Rluc_DSM_cart_ddg_%j.out
#SBATCH --error=/central/groups/shapirolab/idev/data/semper_mutate/notebooks/20241204_Rosetta_Testing/data_cartddg/outputs/rluc_200_ea_ddg_predictions_dir/franz_cartddg_Rluc_DSM_cart_ddg_%j.err
#SBATCH --mail-user=idev@caltech.edu


source activate rosetta_cml  # Load any required modules

temp_dir=$(mktemp -d)

cd ${temp_dir}

# Run the Rosetta command
/central/groups/shapirolab/idev/data/semper_mutate/packages/rosetta.source.release-371/main/source/bin/cartesian_ddg.default.linuxgccrelease \
            -s /central/groups/shapirolab/idev/data/semper_mutate/notebooks/20241204_Rosetta_Testing/data_cartddg/outputs/af3_renilla_luc_200_0001.pdb \
            -ddg::iterations 50 \
            -ddg::score_cutoff 1.0 \
            -ddg::dump_pdbs false \
            -ddg::bbnbrs 1 \
            -score:weights ref2015_cart \
            -ddg::mut_file /central/groups/shapirolab/idev/data/semper_mutate/notebooks/20241204_Rosetta_Testing/data_cartddg/inputs/ddg_monomer_mut_files_rluc_one_ea/mutation_file_160.txt \
            -ddg:frag_nbrs 2 \
            -ignore_zero_occupancy false \
            -missing_density_to_jump \
            -ddg:flex_bb false \
            -ddg::force_iterations false \
            -fa_max_dis 9.0 \
            -ddg::json true \
            -ddg:legacy false \
            > ${temp_dir}/Rluc_DSM_cart_ddg_franz_cartddg_log_160.log

for file in ${temp_dir}/*; do
    base_name=$(basename "$file")  # Extract the file name
    mv "$file" "/central/groups/shapirolab/idev/data/semper_mutate/notebooks/20241204_Rosetta_Testing/data_cartddg/outputs/rluc_200_ea_ddg_predictions_dir/160_batch_${base_name}"  # Move and rename
done

if [ -d "${temp_dir}" ]; then
    rm -rf "${temp_dir}"
fi
    