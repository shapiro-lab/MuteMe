import os
import subprocess
import sys
import argparse

import Bio 
from Bio.Seq import Seq
from Bio import SeqIO

muteme_path = "/resnick/groups/shapirolab/jkwon/MuteMe/muteme"

# Add the parent directory of muteme to sys.path
sys.path.append(os.path.abspath(muteme_path))

# Now, import the function or class
from muteme import MuteMe

def main():
    p = argparse.ArgumentParser(description="Run MuteMe with ESM-1b model for DMS analysis.")
    p.add_argument(
        "--base-dir",
        required=True,
        help="Directory named <basename> containing <basename>.fasta. \
        Outputs will be written to <basename>_aa.fasta and <basename>_dms_input.csv inside this dir."
    )
    p.add_argument(
        "--input-fasta-path",
        required=True,
        help="Path for the input AA sequence"
    )
    p.add_argument(
        "--dms-input-path",
        required=True,
        help="Path for the dms input"
    )
    p.add_argument(
        "--out-dir",
        required=True,
        help="Path to output directory"
    )
    p.add_argument(
        "--script-path",
        required=True,
        help="Path to python script"
    )
    p.add_argument(
        "--model-name",
        required=True,
        help="model name"
    )
    p.add_argument(
        "--file-paths-list",
        required=True,
        help="file paths list"
    )
    p.add_argument(
        "--mask-opt",
        required=True,
        help="masking option"
    )
    p.add_argument(
        "--email",
        required=True,
        help="email"
    )
    p.add_argument(
        "--conda-base",
        required=True,
        help="conda base"
    )
    p.add_argument(
        "--conda-env",
        required=True,
        help="conda environment name"
    )
    args = p.parse_args()

    input_fasta_path = args.input_fasta_path
    dms_input_path = args.dms_input_path
    model_name = args.model_name
    out_dir = args.out_dir
    mask_opt = args.mask_opt
    file_paths_list = args.file_paths_list.split(",")
    script_path = args.script_path
    email = args.email
    conda_base = args.conda_base
    conda_env = args.conda_env
    
    record = next(SeqIO.parse(input_fasta_path, "fasta"))
    AA = str(record.seq)

    if mask_opt == "single":
        os.makedirs(out_dir, exist_ok=True)

        for file in file_paths_list:
            basename = os.path.basename(file).replace(".a3m", "")
            MuteMe.slurm_esm_msa_1b_scoring(job_name_str=basename,
                                    out_dir=out_dir,
                                    email=email,
                                    scoring_script="/resnick/groups/shapirolab/jkwon/installs/esm_2/examples/variant-prediction/predict_cpu_msa_single_mutant.py",
                                    model=model_name,
                                    sequence=AA,
                                    dms_input=dms_input_path,
                                    mut_col='mutant',
                                    dms_output=os.path.join(out_dir, f'{basename}.csv'),
                                    strategy="masked-marginals",
                                    msa_path=file,
                                    conda_base = conda_base,
                                    conda_env=conda_env,
                                    msa_int=1024,
                                    offset=1
                                    )
    elif mask_opt == "full":
        os.makedirs(out_dir, exist_ok=True)

        for file in file_paths_list:
            basename = os.path.basename(file).replace(".a3m", "")
            MuteMe.slurm_esm_msa_1b_scoring(job_name_str=basename,
                                        out_dir=out_dir,
                                        email=email,
                                        scoring_script="/resnick/groups/shapirolab/jkwon/installs/esm_2/examples/variant-prediction/predict_cpu_full_mask.py",
                                        model=model_name,
                                        sequence=AA,
                                        dms_input=dms_input_path,
                                        mut_col="mutant",
                                        dms_output=os.path.join(out_dir, f'{basename}_full_mask.csv'),
                                        strategy="masked-marginals",
                                        msa_path=file,
                                        conda_base = conda_base,
                                        conda_env=conda_env,
                                        msa_int=1024,
                                        offset=1
                                        )

if __name__ == "__main__":
    main()     