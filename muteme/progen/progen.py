import os
import subprocess
import argparse

import pandas as pd

from Bio import SeqIO

from Bio.Seq import Seq

import os
import glob

import re

import matplotlib.pyplot as plt

# Get the absolute path to the muteme directory
muteme_path = "/resnick/groups/shapirolab/jkwon/MuteMe/muteme"

# Add the parent directory of muteme to sys.path
sys.path.append(os.path.abspath(muteme_path))

# Now, import the function or class
from muteme import MuteMe

def marginal_calculation(progen2_df,  mut_AA, mutant_col, value_cols=[]):
    df = progen2_df.copy()
    wt_values = df[df[mutant_col].str.endswith(mut_AA)][value_cols].mean().tolist()

    for wt_val, val_col in zip(wt_values, value_cols):
        df[f"{val_col}_wt_marginal"]= df[val_col] - wt_val

    return df

def main():
    p = argparse.ArgumentParser(description="Transception Script")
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
        "--progen-dir",
        required=True,
        help="Path to progen installs directory"
    )
    p.add_argument(
        "--model-name",
        required=True,
        help="model name"
    )
    args = p.parse_args()

    base_dir = args.base_dir
    input_fasta_path = args.input_fasta_path
    dms_input_path = args.dms_input_path
    model_name = args.model_name
    out_dir = args.out_dir
    progen_dir = args.progen_dir
    
    dms_input_df = pd.read_csv(dms_input_path)
    AA = str(SeqIO.read(input_fasta_path, "fasta").seq)
    dms_input_df["mutated_protein"] = dms_input_df['mutated_sequence']
    dms_input_df["mutated_protein_test"] = ""
    dms_input_df["passes"] = 0

    for index, row in dms_input_df.iterrows():
        mut_pos = row["position_1_idx"] - 1
        mut_str = row["mutant"]
        mut_prot = AA[:mut_pos] + mut_str[-1] + AA[mut_pos+1:]
        dms_input_df.at[index, "mutated_protein_test"] = mut_prot

        
        if row["mutated_protein"] ==  mut_prot:
            dms_input_df.at[index, "passes"] = 1

        if mut_str[-1] == mut_str[0]:
            if dms_input_df.at[index, "mutated_protein_test"] == AA:
                dms_input_df.at[index, "passes"] = 1
        
        dms_input_df[["mutant", "mutated_protein_test"]].rename(columns={"mutated_protein_test": "mutated_sequence"}).to_csv(base_dir)

        for job, context in list(zip(dms_input_df["mutant"], dms_input_df["mutated_protein_test"])):
        MuteMe.slurm_progen_2_likelihood(job_name_str=job,
                              model=model_name,
                              context=context,
                              progen_dir=progen_dir,
                              out_dir=out_dir,
                              )
        # ll_mean_values_list = []
        # ll_sum_values_list = []
        # mutation_str_list = []
        # for file_path in glob.glob(os.path.join(out_dir, "progen2_*.out")):
        #     mut_str = re.findall(r"(M\d+[A-Z]{1,})", file_path)
        
        #     mutation_str_list.append(mut_str[0])
        #     ll_mean_value = None
        #     ll_sum_value = None
        #     with open(file_path, 'r') as file:
        #         for line in file:
        #             if "ll_mean=" in line:
        #                 # Extract the number after "ll_mean="
        #                 ll_mean_value = line.split("ll_mean=")[-1].strip()
        #             if "ll_sum=" in line:
        #                 ll_sum_value = line.split("ll_sum=")[-1].strip()
                    
        #     if (ll_mean_value == None) | (ll_sum_value == None):
        #         print(f"Mutation {mut_str} errored out")
        #     else:
        #         ll_mean_values_list.append(float(ll_mean_value))
        #         ll_sum_values_list.append(float(ll_sum_value))
                        

        # progen2_df = pd.DataFrame({
        #     "mutant": mutation_str_list,
        #     "progen_ll_mean": ll_mean_values_list,
        #     "progen2_ll_sum": ll_sum_values_list,
            
        # })

        # progen_norm_df = marginal_calculation(progen2_df=progen2_df,
        #              mut_AA="M",
        #              mutant_col="mutant",
        #              value_cols=["progen_ll_mean", "progen2_ll_sum"])
        
        # progen_norm_df.to_csv(f"{out_dir}/progen2_rluc_output.csv")

if __name__ == "__main__":
    main()