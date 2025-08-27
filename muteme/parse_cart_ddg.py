import re
import argparse
import pandas as pd
import torch
from pathlib import Path
import glob
import os

def log_softmax_group(x):
    tensor = torch.tensor(x.values, dtype=torch.float32)
    return torch.nn.functional.log_softmax(tensor, dim=0).numpy()

aa_codes_dict = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLU": "E",
    "GLN": "Q",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V"}


def ddg_subtract(df_path, out_path, wt_aa_seq, name_col=2, total_col=3):

    test_df = pd.read_csv(df_path, sep=r'\s+', header=None)

    test_df[total_col] = test_df[total_col].astype(float)

    means_df = test_df[[name_col,total_col]].groupby(by=name_col).mean()

    wt_dg=means_df.loc["WT_:",:]

    means_df = means_df.drop(index="WT_:")
    
    with open(out_path, "w") as f_out:
        for index, row in means_df.iterrows():
            pos = int(re.search(r"MUT_(\d+)[A-Z]{3}", index).group(1))
            wt_aa = wt_aa_seq[pos-1]
            mut_aa = aa_codes_dict.get(re.search(r"MUT_\d+([A-Z]{3})", index).group(1))
            mut_str=f"{wt_aa}{str(pos)}{mut_aa}"
            ddg_score = row[total_col] - wt_dg[total_col]
            f_out.write(f"{mut_str}\t{ddg_score:.4f}\n")
    
    return 

def main(ddg_files_dir, output_path, wt_aa_seq, name_col, total_col):

    ddg_files_dir = os.path.abspath(ddg_files_dir)
    output_path = os.path.abspath(output_path)

    # Get all .ddg files in the directory
    ddg_files = [f for f in os.listdir(ddg_files_dir) if f.endswith(".ddg")]
    intermediate_outputs = []
    print(ddg_files)
    for fname in ddg_files:
        score_file = os.path.join(ddg_files_dir, fname)
        base_name = os.path.splitext(os.path.basename(score_file))[0]
        output_file = os.path.join(ddg_files_dir, f"{base_name}_ddg_calc.txt")
        intermediate_outputs.append(output_file)

    
        ddg_subtract(score_file, output_file, wt_aa_seq, name_col, total_col)
    
    # Combine all intermediate outputs into a single file
    combined_output = os.path.join(ddg_files_dir, "combined_ddg_scores.txt")
    with open(combined_output, "w") as outfile:
        for file in intermediate_outputs:
            with open(file, "r") as infile:
                outfile.write(infile.read())            
    print(f"Combined ddG scores written to {combined_output}")

    combined_df = pd.read_csv(combined_output, sep="\t", header=None, names=["mutant", "ddg"])
    combined_df["position"] = combined_df["mutant"].str.extract(r'[\w]{1}(\d+)[\w]{1}')[0].astype(int)
    combined_df["ddg"] = combined_df["ddg"].astype(float)
    combined_df["neg_ddg"] = -combined_df["ddg"]
    combined_df["neg_ddg_logp"] = combined_df.groupby('position')['neg_ddg'].transform(log_softmax_group)

    combined_df.to_csv(output_path, index=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calculate ddG scores.")
    parser.add_argument("--ddg_files_dir", type=str, required=True, help="Directory containing ddG files.")
    parser.add_argument("--wt_aa_seq", type=str, required=True, help="Wild-type amino acid sequence.")
    parser.add_argument("--output_file", type=str, required=True, help="Output file path for ddG calculations.")
    parser.add_argument("--name_col", type=int, default=2, help="Column index for mutation names (default: 2).")
    parser.add_argument("--total_col", type=int, default=3, help="Column index for total energy values (default: 3).")
    
    args = parser.parse_args()

    main(args.ddg_files_dir, args.output_file, args.wt_aa_seq, args.name_col, args.total_col)