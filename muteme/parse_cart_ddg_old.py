import re
import argparse
import pandas as pd
import torch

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
    
    df = pd.read_csv(out_path, sep="\t", header=None, names=["mutant", "ddG"])
    df['position'] = df['mutant'].str.extract(r'[\w]{1}(\d+)[\w]{1}')[0].astype(int)
    df['logp'] = df.groupby('position')['ddG'].transform(log_softmax_group)

    df.to_csv(out_path,  index=False)
    
    return 

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calculate ddG scores.")
    parser.add_argument("input_file", type=str, help="Path to the input mutation ddg file.")
    parser.add_argument("output_file", type=str, help="Path to the output file to save results.")
    parser.add_argument("wt_aa_seq", type=str, help="Wild-type amino acid sequence.")
    parser.add_argument("--name_col", type=int, default=2, help="Column index for mutation names (default: 2).")
    parser.add_argument("--total_col", type=int, default=3, help="Column index for total energy values (default: 3).")
    
    args = parser.parse_args()

    ddg_subtract(args.input_file, args.output_file, args.wt_aa_seq, args.name_col, args.total_col)