import pandas as pd
import numpy as np
import argparse
import torch

def log_softmax_group(x):
    tensor = torch.tensor(x.values, dtype=torch.float32)
    return torch.nn.functional.log_softmax(tensor, dim=0).numpy()


def process_protein_mpnn_ddg(input_file, output_file, positions, score_title="protein_mpnn"):
    positions = [i+1 for i in positions]
    df = pd.read_csv(input_file)
    df = df[df["pos"].isin(positions)].copy()
    df["mutant"] = df.apply(lambda row: "".join([row["pre"], str(row["pos"]), row["post"]]), axis=1)

    df["position"] = df["mutant"].str.extract(r"[\w]{1}(\d+)[\w]{1}")[0].astype(int)
    df = df[["mutant", "position", "logit_difference", "logit_difference_ddg"]]
    df = df.rename(columns={"logit_difference":f"{score_title}_logit_difference", "logit_difference_ddg":f"{score_title}_logit_difference_ddg"})

    df['exp_log'] = np.exp(df[f"{score_title}_logit_difference"])
    df[f"{score_title}_logp"] = df.groupby('position')['exp_log'].transform(log_softmax_group)

    df['exp_log_ddg'] = np.exp(df[f"{score_title}_logit_difference_ddg"])
    df[f"{score_title}_ddg_logp"] = df.groupby('position')['exp_log_ddg'].transform(log_softmax_group)

    df.drop(columns=["exp_log", "exp_log_ddg", "position"]).to_csv(output_file, index=False)
    return 


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calculate ddG scores.")
    parser.add_argument("--input_file", type=str, required=True, help="Path to the csv file.")
    parser.add_argument("--output_file", type=str,required=True, help="Path to the output file to save results.")
    parser.add_argument("--positions", type=list, required=True, help="list of mutant positions")
    parser.add_argument("--score_title", type=str, required=True, help="Title of the score column in the output file.")
    
    args = parser.parse_args()

    process_protein_mpnn_ddg(args.input_file, args.output_file, args.positions, args.score_title)





