import pandas as pd
import numpy as np
import argparse


def process_protein_mpnn_ddg(input_file, output_file, positions, score_title="protein_mpnn"):
    positions = [i+1 for i in positions]
    df = pd.read_csv(input_file)
    df = df[df["pos"].isin(positions)]
    df["mutant"] = df.apply(lambda row: "".join([row["pre"], str(row["pos"]), row["post"]]), axis=1)

    df = df[["mutant", "logit_difference", "logit_difference_ddg"]]
    df = df.rename(columns={"logit_difference":f"{score_title}_logit_difference", "logit_difference_ddg":f"{score_title}_logit_difference_ddg"})

    df.to_csv(output_file, index=False)
    return 


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calculate ddG scores.")
    parser.add_argument("--input_file", type=str, required=True, help="Path to the pt file.")
    parser.add_argument("--output_file", type=str,required=True, help="Path to the output file to save results.")
    parser.add_argument("--positions", type=list, required=True, help="list of mutant positions")
    parser.add_argument("--score_title", type=str, required=True, help="Title of the score column in the output file.")
    
    args = parser.parse_args()

    process_protein_mpnn_ddg(args.input_file, args.output_file, args.positions, args.score_title)





