import torch
import os

import pandas as pd
import numpy as np

import argparse



# deine dict for parsing outputs
restype_str_to_int = {"A": 0, "C": 1, "D": 2, "E": 3, "F": 4, "G": 5, "H": 6, "I": 7, "K": 8, "L": 9, "M": 10, 
                      "N": 11, "P": 12, "Q": 13, "R": 14, "S": 15, "T": 16, "V": 17, "W": 18, "Y": 19, "X": 20,
}

ligandmpnn_dict = {v: k for k, v in restype_str_to_int.items()}

def read_score_pt(pt_file_path):
    """function imports the scoring dictionary which is saved as a pytorch file"""
    data = torch.load(pt_file_path, weights_only=False)
    # Inspect the contents
    if not isinstance(data, dict):
        raise TypeError(f"Expected a dict in {pt_file_path}, but got {type(data)}")
    return data

def process_ligandmpnn(input_file, output_file, positions, protein_seq, score_title):
    """Plot the heatmap of most probable amino acids at positions of interest"""
    score_mat = read_score_pt(input_file)
    # avg the batch scores at each position for each probability
    score_mat = np.mean(score_mat['probs'], axis=0)
    data = score_mat[positions, :]

    line_items_list = []
    for index, row in pd.DataFrame(data).iterrows():
        for i, r in enumerate(row):
            mut_id = f"{protein_seq[positions[index]]}{positions[index]+1}{ligandmpnn_dict[i]}"
            prob = r
            if i== 20:
                continue
            line_items_list.append({"mutant":mut_id, score_title:prob})
    df = pd.DataFrame(line_items_list)
    
    df["position_1_idx"] = df["mutant"].apply(lambda x: int(x[1:-1]))

    for idx in df["position_1_idx"].unique():
        df_subset = df[df["position_1_idx"] == idx]
        
        # Boolean mask: WT residue == mutant residue
        mask_wt = df_subset["mutant"].str[0] == df_subset["mutant"].str[-1]

        wt_value = df_subset.loc[mask_wt, score_title].values[0]

        df.loc[df_subset.index, f"{score_title}_marginal"] = np.log(df_subset[score_title]) -  np.log(wt_value)



    df[f"{score_title}_logp"] = np.log(df[score_title])
    df = df.drop(columns=["position_1_idx"])

    df.to_csv(output_file, index=False)
    return df




if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calculate ddG scores.")
    parser.add_argument("--input_file", type=str, required=True, help="Path to the pt file.")
    parser.add_argument("--output_file", type=str,required=True, help="Path to the output file to save results.")
    parser.add_argument("--positions", type=list, required=True, help="list of mutant positions")
    parser.add_argument("--protein_seq", type=str, required=True, help="Wild-type amino acid sequence.")
    parser.add_argument("--score_title", type=str, required=True, help="Title of the score column in the output file.")
    
    args = parser.parse_args()

    process_ligandmpnn(args.input_file, args.output_file, args.positions, args.protein_seq, args.score_title)





