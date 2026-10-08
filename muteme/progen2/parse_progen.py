import glob
import re
import pandas as pd
import os
import argparse
import torch
import numpy as np

def marginal_calculation(df, mutant_col, value_cols=[]):
    df = df.copy()
    wt_values = df[df[mutant_col].apply(lambda x: x[0] == x[-1])][value_cols].mean().tolist()

    for wt_val, val_col in zip(wt_values, value_cols):
        df[f"{val_col}_wt_marginal"]= df[val_col] - wt_val

    return df


def process_progen(model_outputs_dir, output_path):
    ll_mean_values_list = []
    ll_sum_values_list = []
    mutation_str_list = []
    for file_path in glob.glob(os.path.join(model_outputs_dir, "progen2_*.out")):
        mut_str = re.findall(r"([A-Z]\d+[A-Z])", os.path.basename(file_path))
    
        mutation_str_list.append(mut_str[0])
        ll_mean_value = None
        ll_sum_value = None
        with open(file_path, 'r') as file:
            for line in file:
                if "ll_mean=" in line:
                    # Extract the number after "ll_mean="
                    ll_mean_value = line.split("ll_mean=")[-1].strip()
                if "ll_sum=" in line:
                    ll_sum_value = line.split("ll_sum=")[-1].strip()
                
        if (ll_mean_value is None) or (ll_sum_value is None):
            print(f"Mutation {mut_str} errored out")
        else:
            ll_mean_values_list.append(float(ll_mean_value))
            ll_sum_values_list.append(float(ll_sum_value))
                    

    progen2_df = pd.DataFrame({
        "mutant": mutation_str_list,
        "progen2_ll_mean": ll_mean_values_list,
        "progen2_ll_sum": ll_sum_values_list,
        
    })

    progen_norm_df = marginal_calculation(df=progen2_df,
                     mutant_col="mutant",
                     value_cols=["progen2_ll_mean", "progen2_ll_sum"])

    # Assume progen_norm_df is your DataFrame
    progen_norm_df['position'] = progen_norm_df['mutant'].str.extract(r'[\w]{1}(\d+)[\w]{1}')[0].astype(int)

    def log_softmax_group(x):
        tensor = torch.tensor(x.values, dtype=torch.float32)
        return torch.nn.functional.log_softmax(tensor, dim=0).numpy()

    progen_norm_df["progen2_ll_mean_logp"] = progen_norm_df.groupby('position')['progen2_ll_mean'].transform(log_softmax_group)

    progen_norm_df.to_csv(output_path, index=False)

    return output_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calculate progen scores.")
    parser.add_argument("--model-outputs-dir", type=str, required=True, help="Path to the directory with all model outputs. Files in dir should have progen2_*.out")
    parser.add_argument("--output-path", type=str,required=True, help="Path to the output file to save results.")
    
    args = parser.parse_args()

    process_progen(args.model_outputs_dir, args.output_path)