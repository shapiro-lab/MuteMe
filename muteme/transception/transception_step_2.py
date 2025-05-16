import sys
import argparse


sys.path.append("/resnick/groups/shapirolab/jkwon/MuteMe/installs/Tranception")

from tranception.utils.msa_utils import *
from tranception.utils.msa_utils import MSA_processing

import os
import subprocess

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


def get_mutation_string(wt_seq, mut_seq):
    if len(wt_seq) != len(mut_seq):
        raise ValueError("Sequences must be the same length for substitution-based mutations.")
    
    mutations = []
    for i, (wt_aa, mut_aa) in enumerate(zip(wt_seq, mut_seq)):
        if wt_aa != mut_aa:
            mutations.append(f"{wt_aa}{i+1}{mut_aa}")  # +1 for 1-based indexing

    return ",".join(mutations) if mutations else "WT"  # Optional: return "WT" if no mutatio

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
        "--input-msa-path",
        required=True,
        nargs="+", 
        help="List of paths for the msa input files"
    )
    p.add_argument(
        "--codon-dict",
        required=True,
        help="Path to codon_dict.pkl"
    )
    p.add_argument(
        "--tranception-dir",
        required=True,
        help="Path to transception directory"
    )
    p.add_argument(
        "--dms-dir",
        required=True,
        help="Path to dms directory"
    )
    p.add_argument(
        "--dms-filename",
        required=True,
        help="dms-filename"
    )
    p.add_argument(
        "--msa-dir",
        required=True,
        help="Path to msa directory"
    )
    p.add_argument(
        "--model-checkpoint",
        required=True,
        help="Path to model checkpoint"
    )
    args = p.parse_args()

    base_dir = args.base_dir
    input_fasta_path = args.input_fasta_path
    dms_input_path = args.dms_input_path
    file_paths_list = args.input_msa_path
    codon_dict = args.codon_dict
    tranception_dir = args.tranception_dir
    dms_dir = args.dms_dir
    dms_filename = args.dms_filename
    msa_dir = args.msa_dir
    model_checkpoint = args.model_checkpoint


    dms_input_df = pd.read_csv(dms_input_path)

    AA = str(SeqIO.read(input_fasta_path, "fasta").seq)
    # dms_input_df["mutated_sequence"] = dms_input_df["mutated_sequence"].astype(str)
    # dms_input_df["mutated_protein"] = dms_input_df['mutated_sequence'].apply(lambda x: str(Seq(x).translate()).replace('*', '') if x else None)
    dms_input_df["mutated_protein"] = dms_input_df["mutated_sequence"]
    dms_input_df.head()["mutated_sequence"][0][-3:]


    dms_input_df["mutated_protein_test"] = ""
    dms_input_df["passes"] = 0

    for index, row in dms_input_df.iterrows():
        mut_pos = row["position_1_idx"] - 1
        mut_str = row["mutant"]
        mut_prot = AA[:mut_pos] + mut_str[-1] + AA[mut_pos+1:]
        dms_input_df.at[index, "mutated_protein_test"] = mut_prot

        
        if row["mutated_protein"] ==  mut_prot:
            dms_input_df.at[index, "passes"] = 1

        # these are the wild type mutations
        if mut_str[-1] == mut_str[0]:
            if dms_input_df.at[index, "mutated_protein_test"] == AA:
                dms_input_df.at[index, "passes"] = 1


    # dms_input_df[["mutant", "mutated_protein_test"]].rename(columns={"mutated_protein_test": "mutated_sequence"}).to_csv(f"{base_dir}/dms_input_transception.csv")

    weights_dir = (
        f"{base_dir}/msa_weights"
    )
    os.makedirs(weights_dir, exist_ok=True)

    # for msa_file in file_paths_list:
    #     # 2) strip BOTH the path *and* the .a3m (or .fasta, etc) extension
    #     base, _ = os.path.splitext(os.path.basename(msa_file))
    #     weights_file = os.path.join(weights_dir, f"{base}_preprocess_true.npy")

    #     print(f"→ Processing {base}")
    #     msa = MSA_processing(
    #         MSA_location=msa_file,
    #         theta=0.2,
    #         use_weights=True,
    #         weights_location=weights_file,
    #         preprocess_MSA=True,
    #         threshold_sequence_frac_gaps=0.5,
    #         threshold_focus_cols_frac_gaps=0.3,
    #         remove_sequences_with_indeterminate_AA_in_focus_cols=True
    #     )

    #     output_path = f"{msa_file}_focus_trimmed.a3m"
    #     print(f"   focus cols = {len(msa.focus_cols)}; writing to {output_path}")
    #     with open(output_path, "w") as out_f:
    #         for name, seq in msa.seq_name_to_sequence.items():
    #             out_f.write(f">{name}\n")
    #             out_f.write("".join(seq) + "\n")
#good so far
    for file in file_paths_list:
        base_name = os.path.basename(file)[:-4]
        out_dir = f"{base_dir}/results_{base_name}"
        os.makedirs(out_dir, exist_ok=True)

        # MuteMe.slurm_tranception_scoring(job_name_str= f"{base_name}_preprocess_true",
        #                         tranception_dir=f"{tranception_dir}",
        #                         model_checkpoint= f"{tranception_dir}/Tranception_Large",
        #                         target_seq= AA,
        #                         dms_dir=f"{dms_dir}", 
        #                         dms_filename= f"{dms_filename}",
        #                         msa_dir= f"{msa_dir}",
        #                         msa_filename=f"{base_name}.a3m_focus_trimmed.a3m",
        #                         msa_weights_dir=weights_dir,
        #                         msa_weights_filename=f"{base_name}_preprocess_true.npy",
        #                         msa_start=1,
        #                         msa_end=311,
        #                         out_dir=out_dir)

    consolidated_dir = f"{base_dir}/transception_outputs"
    os.makedirs(consolidated_dir, exist_ok=True)
    for file in file_paths_list:
        base_name = os.path.basename(file)[:-4]
        csv_path = f"{base_dir}/results_{base_name}/Tranception_Large_retrieval_0.6_substitutions/dms_input_transception.csv"
        scores_df = pd.read_csv(csv_path)
        scores_df = scores_df.drop_duplicates()
        scores_df = scores_df
        scores_df["mutant"] = scores_df['mutated_sequence'].apply(lambda x: get_mutation_string(AA, x))
        scores_df = scores_df[["mutant", "avg_score_L_to_R","avg_score_R_to_L","avg_score"]]
        scores_df.to_csv(f"{consolidated_dir}/tranception_scores_{base_name}.csv", index=False)

    base_name = os.path.basename(file)[:-4]
    out_dir = f"{base_dir}/no_retrieval_results"
    os.makedirs(out_dir, exist_ok=True)

    MuteMe.slurm_tranception_scoring_autoregressive(job_name_str= f"{base_name}_autoregressive",
                            tranception_dir=f"{tranception_dir}",
                            model_checkpoint= f"{model_checkpoint}",
                            target_seq= AA,
                            dms_dir=f"{dms_dir}", 
                            dms_filename= f"{dms_filename}",
                            out_dir=out_dir)
    # consolidated_dir = f"{base_dir}/outputs"
    
    # os.makedirs(consolidated_dir, exist_ok=True)

    # out_dir = f"{base_dir}/no_retrieval_results/Tranception_Large_no_retrieval_substitutions"
    # csv_path = f"{out_dir}/dms_input_transception.csv"
    # scores_df = pd.read_csv(csv_path)
    # scores_df = scores_df.drop_duplicates()
    # scores_df = scores_df
    # scores_df["mutant"] = scores_df['mutated_sequence'].apply(lambda x: get_mutation_string(AA, x))
    # scores_df = scores_df[["mutant", "avg_score_L_to_R","avg_score_R_to_L","avg_score"]]
    # scores_df.to_csv(f"{consolidated_dir}/tranception_scores_no_retrieval.csv", index=False)

if __name__ == "__main__":
    main()

# import sys
# import argparse

# sys.path.append("/resnick/groups/shapirolab/jkwon/MuteMe/installs/Tranception")
# from tranception.utils.msa_utils import *
# from tranception.utils.msa_utils import MSA_processing

# import os
# import subprocess

# import pandas as pd

# from Bio import SeqIO
# from Bio.Seq import Seq

# # Get the absolute path to the muteme directory
# muteme_path = "/resnick/groups/shapirolab/jkwon/MuteMe/muteme"
# # Add the parent directory of muteme to sys.path
# sys.path.append(os.path.abspath(muteme_path))
# from muteme import MuteMe


# def get_mutation_string(wt_seq, mut_seq):
#     if len(wt_seq) != len(mut_seq):
#         raise ValueError("Sequences must be the same length for substitution-based mutations.")
    
#     mutations = []
#     for i, (wt_aa, mut_aa) in enumerate(zip(wt_seq, mut_seq)):
#         if wt_aa != mut_aa:
#             mutations.append(f"{wt_aa}{i+1}{mut_aa}")  # +1 for 1-based indexing

#     return ",".join(mutations) if mutations else "WT"


# def main():
#     p = argparse.ArgumentParser(description="Transception Script")
#     p.add_argument(
#         "--base-dir",
#         required=True,
#         help="Base directory for all outputs"
#     )
#     p.add_argument(
#         "--input-fasta-path",
#         required=True,
#         help="Path for the input AA sequence"
#     )
#     p.add_argument(
#         "--dms-input-path",
#         required=True,
#         help="Path for the dms input"
#     )
#     p.add_argument(
#         "--input-msa-path",
#         required=True,
#         nargs='+',
#         help="List of paths for the msa input files"
#     )
#     p.add_argument(
#         "--codon-dict",
#         required=True,
#         help="Path to codon_dict.pkl"
#     )
#     p.add_argument(
#         "--tranception-dir",
#         required=True,
#         help="Path to transception directory"
#     )
#     # p.add_argument(
#     #     "--retrieval-results-dir",
#     #     required=True,
#     #     help="Directory to write retrieval-based results"
#     # )
#     # p.add_argument(
#     #     "--no-retrieval-results-dir",
#     #     required=True,
#     #     help="Directory to write no-retrieval results"
#     # )

#     args = p.parse_args()

#     base_dir = args.base_dir
#     input_fasta_path = args.input_fasta_path
#     dms_input_path = args.dms_input_path
#     file_paths_list = args.input_msa_path
#     codon_dict = args.codon_dict
#     tranception_dir = args.tranception_dir
#     # retrieval_results_dir = args.retrieval_results_dir
#     # no_retrieval_results_dir = args.no_retrieval_results_dir
#     consolidated_dir = f"{base_dir}/outputs"
#     os.makedirs(consolidated_dir, exist_ok=True)
#     retrieval_results_dir = f"{base_dir}/retrieval_results"
#     os.makedirs(retrieval_results_dir, exist_ok=True)
#     no_retrieval_results_dir = f"{base_dir}/no_retrieval_results"
#     os.makedirs(no_retrieval_results_dir, exist_ok=True)



#     # Read DMS and sequence
#     dms_input_df = pd.read_csv(dms_input_path)
#     AA = str(SeqIO.read(input_fasta_path, "fasta").seq)

#     # Validate mutated sequences
#     # dms_input_df["mutated_sequence"] = dms_input_df["mutated_sequence"].astype(str)
#     # dms_input_df["mutated_protein"] = dms_input_df['mutated_sequence'].apply(lambda x: str(Seq(x).translate()).replace('*', '') if x else None)
#     dms_input_df["mutated_protein"] = dms_input_df["mutated_sequence"]
#     dms_input_df['mutated_protein_test'] = ''
#     dms_input_df['passes'] = 0

#     for idx, row in dms_input_df.iterrows():
#         mut_pos = row['position_1_idx'] - 1
#         mut_str = row['mutant']
#         mut_prot = AA[:mut_pos] + mut_str[-1] + AA[mut_pos+1:]
#         dms_input_df.at[idx, 'mutated_protein_test'] = mut_prot
#         if row['mutated_protein'] == mut_prot:
#             dms_input_df.at[idx, 'passes'] = 1
#         if mut_str[-1] == mut_str[0] and mut_prot == AA:
#             dms_input_df.at[idx, 'passes'] = 1

#     # Save validated DMS input
#     validated_dms = os.path.join(base_dir, 'dms_input_transception.csv')
#     dms_input_df[['mutant','mutated_protein_test']].rename(columns={'mutated_protein_test':'mutated_sequence'}).to_csv(validated_dms, index=False)

#     # MSA preprocessing
#     weights_dir = os.path.join(base_dir, 'msa_weights')
#     os.makedirs(weights_dir, exist_ok=True)

#     for msa_file in file_paths_list:
#         base, _ = os.path.splitext(os.path.basename(msa_file))
#         weights_file = os.path.join(weights_dir, f"{base}_preprocess_true.npy")
#         print(f"→ Processing {base}")
#         msa = MSA_processing(
#             MSA_location=msa_file,
#             theta=0.2,
#             use_weights=True,
#             weights_location=weights_file,
#             preprocess_MSA=True,
#             threshold_sequence_frac_gaps=0.5,
#             threshold_focus_cols_frac_gaps=0.3,
#             remove_sequences_with_indeterminate_AA_in_focus_cols=True
#         )
#         output_path = f"{msa_file}_focus_trimmed.a3m"
#         print(f"   focus cols = {len(msa.focus_cols)}; writing to {output_path}")
#         with open(output_path, 'w') as out_f:
#             for name, seq in msa.seq_name_to_sequence.items():
#                 out_f.write(f">{name}\n{''.join(seq)}\n")

#     # Retrieval-based scoring
#     for msa_file in file_paths_list:
#         base_name = os.path.basename(msa_file)[:-4]
#         out_dir = os.path.join(retrieval_results_dir, base_name)
#         os.makedirs(out_dir, exist_ok=True)
#         MuteMe.slurm_tranception_scoring(
#             job_name_str=f"{base_name}_preprocess_true",
#             tranception_dir=tranception_dir,
#             model_checkpoint=os.path.join(tranception_dir, 'Tranception_Large'),
#             target_seq=AA,
#             dms_dir=base_dir,
#             dms_filename='dms_input_transception.csv',
#             msa_dir=os.path.dirname(msa_file),
#             msa_filename=f"{base_name}_focus_trimmed.a3m",
#             msa_weights_dir=weights_dir,
#             msa_weights_filename=f"{base_name}_preprocess_true.npy",
#             msa_start=1,
#             msa_end=len(AA),
#             out_dir=out_dir
#         )
#         # Consolidate
#         csv_path = os.path.join(out_dir, 'dms_input_transception.csv')
#         df = pd.read_csv(csv_path).drop_duplicates()
#         df['mutant'] = df['mutated_sequence'].apply(lambda x: get_mutation_string(AA, x))
#         df[['mutant','avg_score_L_to_R','avg_score_R_to_L','avg_score']].to_csv(
#             os.path.join(consolidated_dir, f"tranception_scores_{base_name}.csv"), index=False
#         )

#     # No-retrieval scoring
#     out_dir_nr = os.path.join(no_retrieval_results_dir, 'Tranception_Large_no_retrieval_substitutions')
#     os.makedirs(out_dir_nr, exist_ok=True)
#     MuteMe.slurm_tranception_scoring_autoregressive(
#         job_name_str=f"autoregressive",
#         tranception_dir=tranception_dir,
#         model_checkpoint=os.path.join(tranception_dir, 'Tranception_Large'),
#         target_seq=AA,
#         dms_dir=base_dir,
#         dms_filename='dms_input_transception.csv',
#         out_dir=out_dir_nr
#     )
#     csv_path_nr = os.path.join(out_dir_nr, 'dms_input_transception.csv')
#     df_nr = pd.read_csv(csv_path_nr).drop_duplicates()
#     df_nr['mutant'] = df_nr['mutated_sequence'].apply(lambda x: get_mutation_string(AA, x))
#     df_nr[['mutant','avg_score_L_to_R','avg_score_R_to_L','avg_score']].to_csv(
#         os.path.join(consolidated_dir, 'tranception_scores_no_retrieval.csv'), index=False
#     )

# if __name__ == "__main__":
#     main()
