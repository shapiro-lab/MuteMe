import argparse
import sys
import os
import pandas as pd
import numpy as np

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ))
sys.path.append(BASE_DIR)

from esm.models.esmc import ESMC
from esm.sdk.api import ESMProtein, LogitsConfig
from Bio import SearchIO
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
from Bio.SeqIO import parse, write
import torch

AMINO_ACIDS = ['A', 'R', 'N', 'D', 'C', 'E', 'Q', 'G', 'H', 'I', 'L', 'K', 'M', 'F', 'P', 'S', 'T', 'W', 'Y', 'V']


def replace_at_position(original_seq, position, replacement_seq):
    """replace amino acid at a specific position in the sequence with a replacement sequence."""
    return original_seq[:position] + replacement_seq + original_seq[position + 1:]

def mask_full(original_seq, positions,replacement_seq="<mask>"):
    """
    Replace all amino acids at specified positions in the original sequence with a replacement sequence.
    """
    for pos in positions:
        original_seq = replace_at_position(original_seq, pos, replacement_seq)
    return original_seq

def main():
    p = argparse.ArgumentParser(description="NT → AA → DMS → ESMC pipeline")
    
    p.add_argument(
        "--model_name",
        default="esmc_600m",
        help="Name of the ESMC model to load (e.g. esmc_600m, esmc_60m)"
    )

    p.add_argument(
        "--output_dir",
        required=True,
        help="Directory for outputs  \
        Outputs will be written to this dir."
    )

    p.add_argument(
        "--wt_aa_sequence",
        required=True,
        help="String of the wild type amino acid sequence"
    )

    p.add_argument(
        "--file_basename",
        required=True,
        help="Prefix for output file basename", 
    )

    p.add_argument(
        "--dms_input_path",
        required=True,
        help="file path to dms dataframe csv"
    )

    args = p.parse_args()

    # Basic Setup

    output_dir = args.output_dir
    basename = args.file_basename

    dms_input = pd.read_csv(args.dms_input_path)
    mut_positions = dms_input["position_1_idx"].unique().tolist()

    model = args.model_name

    client = ESMC.from_pretrained(model).to("cpu")
    token_mapping = client.tokenizer.vocab
    
    input_aa = args.wt_aa_sequence.upper()

    # Compute wt_marginal probabilities
    protein = ESMProtein(sequence=input_aa)
    protein_tensor = client.encode(protein)
    logits_output = client.logits(
    protein_tensor, LogitsConfig(sequence=True, return_embeddings=True)
    )
    with torch.no_grad():
        token_probs = torch.log_softmax(logits_output.logits.sequence, dim=-1)

    new_line=[]
    for i in mut_positions:
        aa = input_aa[i-1]
        print(aa)
        log_wt = token_probs[0,i,token_mapping[aa]] # remember bos token.
        for j in AMINO_ACIDS:
            log_mut=token_probs[0,i,token_mapping[j]]
            new_line.append({"mutant" : f"{aa}{i}{j}",
                            "position_1_idx":i,
                            f"{model}_wt_marginal": float(log_mut - log_wt),
                            f"{model}_wt_logp": float(log_mut)})
    wt_marg_mutant_df = pd.DataFrame(new_line)
    wt_output_path = os.path.join(output_dir, f"predictions_esmc_wt_marginal.csv")
    wt_marg_mutant_df.to_csv(wt_output_path, index=False)

    # run with single masked input
    new_line=[]
    for i in mut_positions:
        masked_input = replace_at_position(input_aa, i-1, "<mask>")
        print(masked_input)
        protein = ESMProtein(sequence=masked_input)
        protein_tensor = client.encode(protein)
        logits_output = client.logits(
        protein_tensor, LogitsConfig(sequence=True, return_embeddings=True)
        )

        with torch.no_grad():
            token_probs = torch.log_softmax(logits_output.logits.sequence, dim=-1)


        aa = input_aa[i-1]
        log_wt = token_probs[0,i,token_mapping[aa]] # remember bos token.
        for j in AMINO_ACIDS:
            log_mut=token_probs[0,i,token_mapping[j]]
            new_line.append({"mutant" : f"{aa}{i}{j}",
                            "position_1_idx":i,
                            f"{model}_single_mask_marginal": float(log_mut - log_wt),
                            f"{model}_single_mask_logp": float(log_mut)})
    single_mutant_df = pd.DataFrame(new_line)
    esmc_single_masked_output_path = os.path.join(output_dir, f"predictions_esmc_single_mask_marginal.csv")
    single_mutant_df.to_csv(esmc_single_masked_output_path, index=False)
    
    # run with full masked_input
    full_masked_input = mask_full(input_aa, mut_positions, replacement_seq="<mask>")
    print(full_masked_input)
    protein = ESMProtein(sequence=full_masked_input)
    protein_tensor = client.encode(protein)
    logits_output = client.logits(
    protein_tensor, LogitsConfig(sequence=True, return_embeddings=True)
    )

    with torch.no_grad():
        token_probs = torch.log_softmax(logits_output.logits.sequence, dim=-1)

    new_line=[]
    for i in mut_positions:
        aa = input_aa[i-1]
        print(aa)
        log_wt = token_probs[0,i,token_mapping[aa]] # remember bos token.
        for j in AMINO_ACIDS:
            log_mut=token_probs[0,i,token_mapping[j]]
            new_line.append({"mutant" : f"{aa}{i}{j}",
                            "position_1_idx":i,
                            f"{model}_full_mask_marginal": float(log_mut - log_wt),
                            f"{model}_full_mask_logp": float(log_mut)})
    full_mutant_df = pd.DataFrame(new_line)
    esmc_fullmask_output_path = os.path.join(output_dir, f"predictions_esmc_full_mask_marginal.csv")
    full_mutant_df.to_csv(esmc_fullmask_output_path, index=False)

if __name__ == "__main__":
    main()
