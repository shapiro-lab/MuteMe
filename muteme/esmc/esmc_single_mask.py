import argparse
import sys
import os
import pandas as pd

# Get the absolute path to the muteme directory
muteme_path = "/resnick/groups/shapirolab/jkwon/MuteMe/muteme"

# Add the parent directory of muteme to sys.path
sys.path.append(os.path.abspath(muteme_path))

from muteme import MuteMe

from esm.models.esm3 import ESM3
from esm.sdk.api import ESMProtein, GenerationConfig
from esm.sdk.experimental import ESM3GuidedDecoding, GuidedDecodingScoringFunction

from esm.models.esmc import ESMC
from esm.sdk.api import ESMProtein, LogitsConfig

from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

import torch

AMINO_ACIDS = ["A", "C", "D", "E", "F", "G", "H", "I", "K", "L", "M", "N", "P", "Q", "R", "S", "T", "V", "W", "Y"]

def mask_met(sequence):
    sequence = sequence.upper()[1:]
    return "M" + sequence.replace('M', '<mask>')

def replace_at_position(original_seq, position, replacement_seq):
    return original_seq[:position] + replacement_seq + original_seq[position + 1:]


def main():
    p = argparse.ArgumentParser(description="NT → AA → DMS → ESMC pipeline")
    p.add_argument(
        "--mask-option",
        required=True,
        help="Single Mask or Full Mask Marginal"
    )
    p.add_argument(
        "--base-dir",
        required=True,
        help="Directory named <basename> containing <basename>.fasta. \
Outputs will be written to <basename>_aa.fasta and <basename>_dms_input.csv inside this dir."
    )
    p.add_argument(
        "--input-fasta-path",
        required=True,
        help="Path for the input nucleotide sequence"
    )
    p.add_argument(
        "--dms-input-path",
        required=True,
        help="Path for the dms input"
    )
    p.add_argument(
        "--codon-dict",
        required=True,
        help="Path to codon_dict.pkl"
    )
    p.add_argument(
        "--model_name",
        default="esmc_600m",
        help="Name of the ESMC model to load (e.g. esmc_600m, esmc_60m)"
    )
    args = p.parse_args()

    mask_option = args.mask_option

    if (mask_option == "single"):

        base_dir = args.base_dir
        basename = os.path.basename(os.path.normpath(base_dir))

        input_aa_fasta = os.path.join(base_dir, f"{basename}_aa.fasta")
        dms_input_path  = args.dms_input_path
        esmc_single_masked_output_path = os.path.join(base_dir, f"{basename}_esmc_single_masked_marginal.csv")
        
        input_fasta_path = args.input_fasta_path
        model = args.model_name

        # Translate Input NT sequence to AA sequence 

        records = SeqIO.parse(input_fasta_path, "fasta")
        translated_records = []

        for record in records:
            translated_seq = record.seq.translate(to_stop=True)
            translated_record = SeqRecord(
                translated_seq,
                id=record.id,
                description="translated"
            )
            translated_records.append(translated_record)

        SeqIO.write(translated_records, input_aa_fasta, "fasta")

        # Generate DMS Input 

        with open(input_fasta_path, "r") as f:
            lines = f.readlines()

        # remove header (first line) and join sequence lines into a single string
        input_sequence = "".join(line.strip() for line in lines if not line.startswith(">"))

        input_muteme = MuteMe(input_sequence)

        mut_pos = input_muteme.identify_aa_fragments('M')

        dms_input=pd.read_csv(dms_input_path)
        met_positions = dms_input["position_1_idx"].unique().tolist()

        # ESMC Setup

        aa = SeqIO.read(input_aa_fasta, "fasta")
        aa_seq = str(aa.seq)
        protein = ESMProtein(sequence=aa_seq)
        client = ESMC.from_pretrained(model).to("cpu") # or "cuda"
        token_mapping = client.tokenizer.vocab
        protein_tensor = client.encode(protein)
        logits_output = client.logits(
        protein_tensor, LogitsConfig(sequence=True, return_embeddings=True)
        )
        print(logits_output.logits, logits_output.embeddings)

        # masking
        masked = mask_met(aa_seq)

        # Full Mask

        new_line=[]
        for i in met_positions:
            masked_rfp = replace_at_position(aa_seq, i-1, "<mask>")
            print(masked_rfp)
            protein = ESMProtein(sequence=masked_rfp)
            protein_tensor = client.encode(protein)
            logits_output = client.logits(
            protein_tensor, LogitsConfig(sequence=True, return_embeddings=True)
            )
            with torch.no_grad():
                token_probs = torch.log_softmax(logits_output.logits.sequence, dim=-1)


            aa = aa_seq[i-1]
            log_wt = token_probs[0,i,token_mapping[aa]] # remember bos token.
            for j in AMINO_ACIDS:
                log_mut=token_probs[0,i,token_mapping[j]]
                new_line.append({"mutant" : f"{aa}{i}{j}",
                                "position_1_idx":i,
                            f"{model}_masked_marginal": float(log_mut - log_wt)})
        single_mutant_df = pd.DataFrame(new_line)
        single_mutant_df.to_csv(esmc_single_masked_output_path)
    elif (mask_option == "full"):
        base_dir = args.base_dir
    basename = os.path.basename(os.path.normpath(base_dir))

    input_aa_fasta = os.path.join(base_dir, f"{basename}_aa.fasta")
    dms_save_path  = os.path.join(base_dir, f"{basename}_dms_input.csv")
    esmc_fullmask_output_path = os.path.join(base_dir, f"{basename}_esmc_full_masked_marginal.csv")
    
    input_fasta_path = args.input_fasta_path
    model = args.model_name

    # Translate Input NT sequence to AA sequence 

    records = SeqIO.parse(input_fasta_path, "fasta")
    translated_records = []

    for record in records:
        translated_seq = record.seq.translate(to_stop=True)
        translated_record = SeqRecord(
            translated_seq,
            id=record.id,
            description="translated"
        )
        translated_records.append(translated_record)

    SeqIO.write(translated_records, input_aa_fasta, "fasta")

    # Generate DMS Input 

    with open(input_fasta_path, "r") as f:
        lines = f.readlines()

    # remove header (first line) and join sequence lines into a single string
    input_sequence = "".join(line.strip() for line in lines if not line.startswith(">"))

    input_muteme = MuteMe(input_sequence)

    mut_pos = input_muteme.identify_aa_fragments('M')
    input_muteme.make_dms_input(mut_pos[1:], dms_save_path)

    dms_input=pd.read_csv(dms_save_path)
    met_positions = dms_input["position_1_idx"].unique().tolist()

    # ESMC Setup

    aa = SeqIO.read(input_aa_fasta, "fasta")
    aa_seq = str(aa.seq)
    protein = ESMProtein(sequence=aa_seq)
    client = ESMC.from_pretrained(model).to("cpu") # or "cuda"
    token_mapping = client.tokenizer.vocab
    protein_tensor = client.encode(protein)
    logits_output = client.logits(
    protein_tensor, LogitsConfig(sequence=True, return_embeddings=True)
    )
    print(logits_output.logits, logits_output.embeddings)

    # masking
    masked = mask_met(aa_seq)

    # Full Mask
    full_masked = mask_met(aa_seq)
    print(full_masked)
    protein = ESMProtein(sequence=full_masked)
    protein_tensor = client.encode(protein)
    logits_output = client.logits(
    protein_tensor, LogitsConfig(sequence=True, return_embeddings=True)
    )
    with torch.no_grad():
        token_probs = torch.log_softmax(logits_output.logits.sequence, dim=-1)

    new_line=[]
    for i in met_positions:
        aa = aa_seq[i-1]
        print(aa)
        log_wt = token_probs[0,i,token_mapping[aa]] # remember bos token.
        for j in AMINO_ACIDS:
            log_mut=token_probs[0,i,token_mapping[j]]
            new_line.append({"mutant" : f"{aa}{i}{j}",
                            "position_1_idx":i,
                            f"{model}_masked_marginal_full": float(log_mut - log_wt)})
    full_mutant_df = pd.DataFrame(new_line)
    full_mutant_df.to_csv(esmc_fullmask_output_path)

if __name__ == "__main__":
    main()
