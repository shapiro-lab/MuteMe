"""Code is adapted from https://github.com/OATML-Markslab/Tranception/blob/main"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from config import TRANCEPTION_DIR
if not os.path.isdir(TRANCEPTION_DIR):
    raise FileNotFoundError(f"Tranception not found at {TRANCEPTION_DIR}; set path in config.py")
sys.path.append(TRANCEPTION_DIR)

from tranception.utils.msa_utils import *

import argparse
import pandas as pd

from Bio import SeqIO


def clean_a3m(infile, outfile):
    """
    Clean an .a3m alignment for Tranception.

    Lowercase insertion characters are removed and sequences are uppercased.
    The first record is renamed to ``query/1-N``, where N is the query length.
    Each sequence must be on a single line.

    Parameters
    ----------
    infile : str
        Path to the input .a3m file.
    outfile : str
        Path to write the cleaned alignment in FASTA format.
    """
    with open(infile) as f_in:
        lines = f_in.readlines()

    with open(outfile, "w") as f_out:
        # process the first sequence separately
        header, seq = lines[0], lines[1]
        seq = "".join([aa for aa in seq.strip() if not aa.islower()]).upper()
        f_out.write(f">query/1-{len(seq)}\n")
        f_out.write(seq + "\n")

        # process the rest as usual
        for line in lines[2:]:
            if line.startswith(">"):
                f_out.write(line)
            else:
                seq = "".join([aa for aa in line.strip() if not aa.islower()]).upper()
                f_out.write(seq + "\n")


def tranception_process_msa(file, weights_path, output_path, theta, thresh_sequence_frac_gaps, thresh_focus_cols_frac_gaps):
    """
    Prepare an MSA for Tranception scoring.

    Cleans the input .a3m, filters it with Tranception's ``MSA_processing``,
    and writes the processed alignment as name/sequence pairs. The intermediate
    cleaned file ``<basename>_cleaned.a3m`` is written to the output directory.

    Parameters
    ----------
    file : str
        Path to the input .a3m alignment.
    weights_path : str
        Path to the sequence-weights file, read or created by ``MSA_processing``.
    output_path : str
        Path to write the processed alignment.
    theta : float
        Sequence-identity threshold used for sequence weighting.
    thresh_sequence_frac_gaps : float
        Maximum fraction of gaps allowed in a sequence before it is removed.
    thresh_focus_cols_frac_gaps : float
        Maximum fraction of gaps allowed in a focus column.
    """
    
    msa_basename = os.path.basename(file).split(".a3m")[0]
    cleaned_file = os.path.join(os.path.dirname(output_path), f"{msa_basename}_cleaned.a3m")
    clean_a3m(file, cleaned_file)
    lengths = [len(str(rec.seq)) for rec in SeqIO.parse(cleaned_file, "fasta")]
    print(set(lengths))

    seqs = [str(rec.seq) for rec in SeqIO.parse(cleaned_file, "fasta")]
    lens = [len(s) for s in seqs]

    print("Lengths:", set(lens))
    for i, (name, s) in enumerate(zip([rec.id for rec in SeqIO.parse(cleaned_file, "fasta")], seqs)):
        print(i, name, len(s), s[:50])  # first 50 chars

    
    msa=MSA_processing(MSA_location=cleaned_file,
                theta=theta,
                use_weights=True,
                weights_location=weights_path,
                preprocess_MSA=True,
                threshold_sequence_frac_gaps=thresh_sequence_frac_gaps,
                threshold_focus_cols_frac_gaps=thresh_focus_cols_frac_gaps,
                remove_sequences_with_indeterminate_AA_in_focus_cols=True)
    print(len(msa.focus_cols))

    with open(output_path, "w") as out_f:
        for name, seq in msa.seq_name_to_sequence.items():
            out_f.write(f"{name}\n")
            out_f.write("".join(seq) + "\n")



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="prepare msas for tranception")
    parser.add_argument("--msa_input", type=str, required=True, help="Path to the input .a3m.")
    parser.add_argument("--weights_path", type=str, required=True, help="Path to the weights save file location.")
    parser.add_argument("--output_path", type=str, required=True, help="Path to the processed msa.")
    parser.add_argument("--theta", type=float, default=0.2, help="Theta value for MSA processing.")
    parser.add_argument("--thresh_sequence_frac_gaps", type=float, default=0.5, help="Threshold for sequence fraction of gaps.")
    parser.add_argument("--thresh_focus_cols_frac_gaps", type=float, default=0.3, help="Threshold for focus columns fraction of gaps.")    
    args = parser.parse_args()

    tranception_process_msa(args.msa_input, args.weights_path, args.output_path, args.theta, args.thresh_sequence_frac_gaps, args.thresh_focus_cols_frac_gaps)




