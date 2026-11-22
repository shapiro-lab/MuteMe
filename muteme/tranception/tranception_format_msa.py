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

VALID_A3M_CHARS = frozenset("ACDEFGHIKLMNPQRSTVWYBJXZUO-")

def clean_a3m(infile, outfile):
    """Clean an .a3m alignment for Tranception retrieval scoring.
    """
    records = []
    with open(infile) as f_in:
        for raw in f_in:
            line = raw.rstrip()
            if line.startswith(">"):
                records.append([line, ""])
            elif records:
                records[-1][1] += "".join(c for c in line if c in VALID_A3M_CHARS)
        if not records:
            raise ValueError(f"No sequences found in {infile}")

        query = records[0][1]
        width = len(query)
        if width == 0:
            raise ValueError(f"Query sequence in {infile} is empty after cleaning")

        seen, dropped, renamed = {}, [], 0
        with open(outfile, "w") as f_out:
            f_out.write(f">query/1-{width}\n{query}\n")
            for header, seq in records[1:]:
                if len(seq) != width:
                    dropped.append((header[:70], len(seq)))
                    continue
                n = seen.get(header, 0)
                seen[header] = n + 1
                if n:                      # process_msa_data keys on the header and
                    header = f"{header}__dup{n}"   # would merge duplicates into one
                    renamed += 1                   # oversized sequence
                f_out.write(f"{header}\n{seq}\n")

        print(f"[muteme] clean_a3m: {os.path.basename(infile)} -> width {width}, "
            f"{sum(seen.values()) + 1} sequences written")
        if renamed:
            print(f"[muteme]   renamed {renamed} duplicate header(s) "
                "(process_msa_data would otherwise merge them)")
        if dropped:
            shown = ", ".join(f"{h} (width {w})" for h, w in dropped[:3])
            print(f"[muteme]   dropped {len(dropped)} sequence(s) != width {width}: {shown}"
                f"{' ...' if len(dropped) > 3 else ''}")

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




