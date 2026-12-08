# script is adapted from:
# Copyright (c) Meta Platforms, Inc. and affiliates.
import argparse
import pathlib
import string
import os
import sys

# Imported for its side effect: config sets TORCH_HOME to MODEL_CACHE, which
# is where pretrained.load_model_and_alphabet looks for the checkpoint. Must
# precede the esm import.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from config import MODEL_CACHE

import torch

from esm import Alphabet, FastaBatchedDataset, ProteinBertModel, pretrained, MSATransformer
import pandas as pd
from tqdm import tqdm
from Bio import SeqIO
import itertools
from typing import List, Tuple
import numpy as np
import os


def remove_insertions(sequence: str) -> str:
    """ Removes any insertions into the sequence. Needed to load aligned sequences in an MSA. """
    # This is an efficient way to delete lowercase characters and insertion characters from a string
    deletekeys = dict.fromkeys(string.ascii_lowercase)
    deletekeys["."] = None
    deletekeys["*"] = None

    translation = str.maketrans(deletekeys)
    return sequence.translate(translation)


def read_msa(filename: str, nseq: int) -> List[Tuple[str, str]]:
    """ Reads the first nseq sequences from an MSA file, automatically removes insertions.
    
    The input file must be in a3m format (although we use the SeqIO fasta parser)
    for remove_insertions to work properly."""

    msa = [
        (record.description, remove_insertions(str(record.seq)))
        for record in itertools.islice(SeqIO.parse(filename, "fasta"), nseq)
    ]
    return msa


def create_parser():
    parser = argparse.ArgumentParser(
        description="Label a deep mutational scan with predictions from an ensemble of ESM-1v models."  # noqa
    )

    # fmt: off
    parser.add_argument(
        "--model-location",
        type=str,
        help="PyTorch model file OR name of pretrained model to download (see README for models)",
        nargs="+",
    )
    parser.add_argument(
        "--sequence",
        type=str,
        help="Base sequence to which mutations were applied",
    )
    parser.add_argument(
        "--dms-input",
        type=pathlib.Path,
        help="CSV file containing the deep mutational scan",
    )
    parser.add_argument(
        "--mutation-col",
        type=str,
        default="mutant",
        help="column in the deep mutational scan labeling the mutation as 'AiB'"
    )
    parser.add_argument(
        "--offset-idx",
        type=int,
        default=0,
        help="Offset of the mutation positions in `--mutation-col`"
    )
    parser.add_argument(
        "--scoring-strategy",
        type=str,
        default="wt-marginals",
        choices=["wt-marginals", "pseudo-ppl", "masked-marginals"],
        help=""
    )
    parser.add_argument(
        "--msa-path",
        type=pathlib.Path,
        help="path to MSA in a3m format (required for MSA Transformer)"
    )
    parser.add_argument(
        "--msa-samples",
        type=int,
        default=400,
        help="number of sequences to select from the start of the MSA"
    )

    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory for outputs  \
        Outputs will be written to this dir."
    )


    # fmt: on
    parser.add_argument("--nogpu", action="store_true", help="Do not use GPU even if available")
    return parser


def main(args):
    # Load the deep mutational scan
    msa_name = args.msa_path.stem
    df = pd.read_csv(args.dms_input)
    AMINO_ACIDS = ["A", "C", "D", "E", "F", "G", "H", "I", "K", "L", "M", "N", "P", "Q", "R", "S", "T", "V", "W", "Y"]
    # inference for each model
    for model_location in args.model_location:
        print(f"starting {model_location} predictions")
        model, alphabet = pretrained.load_model_and_alphabet(model_location)
        token_mapping = alphabet.tok_to_idx
        model.eval()

        batch_converter = alphabet.get_batch_converter()

        if isinstance(model, MSATransformer):
            data = [read_msa(args.msa_path, args.msa_samples)]
            assert (
                args.scoring_strategy == "masked-marginals"
            ), "MSA Transformer only supports masked marginal strategy"

            batch_labels, batch_strs, batch_tokens = batch_converter(data)
            

            print(batch_tokens.shape)
            print(args.model_location)

            batch_tokens_masked = batch_tokens.clone()
            for i in df["position_1_idx"].unique().tolist():
                batch_tokens_masked[0, 0, i] = alphabet.mask_idx  # mask out first sequence
            
            with torch.no_grad():
                token_probs = torch.log_softmax(
                    model(batch_tokens_masked)["logits"], dim=-1
                    )
            print(token_probs.shape)
            
            new_lines=[]
            for i in df["position_1_idx"].unique().tolist():
                aa = args.sequence[i-1]
                log_wt = token_probs[0,0, i, token_mapping[aa]] # remember bos token.
                print(log_wt)
                for j in AMINO_ACIDS:
                    log_mut=token_probs[0, 0, i, token_mapping[j]]
                    print(log_mut)
                    new_lines.append({"mutant" : f"{aa}{i}{j}",
                                    "position_1_idx":i,
                                    f"{model_location}_{msa_name}_full_mask_marginal" : float(log_mut - log_wt),
                                    f"{model_location}_{msa_name}_full_mask_logp" : float(log_mut)})
            single_mutant_df = pd.DataFrame(new_lines)
            
            single_mutant_df.to_csv(os.path.join(args.output_dir, f"predictions_{model_location}_{msa_name}_full_mask.csv"), index=False)

        else:
            print("script only for MSA transformer")



if __name__ == "__main__":
    parser = create_parser()
    args = parser.parse_args()
    main(args)
