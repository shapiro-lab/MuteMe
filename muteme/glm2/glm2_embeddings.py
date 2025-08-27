# code has some adaptations from the glm2 repository
import re
import os
import argparse
import numpy as np
os.environ['TRANSFORMERS_CACHE'] = 'resnick/groups/shapirolab/idev/packages/model_cache'


import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer, AutoModelForMaskedLM
model = AutoModelForMaskedLM.from_pretrained('tattabio/gLM2_650M', torch_dtype=torch.bfloat16, trust_remote_code=True).cuda()
tokenizer = AutoTokenizer.from_pretrained('tattabio/gLM2_650M', trust_remote_code=True)

AA_TOKENS = tuple(range(4,24))


def glm2_logits(input_file, output_dir, dms_input_path):
    #load the input sequence 
    with open(input_file, "r") as f:
        input_lines = [line.upper() for line in f.readlines()]

    # figure out what the segments are
    segments = re.split(r'(<[+-]>)', input_lines[0])

    updated_segments = []
    for i in segments:
        if set(i).issubset({"A", "T", "C", "G"}):
            print("Nucleotide segment:", i)
            updated_segments.append(i.lower())
            continue
        updated_segments.append(i)

    sequence = "".join(updated_segments)


    formatted_seq_path =os.path.join(output_dir, "formatted_input_sequence.txt")
    with open(formatted_seq_path, "w") as f:
        f.write(sequence)


    # Encode the sequence
    encodings = tokenizer([sequence], return_tensors='pt')
    input_ids = encodings["input_ids"][0]
    
    # Extract embeddings.
    with torch.no_grad():
        embeddings = model(encodings.input_ids.cuda(), output_hidden_states=True)

    # Save the full embedding to file 
    full_embedding_path = os.path.join(output_dir, "glm2_embedding_full.pt")
    torch.save(embeddings, full_embedding_path)

    # save the full embeddings to numpy file
    full_embedding_np_path = os.path.join(output_dir, "glm2_embedding_full.npy")
    np.save(full_embedding_np_path, embeddings.logits.cpu().to(dtype=torch.float32).numpy(), allow_pickle=True)


    # now prepare to parse the embeddings
    # get the vocab dictionary
    vocab_dict = tokenizer.get_vocab()

    # Optionally, sort it by index (to get a list of tokens in vocab order)
    sorted_vocab = sorted(vocab_dict.items(), key=lambda x: x[1])

    NUC_TOKENS = tuple(range(29, 33)) # 4 nucleotides a,t,c,g
    AA_TOKENS = tuple(range(4,24)) # 20 amino acids
    NUM_TOKENS = len(AA_TOKENS) + len(NUC_TOKENS)
    all_tokens = NUC_TOKENS + AA_TOKENS
    num_tokens = len(all_tokens)

    tokens = tokenizer.convert_ids_to_tokens(input_ids)
    seqlen = input_ids.shape[0]
    # [seqlen, 1, seqlen, 1].
    is_nuc_pos = torch.isin(input_ids, torch.tensor(NUC_TOKENS))#.view(-1, 1, 1, 1).repeat(1, 1, seqlen, 1)
    # [1, num_tokens, 1, num_tokens].
    is_nuc_token = torch.isin(torch.tensor(all_tokens), torch.tensor(NUC_TOKENS)).view(1, -1, 1, 1).repeat(1, 1, 1, num_tokens)
    # [seqlen, 1, seqlen, 1].
    is_aa_pos = torch.isin(input_ids, torch.tensor(AA_TOKENS)).view(-1, 1, 1, 1).repeat(1, 1, seqlen, 1)
    # [1, num_tokens, 1, num_tokens].
    is_aa_token = torch.isin(torch.tensor(all_tokens), torch.tensor(AA_TOKENS)).view(1, -1, 1, 1).repeat(1, 1, 1, num_tokens)

    logits = embeddings.logits  # shape [1, seq_len, vocab_size]
    is_aa_flags = is_aa_pos[:, 0, 0, 0].bool()  # flatten to [seq_len]
    transitions = is_aa_flags.int().diff().cpu()

    # Find where transitions occur
    start_positions = (transitions == 1).nonzero(as_tuple=True)[0] + 1
    end_positions = (transitions == -1).nonzero(as_tuple=True)[0] + 1

    # Handle edge cases: start or end of sequence is inside a segment
    if is_aa_flags[0]:
        start_positions = torch.cat((torch.tensor([0]), start_positions))
    if is_aa_flags[-1]:
        end_positions = torch.cat((end_positions, torch.tensor([len(is_aa_flags)])))

    # Collect per-segment logits
    all_protein_embeddings = []
    for start_pos, end_pos in zip(start_positions, end_positions):
        segment_logits = logits[0, start_pos:end_pos, AA_TOKENS]  # [seg_len, 20]
        segment_probs = torch.softmax(segment_logits, dim=1)  # [seg_len, 20]
        all_protein_embeddings.append(segment_probs.detach().cpu().to(dtype=torch.float32).numpy())

    
    protein_embeddings_path = os.path.join(output_dir, "glm2_protein_embeddings.npy")
    
    np.save(protein_embeddings_path, all_protein_embeddings, allow_pickle=True)

    token_mapping = dict([(letter, idx-4) for letter, idx in sorted_vocab[4:24]])

    dms_df = pd.read_csv(dms_input_path)
    print(len(all_protein_embeddings))
    if len(all_protein_embeddings) ==  1:
        token_probs = np.log(all_protein_embeddings)
        new_line = []
        # calculate the wild type marginal probabilities and the log probabilities
        for index, row in dms_df.iterrows():
            pos = row["position_1_idx"] - 1
            wt_aa = row["mutant"][0]
            mut_aa = row["mutant"][-1]
            log_wt = token_probs[0, pos, token_mapping[wt_aa]] # remember bos token.
            log_mut= token_probs[0, pos, token_mapping[mut_aa]]
            new_line.append({"mutant" : f"{wt_aa}{pos+1}{mut_aa}",
                            "position_1_idx":pos+1,
                            f"glm2_650m_wt_marginal": float(log_mut - log_wt),
                            "glm2_650m_wt_logp": float(log_mut)})
        wt_marg_mutant_df = pd.DataFrame(new_line)
        wt_output_path = os.path.join(output_dir, f"predictions_glm2_wt_marginal.csv")
        wt_marg_mutant_df.to_csv(wt_output_path, index=False)
        return



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Retrieve logits and marginal scores for amino acid mutations at specific positions in a sequence using gLM2.")
    parser.add_argument("--input_file", type=str, required=True, help="Path to the input text file.")
    parser.add_argument("--output_dir", type=str,required=True, help="Path to the output file to save results.")
    parser.add_argument("--dms_input_path", type=str, required=True, help="Path to the DMS input file for mutation strings.")
    
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    glm2_logits(args.input_file, args.output_dir, args.dms_input_path)