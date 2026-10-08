# code has some adaptations from the glm2 repository
import re
import os
import argparse
import numpy as np
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from config import MODEL_CACHE
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer, AutoModelForMaskedLM
model = AutoModelForMaskedLM.from_pretrained('tattabio/gLM2_650M', torch_dtype=torch.bfloat16, trust_remote_code=True).cuda()
tokenizer = AutoTokenizer.from_pretrained('tattabio/gLM2_650M', trust_remote_code=True)

AA_TOKENS = tuple(range(4,24))


def glm2_logits(input_file, output_dir, dms_input_path, protein_sequence, protein_index=0):

    with open(input_file, "r") as f:
        sequence = f.read().strip()
        print(sequence)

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

    
    protein_embeddings_path = os.path.join(output_dir, f"glm2_protein_embeddings_segment_{protein_index}.npy")
    
        # Just save the embedding for the selected protein_index
    protein_emb = all_protein_embeddings[protein_index]

    np.save(protein_embeddings_path, protein_emb)

    token_mapping = dict([(letter, idx-4) for letter, idx in sorted_vocab[4:24]])

    dms_df = pd.read_csv(dms_input_path)
    print(len(all_protein_embeddings))
    print(all_protein_embeddings)

    num_segments = len(all_protein_embeddings)
    print(f"Number of protein segments detected: {num_segments}")

    if num_segments == 0:
        print("No protein segments found in sequence, exiting.")
        return

    if protein_index >= num_segments:
        raise ValueError(f"--protein_index {protein_index} is out of range (max {num_segments-1})")
    
    # Select the user-specified protein segment
    selected_probs = all_protein_embeddings[protein_index]
    token_probs = np.log(selected_probs)  # shape [seg_len, 20]

    # Decode tokens
    tokens = tokenizer.convert_ids_to_tokens(input_ids)

    # Get argmax AA predictions at each position in protein segment
    aa_vocab = list(token_mapping.keys())  # ['A','C','D',...]
    predicted_idx = np.argmax(selected_probs, axis=1)  # [seg_len]
    predicted_aa = [aa_vocab[i] for i in predicted_idx]

    # Now compare with original sequence
    num_mismatches = 0
    for i, (seq_aa, pred_aa) in enumerate(zip(protein_sequence, predicted_aa)):
        print(f"Pos {i+1:3d} | Seq: {seq_aa} | Model argmax: {pred_aa} | Match: {seq_aa==pred_aa}")
        if seq_aa != pred_aa:
            print("Warning: mismatch at position", i+1)
            num_mismatches += 1
    
    print(f"Total mismatches: {num_mismatches} out of {len(protein_sequence)} {(num_mismatches/len(protein_sequence))*100}%")

    # Convert token_probs into DataFrame
    # token_probs has shape [seq_len, 20] where columns correspond to amino acids in AA_TOKENS order
    aa_vocab = list(token_mapping.keys())  # ['A','C','D','E',...,'Y']
    seq_len = token_probs.shape[0]

    # Create DataFrame: rows = amino acids, columns = positions
    token_probs_df = pd.DataFrame(token_probs.T, index=aa_vocab, columns=[f"pos_{i+1}" for i in range(seq_len)])

    # (Optional) Save for inspection
    token_probs_path = os.path.join(output_dir, f"glm2_token_probs_segment_{protein_index}.csv")
    token_probs_df.to_csv(token_probs_path)

    print(f"Token probability DataFrame saved to {token_probs_path}")

    # You can now sort each position’s column to get top predictions:
    top3_dict = {
        col: token_probs_df[col].sort_values(ascending=False).index[:3].tolist()
        for col in token_probs_df.columns
    }

    # Compare top-3 to wild-type
    wt_seq = list(protein_sequence)
    wt_in_top3 = []
    for i, col in enumerate(token_probs_df.columns):
        top3 = top3_dict[col]
        wt_aa = wt_seq[i]
        wt_in_top3.append(wt_aa in top3)
        print(f"Pos {i+1:3d} | WT: {wt_aa} | Top3: {top3} | In top3: {wt_aa in top3}")

    print(f"\nWT is in top 3 for {np.mean(wt_in_top3)*100:.1f}% of positions")

    

    new_line = []
    # calculate the wild type marginal probabilities and the log probabilities
    for index, row in dms_df.iterrows():
        pos = row["position_1_idx"] - 1
        wt_aa = row["mutant"][0]
        mut_aa = row["mutant"][-1]
        log_wt = token_probs[pos, token_mapping[wt_aa]] # remember bos token.
        log_mut= token_probs[pos, token_mapping[mut_aa]]
        new_line.append({"mutant" : f"{wt_aa}{pos+1}{mut_aa}",
                        "position_1_idx":pos+1,
                        f"glm2_650m_wt_marginal": float(log_mut - log_wt),
                        "glm2_650m_wt_logp": float(log_mut)})
    wt_marg_mutant_df = pd.DataFrame(new_line)
    wt_output_path = os.path.join(output_dir, f"predictions_glm2_wt_marginal_segment_{protein_index}.csv")
    wt_marg_mutant_df.to_csv(wt_output_path, index=False)
    return



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Retrieve logits and marginal scores for amino acid mutations at specific positions in a sequence using gLM2.")
    parser.add_argument("--input_file", type=str, required=True, help="Path to the input text file. Should already be formatted correctly")
    parser.add_argument("--output_dir", type=str,required=True, help="Path to the output file to save results.")
    parser.add_argument("--dms_input_path", type=str, required=True, help="Path to the DMS input file for mutation strings.")
    parser.add_argument("--protein_index", type=int, default=0, help="Index of the protein segment to analyze (default: 0).")
    parser.add_argument("--protein_sequence", type=str, required=True, help="Provide the protein sequence to ensure correct parsing and checking.")
    
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    glm2_logits(args.input_file, args.output_dir, args.dms_input_path, args.protein_sequence, args.protein_index,)