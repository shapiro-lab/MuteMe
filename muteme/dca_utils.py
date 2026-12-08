import numpy as np
import pandas as pd


AA_LIST =  ['A', 'R', 'N', 'D', 'C', 'E', 'Q', 'G', 'H', 'I', 'L', 'K', 'M', 'F', 'P', 'S', 'T', 'W', 'Y', 'V', "-"]

AA_TO_INDEX = {aa: i for i, aa in enumerate(AA_LIST)}


def load_a3m(a3m_path):
    """Loads A3M and strips lowercase (insertions), returns list of sequences."""
    seqs = []
    with open(a3m_path, "r") as f:
        for line in f:
            if line.startswith(">"):
                continue
            # remove lowercase insertion characters
            seq = ''.join(c for c in line.strip() if (c.isupper() and c != '.') or c == '-')

            seqs.append(seq)
    return seqs

def seqs_to_matrix(seqs):
    """Convert list of sequences to integer matrix M x L."""
    M = len(seqs)
    L = len(seqs[0])
    mat = np.zeros((M, L), dtype=np.int8)
    for i, seq in enumerate(seqs):
        for j, aa in enumerate(seq):
            mat[i, j] = AA_TO_INDEX.get(aa, 20)  # add an gap if aa not found
    return mat

def single_frequency_matrix(seq_mat):
    """
    seqs: list of equal-length aligned sequences (after cleaning)
    returns: 21 x L frequency matrix (numpy array)
    """

    M, L = seq_mat.shape
    freq = np.zeros((21, L), dtype=float)

    for a in range(21):
        freq[a] = np.mean(seq_mat == a, axis=0)

    return freq

def pairwise_frequency_matrix(seq_matrix):
    """
    Vectorized 21 x 21 x L x L pairwise frequency matrix.
    """
    M, L = seq_matrix.shape
    
    # One-hot encode: M x L x 21
    onehot = np.eye(21, dtype=np.float32)[seq_matrix]  # broadcast
    pair_freq = np.einsum("mia,mjb->abij", onehot, onehot) / M

    return pair_freq


def correlation_2_site(single_freq, pair_freq):
    """Calculate the 2-site correlation matrix from single and pairwise frequency matrices."""

    return pair_freq - single_freq[:, None, :, None] * single_freq[None, :, None, :]


def compute_sequence_weights(seq_mat, theta=0.8):
    """
    Compute sequence weights using sequence-identity threshold theta.
    Returns weights (M,) and Meff.
    """
    M, L = seq_mat.shape
    # identity matrix: M x M (fraction of identical positions)
    same = (seq_mat[:, None, :] == seq_mat[None, :, :])
    ident = same.mean(axis=2)          # M x M
    counts = (ident >= theta).sum(axis=1)  # m_a
    weights = 1.0 / counts
    Meff = weights.sum()
    return weights, Meff

def weighted_single_frequency_matrix(seq_mat, weights, Meff):
    """
    seqs: list of equal-length aligned sequences (after cleaning)
    weights: sequence weights (M,)
    returns: 21 x L weighted frequency matrix (numpy array)
    """

    M, L = seq_mat.shape
    freq = np.zeros((21, L), dtype=float)

    for a in range(21):
        freq[a] = np.dot(weights, (seq_mat == a))

    return freq / Meff

def weighted_pairwise_frequency_matrix(seq_matrix, weights, Meff):
    """
    Vectorized 21 x 21 x L x L weighted pairwise frequency matrix.
    """
    M, L = seq_matrix.shape
    
    # One-hot encode: M x L x 21
    onehot = np.eye(21, dtype=np.float32)[seq_matrix]  # broadcast
    weighted_onehot = onehot * weights[:, None, None]  # M x L x 21
    pair_freq = np.einsum("mia,mjb->abij", weighted_onehot, onehot) / Meff

    return pair_freq






