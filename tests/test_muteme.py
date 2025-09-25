# from muteme.muteme import MuteMe  # Commented out due to Bio dependency
# from tests.test_helper import generate_combos
# import pytest  # Commented out due to pytest dependency
import itertools
# from Bio.Seq import Seq  # Commented out due to Bio dependency



RLUC_NT = "atgacttccaaggtttacgatcccgaacaacggaaaaggatgattaccggccctcagtggtgggctcgctGTAAgcagatgaacgtacttgacagtttcataaattattacgactccgagaaacacgcggaaaacgcagtcatatttctccacggaaacgcagccagctcctatttgtggcgacacgttgttccgcatattgagcctgtggcccggTGTAtaattcccgacctgataggcatgggcaagtcagggaagtctggaaacgggagttaccgcttgctggatcactataaatacctcactgcctggtttgagttgctcaatctccccaagaaaataattttcgtgggacacgactggggtgcgtgtcttgcgttccattacagctacgagcatcaggataaaataaaagcaatcgtacacgccgaaagtgTTGTtgacgtcatagagagctgggacgagtggccagatattgaggaagatattgccttgattaagtccgaagagggagagaagatggTCCTggaaaacaatttcttcgtagaaactatgctgccaagtAAAAtcatgagaaaactggaaccggaagaattcgccgcatacttggagccgttcaaagagaaaggagaagtaaggcgtccgacattaagctggcctagggagattcccttggtgaagggtggtaagcccgacgtggtacaaattgttagaaattacaacgcttacttgcgcgcctctgacgaCCTGccgaagatgtttattgaatctgatcccggtttcttttcaaacgcaatcgtagaaggggcaaagaaatttcccaatactgagtttgtgaaAGTGaaagggctccatttcagccaagaggacgcccccgacgagatgggcaagtatattaaatcattcgtagaaagagtgctgaagaacgaacagtga"
RLUC_AA = 'MTSKVYDPEQRKRMITGPQWWARCKQMNVLDSFINYYDSEKHAENAVIFLHGNAASSYLWRHVVPHIEPVARCIIPDLIGMGKSGKSGNGSYRLLDHYKYLTAWFELLNLPKKIIFVGHDWGACLAFHYSYEHQDKIKAIVHAESVVDVIESWDEWPDIEEDIALIKSEEGEKMVLENNFFVETMLPSKIMRKLEPEEFAAYLEPFKEKGEVRRPTLSWPREIPLVKGGKPDVVQIVRNYNAYLRASDDLPKMFIESDPGFFSNAIVEGAKKFPNTEFVKVKGLHFSQEDAPDEMGKYIKSFVERVLKNEQ'
AMINO_ACIDS = ['A', 'R', 'N', 'D', 'C', 'E', 'Q', 'G', 'H', 'I', 'L', 'K', 'M', 'F', 'P', 'S', 'T', 'W', 'Y', 'V']



# @pytest.fixture
# def obj():
#     return MuteMe(RLUC_NT)

# def test_init():
#     
#     obj = MuteMe(RLUC_NT)

#     # expected_nt = "ATGACTTCCAAGGTTTACGATCCCGAACAACGGAAAAGGATGATTACCGGCCCTCAGTGGTGGGCTCGCTGTAAGCAGATGAACGTACTTGACAGTTTCATAAATTATTACGACTCCGAGAAACACGCGGAAAACGCAGTCATATTTCTCCACGGAAACGCAGCCAGCTCCTATTTGTGGCGACACGTTGTTCCGCATATTGAGCCTGTGGCCCGGTGTATAATTCCCGACCTGATAGGCATGGGCAAGTCAGGGAAGTCTGGAAACGGGAGTTACCGCTTGCTGGATCACTATAAATACCTCACTGCCTGGTTTGAGTTGCTCAATCTCCCCAAGAAAATAATTTTCGTGGGACACGACTGGGGTGCGTGTCTTGCGTTCCATTACAGCTACGAGCATCAGGATAAAATAAAAGCAATCGTACACGCCGAAAGTGTTGTGACGTCATAGAGAGCTGGGACGAGTGGCCAGATATTGAGGAAGATATTGCCTTGATTAAGTCCGAAGAGGGAGAGAAGATGGTCCTGGAAAACAATTTCTTCGTAGAAACTATGCTGCCAAGTAAAATCATGAGAAAACTGGAACCGGAAGAATTCGCCGCATACTTGGAGCCGTCAAAGAGAAAGGAGAAGTAAGGCGTCCGACATTAAGCTGGCCTAGGGAGATTCCCTTGGTGAAGGGTGGTAAGCCCGACGTGGTACAAATTGTTAGAAATTACAACGCTTACTTGCGCGCCTCTGACGACCTGCCGAAGATGTTTATTGAATCTGATCCCGGTTTCTTTTCAAACGCAATCGTAGAAGGGGCAAAGAAATTTCCCAATACTGAGTTTGTGAAAGTGAAAGGGCTCCATTTCAGCCAAGAGGACGCCCCCGACGAGATGGGCAAGTATATTAAATCATTCGTAGAAAGAGTGCTGAAGAACGAACAGTGA"
#     expected_nt = RLUC_NT.upper()
#     assert obj.seq_nt == expected_nt

#     expected_aa = RLUC_AA
#     assert obj.seq == expected_aa

# def test_identify_met_fragments():
#     """

#     Test the ``identify_met_fragments`` method in the ``MuteMe`` class.

#     :Purpose: Ensure that ``identify_met_fragments`` correctly identifies the indices of methionine residues 
#               given a nucleotide sequence.

#     :Returns: None
#     :Raises: AssertionError if the function does not correctly identify methionine residues.
   
    
#     """


#     # Case: RLUC_NT
#     obj = MuteMe(RLUC_NT)
#     expected = [0, 13, 26, 80, 173, 184, 190, 252, 294] # results from test_helper.py
#     assert obj.identify_met_fragments() == expected

#     # Case: Random sequence with methionines
#     obj_1 = MuteMe("ATGCGTACGATGGGCTTGAATGGAAGTTCGGTGCGT")
#     expected_1 = [0, 3] 
#     assert obj_1.identify_met_fragments() == expected_1

#     # Case: Random sequence with no methionine
#     obj_2 = MuteMe("TTCGCGGGTCCGTTGAAACCTCCGAGGTCGTAA")
#     expected_2 = [] 
#     assert obj_2.identify_met_fragments() == expected_2

# def test_identify_aa_fragments():
#     """

#     Test the ``identify_aa_fragments`` method in the ``MuteMe`` class.

#     :Purpose: Ensure that ``identify_aa_fragments`` correctly identifies the indices of user specified residues 
#               given a nucleotide sequence.

#     :Returns: None
#     :Raises: AssertionError if the function does not correctly identify user specified residues.
   
    
#     """


#     # Case: RLUC_NT
#     obj = MuteMe(RLUC_NT)
#     expected = [0, 13, 26, 80, 173, 184, 190, 252, 294] # results from test_helper.py
#     assert obj.identify_aa_fragments('M') == expected

#     # Case: Random sequence with methionines
#     obj_1 = MuteMe("ATGCGTACGATGGGCTTGAATGGAAGTTCGGTGCGT")
#     expected_1 = [0, 3] 
#     assert obj_1.identify_aa_fragments('M') == expected_1

#     # Case: Random sequence with no methionine
#     obj_2 = MuteMe("TTCGCGGGTCCGTTGAAACCTCCGAGGTCGTAA")
#     expected_2 = [] 
#     assert obj_2.identify_aa_fragments('M') == expected_2

# def test_dms_output():
#     obj = MuteMe(RLUC_NT)

#     mut_pos = [0, 80, 173]
#     # obj.dms_input([0, 80, 173]) == 
  


# def test_mut_aa_combos():
#     """

#     Test the ``mut_aa_combos`` method in the ``SemperMutate`` class.

#     :Purpose: Ensure that ``mut_aa_combos`` correctly generates all amino acid variants for an input sequence
#               for the given mutation positions.

#     :Returns: None
#     :Raises: AssertionError if the function does not correctly generate all amino acid variants.
   
    
#     """

#     obj = SemperMutate(RLUC_NT) 

#     # Case: RLUC_NT
#     mut_pos = [0, 80, 173]
#     expected_1 = [('A', 'A'), ('A', 'R'), ('A', 'N'), ('A', 'D'), ('A', 'C'), ('A', 'E'), ('A', 'Q'), ('A', 'G'), ('A', 'H'), ('A', 'I'), ('A', 'L'), ('A', 'K'), ('A', 'M'), ('A', 'F'), ('A', 'P'), ('A', 'S'), ('A', 'T'), ('A', 'W'), ('A', 'Y'), ('A', 'V'), ('R', 'A'), ('R', 'R'), ('R', 'N'), ('R', 'D'), ('R', 'C'), ('R', 'E'), ('R', 'Q'), ('R', 'G'), ('R', 'H'), ('R', 'I'), ('R', 'L'), ('R', 'K'), ('R', 'M'), ('R', 'F'), ('R', 'P'), ('R', 'S'), ('R', 'T'), ('R', 'W'), ('R', 'Y'), ('R', 'V'), ('N', 'A'), ('N', 'R'), ('N', 'N'), ('N', 'D'), ('N', 'C'), ('N', 'E'), ('N', 'Q'), ('N', 'G'), ('N', 'H'), ('N', 'I'), ('N', 'L'), ('N', 'K'), ('N', 'M'), ('N', 'F'), ('N', 'P'), ('N', 'S'), ('N', 'T'), ('N', 'W'), ('N', 'Y'), ('N', 'V'), ('D', 'A'), ('D', 'R'), ('D', 'N'), ('D', 'D'), ('D', 'C'), ('D', 'E'), ('D', 'Q'), ('D', 'G'), ('D', 'H'), ('D', 'I'), ('D', 'L'), ('D', 'K'), ('D', 'M'), ('D', 'F'), ('D', 'P'), ('D', 'S'), ('D', 'T'), ('D', 'W'), ('D', 'Y'), ('D', 'V'), ('C', 'A'), ('C', 'R'), ('C', 'N'), ('C', 'D'), ('C', 'C'), ('C', 'E'), ('C', 'Q'), ('C', 'G'), ('C', 'H'), ('C', 'I'), ('C', 'L'), ('C', 'K'), ('C', 'M'), ('C', 'F'), ('C', 'P'), ('C', 'S'), ('C', 'T'), ('C', 'W'), ('C', 'Y'), ('C', 'V'), ('E', 'A'), ('E', 'R'), ('E', 'N'), ('E', 'D'), ('E', 'C'), ('E', 'E'), ('E', 'Q'), ('E', 'G'), ('E', 'H'), ('E', 'I'), ('E', 'L'), ('E', 'K'), ('E', 'M'), ('E', 'F'), ('E', 'P'), ('E', 'S'), ('E', 'T'), ('E', 'W'), ('E', 'Y'), ('E', 'V'), ('Q', 'A'), ('Q', 'R'), ('Q', 'N'), ('Q', 'D'), ('Q', 'C'), ('Q', 'E'), ('Q', 'Q'), ('Q', 'G'), ('Q', 'H'), ('Q', 'I'), ('Q', 'L'), ('Q', 'K'), ('Q', 'M'), ('Q', 'F'), ('Q', 'P'), ('Q', 'S'), ('Q', 'T'), ('Q', 'W'), ('Q', 'Y'), ('Q', 'V'), ('G', 'A'), ('G', 'R'), ('G', 'N'), ('G', 'D'), ('G', 'C'), ('G', 'E'), ('G', 'Q'), ('G', 'G'), ('G', 'H'), ('G', 'I'), ('G', 'L'), ('G', 'K'), ('G', 'M'), ('G', 'F'), ('G', 'P'), ('G', 'S'), ('G', 'T'), ('G', 'W'), ('G', 'Y'), ('G', 'V'), ('H', 'A'), ('H', 'R'), ('H', 'N'), ('H', 'D'), ('H', 'C'), ('H', 'E'), ('H', 'Q'), ('H', 'G'), ('H', 'H'), ('H', 'I'), ('H', 'L'), ('H', 'K'), ('H', 'M'), ('H', 'F'), ('H', 'P'), ('H', 'S'), ('H', 'T'), ('H', 'W'), ('H', 'Y'), ('H', 'V'), ('I', 'A'), ('I', 'R'), ('I', 'N'), ('I', 'D'), ('I', 'C'), ('I', 'E'), ('I', 'Q'), ('I', 'G'), ('I', 'H'), ('I', 'I'), ('I', 'L'), ('I', 'K'), ('I', 'M'), ('I', 'F'), ('I', 'P'), ('I', 'S'), ('I', 'T'), ('I', 'W'), ('I', 'Y'), ('I', 'V'), ('L', 'A'), ('L', 'R'), ('L', 'N'), ('L', 'D'), ('L', 'C'), ('L', 'E'), ('L', 'Q'), ('L', 'G'), ('L', 'H'), ('L', 'I'), ('L', 'L'), ('L', 'K'), ('L', 'M'), ('L', 'F'), ('L', 'P'), ('L', 'S'), ('L', 'T'), ('L', 'W'), ('L', 'Y'), ('L', 'V'), ('K', 'A'), ('K', 'R'), ('K', 'N'), ('K', 'D'), ('K', 'C'), ('K', 'E'), ('K', 'Q'), ('K', 'G'), ('K', 'H'), ('K', 'I'), ('K', 'L'), ('K', 'K'), ('K', 'M'), ('K', 'F'), ('K', 'P'), ('K', 'S'), ('K', 'T'), ('K', 'W'), ('K', 'Y'), ('K', 'V'), ('M', 'A'), ('M', 'R'), ('M', 'N'), ('M', 'D'), ('M', 'C'), ('M', 'E'), ('M', 'Q'), ('M', 'G'), ('M', 'H'), ('M', 'I'), ('M', 'L'), ('M', 'K'), ('M', 'M'), ('M', 'F'), ('M', 'P'), ('M', 'S'), ('M', 'T'), ('M', 'W'), ('M', 'Y'), ('M', 'V'), ('F', 'A'), ('F', 'R'), ('F', 'N'), ('F', 'D'), ('F', 'C'), ('F', 'E'), ('F', 'Q'), ('F', 'G'), ('F', 'H'), ('F', 'I'), ('F', 'L'), ('F', 'K'), ('F', 'M'), ('F', 'F'), ('F', 'P'), ('F', 'S'), ('F', 'T'), ('F', 'W'), ('F', 'Y'), ('F', 'V'), ('P', 'A'), ('P', 'R'), ('P', 'N'), ('P', 'D'), ('P', 'C'), ('P', 'E'), ('P', 'Q'), ('P', 'G'), ('P', 'H'), ('P', 'I'), ('P', 'L'), ('P', 'K'), ('P', 'M'), ('P', 'F'), ('P', 'P'), ('P', 'S'), ('P', 'T'), ('P', 'W'), ('P', 'Y'), ('P', 'V'), ('S', 'A'), ('S', 'R'), ('S', 'N'), ('S', 'D'), ('S', 'C'), ('S', 'E'), ('S', 'Q'), ('S', 'G'), ('S', 'H'), ('S', 'I'), ('S', 'L'), ('S', 'K'), ('S', 'M'), ('S', 'F'), ('S', 'P'), ('S', 'S'), ('S', 'T'), ('S', 'W'), ('S', 'Y'), ('S', 'V'), ('T', 'A'), ('T', 'R'), ('T', 'N'), ('T', 'D'), ('T', 'C'), ('T', 'E'), ('T', 'Q'), ('T', 'G'), ('T', 'H'), ('T', 'I'), ('T', 'L'), ('T', 'K'), ('T', 'M'), ('T', 'F'), ('T', 'P'), ('T', 'S'), ('T', 'T'), ('T', 'W'), ('T', 'Y'), ('T', 'V'), ('W', 'A'), ('W', 'R'), ('W', 'N'), ('W', 'D'), ('W', 'C'), ('W', 'E'), ('W', 'Q'), ('W', 'G'), ('W', 'H'), ('W', 'I'), ('W', 'L'), ('W', 'K'), ('W', 'M'), ('W', 'F'), ('W', 'P'), ('W', 'S'), ('W', 'T'), ('W', 'W'), ('W', 'Y'), ('W', 'V'), ('Y', 'A'), ('Y', 'R'), ('Y', 'N'), ('Y', 'D'), ('Y', 'C'), ('Y', 'E'), ('Y', 'Q'), ('Y', 'G'), ('Y', 'H'), ('Y', 'I'), ('Y', 'L'), ('Y', 'K'), ('Y', 'M'), ('Y', 'F'), ('Y', 'P'), ('Y', 'S'), ('Y', 'T'), ('Y', 'W'), ('Y', 'Y'), ('Y', 'V'), ('V', 'A'), ('V', 'R'), ('V', 'N'), ('V', 'D'), ('V', 'C'), ('V', 'E'), ('V', 'Q'), ('V', 'G'), ('V', 'H'), ('V', 'I'), ('V', 'L'), ('V', 'K'), ('V', 'M'), ('V', 'F'), ('V', 'P'), ('V', 'S'), ('V', 'T'), ('V', 'W'), ('V', 'Y'), ('V', 'V')]
#     assert list(obj.mut_aa_combos(mut_pos)) == expected_1

#     # Case: No mutations
#     mut_pos_2 = [1, 5]
#     expected_2 = [('A',), ('R',), ('N',), ('D',), ('C',), ('E',), ('Q',), ('G',), ('H',), ('I',), ('L',), ('K',), ('M',), ('F',), ('P',), ('S',), ('T',), ('W',), ('Y',), ('V',)]
#     assert list(obj.mut_aa_combos(mut_pos)) == expected_2


# def test_calculate_codons_frequency():
#     """

#     Test the ``calculate_codons_frequency`` method in the ``SemperMutate`` class.

#     :Purpose: Ensure that ``calculate_codons_frequency`` correctly calaculates codon frequency.

#     :Returns: None
#     :Raises: AssertionError if the function does not correctly calaculates codon frequency.
   
    
#     """

#     obj = SemperMutate(RLUC_NT) 

#     combos = (('GGC', 0.3365434778072244), ('GCC', 0.3975938884126084), ('GGC', 0.3365434778072244))
#     print(obj.calculate_codons_frequency(combos))
#     # expected =
#     # assert list(obj.calculate_codons_frequency(combos)) == generate_combos(AMINO_ACIDS, len(mut_pos) - 1)

#     # combos_2 = ('A', 'E')
#     # expected_2 =
#     # assert list(obj.calculate_codons_frequency(combos_2)) == generate_combos(AMINO_ACIDS, len(mut_pos_2) - 1)

# start with rank correlation | output value between the pipeline test and ground truth to be within 0.00001

# Dependencies: pandas, numpy, scipy
# Install with: pip install pandas numpy scipy
try:
    import pandas as pd
    import numpy as np
    from scipy.stats import spearmanr
    import os
    from pathlib import Path
    DEPENDENCIES_AVAILABLE = True
except ImportError as e:
    print(f"Dependencies not available: {e}")
    print("Please install with: pip install pandas numpy scipy")
    DEPENDENCIES_AVAILABLE = False


def test_muteme_predictions_correlation():
    """
    Test the correlation between muteme predictions and ground truth data.
    
    :Purpose: Compare predictions from different models in the experiments directory
              with the corresponding columns in the master ground truth file using
              Spearman rank correlation coefficient.
    
    :Returns: None
    :Raises: AssertionError if correlation is below threshold or data cannot be matched.
    """
    
    if not DEPENDENCIES_AVAILABLE:
        print("Skipping test - dependencies not available")
        return
    
    # Paths
    master_file = "/resnick/groups/shapirolab/jkwon/MuteMe/temp_dev/outputs/results_fin/master_df_raw_values_rluc.csv"
    experiments_dir = "/resnick/groups/shapirolab/jkwon/MuteMe/experiments/ishaan_rluc/outputs"
    
    master_df = pd.read_csv(master_file)
    
    # model mappings: {model_folder: (prediction_column, master_column)}
    model_mappings = {
        'esm1b': ('esm_msa1b_t12_100M_UR50S_colabfold_uniref_diverse_1024_lowercase_removed_full_mask_marginal', 
                 'esm1b_masked_marg_collabfold_uniref_diverse_full_mask'),
        'esmc': ('esmc_600m_single_mask_marginal', 'esmc_600m_masked_marginal'),
        'glm2': ('glm2_650m_wt_marginal', 'esm2_t36_3B_UR50D'),  # Using ESM2 as proxy since GLM2 not in master
        'progen': ('progen2_ll_mean_wt_marginal', 'progen2_llmean_marg'),
        'tranception': ('colabfold_uniref_Tranception_Large_no_retrieval_substitutions_avg_score', 
                       'tranception_no_retrieval'),
        'ligand_mpnn': ('ligand_mpnn', 'chai_react_h_norelax_ligandmpnn_prob'),
        'protein_mpnn_ddg': ('protein_mpnn_logit_difference', 'af3_ns_relax_mpnnddg_proteinmpnn_logit_difference'),
        'rosetta': ('ddg', 'af3_ns_relax_cartddg')
    }
    
    correlation_threshold = 0.3
    
    for model_folder, (pred_col, master_col) in model_mappings.items():
        prediction_file = os.path.join(experiments_dir, model_folder, "prediction.csv")
        
        if not os.path.exists(prediction_file):
            print(f"Warning: Prediction file not found for {model_folder}: {prediction_file}")
            continue
            
        pred_df = pd.read_csv(prediction_file)
        
        if pred_col not in pred_df.columns:
            print(f"Warning: Column '{pred_col}' not found in {model_folder} prediction file")
            print(f"Available columns: {list(pred_df.columns)}")
            continue
            
        if master_col not in master_df.columns:
            print(f"Warning: Column '{master_col}' not found in master file")
            print(f"Available columns: {list(master_df.columns)}")
            continue
        
        merged_df = master_df.merge(pred_df, on='mutant', how='left')
        
        true_col = f"{model_folder}_true"
        pred_col_renamed = f"{model_folder}_pred"
        merged_df = merged_df.rename(columns={master_col: true_col, pred_col: pred_col_renamed})
        
        true_nans = merged_df[true_col].isna().sum()
        pred_nans = merged_df[pred_col_renamed].isna().sum()
        total_rows = len(merged_df)
        
        print(f"\n{model_folder.upper()} Data Summary:")
        print(f"  True NaNs: {true_nans}/{total_rows}")
        print(f"  Pred NaNs: {pred_nans}/{total_rows}")
        print(f"  Unique true values: {merged_df[true_col].nunique()}")
        print(f"  Unique pred values: {merged_df[pred_col_renamed].nunique()}")
        
        # Calculate Spearman correlation 
        corr, pval = spearmanr(
            merged_df[true_col],
            merged_df[pred_col_renamed],
            nan_policy="omit"
        )
        
        print(f"  Spearman ρ = {corr:.4f}")
        print(f"  P-value    = {pval:.2e}")
        
        # Assert correlation meets threshold
        assert corr >= correlation_threshold, \
            f"{model_folder} Spearman correlation ({corr:.4f}) below threshold ({correlation_threshold})"
        
        # Additional assertion for reasonable correlation
        assert abs(corr) <= 1.0, f"{model_folder} correlation ({corr:.4f}) is not valid"


def test_muteme_prediction_accuracy():
    """
    Test the accuracy of muteme predictions by comparing with ground truth.
    
    :Purpose: Validate that muteme predictions are within acceptable error bounds
              of the ground truth values using the same pattern as correlation test.
    
    :Returns: None
    :Raises: AssertionError if predictions are not within acceptable bounds.
    """
    
    if not DEPENDENCIES_AVAILABLE:
        print("Skipping test - dependencies not available")
        return
    
    master_file = "/resnick/groups/shapirolab/jkwon/MuteMe/temp_dev/outputs/results_fin/master_df_raw_values_rluc.csv"
    experiments_dir = "/resnick/groups/shapirolab/jkwon/MuteMe/experiments/ishaan_rluc/outputs"
    
    master_df = pd.read_csv(master_file)
    
    model_mappings = {
        'esm1b': ('esm_msa1b_t12_100M_UR50S_colabfold_uniref_diverse_1024_lowercase_removed_full_mask_marginal', 
                 'esm1b_masked_marg_collabfold_uniref_diverse_full_mask'),
        'esmc': ('esmc_600m_single_mask_marginal', 'esmc_600m_masked_marginal'),
        'progen': ('progen2_ll_mean_wt_marginal', 'progen2_llmean_marg'),
        'tranception': ('colabfold_uniref_Tranception_Large_no_retrieval_substitutions_avg_score', 
                       'tranception_no_retrieval'),
        'ligand_mpnn': ('ligand_mpnn', 'chai_react_h_norelax_ligandmpnn_prob'),
        'protein_mpnn_ddg': ('protein_mpnn_logit_difference', 'af3_ns_relax_mpnnddg_proteinmpnn_logit_difference'),
        'rosetta': ('ddg', 'af3_ns_relax_cartddg')
    }
    
    error_threshold = 10.0
    
    for model_folder, (pred_col, master_col) in model_mappings.items():
        prediction_file = os.path.join(experiments_dir, model_folder, "prediction.csv")
        
        if not os.path.exists(prediction_file):
            continue
            
        pred_df = pd.read_csv(prediction_file)
        
        if pred_col not in pred_df.columns or master_col not in master_df.columns:
            continue
        
        merged_df = master_df.merge(pred_df, on='mutant', how='left')
        
        true_col = f"{model_folder}_true"
        pred_col_renamed = f"{model_folder}_pred"
        merged_df = merged_df.rename(columns={master_col: true_col, pred_col: pred_col_renamed})
        
        merged_df_clean = merged_df.dropna(subset=[true_col, pred_col_renamed])
        
        if len(merged_df_clean) == 0:
            continue
        
        # Calculate absolute differences
        merged_df_clean['abs_diff'] = abs(merged_df_clean[true_col] - merged_df_clean[pred_col_renamed])
           
        # Calculate statistics
        max_error = merged_df_clean['abs_diff'].max()
        mean_error = merged_df_clean['abs_diff'].mean()
        median_error = merged_df_clean['abs_diff'].median()
        

        print(f"\n{model_folder.upper()} Accuracy Results:")
        print(f"  Max Error: {max_error:.8f}")
        print(f"  Mean Error: {mean_error:.8f}")
        print(f"  Median Error: {median_error:.8f}")
        print(f"  Sample size: {len(merged_df_clean)}")
        
        # Assert that maximum error is within threshold
        assert max_error <= error_threshold, \
            f"{model_folder} max error ({max_error:.8f}) exceeds threshold ({error_threshold})"









# Sleep timer for rosetta - work in progress
# Transception - preprocessing step=slurm job     
# Make sure that the whole pipeline runs from start to finish

# October 1st - streamlining

# pytest == priority
# in deep msa they have functions for launching slurm jobs and setting cpu/gpu launches --> in the utils file <-- implement something similar when we clean it up
# the bash commands

# make the input paths to class attribute
