from muteme.semper_recode import SemperMutate
from muteme.test_helper import generate_combos
import pytest
import itertools
from Bio.Seq import Seq



RLUC_NT = "atgacttccaaggtttacgatcccgaacaacggaaaaggatgattaccggccctcagtggtgggctcgctGTAAgcagatgaacgtacttgacagtttcataaattattacgactccgagaaacacgcggaaaacgcagtcatatttctccacggaaacgcagccagctcctatttgtggcgacacgttgttccgcatattgagcctgtggcccggTGTAtaattcccgacctgataggcatgggcaagtcagggaagtctggaaacgggagttaccgcttgctggatcactataaatacctcactgcctggtttgagttgctcaatctccccaagaaaataattttcgtgggacacgactggggtgcgtgtcttgcgttccattacagctacgagcatcaggataaaataaaagcaatcgtacacgccgaaagtgTTGTtgacgtcatagagagctgggacgagtggccagatattgaggaagatattgccttgattaagtccgaagagggagagaagatggTCCTggaaaacaatttcttcgtagaaactatgctgccaagtAAAAtcatgagaaaactggaaccggaagaattcgccgcatacttggagccgttcaaagagaaaggagaagtaaggcgtccgacattaagctggcctagggagattcccttggtgaagggtggtaagcccgacgtggtacaaattgttagaaattacaacgcttacttgcgcgcctctgacgaCCTGccgaagatgtttattgaatctgatcccggtttcttttcaaacgcaatcgtagaaggggcaaagaaatttcccaatactgagtttgtgaaAGTGaaagggctccatttcagccaagaggacgcccccgacgagatgggcaagtatattaaatcattcgtagaaagagtgctgaagaacgaacagtga"
RLUC_AA = 'MTSKVYDPEQRKRMITGPQWWARCKQMNVLDSFINYYDSEKHAENAVIFLHGNAASSYLWRHVVPHIEPVARCIIPDLIGMGKSGKSGNGSYRLLDHYKYLTAWFELLNLPKKIIFVGHDWGACLAFHYSYEHQDKIKAIVHAESVVDVIESWDEWPDIEEDIALIKSEEGEKMVLENNFFVETMLPSKIMRKLEPEEFAAYLEPFKEKGEVRRPTLSWPREIPLVKGGKPDVVQIVRNYNAYLRASDDLPKMFIESDPGFFSNAIVEGAKKFPNTEFVKVKGLHFSQEDAPDEMGKYIKSFVERVLKNEQ'
AMINO_ACIDS = ['A', 'R', 'N', 'D', 'C', 'E', 'Q', 'G', 'H', 'I', 'L', 'K', 'M', 'F', 'P', 'S', 'T', 'W', 'Y', 'V']



@pytest.fixture
def obj():
    return SemperMutate(RLUC_NT)



def test_identify_met_fragments():
    """
    Purpose: Test the functionality of "identify_met_fragments" in SemperMutate class

    Goal: Check that "identify_met_fragments" correctly identify indices of methionine residues given a nucleotide sequence

    """

    # Case: RLUC_NT
    obj = SemperMutate(RLUC_NT)
    expected = [0, 13, 26, 80, 173, 184, 190, 252, 294] # results from test_helper.py
    assert obj.identify_met_fragments() == expected

    # Case: Random sequence with methionines
    obj_1 = SemperMutate("ATGCGTACGATGGGCTTGAATGGAAGTTCGGTGCGT")
    expected_1 = [0, 3] 
    assert obj_1.identify_met_fragments() == expected_1

    # Case: Random sequence with no methionine
    obj_2 = SemperMutate("TTCGCGGGTCCGTTGAAACCTCCGAGGTCGTAA")
    expected_2 = [] 
    assert obj_2.identify_met_fragments() == expected_2



def test_mut_aa_combos():
    """
    Purpose: Test the functionality of "identify_met_fragments" in SemperMutate class

    Goal: Check that "identify_met_fragments" correctly identify indices of methionine residues given a nucleotide sequence

    """
    obj = SemperMutate(RLUC_NT) 

    # Case: RLUC_NT
    mut_pos = [0, 80, 173]
    assert list(obj.mut_aa_combos(mut_pos)) == generate_combos(AMINO_ACIDS, len(mut_pos) - 1)

    # Case: No mutations
    mut_pos_2 = [1, 5]
    assert list(obj.mut_aa_combos(mut_pos_2)) == generate_combos(AMINO_ACIDS, len(mut_pos_2) - 1)

