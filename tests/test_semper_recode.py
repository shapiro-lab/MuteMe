from muteme.semper_recode import SemperMutate
from tests.test_helper import generate_combos
import pytest
import itertools
from Bio.Seq import Seq



RLUC_NT = "atgacttccaaggtttacgatcccgaacaacggaaaaggatgattaccggccctcagtggtgggctcgctGTAAgcagatgaacgtacttgacagtttcataaattattacgactccgagaaacacgcggaaaacgcagtcatatttctccacggaaacgcagccagctcctatttgtggcgacacgttgttccgcatattgagcctgtggcccggTGTAtaattcccgacctgataggcatgggcaagtcagggaagtctggaaacgggagttaccgcttgctggatcactataaatacctcactgcctggtttgagttgctcaatctccccaagaaaataattttcgtgggacacgactggggtgcgtgtcttgcgttccattacagctacgagcatcaggataaaataaaagcaatcgtacacgccgaaagtgTTGTtgacgtcatagagagctgggacgagtggccagatattgaggaagatattgccttgattaagtccgaagagggagagaagatggTCCTggaaaacaatttcttcgtagaaactatgctgccaagtAAAAtcatgagaaaactggaaccggaagaattcgccgcatacttggagccgttcaaagagaaaggagaagtaaggcgtccgacattaagctggcctagggagattcccttggtgaagggtggtaagcccgacgtggtacaaattgttagaaattacaacgcttacttgcgcgcctctgacgaCCTGccgaagatgtttattgaatctgatcccggtttcttttcaaacgcaatcgtagaaggggcaaagaaatttcccaatactgagtttgtgaaAGTGaaagggctccatttcagccaagaggacgcccccgacgagatgggcaagtatattaaatcattcgtagaaagagtgctgaagaacgaacagtga"
RLUC_AA = 'MTSKVYDPEQRKRMITGPQWWARCKQMNVLDSFINYYDSEKHAENAVIFLHGNAASSYLWRHVVPHIEPVARCIIPDLIGMGKSGKSGNGSYRLLDHYKYLTAWFELLNLPKKIIFVGHDWGACLAFHYSYEHQDKIKAIVHAESVVDVIESWDEWPDIEEDIALIKSEEGEKMVLENNFFVETMLPSKIMRKLEPEEFAAYLEPFKEKGEVRRPTLSWPREIPLVKGGKPDVVQIVRNYNAYLRASDDLPKMFIESDPGFFSNAIVEGAKKFPNTEFVKVKGLHFSQEDAPDEMGKYIKSFVERVLKNEQ'
AMINO_ACIDS = ['A', 'R', 'N', 'D', 'C', 'E', 'Q', 'G', 'H', 'I', 'L', 'K', 'M', 'F', 'P', 'S', 'T', 'W', 'Y', 'V']



@pytest.fixture
def obj():
    return SemperMutate(RLUC_NT)

def test_init():
    
    obj = SemperMutate(RLUC_NT)

    # expected_nt = "ATGACTTCCAAGGTTTACGATCCCGAACAACGGAAAAGGATGATTACCGGCCCTCAGTGGTGGGCTCGCTGTAAGCAGATGAACGTACTTGACAGTTTCATAAATTATTACGACTCCGAGAAACACGCGGAAAACGCAGTCATATTTCTCCACGGAAACGCAGCCAGCTCCTATTTGTGGCGACACGTTGTTCCGCATATTGAGCCTGTGGCCCGGTGTATAATTCCCGACCTGATAGGCATGGGCAAGTCAGGGAAGTCTGGAAACGGGAGTTACCGCTTGCTGGATCACTATAAATACCTCACTGCCTGGTTTGAGTTGCTCAATCTCCCCAAGAAAATAATTTTCGTGGGACACGACTGGGGTGCGTGTCTTGCGTTCCATTACAGCTACGAGCATCAGGATAAAATAAAAGCAATCGTACACGCCGAAAGTGTTGTGACGTCATAGAGAGCTGGGACGAGTGGCCAGATATTGAGGAAGATATTGCCTTGATTAAGTCCGAAGAGGGAGAGAAGATGGTCCTGGAAAACAATTTCTTCGTAGAAACTATGCTGCCAAGTAAAATCATGAGAAAACTGGAACCGGAAGAATTCGCCGCATACTTGGAGCCGTCAAAGAGAAAGGAGAAGTAAGGCGTCCGACATTAAGCTGGCCTAGGGAGATTCCCTTGGTGAAGGGTGGTAAGCCCGACGTGGTACAAATTGTTAGAAATTACAACGCTTACTTGCGCGCCTCTGACGACCTGCCGAAGATGTTTATTGAATCTGATCCCGGTTTCTTTTCAAACGCAATCGTAGAAGGGGCAAAGAAATTTCCCAATACTGAGTTTGTGAAAGTGAAAGGGCTCCATTTCAGCCAAGAGGACGCCCCCGACGAGATGGGCAAGTATATTAAATCATTCGTAGAAAGAGTGCTGAAGAACGAACAGTGA"
    expected_nt = RLUC_NT.upper()
    assert obj.seq_nt == expected_nt

    expected_aa = RLUC_AA
    assert obj.seq == expected_aa

def test_identify_met_fragments():
    """

    Test the ``identify_met_fragments`` method in the ``SemperMutate`` class.

    :Purpose: Ensure that ``identify_met_fragments`` correctly identifies the indices of methionine residues 
              given a nucleotide sequence.

    :Returns: None
    :Raises: AssertionError if the function does not correctly identify methionine residues.
   
    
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

def test_identify_aa_fragments():
    """

    Test the ``identify_aa_fragments`` method in the ``SemperMutate`` class.

    :Purpose: Ensure that ``identify_aa_fragments`` correctly identifies the indices of user specified residues 
              given a nucleotide sequence.

    :Returns: None
    :Raises: AssertionError if the function does not correctly identify user specified residues.
   
    
    """


    # Case: RLUC_NT
    obj = SemperMutate(RLUC_NT)
    expected = [0, 13, 26, 80, 173, 184, 190, 252, 294] # results from test_helper.py
    assert obj.identify_aa_fragments('M') == expected

    # Case: Random sequence with methionines
    obj_1 = SemperMutate("ATGCGTACGATGGGCTTGAATGGAAGTTCGGTGCGT")
    expected_1 = [0, 3] 
    assert obj_1.identify_aa_fragments('M') == expected_1

    # Case: Random sequence with no methionine
    obj_2 = SemperMutate("TTCGCGGGTCCGTTGAAACCTCCGAGGTCGTAA")
    expected_2 = [] 
    assert obj_2.identify_aa_fragments('M') == expected_2

def test_dms_output():
    obj = SemperMutate(RLUC_NT)

    mut_pos = [0, 80, 173]
    obj.dms_input([0, 80, 173]) == 
  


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

