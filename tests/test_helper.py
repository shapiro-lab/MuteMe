from Bio.Seq import Seq
import math


RLUC_NT = "atgacttccaaggtttacgatcccgaacaacggaaaaggatgattaccggccctcagtggtgggctcgctGTAAgcagatgaacgtacttgacagtttcataaattattacgactccgagaaacacgcggaaaacgcagtcatatttctccacggaaacgcagccagctcctatttgtggcgacacgttgttccgcatattgagcctgtggcccggTGTAtaattcccgacctgataggcatgggcaagtcagggaagtctggaaacgggagttaccgcttgctggatcactataaatacctcactgcctggtttgagttgctcaatctccccaagaaaataattttcgtgggacacgactggggtgcgtgtcttgcgttccattacagctacgagcatcaggataaaataaaagcaatcgtacacgccgaaagtgTTGTtgacgtcatagagagctgggacgagtggccagatattgaggaagatattgccttgattaagtccgaagagggagagaagatggTCCTggaaaacaatttcttcgtagaaactatgctgccaagtAAAAtcatgagaaaactggaaccggaagaattcgccgcatacttggagccgttcaaagagaaaggagaagtaaggcgtccgacattaagctggcctagggagattcccttggtgaagggtggtaagcccgacgtggtacaaattgttagaaattacaacgcttacttgcgcgcctctgacgaCCTGccgaagatgtttattgaatctgatcccggtttcttttcaaacgcaatcgtagaaggggcaaagaaatttcccaatactgagtttgtgaaAGTGaaagggctccatttcagccaagaggacgcccccgacgagatgggcaagtatattaaatcattcgtagaaagagtgctgaagaacgaacagtga"
AMINO_ACIDS = ['A', 'R', 'N', 'D', 'C', 'E', 'Q', 'G', 'H', 'I', 'L', 'K', 'M', 'F', 'P', 'S', 'T', 'W', 'Y', 'V']

#==========test_identify_met_fragments==========#

def find_M(nt_seq):
    aa_seq = Seq(nt_seq).translate().upper()
    print(aa_seq)
    met = []
    i = 0
    for aa in aa_seq:
        print(aa)
        if aa =="M":
            met.append(i)
        i += 1
    return met

def find_AA(nt_seq, aa_char):
    aa_seq = Seq(nt_seq).translate().upper()
    print(aa_seq)
    AA = []
    i = 0
    for aa in aa_seq:
        print(aa)
        if aa == aa_char:
            AA.append(i)
        i += 1
    return AA


#==========test_mut_aa_combos==========#

def generate_combos(aa_list, num_positions):
    """Generate expected output using nested loops instead of itertools.product"""
    if num_positions == 1:
        return [(aa,) for aa in aa_list]
    return [(aa,) + rest for aa in aa_list for rest in generate_combos(aa_list, num_positions - 1)]

# print(generate_combos(AMINO_ACIDS, len([0, 80, 173]) - 1))
print(generate_combos(AMINO_ACIDS, len([1, 5]) - 1))

# def calc_codons_frequency(combo):
#     return math.prod(float(codon[1]) for codon in combo)

# print(calc_codons_frequency(('A', 'A')))