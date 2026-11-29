"""MuteMe pipeline orchestration: sequence recoding, variant/DMS-input
generation, per-model scoring job submission, and output parsing."""

import itertools
import os
import pickle
import subprocess
import textwrap
import warnings

import numpy as np
import pandas as pd
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqIO.FastaIO import FastaWriter
from Bio.SeqRecord import SeqRecord

from muteme_analyze import muteme_analyze
from muteme_utils import (
    convert_cif_to_pdb,
    create_msa_log_prob_df,
    get_mutation_string,
    log_softmax_group,
    slurm_franz_relax,
    write_script,
)
from ligandmpnn.parse_ligand_mpnn import process_ligandmpnn
from progen2.parse_progen import process_progen
from proteinmpnn_ddg.parse_protein_mpnn_ddg import process_protein_mpnn_ddg
from config import (
    ROSETTA_BIN_PATH,
    LIGAND_MPNN_ENV,
    LIGAND_MPNN_BIN,
    PROGEN_DIR_PATH,
    PROGEN_ENV,
    EMC_ENV,
    ESMFOLD_ENV,
    TRANCEPTION_DIR,
    TRANCEPTION_ENV,
    GLM2_ENV,
    MUTEME_ENV,
    PROTEIN_MPNN_DDG_ENV,
    ENV_SETUP_TEMPLATE,
    ROSETTA_ENV,
    SLURM_ACCOUNT,
    SLURM_MAIL_USER,
    SLURM_PARTITION_CPU,
    SLURM_PARTITION_GPU,
    SLURM_GRES_GPU,
    SLURM_EXTRA_DIRECTIVES,
    USE_CONTAINERS,
    CONTAINER_DIR,
    CONTAINER_BIND_PATHS,
    CONTAINER_IMAGES,
    APPTAINER_BIN,
    PROTEINMPNN_DDG_SIF,
    PROTEINMPNN_DDG_DIGEST,
)
AMINO_ACIDS = ['A', 'R', 'N', 'D', 'C', 'E', 'Q', 'G', 'H', 'I', 'L', 'K', 'M', 'F', 'P', 'S', 'T', 'W', 'Y', 'V']


BASE_DIR = os.path.dirname(__file__)

def env_setup_line(conda_env):
    """Creates the lines for entering the desired execution environment to be
    used for executing a slurm script.

    In the default conda mode this is the original `conda activate` line. In
    container mode it is a shell function named `python` that execs the
    model's apptainer image, which routes the job into a container without
    any change to the calling submitter.

    Parameters
    ----------
    conda_env : str
        Path to the conda environment for this arm. Also the key into
        `CONTAINER_IMAGES` when containers are enabled.

    Returns
    -------
    str
        Shell lines to insert into the generated slurm script.

    Notes
    -----
    Container mode is opt-in via `MUTEME_USE_CONTAINERS=1`; with it unset the
    returned line is byte-identical to the pre-container behaviour, so an
    existing conda setup is unaffected.

    A shell function shadows a `PATH` lookup, so defining `python` and
    `python3` here covers all of the python based arms without touching a call
    site, a submitter signature, or a notebook cell. Both names are needed:
    most submitters emit `python`, but ProGen2 and both Tranception scoring
    submitters emit `python3`. The only non-python executables in any
    generated script are the Rosetta binary, which is an absolute host path
    that is bound in, and the ProteinMPNN-ddG `singularity` calls, since that
    arm ships its own upstream container and invokes its interpreter by
    absolute path inside it.

    Bind mounts are identity mappings, so an absolute path is valid both
    inside and outside the image and no path in this module needs rewriting.

    If container mode is on but the image for this env is absent, this falls
    back to conda and warns on stderr, so a partial image set degrades rather
    than failing the run.

    The return value must stay a SINGLE line. The submitters interpolate it into
    an indented f-string and then run textwrap.dedent over the result. Only the
    first line of a multi line return receives that indent, which drops the
    common prefix to zero, so dedent removes nothing and every `#SBATCH` stays
    indented -- and sbatch silently ignores an indented directive. Statements
    here are therefore joined with `;` and never with a newline.
    """
    if not USE_CONTAINERS:
        return ENV_SETUP_TEMPLATE.format(env=conda_env)

    entry = CONTAINER_IMAGES.get(conda_env)
    if entry is None:
        return ENV_SETUP_TEMPLATE.format(env=conda_env) # arm has no image, use conda

    image_name, needs_gpu = entry
    image = os.path.join(CONTAINER_DIR, image_name)

    if not os.path.exists(image):
        return (f'echo "[muteme] WARNING: {image} missing, falling back to conda" >&2; '
                + ENV_SETUP_TEMPLATE.format(env=conda_env))

    # Identity binds, so paths are unchanged inside the image
    binds = " ".join(f"--bind {path}" for path in CONTAINER_BIND_PATHS if os.path.isdir(path))
    nv = " --nv" if needs_gpu else "" # driver passthrough, torch wheels carry their own cuda libs

    # Both names are shadowed. Most arms call `python`, but ProGen2 and both
    # Tranception scoring submitters call `python3`, and a function defined for
    # one name does not cover the other.
    exec_line = f"{APPTAINER_BIN} exec{nv} {binds} {image}"

    return (f'python() {{ {exec_line} python "$@"; }}; '
            f'python3() {{ {exec_line} python "$@"; }}; '
            f'echo "[muteme] container: {image_name}"')

def slurm_directives(gpu=False):
    """Writes the slurm directives based on the config.py file.

    Returns a list of unindented lines. A config value of None or [] omits
    its directive rather than emitting an empty one.
    """
    out = []
    if SLURM_ACCOUNT:
        out.append(f"#SBATCH --account={SLURM_ACCOUNT}")
    if SLURM_MAIL_USER:
        out.append(f"#SBATCH --mail-user={SLURM_MAIL_USER}")
    partition = SLURM_PARTITION_GPU if gpu else SLURM_PARTITION_CPU
    if partition:
        out.append(f"#SBATCH --partition={partition}")
    if gpu and SLURM_GRES_GPU:
        out.append(f"#SBATCH --gres={SLURM_GRES_GPU}")
    out += [f"#SBATCH {d}" for d in SLURM_EXTRA_DIRECTIVES]
    return out

def inject_directives(slurm_script, gpu=False):
    """Format the slurm directives.
    """
    extra = slurm_directives(gpu=gpu)
    if not extra:
        return slurm_script
    lines = slurm_script.splitlines()
    last = max((i for i, l in enumerate(lines) if l.startswith("#SBATCH")),
               default=None)
    if last is None:
        raise ValueError("no #SBATCH directives found in generated script")
    return "\n".join(lines[:last + 1] + extra + lines[last + 1:]) + "\n"

ESMC_PYTHON_SCRIPT = os.path.join(BASE_DIR, 'esmc', 'esmc.py')
ESM_MSA_1B_FULL_MASK_PYTHON_SCRIPT = os.path.join(BASE_DIR, 'esm-msa-1b', 'predict_full_mask_cpu.py')
ESM_MSA_1B_SINGLE_MASK_PYTHON_SCRIPT = os.path.join(BASE_DIR, 'esm-msa-1b', 'predict_single_mutant_cpu.py')
TRANCEPTION_FORMAT_PYTHON_SCRIPT = os.path.join(BASE_DIR, 'tranception', 'tranception_format_msa.py')
GLM2_EMBEDDINGS_PYTHON_SCRIPT = os.path.join(BASE_DIR, 'glm2', 'glm2_embeddings.py')
ROSETTA_RELAX_XML_PATH = os.path.join(BASE_DIR, 'vars', 'rosetta_relax_Frenz2020.xml')
PARSE_CARTDDG_PATH = os.path.join(BASE_DIR, "rosetta_cartesian_ddg", 'parse_cart_ddg.py')

# A list of canonical start codons.
START_CODON = ['ATG']

# Load codon dictionary and codon list (ship with the package under vars/).
CODON_DICT_PATH = os.path.join(BASE_DIR, 'vars', 'codon_dict.pkl')
if not os.path.exists(CODON_DICT_PATH):
    raise FileNotFoundError(f"Codon dict (.pkl) file not found: {CODON_DICT_PATH}")
with open(CODON_DICT_PATH, 'rb') as file:
    CODON_DICT = pickle.load(file)

CODON_LIST_PATH = os.path.join(BASE_DIR, 'vars', 'codon_list.pkl')
if not os.path.exists(CODON_LIST_PATH):
    raise FileNotFoundError(f"Codon list (.pkl) file not found: {CODON_LIST_PATH}")
with open(CODON_LIST_PATH, 'rb') as file:
    CODON_LIST = pickle.load(file)

if CODON_LIST == {}:
    raise ValueError("codon_list is empty")


class MuteMe():
    """Design a substitution library for one protein.

    Takes a wild-type coding (nucleotide) sequence and drives a single-mutant mutation pipeline with functions that:
    i) identify internal translation-initiation sites both in-frame and out-of-frame, ii) for in-frame sites,
    prepares deep mutation scans for target residues, iii) submits per-model scoring jobs

    Parameters
    ----------
    user_seq_id : str
        Identifier for the sequence. Whitespace is replaced with
        underscores and used as the basename of the amino-acid FASTA
        written on construction.
    user_seq : str
        Wild-type coding **nucleotide** sequence (in frame, start to stop).
    wrap_val : int, optional
        Line-wrap width for the FASTA written on construction. ``0``
        (default) writes the sequence unwrapped.

    Attributes
    ----------
    user_seq_id : str
        Sanitized sequence identifier.
    seq_nt : str
        Coding sequence after internal start-codon recoding removes out-of-frame start codons
        (`remove_out_of_frame_start`).
    seq : str
        Translated wild-type amino-acid sequence (trailing ``*`` stripped).
    aa_seq_path : str
        Path of the amino-acid FASTA file written on construction.


    """

    def __init__(self, user_seq_id, user_seq, wrap_val=0):
            
            self.user_seq_id = user_seq_id.replace(" ", "_").replace("\n", "_").replace("\t", "_")
            self.seq_nt, _ = self.remove_out_of_frame_start(user_seq.upper())
            aa_seq = Seq(user_seq).translate().upper()
            if aa_seq.endswith("*"):
                aa_seq = aa_seq[:-1]
            self.seq = aa_seq

            aa_fasta_path = f"{self.user_seq_id}.fasta"
            self.aa_seq_path = aa_fasta_path

            # build SeqRecord
            record = SeqRecord(
                Seq(str(self.seq)),
                id=self.user_seq_id,
                description=""
            )

            # write FASTA
            with open(self.aa_seq_path, "w") as out_handle:
                if wrap_val == 0:
                    # Unwrapped sequence
                    out_handle.write(f">{record.id}\n{str(record.seq)}\n")
                else:
                    writer = FastaWriter(out_handle, wrap=wrap_val)
                    writer.write_header()
                    writer.write_record(record)
            

    def identify_met_fragments(self):
        """Identify methionine positions in the amino acid sequence.

        Equivalent to ``identify_aa_fragments('M')``; kept for existing
        callers.

        Returns
        -------
        list
            0-indexed positions of methionine residues in `self.seq`,
            including the N-terminal methionine.

        """

        # Find positions of Methionine ('M')
        met_pos = [i for i, aa in enumerate(self.seq) if aa == 'M']

        return met_pos

    def identify_aa_fragments(self, aa_char):
        """
        Identifies positions of a specified amino acid in a sequence.

        Parameters
        ----------
        aa_char : str
            Single-letter representation of the amino acid to find.

        Returns
        -------
        list
            List of 0-indexed positions of the specified amino acid.

        Raises
        ------
        ValueError
            If `aa_char` is not a single alphabetic character.
        """
        aa_char = aa_char.upper()
        if len(aa_char) != 1 or not aa_char.isalpha():
            raise ValueError("Input must be a single valid amino acid character.")

        aa_pos = [i for i, aa in enumerate(self.seq) if aa == aa_char]

        return aa_pos
    
    def calculate_codons_frequency(self, combo):
        """Multiply the usage frequencies of a combination of codons.

        Parameters
        ----------
        combo : iterable of tuple
            Codon entries, each a `(codon, frequency)` pair (as produced by
            `CODON_DICT[aa].items()`).

        Returns
        -------
        float
            Product of the frequencies across `combo`.
        """
        freq = 1 
        for codon in combo:
            freq = freq * float(codon[1])
        return freq
    
    def remove_out_of_frame_start(self, sequence_input):
        """Recode the sequence to remove out-of-frame internal start codons.

        Repeatedly applies `modify_TIS_out_of_frame` so that any internal,
        out-of-frame AUG is replaced with a synonymous codon,
        minimizing out-of-frame translation initiation.

        Parameters
        ----------
        sequence_input : str
            Nucleotide sequence to recode.

        Returns
        -------
        tuple of (str, list)
            The recoded sequence, and the list of errors (`self.error_list`)
            accumulated while recoding.
        """
    
        replace_sequence = sequence_input
        self.round = 0
        self.error_list = []
        self.error_code = 0
        # Loop modify_TIS_out_of_frame() atleast 10 time
        while self.round <= 10:
            replace_sequence = self.modify_TIS_out_of_frame(replace_sequence)

            self.round += 1
        
        # Return modified sequence along with error list
        return replace_sequence, self.error_list

    def modify_TIS_out_of_frame(self, sequence):
        """ Recode one out-of-frame internal AUG to a synonymous codon,
        removing the internal start-site.

        Parameters
        ----------
        sequence : str
            Nucleotide sequence to modify.

        Returns
        -------
        str
            Modified sequence.
        """
        
        new_seq = list(sequence)
        index = self.find_out_of_frame_list(sequence) # Get the indices of out-of-frame AUG(s)

        '''
        Iterate through sequene and modify sequence to get rid of any out-of-frame AUG(s)
        using the index from find_out_of_frame_list()
        '''
        
        for pos in index:
            # Break the it down into 2 codons according to its proper codon frame
            start = pos - pos%3
            first_aa = sequence[start : start + 3]
            second_aa = sequence[start + 3 : start + 6]

            self.error_code = 0

            # Find the amino acid of the codon
            first_aa_key = self.return_key(first_aa)
            second_aa_key = self.return_key(second_aa)

            # Case 1: xAT Gxx - only the second codon can be modified
            if first_aa[1:3] == 'AT' and second_aa[0] == 'G':

                # Since there's no other codons that starts with G besides 'D','E','V','A','G', we'll always modify the first codon
                new_codon = self.get_alternative_codon(first_aa)[0]

                if new_codon[1:3] == "AT": 
                    new_codon = self.get_alternative_codon(first_aa)[0]

                if new_codon != '':
                    new_seq[start : start + 3] = new_codon # Replace the first codon

            # Case 2: xxA TGx
            elif first_aa[2] == 'A' and second_aa[0:2] == 'TG': # There's no codon that always ends with A
                '''
                Compare which codon (the old and the new one) has the least difference in fraction value
                When the pair is found, replace the old codon with the new codon
                '''
                if second_aa_key == 'C' or second_aa_key == 'W':
                    '''
                    If the second aa is C or W, then we can only change the first codon

                    'C': {'TGC': 0.5344579250795931, 'TGT': 0.4655420749204069},
                    'W': {'TGG': 1.0},
                    '''
                    new_codon = self.get_alternative_codon(first_aa)[0]
                    new_seq[start : start + 3] = new_codon

                else:
                    # Get the fraction value of the first and second old codon
                    first_old_val = CODON_DICT[first_aa_key][first_aa]
                    second_old_val = CODON_DICT[second_aa_key][second_aa]
                    
                    # Get the codons and fraction values of the two new codons
                    first_new_codon, first_new_val = self.get_alternative_codon(first_aa)
                    second_new_codon, second_new_val = self.get_alternative_codon(second_aa)

                    first_codon_diff = abs(first_new_val - first_old_val)
                    second_codon_diff = abs(second_new_val - second_old_val)

                    '''
                    Replace the codon with the least fraction difference
                    i.e. if the fraction difference between the old and the new amino acids of first aa is greater,
                    replace the second codon with the new codon
                    '''

                    if first_aa == first_new_codon:
                        new_seq[start + 3 : start + 6] = second_new_codon # Replace the second codon
                    elif second_aa == second_new_codon:
                        new_seq[start : start + 3] = first_new_codon # Replace the first codon, the stop codon will  
                    elif second_aa in list(CODON_LIST["*"]):
                        new_seq[start : start + 3] = first_new_codon
                    else:
                        if second_codon_diff > first_codon_diff:
                            new_seq[start : start + 3] = first_new_codon # Replace the first codon
                        else: 
                            new_seq[start + 3 : start + 6] = second_new_codon # Replace the second codon

                if self.error_code == -1:
                    self.raiseWarning(f"Part of the sequence {first_aa}{second_aa} cannot be modified consider mutate/remove the sequence ({start},{start+6})")

        return ''.join(new_seq)      

    def find_out_of_frame_list(self, sequence):
        """Find positions of out-of-frame start codons in a sequence.

        Parameters
        ----------
        sequence : str
            Nucleotide sequence to search.

        Returns
        -------
        list
            0-indexed positions of out-of-frame `START_CODON` matches.
        """

        pos = []
        index = -1

        for codon in START_CODON:
            index = -1

            while True:
                index = sequence.find(codon, index + 1)
                if index == -1:
                    break

                if index%3 != 0:
                    pos.append(index)
    
        return pos


    def return_key(self, codon):
        """
        Look up which amino acid a codon encodes.

        Parameters
        ----------
        codon : str
            Codon to look up.

        Returns
        -------
        str
            The one-letter amino acid key from `CODON_LIST`, or `""` if
            `codon` is not found.
        """
        
        key = ""

        for char, value in CODON_LIST.items():
            if codon in value:
                key = char
                break

        return key
    
    def get_alternative_codon(self, original_codon):
        """Pick the next-best alternative codon for the same amino acid.

        Returns the codon (other than `original_codon` itself) with the
        highest usage fraction for that amino acid, skipping any
        candidate that would itself risk creating an out-of-frame AUG
        (ends in "A" or starts with "TG", matching `original_codon`).

        Examples
        --------
        >>> get_alternative_codon('GCC')
        ('GCT', 0.2301414614526459)

        Parameters
        ----------
        original_codon : str
            Codon to find an alternative for, e.g. "GCC", "GAG", "TCA".

        Returns
        -------
        tuple of (str, float)
            The alternative codon, and its usage fraction.
        """
        # Find the corresponding amino acid (ex: 'A', 'R', 'N')
        ori_codon = self.return_key(original_codon)

        # Get all the possible codons which product the key (ex: ['CAC': 0.5742015169781323, 'CAT': 0.4257984830218677])
        codons = list(CODON_DICT[ori_codon].keys())
        index = 0

        '''
        If any of the following condition is met, then increase index by 1 and choose the next possible codon instead
            1. If the alternative codon is the same as the original codon
            2. If the alternatives and the original codon both ends with A or starts with TG (to avoid potential out-of-frame AUG)
        
        '''
        # If the codon is the same as the original one and there's an alternative, get to the next one

        if len(codons) > 1 and codons[0] == original_codon:
            index += 1

        while (original_codon[2] == 'A' and codons[index][2] == 'A') or (original_codon[1:3] == 'TG' and codons[index][1:3] == 'TG'):
            if len(codons) > index +1:
                index += 1
            else:
                self.error_code = -1;
                break
    

        # The fraction of the new codon
        value = CODON_DICT[ori_codon][codons[index]]

        return codons[index], value
        
    def raiseWarning(self, error):
        """
        Emit a warning and record it, but only on the final recode attempt.

        Formats "error" as (start index, end index) so the caller can parse
        `self.error_list` and locate the problem region if needed, e.g.
        "AUG at [2] cannot be modified. Consider mutate/remove the sequence. (0, 1)".

        Parameters
        ----------
        error : str
            Error message to record.

        Returns
        -------
        None

        Notes
        -----
        Despite the name, this does not raise an exception. It only takes
        effect when `self.round == 10` (the last iteration of the retry
        loop in `remove_out_of_frame_start`) — on earlier rounds the
        message is silently dropped. When it does fire, it appends
        `error` to `self.error_list` (if not already present) and calls
        `warnings.warn(error)`.
        """
        error_message = error
        if self.round == 10 and error_message not in self.error_list:
            self.error_list.append(error_message) # Append error message to error_list
            warnings.warn(error_message)
    
    def generate_variant(self, mutation_list):
        """Build a recoded nucleotide sequence for a set of mutations.

        For each mutation, selects a synonymous codon combination for the
        surrounding window that avoids introducing new out-of-frame ATGs
        or BsaI/BsmBI restriction sites, preferring the smallest change
        from the original codons where possible.

        Parameters
        ----------
        mutation_list : list of str
            Mutation strings, each formatted as `"{wt_aa}{1-based pos}{mut_aa}"`,
            e.g. `["M14A", "R25G"]`.

        Returns
        -------
        tuple of (str, list)
            The recoded nucleotide sequence with all mutations applied,
            and the list of mutations (from `mutation_list`) for which no
            viable recoding was found.
        """
        mut_seq_nt = self.seq_nt
        failed = []
        print("Warning: Variant generation code may be unstable if mutation is in last four codons of protein.")
        for mut in mutation_list:
            wt_aa = mut[0]
            pos = int(mut[1:-1]) - 1  # Convert to 0-indexed
            mut_aa = mut[-1]

            if pos == 0:
                print(f"Skipping {mut}: cannot mutate the N-terminal initiator "
                      f"methionine (position 1) — it is the start codon.")
                failed.append(mut)
                continue

        
            pos_rec_start = max(pos*3 -9, 0) # need test case for this, WHAT IF METHIONINE IS SECOND AMINO ACID OR THIRD
            pos_rec_end = min(pos*3 + 12, len(mut_seq_nt)) # need test case for this, WHAT IF METHIONINE IS LAST AMINO ACID
    
            #include context sequences around the target codon
            flank_up = mut_seq_nt[pos_rec_start:pos * 3 - 3]
            flank_dn = mut_seq_nt[max(0, pos_rec_end-6):pos_rec_end]

            mut_seq_aa = str(Seq(mut_seq_nt).translate().upper())

            aa_up = mut_seq_aa[pos - 1] if pos > 0 else None
            aa_dn = mut_seq_aa[pos + 1] if pos < len(mut_seq_aa) - 1 else None

            # criteria for our recoding
            # 1. Does not add ATGs
            # 2. Requires the lowest number of changes
            # 3. Has a high frequency
            # 4. does not add a BsaI site or BsmBI site
            
            up_codons = list(CODON_DICT[aa_up].items()) if aa_up else [("", 1.0)]
            dn_codons = list(CODON_DICT[aa_dn].items()) if aa_dn else [("", 1.0)]
            combinations = list(itertools.product(up_codons, list(CODON_DICT[mut_aa].items()), dn_codons))

            
            # THIS FORMATTING WORKS FOR US BUT BUT MAY NOT WORK FOR EDGE CASES
            # self.seq_nt[pos_rec_start:pos*3-3], self.seq_nt[pos*3-3:pos*3], self.seq_nt[pos*3:pos*3+3], self.seq_nt[pos*3+3:pos*3+6], self.seq_nt[pos_rec_end-6:pos_rec_end]])
            # only choose combinations that do not create ATGs (consider 6 nucleotides on either side mutation site)
            filtered_combinations = []
            for combo in combinations:
                window = ''.join([
                    flank_up,
                    combo[0][0], combo[1][0], combo[2][0],
                    flank_dn
                ])

                
                atg_positions = [pos_rec_start + atg_pos for atg_pos in range(len(window) - 2) if window[atg_pos:atg_pos + 3] == 'ATG']

                # a violation cannot be the start codon and in frame atgs are not considered violations 
                atg_violation = any(((atg_pos > 2) and ((atg_pos - pos*3) % 3 != 0)) for atg_pos in atg_positions)
                
                # restriction site filtering for BsaI and BsmBI
                has_site = any(site in window for site in ['GGTCTC', 'GAGACC', 'CGTCTC', 'GAGACG'])

                if atg_violation or has_site:
                    continue

                filtered_combinations.append(combo)

            if filtered_combinations == []: # no combos useful for recoding
                print(f"there are no viable options for {mut} that don't contain an internal ATG or restriction site")
                failed.append(mut)
                continue
            
            else: # choose what codons will be used in the mutation
                
                # easiest mutation is to keep everything the same and just change the codon of residue position of interest with highest frequency codon
                combos_as_strings = [''.join([combo[0][0], combo[1][0], combo[2][0]]) for combo in filtered_combinations]
                
                easy_mut = [mut_seq_nt[pos*3-3:pos*3], list(CODON_DICT[mut_aa])[0], mut_seq_nt[pos*3+3:pos*3+6]]
                easy_mut_str = ''.join(easy_mut)
                
                if easy_mut_str in combos_as_strings: # if easy mutations is in our useable list, then use it
                    mut_seq_nt = mut_seq_nt[:pos*3-3] + easy_mut_str + mut_seq_nt[pos*3+6:]
                    continue

                # Cases for changing one codon up or downstream of the mutation site or choosing the highest efficiency combination
                sorted_combinations = sorted(filtered_combinations, key=self.calculate_codons_frequency, reverse=True) # sort all options by frequency
                high_eff_combo = sorted_combinations[0]
                main_combos = [high_eff_combo]

                medium_mut_up = [combo for combo in sorted_combinations if combo[0][0] == mut_seq_nt[pos*3-3:pos*3]] # WILL FAIL TEST CASE, the codon upstream of the mutation doesn't need to change, take highest efficnecy
                if medium_mut_up != []:
                    if float(medium_mut_up[0][2][1]) > 0.2: # if the codon being replaced has an efficiency greater than 0.2, consider the recoding combo
                        main_combos += [(medium_mut_up[0])]

                medium_mut_dn = [combo for combo in sorted_combinations if combo[2][0] == mut_seq_nt[pos*3+3:pos*3+6]] # WILL FAIL TEST CASE, the codon downstream of the mutation doesn't need to change
                if medium_mut_dn != []:
                    if float(medium_mut_dn[0][0][1]) > 0.2: # if the codon being replaced has an efficiency greater than 0.2, consider the recoding combo
                        main_combos += [(medium_mut_dn[0])]

                # sort the final combos
                sorted_main_combos = sorted(main_combos, key=self.calculate_codons_frequency, reverse=True)
                
                # make the final decision
                if len(sorted_main_combos) > 1: # go for the 6 bp change
                    medium_mut_str = ''.join([sorted_main_combos[1][0][0], sorted_main_combos[1][1][0], sorted_main_combos[1][2][0]])
                    mut_seq_nt = mut_seq_nt[:pos*3-3] + medium_mut_str + mut_seq_nt[pos*3+6:]
                
                else: # if no medium mutations availible, go for highest efficiency
                    hard_mut_str = ''.join([sorted_main_combos[0][0][0], sorted_main_combos[0][1][0], sorted_main_combos[0][2][0]])
                    mut_seq_nt = mut_seq_nt[:pos*3-3] + hard_mut_str + mut_seq_nt[pos*3+6:]

        # final check for ATGs
        if "ATG" in mut_seq_nt[3:]:
            print(f"Note: Generated sequence still contains internal ATGs")

        return mut_seq_nt, failed

    
    def make_dms_input(self, mut_pos, save_path=None):
        """Build a deep-mutational-scan input: every amino acid at each position.

        For each position in `mut_pos`, generates all 20 substitution
        variants (one row per amino acid in `AMINO_ACIDS`).

        Parameters
        ----------
        mut_pos : list of int
            0-indexed positions to mutate.
        save_path : str, optional
            If given, the resulting dataframe is also written here as CSV
            and stored as `self.dms_input_path`.

        Returns
        -------
        pandas.DataFrame
            One row per (position, amino acid) combination, with columns
            `mutant` (e.g. "M14A"), `position_1_idx`, and
            `mutated_sequence`. Also stored as `self.dms_input`;
            `self.mut_pos` is set to `mut_pos`.
        """
        
        mutations_list = []
        index_list = []
        mutated_seq_list =[]
        
        for pos in mut_pos:
            for aa in AMINO_ACIDS:
                
                mut_str = str(self.seq[pos]) + str(pos+1) + str(aa)
                mutations_list.append(mut_str)
                index_list.append(pos+1)

                mutated_seq = self.seq[:pos] + aa + self.seq[pos+1:]
                mutated_seq_list.append(mutated_seq)
               

        dms_df = pd.DataFrame({'mutant' : mutations_list, "position_1_idx" : index_list, "mutated_sequence" : mutated_seq_list})
        dms_df["mutated_sequence"] = dms_df["mutated_sequence"].astype(str)
        
        # save only if string provided
        if save_path:
            dms_df.to_csv(save_path)
            self.dms_input_path = save_path
            
        self.dms_input = dms_df
        self.mut_pos = mut_pos
        return dms_df
    
    def generate_deepmsa_sh(self, job_name, email, slurm_account, base_dir, input_dir, output_dir, conda_env_name):
        """Write the FASTA input and 3-step sbatch scripts for a DeepMSA2 run.

        Writes the amino-acid sequence to `input_dir` as FASTA, then
        writes (but does not submit) three sbatch scripts implementing
        DeepMSA2's step 1/2/3 pipeline.

        Parameters
        ----------
        job_name : str
            Base name used for the job and its output files.
        email : str
            Address for Slurm job-status notifications.
        slurm_account : str
            Slurm account to charge the jobs to.
        base_dir : str
            Directory containing the DeepMSA2 install (`anaconda3/`,
            `DeepMSA2_noIMG.py`, `MSA_selection.py`).
        input_dir : str
            Directory to write the FASTA input into.
        output_dir : str
            Directory for the generated sbatch scripts and Slurm logs.
        conda_env_name : str
            Conda environment to activate for the DeepMSA2 run.

        Returns
        -------
        tuple of (str, str, str)
            Paths to the step 1, step 2, and step 3 sbatch scripts.
        """

        record = SeqRecord(self.seq, id=self.user_seq_id, description="DeepMSA2 input fasta")

        fasta_input_path =os.path.join(input_dir, f"{self.user_seq_id}.fasta")
        
        # Write to a FASTA file
        with open(fasta_input_path, "w") as output_handle:
                writer = FastaWriter(output_handle, wrap=None)  # wrap=None disables line wrapping
                writer.write_header()
                writer.write_record(record)
    
        # make one directory for all the files, no seperate step 1/2/3 directory
        os.makedirs(output_dir, exist_ok=True)
        step_1_job_name = f"step_1_{job_name}"
        step_1_script_path = os.path.join(output_dir, f"{step_1_job_name}.sh")
        step_1_script = textwrap.dedent(f"""
        #!/bin/bash
        #SBATCH --time=00:20:00
        #SBATCH --cpus-per-task=10
        #SBATCH --nodes=1
        #SBATCH --mem=16G
        #SBATCH --gres=gpu:p100:1
        #SBATCH --partition=gpu
        #SBATCH -J {step_1_job_name}
        #SBATCH --output={output_dir}/{step_1_job_name}.out
        #SBATCH --error={output_dir}/{step_1_job_name}.err

        source "{base_dir}/anaconda3/bin/activate" {conda_env_name}


        python {base_dir}/DeepMSA2_noIMG.py -i={fasta_input_path} -o={output_dir}/{job_name} -run_type=sbatch
            """)
        
        # Step 2 Script
        step_2_job_name = f"step_2_{job_name}"
        step_2_script_path = os.path.join(output_dir, f"{step_2_job_name}.sh")
        step_2_script = textwrap.dedent(f"""
        #!/bin/bash
        #SBATCH --time=01:00:00
        #SBATCH --cpus-per-task=10
        #SBATCH --nodes=1
        #SBATCH --mem=16G
        #SBATCH --gres=gpu:p100:1
        #SBATCH --partition=gpu
        #SBATCH -J {step_2_job_name}
        #SBATCH --mail-user={email}
        #SBATCH --account={slurm_account}
        #SBATCH --mail-type=BEGIN
        #SBATCH --mail-type=END
        #SBATCH --mail-type=FAIL
        #SBATCH --output={output_dir}/{step_2_job_name}.out
        #SBATCH --error={output_dir}/{step_2_job_name}.err

        source "{base_dir}/anaconda3/bin/activate" {conda_env_name}

        python {base_dir}/DeepMSA2_IMG.py -i={output_dir}/{job_name}/seq.fasta -o={output_dir}/{job_name} -run_type=sbatch
            """)
        
        # Step 3 Script
        step_3_job_name = f"step_3_{job_name}"
        step_3_script_path = os.path.join(output_dir, f"{step_3_job_name}.sh")
        step_3_script = textwrap.dedent(f"""
        #!/bin/bash
        #SBATCH --time=01:00:00
        #SBATCH --cpus-per-task=10
        #SBATCH --nodes=1
        #SBATCH --mem=16G
        #SBATCH --gres=gpu:p100:1
        #SBATCH --partition=gpu
        #SBATCH -J {step_3_job_name}
        #SBATCH --mail-user={email}
        #SBATCH --account={slurm_account}
        #SBATCH --mail-type=BEGIN
        #SBATCH --mail-type=END
        #SBATCH --mail-type=FAIL
        #SBATCH --output={output_dir}/{step_3_job_name}.out
        #SBATCH --error={output_dir}/{step_3_job_name}.err

        source "{base_dir}/anaconda3/bin/activate" {conda_env_name}

        python {base_dir}/MSA_selection.py -i={fasta_input_path} -o={output_dir}/{job_name} -run_type=sbatch
            """)
        # Write all scripts
        write_script(step_1_script_path, step_1_script)
        write_script(step_2_script_path, step_2_script)
        write_script(step_3_script_path, step_3_script)

        return step_1_script_path, step_2_script_path, step_3_script_path

    def write_ddg_monomer_mut_files(self, output_dir, z=1, series=None):
        """
        Split mutations into files of at most `z` mutations each, in the
        Rosetta ddg_monomer mutfile format.

        Parameters
        ----------
        output_dir : str
            Directory to write the mutation files into.
        z : int, optional
            Maximum number of mutations per file. Default is 1.
        series : pandas.Series, optional
            Mutation strings (e.g. "M14A"). Defaults to
            `self.dms_input['mutant']` if not given.

        Returns
        -------
        tuple of (list, list)
            1-based file indices, and the corresponding file paths.
        """
        if series is None:
            series = self.dms_input['mutant'] # use the dms_input attribute if series is not provided
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Chunk mutations into groups of size Z
        chunks = [series[i:i + z] for i in range(0, len(series), z)]
        
        file_paths_list = []
        file_idx_list = []

        for idx, chunk in enumerate(chunks):
            file_name = f"mutation_file_{idx + 1}.txt"
            file_path = os.path.join(output_dir, file_name)

            file_paths_list.append(file_path)
            file_idx_list.append(idx + 1)
            
            with open(file_path, "w") as f:
                f.write(f"total {len(chunk)}\n")
                for mutation in chunk:
                    # Assumes the mutation is formatted as `M14A`, needs to be split into "M 14 A"
                    wt = mutation[0]
                    resnum = mutation[1:-1]
                    mut = mutation[-1]
                    f.write(f"1\n")
                    f.write(f"{wt} {resnum} {mut}\n")

        return file_idx_list, file_paths_list

    def write_ddg_multimer_mut_files(self, output_dir, z=1, series=None, num_chains=6):
        """
        Split mutations into files of at most `z` mutations each, in the
        Rosetta ddg_monomer multimer mutfile format (one mutation block
        repeated per chain, with residue numbers offset by chain length).

        Parameters
        ----------
        output_dir : str
            Directory to write the mutation files into.
        z : int, optional
            Maximum number of mutations per file. Default is 1.
        series : pandas.Series, optional
            Mutation strings (e.g. "M14A"). Defaults to
            `self.dms_input['mutant']` if not given.
        num_chains : int, optional
            Number of identical chains in the multimer. Default is 6.

        Returns
        -------
        tuple of (list, list)
            1-based file indices, and the corresponding file paths.
        """

        print("Warning: Multimer ddg can only be used with 6 chains containing 6 mutations as implemented.\nEdits may be required for other configurations.")
        if series is None:
            series = self.dms_input['mutant'] # use the dms_input attribute if series is not provided
        
        chain_len = len(self.seq)

        os.makedirs(output_dir, exist_ok=True)
        
        # Chunk mutations into groups of size Z
        chunks = [series[i:i + z] for i in range(0, len(series), z)]
        
        file_paths_list = []
        file_idx_list = []

        for idx, chunk in enumerate(chunks):
            file_name = f"mutation_file_{idx + 1}.txt"
            file_path = os.path.join(output_dir, file_name)

            file_paths_list.append(file_path)
            file_idx_list.append(idx + 1)
           
            with open(file_path, "w") as f:
                f.write(f"total {num_chains}\n")
                for mutation in chunk:
                    # Assumes the mutation is formatted as `M14A`, needs to be split into "M 14 A"
                    wt = mutation[0]
                    resnum = mutation[1:-1]
                    mut = mutation[-1]
                    f.write(f"6\n")
                    for c in range(1, num_chains + 1):
                        f.write(f"{wt} {resnum} {mut}\n")
                        resnum = int(resnum) + chain_len
        return file_idx_list, file_paths_list
    
    def slurm_franz_cartddg(self, job_name_str, batch, cart_out_dir, input_PDB_path, iterations, mutation_file, frag_nbrs,rosetta_bin=ROSETTA_BIN_PATH, conda_env=ROSETTA_ENV):
        """Submit a batch of Rosetta cartesian_ddg jobs via Slurm.

        Parameters
        ----------
        job_name_str : str
            String to be included in the job name for identification.
        batch : int
            Batch number for the job.
        cart_out_dir : str
            Directory where the output files will be saved.
        input_PDB_path : str
            Path to the input PDB file.
        iterations : int
            Number of iterations for the ddg calculation.
        mutation_file : str
            Path to the mutation file containing the mutations to be applied.
        frag_nbrs : int
            Number of fragment neighbors to consider.
        rosetta_bin : str, optional
            Path to the Rosetta binary directory. Defaults to `ROSETTA_BIN_PATH`.
        conda_env : str, optional
            Name of the conda environment to activate. Defaults to `ROSETTA_ENV`.

        Returns
        -------
        str
            Path to the generated sbatch script.
        """
        os.makedirs(cart_out_dir, exist_ok=True)

        job_name=f"franz_cartddg_{job_name_str}"

        slurm_script = textwrap.dedent(f"""\
        #!/bin/bash
        #SBATCH --job-name={job_name}
        #SBATCH --time=4:00:00
        #SBATCH --nodes=1
        #SBATCH --ntasks=1
        #SBATCH --cpus-per-task=4
        #SBATCH --mem=8G

        #SBATCH --output={cart_out_dir}/{job_name}_%j.out
        #SBATCH --error={cart_out_dir}/{job_name}_%j.err


        set -x
        set -eo pipefail
        export PYTHONNOUSERSITE=1

        {env_setup_line(conda_env)}
        python -c "import sys; print('[muteme] interpreter:', sys.executable, sys.version.split()[0])"

        temp_dir=$(mktemp -d)

        cd ${{temp_dir}}

        # Run the Rosetta command
        {rosetta_bin}/cartesian_ddg.default.linuxgccrelease \\
                    -s {input_PDB_path} \\
                    -ddg::iterations {iterations} \\
                    -ddg::score_cutoff 1.0 \\
                    -ddg::dump_pdbs true \\
                    -ddg::bbnbrs 1 \\
                    -score:weights ref2015_cart \\
                    -ddg::mut_file {mutation_file} \\
                    -ddg:frag_nbrs {frag_nbrs} \\
                    -ignore_zero_occupancy false \\
                    -missing_density_to_jump \\
                    -ddg:flex_bb false \\
                    -ddg::force_iterations false \\
                    -fa_max_dis 9.0 \\
                    -ddg::json true \\
                    -ddg:legacy false \\
                    > ${{temp_dir}}/{job_name_str}_franz_cartddg_log_{batch}.log

        for file in ${{temp_dir}}/*; do
            base_name=$(basename "$file")  # Extract the file name
            mv "$file" "{cart_out_dir}/{batch}_batch_${{base_name}}"  # Move and rename
        done

        if [ -d "${{temp_dir}}" ]; then
            rm -rf "${{temp_dir}}"
        fi
            """)
        # Write the script to a file
        slurm_script = inject_directives(slurm_script, gpu=False)
        slurm_script_path = os.path.join(cart_out_dir, f"{job_name}.sh")
        with open(slurm_script_path, "w") as script_file:
            script_file.write(slurm_script)

        # Submit the SLURM job
        subprocess.run(["sbatch", slurm_script_path])

        return slurm_script_path

    def slurm_post_process_calc_ddg(self, job_name_str, ddg_files_dir, output_path, conda_env=MUTEME_ENV ):
        """Submit a Slurm job to parse Rosetta cartesian_ddg output into a table.

        Runs `parse_cart_ddg.py` on the batch output files from
        `slurm_franz_cartddg`.

        Parameters
        ----------
        job_name_str : str
            String to be included in the job name for identification.
        ddg_files_dir : str
            Directory containing the per-batch cartesian_ddg output files.
        output_path : str
            Path to write the parsed ddG table to.
        conda_env : str, optional
            Name of the conda environment to activate before running the script (default is "muteme_env").

        Returns
        -------
        str
            Path to the generated sbatch script.
        """

        job_name=f"process_franz_cartddg_{job_name_str}"

        slurm_script = textwrap.dedent(f"""\
        #!/bin/bash
        #SBATCH --job-name={job_name}
        #SBATCH --time=4:00:00
        #SBATCH --nodes=1
        #SBATCH --ntasks=1
        #SBATCH --cpus-per-task=4
        #SBATCH --mem=6G

        #SBATCH --output={ddg_files_dir}/{job_name}_%j.out
        #SBATCH --error={ddg_files_dir}/{job_name}_%j.err


        set -x
        set -eo pipefail
        export PYTHONNOUSERSITE=1

        {env_setup_line(conda_env)}
        python -c "import sys; print('[muteme] interpreter:', sys.executable, sys.version.split()[0])"

        python {PARSE_CARTDDG_PATH} --ddg_files_dir "{ddg_files_dir}" \\
                                    --wt_aa_seq "{self.seq}" \\
                                    --output_file "{output_path}" \\
                                    --name_col 2 \\
                                    --total_col 3 \\
                                    
        
        """)
        # Write the script to a file
        slurm_script = inject_directives(slurm_script, gpu=False)
        slurm_script_path = os.path.join(ddg_files_dir, f"{job_name}.sh")
        with open(slurm_script_path, "w") as script_file:
            script_file.write(slurm_script)

        # Submit the SLURM job
        subprocess.run(["sbatch", slurm_script_path])

        return slurm_script_path
    
    def slurm_esmc(self, job_name, output_dir, model="esmc_600m", predict_script=ESMC_PYTHON_SCRIPT,conda_env=EMC_ENV):
        """Submit an ESM-C scoring job via Slurm.

        Computes wt-marginal, single-mask-marginal, and full-mask-marginal
        scores for the DMS input in one run, writing one CSV per strategy
        to `output_dir`.

        Parameters
        ----------
        job_name : str
            Name for the job and its output files.
        output_dir : str
            Directory for Slurm logs, the generated sbatch script, and
            the three scoring output CSVs.
        model : str, optional
            ESM-C model name. Default is "esmc_600m".
        predict_script : str, optional
            Path to the scoring script to run. Defaults to
            `ESMC_PYTHON_SCRIPT` (`muteme/esmc/esmc.py`).
        conda_env : str
                    Conda environment to activate for the run.

        Returns
        -------
        str
            Path to the generated sbatch script.

        Notes
        -----
        Runs CPU-only — the generated script sets
        `CUDA_VISIBLE_DEVICES=""` and requests no GPU resources.
        """
        os.makedirs(output_dir, exist_ok=True)
        stdout_log = os.path.join(output_dir, f"{job_name}.out")
        stderr_log = os.path.join(output_dir, f"{job_name}.err")

        # Properly formatted SLURM script
        slurm_script = textwrap.dedent(f"""\
        #!/bin/bash
        #SBATCH --time=8:00:00
        #SBATCH --cpus-per-task=26
        #SBATCH --nodes=1
        #SBATCH --mem=64G
        #SBATCH -J {job_name}

        #SBATCH --output {stdout_log} # STDOUT
        #SBATCH --error={stderr_log} # STDERR

        set -x
        set -eo pipefail
        export PYTHONNOUSERSITE=1

        {env_setup_line(conda_env)}
        python -c "import sys; print('[muteme] interpreter:', sys.executable, sys.version.split()[0])"

        export CUDA_VISIBLE_DEVICES=""
        python {predict_script} \
            --model_name {model} \
            --output_dir {output_dir} \
            --wt_aa_sequence {self.seq} \
            --dms_input_path {self.dms_input_path} \
            """)
        slurm_script = inject_directives(slurm_script, gpu=False)
        slurm_script_path = os.path.join(output_dir, f"{job_name}.sh")

        # Ensure script is written with correct newlines
        with open(slurm_script_path, "w", newline="\n") as script_file:
            script_file.write(slurm_script.strip() + "\n")  # Strip any leading/trailing spaces & ensure a final newline

        # Submit the SLURM job
        subprocess.run(["sbatch", slurm_script_path])

        return slurm_script_path
    
    def parse_esmc_scores(self, esmc_intermediates_dir, esmc_output_prediction_path):
        """Parse the ESMC scores and save to a file.

        Parameters
        ----------
        esmc_intermediates_dir : str
            Path to the directory containing the intermediate CSV files generated by ESMC.
        esmc_output_prediction_path : str
            Path to the output CSV file where the final predictions will be saved.
        Returns
        -------
        None
            The function saves the parsed scores to the specified output file.
        """

        esmc_df = pd.read_csv(self.dms_input_path)[["mutant"]]
        csv_path_list =  [os.path.join(esmc_intermediates_dir,f)  for f in os.listdir(esmc_intermediates_dir) if f.endswith(".csv")]

        for csv in csv_path_list:
            csv_df = pd.read_csv(csv, index_col=False).drop(columns = ["position_1_idx"])
            esmc_df = esmc_df.merge(csv_df, on="mutant", how="left")

        esmc_df.to_csv(esmc_output_prediction_path, index=False) 


    def slurm_protein_mpnnddg_singularity(self, job_name_str, run_dir, model_type, input_PDB_path, output_basename, conda_env=PROTEIN_MPNN_DDG_ENV):
        """Submit a ProteinMPNN-ddG scoring job via Singularity, over Slurm.

        Pulls the `proteinmpnn_ddg` Singularity image into `run_dir` if
        not already present, then runs `predict.py` against chain A of
        `input_PDB_path`.

        Parameters
        ----------
        job_name_str : str
            String to be included in the job name for identification.
        run_dir : str
            Directory holding (or to hold) the Singularity image; also
            bound into the container as `/workspace/input`.
        model_type : str
            ProteinMPNN-ddG model name, e.g. "v_48_020".
        input_PDB_path : str
            Path to the input PDB file.
        output_basename : str
            Output filename (written under `run_dir`).
        conda_env : str
            Conda environment to activate before running Singularity.

        Returns
        -------
        str
            Path to the generated sbatch script.

        Notes
        -----
        Only scores chain A — not parameterized for other chains or
        multimers. Requires a GPU: requests `--partition=gpu`,
        `--gres=gpu:p100:1`, and runs the container with `singularity
        exec --nv` for NVIDIA GPU access.
        """

        job_name=f"protein_mpnn_ddg_{job_name_str}"

        # The image lives in CONTAINER_DIR and is shared by every run. It used to
        # be pulled into run_dir on each run, and a missing path separator put it
        # beside that directory rather than inside it, so each target re-pulled a
        # 4.38 GB image. Pulled by digest, since the 1.0.0_base tag is mutable.
        ddg_image = os.path.join(CONTAINER_DIR, PROTEINMPNN_DDG_SIF)
        os.makedirs(CONTAINER_DIR, exist_ok=True)

        # In container mode take apptainer from the module path, so this arm does
        # not depend on the singularity pinned in the proteinmpnn_ddg conda env
        # (that yml no longer solves -- see docs/phase_0.md section 3.5).
        container_cmd = APPTAINER_BIN if USE_CONTAINERS else "singularity"

        slurm_script = textwrap.dedent(f"""\
        #!/bin/bash
        #SBATCH --job-name={job_name}
        #SBATCH --time=8:00:00
        #SBATCH --nodes=1
        #SBATCH --ntasks=1
        #SBATCH --cpus-per-task=16
        #SBATCH --mem=50G

        #SBATCH --output={run_dir}/{job_name}_%j.out
        #SBATCH --error={run_dir}/{job_name}_%j.err


        set -x
        set -eo pipefail
        export PYTHONNOUSERSITE=1

        {env_setup_line(conda_env)}
        python -c "import sys; print('[muteme] interpreter:', sys.executable, sys.version.split()[0])"

        if [ ! -f {ddg_image} ]; then
            {container_cmd} pull {ddg_image} docker://ghcr.io/peptoneltd/proteinmpnn_ddg@{PROTEINMPNN_DDG_DIGEST}
        fi

        export MPLBACKEND=Agg  # Set Matplotlib to use a non-interactive backend

        # Run the command
        {container_cmd} exec --nv --bind {run_dir}:/workspace/input {ddg_image} /opt/conda/bin/python3 /app/proteinmpnn_ddg/predict.py \\
            --pdb_path /workspace/input/{os.path.basename(input_PDB_path)} \\
            --chains A \\
            --outpath /workspace/input/{output_basename} \\
            --seed 42 \\
            --model_name {model_type}
        """
        )

        # Write the script to a file
        slurm_script = inject_directives(slurm_script, gpu=True)
        slurm_script_path = os.path.join(run_dir, f"{job_name}.sh")
        with open(slurm_script_path, "w") as script_file:
            script_file.write(slurm_script)

        # Submit the SLURM job
        subprocess.run(["sbatch", slurm_script_path])

        return slurm_script_path
    
    def parse_protein_mpnnddg_scores(self, input_file, output_file, positions=None, score_title="protein_mpnn"):
        """Parse ProteinMPNN-ddG scores into a per-mutant CSV.

        Parameters
        ----------
        input_file : str
            Path to the raw ProteinMPNN-ddG output CSV.
        output_file : str
            Path to write the parsed per-mutant scores to, as CSV.
        positions : list of int, optional
            0-indexed positions to keep. Defaults to `self.mut_pos` if
            not given.
        score_title : str, optional
            Prefix for the output score columns. Default is "protein_mpnn".

        Returns
        -------
        None
            The function saves the parsed scores to the specified output file.
        """
        if positions is None:
            positions = self.mut_pos

        process_protein_mpnn_ddg(input_file=input_file, output_file=output_file, positions=positions, score_title=score_title)

        return
    

    def slurm_ligand_mpnn(self, job_name_str, outdir,  model_type, model_path, input_PDB_path, package_bin=LIGAND_MPNN_BIN,conda_env=LIGAND_MPNN_ENV, no_batches=10):
        """Submit a LigandMPNN scoring job via Slurm.

        Parameters
        ----------
        job_name_str : str
            String to be included in the job name for identification.
        outdir : str
            Working/output directory for the job, its sbatch script,
            and Slurm logs.
        package_bin : str
            Directory containing LigandMPNN's `score.py`.
        model_type : str
            LigandMPNN model type.
        model_path : str
            Path to the LigandMPNN model checkpoint.
        input_PDB_path : str
            Path to the input PDB file.
        conda_env : str, optional
            Conda environment name or path to activate for the run. Default is `LIGAND_MPNN_ENV`.
        no_batches : int, optional
            Number of batches to split scoring into. Default is 10.

        Returns
        -------
        str
            Path to the generated sbatch script.
        """

        job_name=f"ligand_mpnn_{job_name_str}"

        slurm_script = textwrap.dedent(f"""\
        #!/bin/bash
        #SBATCH --job-name={job_name}
        #SBATCH --time=8:00:00
        #SBATCH --nodes=1
        #SBATCH --ntasks=1
        #SBATCH --cpus-per-task=16
        #SBATCH --mem=64G

        #SBATCH --output={outdir}/{job_name}_%j.out
        #SBATCH --error={outdir}/{job_name}_%j.err

        set -x
        set -eo pipefail
        export PYTHONNOUSERSITE=1

        {env_setup_line(conda_env)}
        python -c "import sys; print('[muteme] interpreter:', sys.executable, sys.version.split()[0])"

        cd {outdir}

        # Run the LigandMPNN command
        python {package_bin}/score.py \
                --model_type {model_type} \
                --checkpoint_ligand_mpnn {model_path} \
                --single_aa_score 1\
                --pdb_path {input_PDB_path} \
                --out_folder {outdir} \
                --use_sequence 1\
                --batch_size 1 \
                --number_of_batches {no_batches}

        # for file in ${{temp_dir}}/*; do
        #     base_name=$(basename "$file")  # Extract the file name
        #     mv "$file" "{outdir}/${{base_name}}"  # Move and rename
        # done

        # if [ -d "${{temp_dir}}" ]; then
        #     rm -rf "${{temp_dir}}"
        # fi
            """)
        # Write the script to a file
        slurm_script = inject_directives(slurm_script, gpu=False)
        slurm_script_path = os.path.join(outdir, f"{job_name}.sh")
        with open(slurm_script_path, "w") as script_file:
            script_file.write(slurm_script)
 
        # Submit the SLURM job
        subprocess.run(["sbatch", slurm_script_path])

        return slurm_script_path
    
    def slurm_protein_mpnn_homo_oligomer(self, job_name_str, outdir,  model_type, model_path, input_PDB_path, conda_env=LIGAND_MPNN_ENV,package_bin=LIGAND_MPNN_BIN, no_batches=10):
        """Submit a ProteinMPNN scoring job for a homo-oligomer via Slurm.

        Parameters
        ----------
        job_name_str : str
            String to be included in the job name for identification.
        outdir : str
            Working/output directory for the job, its sbatch script,
            and Slurm logs.
        model_type : str
            ProteinMPNN model type.
        model_path : str
            Path to the ProteinMPNN model checkpoint.
        input_PDB_path : str
            Path to the input PDB file.
        conda_env : str, optional
            Conda environment name or path to activate for the run. Default is `LIGAND_MPNN_ENV`.
        package_bin : str
            Directory containing ProteinMPNN's `score.py`.
        no_batches : int, optional
            Number of batches to split scoring into. Default is 10.

        Returns
        -------
        str
            Path to the generated sbatch script.
        """

        job_name=f"protein_mpnn_{job_name_str}"

        slurm_script = textwrap.dedent(f"""\
        #!/bin/bash
        #SBATCH --job-name={job_name}
        #SBATCH --time=8:00:00
        #SBATCH --nodes=1
        #SBATCH --ntasks=1
        #SBATCH --cpus-per-task=16
        #SBATCH --mem=64G

        #SBATCH --output={outdir}/{job_name}_%j.out
        #SBATCH --error={outdir}/{job_name}_%j.err

        set -x
        set -eo pipefail
        export PYTHONNOUSERSITE=1

        {env_setup_line(conda_env)}
        python -c "import sys; print('[muteme] interpreter:', sys.executable, sys.version.split()[0])"

        cd {outdir}

        # Run the Protein_MPNN command
        python {package_bin}/score.py \
                --model_type {model_type} \
                --checkpoint_protein_mpnn {model_path} \
                --single_aa_score 1\
                --pdb_path {input_PDB_path} \
                --out_folder {outdir} \
                --use_sequence 1\
                --batch_size 1 \
                --number_of_batches {no_batches} \
                --homo_oligomer 1

        # for file in ${{temp_dir}}/*; do
        #     base_name=$(basename "$file")  # Extract the file name
        #     mv "$file" "{outdir}/${{base_name}}"  # Move and rename
        # done

        # if [ -d "${{temp_dir}}" ]; then
        #     rm -rf "${{temp_dir}}"
        # fi
            """)
        # Write the script to a file
        slurm_script = inject_directives(slurm_script, gpu=False)
        slurm_script_path = os.path.join(outdir, f"{job_name}.sh")
        with open(slurm_script_path, "w") as script_file:
            script_file.write(slurm_script)
 
        # Submit the SLURM job
        subprocess.run(["sbatch", slurm_script_path])

        return slurm_script_path
    
    def slurm_protein_mpnn_symm_residues(self, job_name_str, outdir, model_type, model_path, input_PDB_path, symmetry_residues, no_batches=10, conda_env=LIGAND_MPNN_ENV, package_bin=LIGAND_MPNN_BIN):
        """Submit a ProteinMPNN scoring job with symmetric residues via Slurm.

        Parameters
        ----------
        job_name_str : str
            String to be included in the job name for identification.
        outdir : str
            Working/output directory for the job, its sbatch script,
            and Slurm logs.
        model_type : str
            ProteinMPNN model type.
        model_path : str
            Path to the ProteinMPNN model checkpoint.
        input_PDB_path : str
            Path to the input PDB file.
        conda_env : str, optional
            Conda environment name or path to activate for the run. Default is `LIGAND_MPNN_ENV`.
        symmetry_residues : str
            Residue groups to tie as symmetric, passed through to
            ProteinMPNN's `--symmetry_residues`.
        no_batches : int, optional
            Number of batches to split scoring into. Default is 10.
        package_bin : str
                    Directory containing ProteinMPNN's `score.py`.

        Returns
        -------
        str
            Path to the generated sbatch script.
        """

        job_name=f"protein_mpnn_{job_name_str}"

        slurm_script = textwrap.dedent(f"""\
        #!/bin/bash
        #SBATCH --job-name={job_name}
        #SBATCH --time=8:00:00
        #SBATCH --nodes=1
        #SBATCH --ntasks=1
        #SBATCH --cpus-per-task=16
        #SBATCH --mem=100G

        #SBATCH --output={outdir}/{job_name}_%j.out
        #SBATCH --error={outdir}/{job_name}_%j.err


        set -x
        set -eo pipefail
        export PYTHONNOUSERSITE=1

        {env_setup_line(conda_env)}
        python -c "import sys; print('[muteme] interpreter:', sys.executable, sys.version.split()[0])"

        cd {outdir}

        # Run the Protein_MPNN command
        python {package_bin}/score.py \
                --model_type {model_type} \
                --checkpoint_protein_mpnn {model_path} \
                --single_aa_score 1\
                --pdb_path {input_PDB_path} \
                --out_folder {outdir} \
                --use_sequence 1\
                --batch_size 1 \
                --number_of_batches {no_batches}\
                --symmetry_residues "{symmetry_residues}"

        # for file in ${{temp_dir}}/*; do
        #     base_name=$(basename "$file")  # Extract the file name
        #     mv "$file" "{outdir}/${{base_name}}"  # Move and rename
        # done

        # if [ -d "${{temp_dir}}" ]; then
        #     rm -rf "${{temp_dir}}"
        # fi
            """)
        # Write the script to a file
        slurm_script = inject_directives(slurm_script, gpu=False)
        slurm_script_path = os.path.join(outdir, f"{job_name}.sh")
        with open(slurm_script_path, "w") as script_file:
            script_file.write(slurm_script)
 
        # Submit the SLURM job
        subprocess.run(["sbatch", slurm_script_path])

        return slurm_script_path
    
    def slurm_protein_mpnn_monomer(self, job_name_str, outdir, model_type, model_path, input_PDB_path, conda_env=LIGAND_MPNN_ENV,  package_bin=LIGAND_MPNN_BIN, no_batches=10):
        """Submit a ProteinMPNN scoring job for a monomer via Slurm.

        Parameters
        ----------
        job_name_str : str
            String to be included in the job name for identification.
        outdir : str
            Working/output directory for the job, its sbatch script,
            and Slurm logs.
        model_type : str
            ProteinMPNN model type.
        model_path : str
            Path to the ProteinMPNN model checkpoint.
        input_PDB_path : str
            Path to the input PDB file.
        conda_env : str, optional
            Conda environment name or path to activate for the run. Default is `LIGAND_MPNN_ENV`.
        no_batches : int, optional
            Number of batches to split scoring into. Default is 10.
        package_bin : str, optional
            Directory containing ProteinMPNN's `score.py`. Default is `LIGAND_MPNN_BIN`.

        Returns
        -------
        str
            Path to the generated sbatch script.
        """

        job_name=f"protein_mpnn_{job_name_str}"

        slurm_script = textwrap.dedent(f"""\
        #!/bin/bash
        #SBATCH --job-name={job_name}
        #SBATCH --time=8:00:00
        #SBATCH --nodes=1
        #SBATCH --ntasks=1
        #SBATCH --cpus-per-task=16
        #SBATCH --mem=100G

        #SBATCH --output={outdir}/{job_name}_%j.out
        #SBATCH --error={outdir}/{job_name}_%j.err


        set -x
        set -eo pipefail
        export PYTHONNOUSERSITE=1

        {env_setup_line(conda_env)}
        python -c "import sys; print('[muteme] interpreter:', sys.executable, sys.version.split()[0])"

        cd {outdir}

        # Run the Protein_MPNN command
        python {package_bin}/score.py \
                --model_type {model_type} \
                --checkpoint_protein_mpnn {model_path} \
                --single_aa_score 1\
                --pdb_path {input_PDB_path} \
                --out_folder {outdir} \
                --use_sequence 1\
                --batch_size 1 \
                --number_of_batches {no_batches}\

        # for file in ${{temp_dir}}/*; do
        #     base_name=$(basename "$file")  # Extract the file name
        #     mv "$file" "{outdir}/${{base_name}}"  # Move and rename
        # done

        # if [ -d "${{temp_dir}}" ]; then
        #     rm -rf "${{temp_dir}}"
        # fi
            """)
        # Write the script to a file
        slurm_script = inject_directives(slurm_script, gpu=False)
        slurm_script_path = os.path.join(outdir, f"{job_name}.sh")
        with open(slurm_script_path, "w") as script_file:
            script_file.write(slurm_script)
 
        # Submit the SLURM job
        subprocess.run(["sbatch", slurm_script_path])

        return slurm_script_path
    
    def parse_ligand_mpnn_scores(self, ligand_mpnn_intermediates_dir, output_file, positions=None, protein_seq=None, score_title="ligand_mpnn"):
        """Parse LigandMPNN scores into a per-mutant CSV.

        Converts each `.pt` file in `ligand_mpnn_intermediates_dir` to a
        CSV (written into the same directory), then merges all CSVs
        there into one table keyed on `mutant`.

        Parameters
        ----------
        ligand_mpnn_intermediates_dir : str
            Path to the directory containing the intermediate `.pt`
            files generated by LigandMPNN. Per-file CSVs are also
            written here — see Notes.
        output_file : str
            Path to write the final merged per-mutant scores to, as CSV.
        positions : list, optional
            Positions to consider for parsing. Defaults to `self.mut_pos`.
        protein_seq : str, optional
            Amino acid sequence of the protein. Defaults to `self.seq`.
        score_title : str, optional
            Prefix for the output score columns. Default is "ligand_mpnn".

        Returns
        -------
        None
            The function saves the parsed scores to `output_file`.
        """
        if positions is None:
            positions = self.mut_pos
        if protein_seq is None:
            protein_seq = self.seq
        
        pt_files = [os.path.join(ligand_mpnn_intermediates_dir, f) for f in os.listdir(ligand_mpnn_intermediates_dir) if f.endswith(".pt")]
        
        for input_file in pt_files:
            score_title_prefix = score_title + "_" + os.path.basename(input_file).replace(".pt", "")
            processed_file_path = os.path.join(ligand_mpnn_intermediates_dir, os.path.basename(input_file).replace(".pt", ".csv"))
            process_ligandmpnn(input_file=input_file, output_file=processed_file_path, positions=positions, protein_seq=protein_seq, score_title=score_title_prefix)
        
        csv_files = [os.path.join(ligand_mpnn_intermediates_dir, f) for f in os.listdir(ligand_mpnn_intermediates_dir) if f.endswith(".csv")]

        ligand_mpnn_df = pd.read_csv(self.dms_input_path)[["mutant"]]
        for csv in csv_files:
            csv_df = pd.read_csv(csv, index_col=False)
            ligand_mpnn_df = ligand_mpnn_df.merge(csv_df, on="mutant", how="left")
        
        ligand_mpnn_df.to_csv(output_file, index=False)

        return 


    def slurm_progen_2_likelihood(self, job_name_str,  model, out_dir, conda_env=PROGEN_ENV, progen_dir=PROGEN_DIR_PATH):
        """Submit one Slurm job per mutant to score with ProGen2 likelihood.

        Unlike the other `slurm_*` methods, this submits a separate job
        for every row in `self.dms_input` rather than one job for the
        whole batch.

        Parameters
        ----------
        job_name_str : str
            String to be included in the job name for identification.
        conda_env : str, optional
            Conda environment to activate for the run. Default is `PROGEN_ENV`.
        model : str
            Name of the ProGen2 model.
        progen_dir : str
            Directory containing ProGen2's `likelihood.py`.
        out_dir : str
            Directory for the per-mutant sbatch scripts and Slurm logs.

        Returns
        -------
        None
        """
        progen2_scores_dir = os.path.join(out_dir, "individual_scores")
        os.makedirs(progen2_scores_dir, exist_ok=True)

        progen2_likelihood_py = os.path.join(progen_dir, "likelihood.py")
        # loop through the mutants to score.
        for index, row in self.dms_input.iterrows():
            context = row['mutated_sequence']
            mut = row["mutant"]
            job_name=f"progen2_{job_name_str}_{mut}"

            slurm_script = textwrap.dedent(f"""\
            #!/bin/bash
            #SBATCH --job-name={job_name}
            #SBATCH --time=1:00:00
            #SBATCH --nodes=1
            #SBATCH --ntasks=1
            #SBATCH --cpus-per-task=8
            #SBATCH --mem=16G

            #SBATCH --output={out_dir}/{job_name}_%j.out
            #SBATCH --error={out_dir}/{job_name}_%j.err

            cd {progen_dir}
                    set -x
            set -eo pipefail
            export PYTHONNOUSERSITE=1

            {env_setup_line(conda_env)}
            python -c "import sys; print('[muteme] interpreter:', sys.executable, sys.version.split()[0])"

            python3 {progen2_likelihood_py} --model {model} --context "1{context}2" 

            """)
            # Write the script to a file
            slurm_script = inject_directives(slurm_script, gpu=False)
            slurm_script_path = os.path.join(out_dir, f"{job_name}.sh")
            with open(slurm_script_path, "w") as script_file:
                script_file.write(slurm_script)

            # Submit the SLURM job
            subprocess.run(["sbatch", slurm_script_path])

        return
    
    def parse_progen2_scores(self, model_outputs_dir, output_path):
        """Parse ProGen2 likelihood outputs into a per-mutant score table.

        Parameters
        ----------
        model_outputs_dir : str
            Directory containing one `progen2_*.out` file per mutant, as
            written by `slurm_progen_2_likelihood`.
        output_path : str
            Path to write the parsed scores to, as CSV.

        Returns
        -------
        None
            The function saves the parsed scores to `output_path`.

        Notes
        -----
        """
        process_progen(model_outputs_dir=model_outputs_dir, output_path=output_path)

        return 


    def slurm_esm_msa_1b_scoring(self, job_name_str, msa_path, out_dir,conda_env=ESMFOLD_ENV, model="esm_msa1b_t12_100M_UR50S", strategy="masked-marginals",  mut_col="mutant", msa_int=1024, offset=1):
        """Submit an ESM-MSA-1b scoring job (single-mask and full-mask) via Slurm.

        Parameters
        ----------
        job_name_str : str
            String to be included in the job name for identification.
        conda_env : str
            Conda environment to activate for the run.
        msa_path : str
            Path to the MSA file to score against.
        out_dir : str
            Directory for the generated sbatch script, Slurm logs, and
            scoring output.
        model : str, optional
            ESM-MSA-1b model name. Default is "esm_msa1b_t12_100M_UR50S".
        strategy : str, optional
            Scoring strategy. Default is "masked-marginals".
        mut_col : str, optional
            Column in the DMS input naming the mutant. Default is "mutant".
        msa_int : int, optional
            Number of MSA sequences to sample. Default is 1024.
        offset : int, optional
            1-based offset applied to mutation positions. Default is 1.

        Returns
        -------
        None

        Notes
        -----
        Currently runs CPU-only
        """
        
        job_name=f"esm_msa_1b_{job_name_str}"

        slurm_script = textwrap.dedent(f"""\
        #!/bin/bash
        #SBATCH --time=2:00:00
        #SBATCH --cpus-per-task=24
        #SBATCH --nodes=1
        #SBATCH --mem=64G
        #SBATCH -J "{job_name}"
        #SBATCH --output={out_dir}/{job_name}_%j.out
        #SBATCH --error={out_dir}/{job_name}_%j.err

        set -x
        set -eo pipefail
        export PYTHONNOUSERSITE=1

        {env_setup_line(conda_env)}
        python -c "import sys; print('[muteme] interpreter:', sys.executable, sys.version.split()[0])"

        python {ESM_MSA_1B_SINGLE_MASK_PYTHON_SCRIPT} \
            --model-location {model} \
            --sequence  {self.seq} \
            --dms-input {self.dms_input_path} \
            --mutation-col {mut_col} \
            --offset-idx {offset} \
            --scoring-strategy {strategy} \
            --msa-path {msa_path} \
            --msa-samples {msa_int} \
            --output-dir {out_dir}

        python {ESM_MSA_1B_FULL_MASK_PYTHON_SCRIPT} \
            --model-location {model} \
            --sequence  {self.seq} \
            --dms-input {self.dms_input_path} \
            --mutation-col {mut_col} \
            --offset-idx {offset} \
            --scoring-strategy {strategy} \
            --msa-path {msa_path} \
            --msa-samples {msa_int} \
            --output-dir {out_dir}
            """)
        # Write the script to a file
        slurm_script = inject_directives(slurm_script, gpu=False)
        slurm_script_path = os.path.join(out_dir, f"{job_name}.sh")
        with open(slurm_script_path, "w") as script_file:
            script_file.write(slurm_script)

        # Submit the SLURM job
        subprocess.run(["sbatch", slurm_script_path])

        return slurm_script_path
    
    def slurm_format_tranception_msa(self, job_name_str,  msa_input, output_dir, conda_env=TRANCEPTION_ENV, theta=0.2, thresh_sequence_frac_gaps=0.5, thresh_focus_cols_frac_gaps=0.3, execute=True):
        """Submit a job to clean and focus-trim an MSA for Tranception, via Slurm.

        Parameters
        ----------
        job_name_str : str
            String to be included in the job name for identification.
        conda_env : str
            Conda environment to activate for the run.
        msa_input : str
            Path to the input a3m MSA.
        output_dir : str
            Directory for the generated sbatch script, Slurm logs, and
            the formatted MSA/weights output.
        theta : float, optional
            Sequence reweighting threshold. Default is 0.2.
        thresh_sequence_frac_gaps : float, optional
            Max fraction of gaps allowed per sequence. Default is 0.5.
        thresh_focus_cols_frac_gaps : float, optional
            Max fraction of gaps allowed per focus column. Default is 0.3.

        Returns
        -------
        tuple of (str, str)
            Paths to the (not-yet-generated) MSA weights file and the
            focus-trimmed MSA.
        """
         
        job_name=f"tranception_msa_format_{job_name_str}"

        base_name = os.path.basename(msa_input).replace('.a3m', '')
        weights_path = os.path.join(output_dir, f"{base_name}_weights.npy")
        output_path = os.path.join(output_dir, f"{base_name}_focus_trimmed.a3m")
        cleaned_msa = os.path.join(output_dir, f"{base_name}_cleaned.a3m")

        slurm_script = textwrap.dedent(f"""\
        #!/bin/bash
        #SBATCH --time=2:00:00
        #SBATCH --cpus-per-task=24
        #SBATCH --nodes=1
        #SBATCH --mem=64G
        #SBATCH -J {job_name}

        #SBATCH --output={output_dir}/{job_name}_%j.out
        #SBATCH --error={output_dir}/{job_name}_%j.err

        set -x
        set -eo pipefail
        export PYTHONNOUSERSITE=1

        {env_setup_line(conda_env)}
        python -c "import sys; print('[muteme] interpreter:', sys.executable, sys.version.split()[0])"

        python {TRANCEPTION_FORMAT_PYTHON_SCRIPT} \
            --msa_input {msa_input} \
            --weights_path  {weights_path} \
            --output_path {output_path} \
            --theta {theta} \
            --thresh_sequence_frac_gaps {thresh_sequence_frac_gaps} \
            --thresh_focus_cols_frac_gaps {thresh_focus_cols_frac_gaps} \
                      """)
        # Write the script to a file
        slurm_script = inject_directives(slurm_script, gpu=False)
        slurm_script_path = os.path.join(output_dir, f"{job_name}.sh")
        with open(slurm_script_path, "w") as script_file:
            script_file.write(slurm_script)
        if execute:
            # Submit the SLURM job
            subprocess.run(["sbatch", slurm_script_path])

        return weights_path, cleaned_msa
    
    def slurm_tranception_scoring(self, job_name_str, msa_path, msa_weights_path, msa_start, msa_end, out_dir, retrieval_inference_weight=0.6, model_checkpoint=os.path.join(TRANCEPTION_DIR, "Tranception_Large"), conda_env=TRANCEPTION_ENV, tranception_dir=TRANCEPTION_DIR):
        """Submit a Tranception with inference-time retrieval scoring job via Slurm.

        Parameters
        ----------
        job_name_str : str
            String to be included in the job name for identification.
        tranception_dir : str, optional
            Directory containing Tranception's `score_tranception_proteingym.py`. Default is `TRANCEPTION_DIR`.
        conda_env : str, optional
            Conda environment to activate for the run. Default is `TRANCEPTION_ENV`.
        model_checkpoint : str
            Path to the Tranception model checkpoint.
        msa_path : str
            Path to the (focus-trimmed) MSA file.
        msa_weights_path : str
            Path to the MSA sequence-weights file.
        msa_start : int
            Start position of the MSA region to use.
        msa_end : int
            End position of the MSA region to use.
        out_dir : str
            Directory for the generated sbatch script, Slurm logs, and
            scoring output.
        retrieval_inference_weight : float, optional
            Weight given to retrieval at inference time. Default is 0.6.

        Returns
        -------
        None
        """
        
        job_name=f"tranception_scoring_{job_name_str}"
        script_score_tranception = os.path.join(tranception_dir, "score_tranception_proteingym.py")
        dms_dir = os.path.dirname(self.dms_input_path)
        dms_filename = os.path.basename(self.dms_input_path)

        msa_dir = os.path.dirname(msa_path)
        msa_filename = os.path.basename(msa_path)
        msa_weights_dir = os.path.dirname(msa_weights_path)
        msa_weights_filename = os.path.basename(msa_weights_path)

        _expected = msa_end - msa_start + 1
        with open(msa_path) as _f:
            _f.readline()                                  # header
            _width = len(_f.readline().strip())            # MSA query row
        if _width != _expected:
            raise ValueError(
                f"MSA width {_width} != msa_end-msa_start+1 ({_expected}) for {msa_path}."
                
            )
        
        slurm_script = textwrap.dedent(f"""\
        #!/bin/bash
        #SBATCH --job-name={job_name}
        #SBATCH --time=4:00:00
        #SBATCH --nodes=1
        #SBATCH --ntasks=1
        #SBATCH --cpus-per-task=16
        #SBATCH --mem=64G

        #SBATCH --output={out_dir}/{job_name}_%j.out
        #SBATCH --error={out_dir}/{job_name}_%j.err

        set -x
        set -eo pipefail
        export PYTHONNOUSERSITE=1

        {env_setup_line(conda_env)}
        python -c "import sys; print('[muteme] interpreter:', sys.executable, sys.version.split()[0])"

        python3 {script_score_tranception} \
                        --checkpoint {model_checkpoint} \
                        --target_seq {self.seq} \
                        --DMS_data_folder {dms_dir} \
                        --DMS_file_name {dms_filename} \
                        --MSA_folder {msa_dir} \
                        --MSA_filename {msa_filename} \
                        --MSA_weights_folder {msa_weights_dir} \
                        --MSA_weight_file_name {msa_weights_filename} \
                        --MSA_start {msa_start} \
                        --MSA_end {msa_end} \
                        --inference_time_retrieval \
                        --output_scores_folder {out_dir} \
                        --retrieval_inference_weight {retrieval_inference_weight}

            """)
        # Write the script to a file
        slurm_script = inject_directives(slurm_script, gpu=False)
        slurm_script_path = os.path.join(out_dir, f"{job_name}.sh")
        with open(slurm_script_path, "w") as script_file:
            script_file.write(slurm_script)

        # Submit the SLURM job
        subprocess.run(["sbatch", slurm_script_path])

        return
    
    def slurm_tranception_autoregressive_scoring(self, job_name_str,   out_dir, model_checkpoint=os.path.join(TRANCEPTION_DIR, "Tranception_Large"), conda_env=TRANCEPTION_ENV, tranception_dir=TRANCEPTION_DIR):
        """Submit a Tranception autoregressive (no-retrieval) scoring job via Slurm.

        Parameters
        ----------
        job_name_str : str
            String to be included in the job name for identification.
        tranception_dir : str, optional
            Directory containing Tranception's `score_tranception_proteingym.py`. Default is `TRANCEPTION_DIR`.
        conda_env : str, optional
            Conda environment to activate for the run. Default is `TRANCEPTION_ENV`.
        model_checkpoint : str
            Path to the Tranception model checkpoint.
        out_dir : str
            Directory for the generated sbatch script, Slurm logs, and
            scoring output.

        Returns
        -------
        None
        """
        
        job_name=f"tranception_autoregressive_{job_name_str}"
        script_score_tranception = os.path.join(tranception_dir, "score_tranception_proteingym.py")
        dms_dir = os.path.dirname(self.dms_input_path)
        dms_filename = os.path.basename(self.dms_input_path)
        
        slurm_script = textwrap.dedent(f"""\
        #!/bin/bash
        #SBATCH --job-name={job_name}
        #SBATCH --time=2:00:00
        #SBATCH --nodes=1
        #SBATCH --ntasks=1
        #SBATCH --cpus-per-task=16
        #SBATCH --mem=64G
        #SBATCH --output={out_dir}/{job_name}_%j.out
        #SBATCH --error={out_dir}/{job_name}_%j.err

        set -x
        set -eo pipefail
        export PYTHONNOUSERSITE=1

        {env_setup_line(conda_env)}
        python -c "import sys; print('[muteme] interpreter:', sys.executable, sys.version.split()[0])"
        
        python3 {script_score_tranception} \
                        --checkpoint {model_checkpoint} \
                        --target_seq {self.seq} \
                        --DMS_data_folder {dms_dir} \
                        --DMS_file_name {dms_filename} \
                        --output_scores_folder {out_dir}

            """)
        # Write the script to a file
        slurm_script = inject_directives(slurm_script, gpu=False)
        slurm_script_path = os.path.join(out_dir, f"{job_name}.sh")
        with open(slurm_script_path, "w") as script_file:
            script_file.write(slurm_script)

        # Submit the SLURM job
        subprocess.run(["sbatch", slurm_script_path])

        return

    def parse_tranception_outputs(self, traception_msa_dir_list, output_path):
        """Parse Tranception outputs across MSAs into one per-mutant CSV.

        For each MSA directory, looks in every subdirectory for a score
        file and processes it to extract the relevant marginal scores.

        Parameters
        ----------
        traception_msa_dir_list : list of str
            Paths to the MSA output directories to parse.
        output_path : str
            Path to write the merged per-mutant scores to, as CSV.

        Returns
        -------
        None
        """  
        dms_input_df=pd.read_csv(self.dms_input_path)
        all_scores_df = dms_input_df[["mutant"]]
        for msa_dir_path in traception_msa_dir_list:
            output_score_filename = os.path.basename(self.dms_input_path)
            msa_name = os.path.basename(msa_dir_path).replace(".a3m", "")
            list_all_files = os.listdir(msa_dir_path)

            dir_names = [i for i in list_all_files if os.path.isdir(os.path.join(msa_dir_path, i))]

            for dir_name in dir_names:
                dir = os.path.join(msa_dir_path, dir_name)
                scores_df = pd.read_csv(os.path.join(dir, output_score_filename))
                scores_df = scores_df.drop_duplicates()
               
                scores_df["mutant"] = scores_df['mutated_sequence'].apply(lambda x: get_mutation_string(self.seq, x))
                scores_df = dms_input_df[["mutant"]].merge(scores_df, on="mutant", how="left")
                # check if any nans are for non-wild type
                if scores_df.isna().any().any():
                    nan_rows = scores_df[scores_df.isna().any(axis=1)]
                    for idx, row in nan_rows.iterrows():
                        if row["mutant"][-1] != row["mutant"][0]:  # Assuming the wild-type residue is the first character of the mutant string
                            raise ValueError(f"NaN found for non-wild type mutant: {row['mutant']}")
                scores_df = scores_df.fillna(0.0)
                scores_df["position"] = scores_df["mutant"].str.extract(r"[\w]{1}(\d+)[\w]{1}")[0].astype(int)


                scores_df["logp"] = scores_df.groupby("position")["avg_score"].transform(lambda x: log_softmax_group(np.exp(x)))
                
                scores_df = scores_df[["mutant","avg_score", "logp"]].rename(columns={"avg_score":f"{msa_name}_{dir_name}_avg_score", "logp":f"{msa_name}_{dir_name}_logp"})
                all_scores_df = all_scores_df.merge(scores_df, on="mutant", how="left")
        
        all_scores_df.to_csv(output_path, index=False)

    
    def slurm_glm2_embeddings(self, job_name, input_path, output_dir, protein_index=0, create_input=True, predict_script=GLM2_EMBEDDINGS_PYTHON_SCRIPT, protein_sequence=None, conda_env=GLM2_ENV):
        """Submit a gLM2 embedding/scoring job via Slurm.

        Requires a GPU. The partition and GPU request come from
        `SLURM_PARTITION_GPU` and `SLURM_GRES_GPU` in `config.py`.

        Parameters
        ----------
        job_name : str
            Full job name
        conda_env : str, optional
            Conda environment to activate for the run. Default is `GLM2_ENV`.
        input_path : str
            Path to the gLM2 input file. Written by this call if
            `create_input` is True; otherwise must already exist.
        output_dir : str
            Directory for Slurm logs, the generated sbatch script, and
            the embeddings output.
        protein_index : int, optional
            Index of this protein in a multi-sequence batch. Default is 0.
        create_input : bool, optional
            If True (default), writes `input_path` as `self.seq` prefixed
            with gLM2's `"<+>"` tag. If False, `input_path` must already exist.
        predict_script : str, optional
            Path to the scoring script to run. Defaults to
            `GLM2_EMBEDDINGS_PYTHON_SCRIPT` (`muteme/glm2/glm2_embeddings.py`).
        protein_sequence : str, optional
            Sequence to pass to the scoring script. Defaults to `self.seq`.

        Returns
        -------
        str
            Path to the generated sbatch script.

        Raises
        ------
        FileNotFoundError
            If `create_input` is False and `input_path` does not exist.

        Notes
        -----
        This uses GPU resources as specified in the SLURM script.
        """
        if create_input:
            # Create the input file for GLM2 embeddings. Only useful for single protein sequences that don't consider context
            with open(input_path, "w") as f:
                f.write("<+>" + str(self.seq))
        else:
            # Ensure the input file exists
            if not os.path.exists(input_path):
                raise FileNotFoundError(f"Input file {input_path} does not exist.")
        if protein_sequence is None:
            protein_sequence = self.seq
        os.makedirs(output_dir, exist_ok=True)
        stdout_log = os.path.join(output_dir, f"{job_name}.out")
        stderr_log = os.path.join(output_dir, f"{job_name}.err")

        # Properly formatted SLURM script
        slurm_script = textwrap.dedent(f"""\
        #!/bin/bash
        #SBATCH --time=00:25:00
        #SBATCH --cpus-per-task=8
        #SBATCH --nodes=1
        #SBATCH --mem=64G
        #SBATCH -J {job_name}
        #SBATCH --output {stdout_log}
        #SBATCH --error={stderr_log}


        set -x
        set -eo pipefail
        export PYTHONNOUSERSITE=1

        {env_setup_line(conda_env)}
        python -c "import sys; print('[muteme] interpreter:', sys.executable, sys.version.split()[0])"

        
        python {predict_script} \
            --input_file {input_path} \
            --output_dir {output_dir} \
            --dms_input_path {self.dms_input_path} \
            --protein_index {protein_index} \
            --protein_sequence {protein_sequence}
            """)

        slurm_script = inject_directives(slurm_script, gpu=True)
        slurm_script_path = os.path.join(output_dir, f"{job_name}.sh")

        # Ensure script is written with correct newlines
        with open(slurm_script_path, "w", newline="\n") as script_file:
            script_file.write(slurm_script.strip() + "\n")  # Strip any leading/trailing spaces & ensure a final newline

        # Submit the SLURM job
        subprocess.run(["sbatch", slurm_script_path])

        return slurm_script_path
