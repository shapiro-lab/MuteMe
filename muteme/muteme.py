"""Main module."""

import os
import subprocess
import pickle
import itertools
from Bio.Seq import Seq
import pandas as pd
from Bio import SeqIO
from Bio.SeqRecord import SeqRecord
from Bio.SeqIO.FastaIO import FastaWriter
from parse_ligand_mpnn import process_ligandmpnn, read_score_pt, ligandmpnn_dict, restype_str_to_int
from parse_protein_mpnn_ddg import process_protein_mpnn_ddg
from parse_progen import process_progen, marginal_calculation
import warnings
from vars.global_vars import AMINO_ACIDS
import torch

import pandas as pd
import numpy as np

import gemmi
import textwrap

from collections import Counter

from Bio import AlignIO, SeqIO


BASE_DIR = os.path.dirname(__file__)

# ESMC_PYTHON_SCRIPT = os.path.join(BASE_DIR, 'esmc', 'esmc.py')
ESMC_PYTHON_SCRIPT = os.path.join(BASE_DIR, 'esmc', 'esmc.py')

ESM_MSA_1B_FULL_MASK_PYTHON_SCRIPT = os.path.join(BASE_DIR, "esm1b", 'predict_full_mask_gpu.py')

ESM_MSA_1B_SINGLE_MASK_PYTHON_SCRIPT = os.path.join(BASE_DIR, "esm1b", 'predict_single_mutant_gpu.py')

TRANCEPTION_FORMAT_PYTHON_SCRIPT = os.path.join(BASE_DIR, 'tranception_format_msa.py')

GLM2_EMBEDDINGS_PYTHON_SCRIPT = os.path.join(BASE_DIR, 'glm2', 'glm2_embeddings.py')

# A list of canonical start codons.
# Note: Future versions may include non-canonical start codons and will be appended to this list.
START_CODON = ['ATG']

# Load codon dictionary
CODON_DICT_PATH = os.path.join("/central/groups/shapirolab/idev/data/semper_mutate/packages/", 'codon_dict.pkl')

with open(CODON_DICT_PATH, 'rb') as file:
    CODON_DICT = pickle.load(file)

# Load codon list
CODON_LIST_PATH = os.path.join("/central/groups/shapirolab/idev/data/semper_mutate/packages/", 'codon_list.pkl')
if not os.path.exists(CODON_LIST_PATH):
    raise FileNotFoundError(f"Codon list (.pkl) file not found: {CODON_LIST_PATH}")

with open(CODON_LIST_PATH, 'rb') as file:
    CODON_LIST = pickle.load(file)

if CODON_LIST == {}:
    raise ValueError("codon_list is empty")

ROSETTA_RELAX_XML_PATH = os.path.join(BASE_DIR, 'vars', 'rosetta_relax_Frenz2020.xml')

PARSE_CARTDDG_PATH = os.path.join(BASE_DIR, 'parse_cart_ddg.py')

PARSE_LIGAND_MPNN_PATH = os.path.join(BASE_DIR, 'parse_ligand_mpnn.py')


# Helper Functions
def write_script(script_path, script_content):
    with open(script_path, "w", newline="\n") as script_file:
        script_file.write(script_content.strip() + "\n")
    os.chmod(script_path, 0o755)  # Make it executable

def submit_slurm_job(script_path, dependencies=None):
    """
    Submit a SLURM job and return the job ID.
    
    Parameters
    ----------
    script_path : str
        Path to the SLURM script file
    dependencies : list, optional
        List of job IDs that this job depends on
        
    Returns
    -------
    int
        The job ID of the submitted job
    """
    cmd = ["sbatch"]
    if dependencies:
        dep_str = "afterok:" + ":".join(map(str, dependencies))
        cmd.extend(["--dependency", dep_str])
    cmd.append(script_path)
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Failed to submit job: {result.stderr}")
    
    # Extract job ID from output like "Submitted batch job 12345"
    job_id = int(result.stdout.strip().split()[-1])
    return job_id

def log_softmax_group(x):
    tensor = torch.tensor(x.values, dtype=torch.float32)
    return torch.nn.functional.log_softmax(tensor, dim=0).numpy()


# Structure Preparation
def convert_cif_to_pdb(input_cif_path, output_pdb_path):
    """
    Converts an mmCIF file to PDB format using Gemmi.

    Args:
        input_cif_path (str): Path to the input mmCIF file.
        output_pdb_path (str): Path to save the output PDB file.
    """
    try:
        # Read the mmCIF file
        doc = gemmi.cif.read_file(input_cif_path)
        block = doc.sole_block()

        # Convert CIF to Gemmi structure
        structure = gemmi.make_structure_from_block(block)

        # Write the structure to a PDB file
        structure.write_pdb(output_pdb_path)
        print(f"Converted {input_cif_path} to {output_pdb_path}")
    except Exception as e:
        print(f"Error during conversion: {e}")

def copy_pdb_file(input_pdb_path, output_pdb_path):
    """
    Copies a PDB file to the output location.

    Args:
        input_pdb_path (str): Path to the input PDB file.
        output_pdb_path (str): Path to the output PDB file.
    """
    try:
        import shutil
        shutil.copy2(input_pdb_path, output_pdb_path)
        print(f"Successfully copied {input_pdb_path} to {output_pdb_path}")
        
    except Exception as e:
        print(f"Error during copy: {e}")

def slurm_franz_relax(job_name_str, relax_out_dir, rosetta_bin, input_PDB_path, relax_xml_path=ROSETTA_RELAX_XML_PATH, num_cyc=200):
    """Takes in a batch of"""

    job_name=f"franz_relax_{job_name_str}"

    slurm_script = textwrap.dedent(f"""\
        #!/bin/bash
        #SBATCH --job-name={job_name}
        #SBATCH --time=2-00:00:00
        ## /SBATCH -p general
        #SBATCH --nodes=1
        #SBATCH --ntasks=1
        #SBATCH --cpus-per-task=16
        #SBATCH --mem=64G

        #SBATCH --output={relax_out_dir}/{job_name}_%j.out
        #SBATCH --error={relax_out_dir}/{job_name}_%j.err
        #SBATCH --mail-user=idev@caltech.edu


        source /central/groups/shapirolab/idev/installs/miniconda3/etc/profile.d/conda.sh
        conda activate rosetta_cml

        cd {relax_out_dir}

        # Run the Rosetta command
        {rosetta_bin}/rosetta_scripts.default.linuxgccrelease \\
                    -s {input_PDB_path} \\
                    -parser:protocol {relax_xml_path} \\
                    -default_max_cycles {num_cyc} \\
                    -missing_density_to_jump \\
                    -ignore_zero_occupancy false \\
                    -fa_max_dis 9 \\
                    > {relax_out_dir}/{job_name_str}_franz_relax_log.log
    """)
    # Write the script to a file
    slurm_script_path = os.path.join(relax_out_dir, f"{job_name}.sh")
    with open(slurm_script_path, "w") as script_file:
        script_file.write(slurm_script)

    # Submit the SLURM job
    subprocess.run(["sbatch", slurm_script_path])

    return slurm_script_path


def create_msa_log_prob_df(alignment_path, character_set=AMINO_ACIDS):

    """Create a log probability DataFrame from a multiple sequence alignment (MSA). 
    The MSA is expected to be in a format readable by Biopython's AlignIO.
    Parameters:
    -----------
    alignment_path : str
        Path to the MSA file.
    character_set : list
        List of characters (e.g., amino acids) to consider in the MSA.
    Returns:
    --------
    pd.DataFrame
        DataFrame with characters as rows and columns representing positions in the MSA.
    """
    alignment = AlignIO.read(alignment_path, "fasta")  # adjust format as needed

    # Get all unique non-gap characters
    all_seqs = [list(str(record.seq)) for record in alignment]

    msa_array = np.array(all_seqs)

    column_counts = [Counter(msa_array[:, i]) for i in range(msa_array.shape[1])]

    counts_array= np.array((len(character_set), msa_array.shape[1]))

    counts_list = []
    for i, col_count in enumerate(column_counts):
        df_count_dict = {}
        for aa in character_set:
            try:
                df_count_dict[aa] = dict(col_count)[aa]
            except KeyError:
                df_count_dict[aa] = 0
            
        counts_list.append(df_count_dict)
    counts_df = pd.DataFrame(counts_list).T
    normalized_df = counts_df.div(counts_df.sum(), axis=1).replace(0, 1e-10)
    log_normalized_df = np.log(normalized_df)

    return log_normalized_df

 
def calc_total_jsd(log_probs_df1, log_probs_df2):
    """
    Calculate the total Jensen–Shannon divergence (JSD) between two log probability matrices using vectorized operations.
    Each input DataFrame is expected to have shape (20, L) where each column represents
    a probability distribution (stored as log probabilities) over the 20 canonical amino acids.
    The function computes the Jensen–Shannon divergence for all columns simultaneously using
    vectorized operations for better performance.
    
    Parameters:
    -----------
    log_probs_df1: pd.DataFrame
        Log probability matrix for distribution P (shape: 20 x L).
    log_probs_df2: pd.DataFrame
        Log probability matrix for distribution Q (shape: 20 x L).

    Returns:
    --------
    float: Total Jensen–Shannon divergence summed over all columns.
    """
    # Convert DataFrames to numpy arrays
    log_probs1 = log_probs_df1.to_numpy()  # shape (20, L)
    log_probs2 = log_probs_df2.to_numpy()  # shape (20, L)
    # Convert log probabilities to probabilities and normalize in one step
    # Using log-sum-exp trick for numerical stability
    max_log_probs1 = np.max(log_probs1, axis=0, keepdims=True)
    max_log_probs2 = np.max(log_probs2, axis=0, keepdims=True)
    P = np.exp(log_probs1 - max_log_probs1)
    Q = np.exp(log_probs2 - max_log_probs2)
    # Normalize each distribution
    P = P / np.sum(P, axis=0, keepdims=True)
    Q = Q / np.sum(Q, axis=0, keepdims=True)
    # Compute M = (P + Q) / 2 for all columns at once
    M = 0.5 * (P + Q)
    # Compute KL divergence for P||M and Q||M for all columns simultaneously
    # Using log probabilities for better numerical stability
    log_P = np.log(P + 1e-12)
    log_Q = np.log(Q + 1e-12)
    log_M = np.log(M + 1e-12)
    # Compute KL(P||M) and KL(Q||M) for all columns
    kl_pm = np.sum(P * (log_P - log_M), axis=0)
    kl_qm = np.sum(Q * (log_Q - log_M), axis=0)
    # Compute JSD = 0.5 * (KL(P||M) + KL(Q||M)) for all columns
    jsd = 0.5 * (kl_pm + kl_qm)
    # Sum over all columns
    print(log_probs_df1.columns)
    plt.bar(log_probs_df1.columns, jsd)
    plt.xticks(log_probs_df1.columns, rotation=90)

    return float(np.sum(jsd)), jsd

def get_mutation_string(wt_seq, mut_seq):
    if len(wt_seq) != len(mut_seq):
        raise ValueError("Sequences must be the same length for substitution-based mutations.")
    
    mutations = []
    for i, (wt_aa, mut_aa) in enumerate(zip(wt_seq, mut_seq)):
        if wt_aa != mut_aa:
            mutations.append(f"{wt_aa}{i+1}{mut_aa}")  # +1 for 1-based indexing

    return ",".join(mutations) if mutations else "WT"



class MuteMe():
    """Class object 
    
    """

    def __init__(self, user_seq_id, user_seq, wrap_val=0):
            """
            Initializes the MuteMe object.

            Parameters
            ----------
            user_seq : str
                Nucleotide sequence for wild type variant

            Raises
            ------
            ValueError
                1. If input sequence is blank.
                2. If input sequence contains "u" or "U"

            """
            self.user_seq_id = user_seq_id.replace(" ", "_").replace("\n", "_").replace("\t", "_")
            self.seq_nt = user_seq.upper()
            aa_seq = Seq(user_seq.upper()).translate().upper()
            if aa_seq.endswith("*"):
                aa_seq = aa_seq[:-1]
            self.seq = aa_seq


            aa_fasta_path = f"{self.user_seq_id}.fasta"
            self.aa_seq_path = aa_fasta_path

            # build SeqRecord
            record = SeqRecord(
                Seq(str(self.seq)),    # ensure Seq object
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
        """Function identifies methionine positions in an amino acid sequence.
        
        Parameters
        ----------
        seq : str
            Amino acid sequence of your protein of interest. Uppcase required

        Returns
        -------
        list
            List of 0-indexed positions of methiones. N-terminal methionine position is included in list.
        """

        # Find positions of Methionine ('M')
        met_pos = [i for i, aa in enumerate(self.seq) if aa == 'M']

        return met_pos

    def identify_aa_fragments(self, aa_char):
        # change name to identify_aa_positions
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
        """
        if len(aa_char) != 1 or not aa_char.isalpha():
            raise ValueError("Input must be a single valid amino acid character.")

        aa_pos = [i for i, aa in enumerate(self.seq) if aa == aa_char]

        return aa_pos

    
    def make_dms_input(self, mut_pos, save_path=None):
        """Function  will create a csv for running predictions of single mutants using predict.py from the ESM package

        Parameters
        -----------
        mut_pos : list
            List of positions to mutate. Assumes 0-indexed input list

        save_path : string
            Path to where dataframe will be saved.

        Returns
        -------
        pd.Dataframe 
            Dataframe object with mutants."""
        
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
        #SBATCH --mail-user={email}
        #SBATCH --account={slurm_account}
        #SBATCH --mail-type=BEGIN
        #SBATCH --mail-type=END
        #SBATCH --mail-type=FAIL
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
        Splits a Series of mutations into multiple files with at most Z mutations per file.

        Args:
            series (pd.Series): Series containing mutation strings.
            output_dir (str): Directory to save the output files.
            z (int): Maximum number of mutations per file.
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

    
    def slurm_franz_cartddg(self, job_name_str, batch, cart_out_dir, rosetta_bin, input_PDB_path, iterations, mutation_file, frag_nbrs, dependencies=None):
        """Takes in a batch of cartesian ddg jobs and submits them to SLURM.
        Parameters
        ----------
        job_name_str : str
            String to be included in the job name for identification.
        batch : int
            Batch number for the job.
        cart_out_dir : str
            Directory where the output files will be saved.
        rosetta_bin : str
            Path to the Rosetta binary directory.
        input_PDB_path : str
            Path to the input PDB file.
        iterations : int
            Number of iterations for the ddg calculation.
        mutation_file : str
            Path to the mutation file containing the mutations to be applied.
        frag_nbrs : int
            Number of fragment neighbors to consider.
        dependencies : list, optional
            List of job IDs that this job depends on.
        
        
        Returns
        -------
        int
            The job ID of the submitted job."""

        job_name=f"franz_cartddg_{job_name_str}"

        slurm_script = textwrap.dedent(f"""\
        #!/bin/bash
        #SBATCH --job-name={job_name}
        #SBATCH --time=2-00:00:00
        ## /SBATCH -p general
        #SBATCH --nodes=1
        #SBATCH --ntasks=1
        #SBATCH --cpus-per-task=4
        #SBATCH --mem=6G

        #SBATCH --output={cart_out_dir}/{job_name}_%j.out
        #SBATCH --error={cart_out_dir}/{job_name}_%j.err
        #SBATCH --mail-user=idev@caltech.edu


        source /central/groups/shapirolab/idev/installs/miniconda3/etc/profile.d/conda.sh
        conda activate /central/groups/shapirolab/idev/installs/miniconda3/envs/rosetta_cml

        temp_dir=$(mktemp -d)

        cd ${{temp_dir}}

        # Run the Rosetta command
        {rosetta_bin}/cartesian_ddg.default.linuxgccrelease \\
                    -s {input_PDB_path} \\
                    -ddg::iterations {iterations} \\
                    -ddg::score_cutoff 1.0 \\
                    -ddg::dump_pdbs false \\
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
        slurm_script_path = os.path.join(cart_out_dir, f"{job_name}.sh")
        with open(slurm_script_path, "w") as script_file:
            script_file.write(slurm_script)

        # Submit the SLURM job
        job_id = submit_slurm_job(slurm_script_path, dependencies)
        return job_id

    def slurm_post_process_calc_ddg(self, job_name_str, ddg_files_dir, output_path, dependencies=None):
        """Parse the ddg files and calculate ddg values
        
        Parameters
        ----------
        job_name_str : str
            String to be included in the job name for identification.
        ddg_files_dir : str
            Directory containing the ddg files to process.
        output_path : str
            Path where the output file will be saved.
        dependencies : list, optional
            List of job IDs that this job depends on.
            
        Returns
        -------
        int
            The job ID of the submitted job."""

        job_name=f"process_franz_cartddg_{job_name_str}"

        slurm_script = textwrap.dedent(f"""\
    #!/bin/bash
    #SBATCH --job-name={job_name}
    #SBATCH --time=2-00:00:00
    ## /SBATCH -p general
    #SBATCH --nodes=1
    #SBATCH --ntasks=1
    #SBATCH --cpus-per-task=4
    #SBATCH --mem=6G

    #SBATCH --output={ddg_files_dir}/{job_name}_%j.out
    #SBATCH --error={ddg_files_dir}/{job_name}_%j.err
    #SBATCH --mail-user=idev@caltech.edu


    source /central/groups/shapirolab/idev/installs/miniconda3/etc/profile.d/conda.sh
    conda activate muteme_env

    python {PARSE_CARTDDG_PATH} --ddg_files_dir "{ddg_files_dir}" \\
                                --wt_aa_seq "{self.seq}" \\
                                --output_file "{output_path}" \\
                                --name_col 2 \\
                                --total_col 3 \\
                                
    
    """)
        # Write the script to a file
        slurm_script_path = os.path.join(ddg_files_dir, f"{job_name}.sh")
        with open(slurm_script_path, "w") as script_file:
            script_file.write(slurm_script)

        # Submit the SLURM job
        job_id = submit_slurm_job(slurm_script_path, dependencies)
        return job_id
    
    def slurm_esmc(self, job_name, conda_env, output_dir, model="esmc_600m", predict_script=ESMC_PYTHON_SCRIPT, dependencies=None):
        """Submit ESMC job to SLURM.
        
        Parameters
        ----------
        job_name : str
            Name for the job.
        conda_env : str
            Conda environment to activate.
        output_dir : str
            Directory for output files.
        model : str, default "esmc_600m"
            ESMC model to use.
        predict_script : str, default ESMC_PYTHON_SCRIPT
            Path to the prediction script.
        dependencies : list, optional
            List of job IDs that this job depends on.
            
        Returns
        -------
        int
            The job ID of the submitted job."""
        os.makedirs(output_dir, exist_ok=True)
        stdout_log = os.path.join(output_dir, f"{job_name}.out")
        stderr_log = os.path.join(output_dir, f"{job_name}.err")

        # Properly formatted SLURM script
        slurm_script = textwrap.dedent(f"""\
        #!/bin/bash
        #SBATCH --time=2-00:00:00
        #SBATCH --cpus-per-task=26
        #SBATCH --nodes=1
        #SBATCH --mem=100G
        #SBATCH -J {job_name}
        #SBATCH --mail-user=idev@caltech.edu
        #SBATCH --mail-type=BEGIN
        #SBATCH --mail-type=END
        #SBATCH --mail-type=FAIL

        #SBATCH --output {stdout_log} # STDOUT
        #SBATCH --error={stderr_log} # STDERR

        set -x

        source /central/groups/shapirolab/idev/installs/miniconda3/etc/profile.d/conda.sh
        conda activate {conda_env}

        export CUDA_VISIBLE_DEVICES=""
        python {predict_script} \
            --model_name {model} \
            --output_dir {output_dir} \
            --wt_aa_sequence {self.seq} \
            --file_basename {self.user_seq_id} \
            --dms_input_path {self.dms_input_path} \
            """)

        slurm_script_path = os.path.join(output_dir, f"{job_name}.sh")

        # Ensure script is written with correct newlines
        with open(slurm_script_path, "w", newline="\n") as script_file:
            script_file.write(slurm_script.strip() + "\n")  # Strip any leading/trailing spaces & ensure a final newline

        # Submit the SLURM job
        job_id = submit_slurm_job(slurm_script_path, dependencies)
        return job_id
    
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

        non_logp_cols = [col for col in esmc_df.columns if col != "mutant" and not col.endswith("logp")]

        esmc_esmc_df[non_logp_cols]


    def slurm_protein_mpnnddg_singularity(self, job_name_str, email, run_dir, model_type, input_PDB_path, output_basename, conda, dependencies=None):
        """Takes in a batch of protein MPNN DDG jobs and submits them to SLURM.
        
        Parameters
        ----------
        job_name_str : str
            String to be included in the job name for identification.
        email : str
            Email address for notifications.
        run_dir : str
            Directory where the job will run.
        model_type : str
            Type of model to use.
        input_PDB_path : str
            Path to the input PDB file.
        output_basename : str
            Base name for output files.
        conda : str
            Conda environment to activate.
        dependencies : list, optional
            List of job IDs that this job depends on.
            
        Returns
        -------
        int
            The job ID of the submitted job."""

        job_name=f"protein_mpnn_ddg_{job_name_str}"

        slurm_script = textwrap.dedent(f"""\
        #!/bin/bash
        #SBATCH --job-name={job_name}
        #SBATCH --time=2-00:00:00
        #SBATCH --partition=gpu
        #SBATCH --nodes=1
        #SBATCH --ntasks=1
        #SBATCH --cpus-per-task=16
        #SBATCH --mem=50G
        #SBATCH --gres=gpu:p100:1

        #SBATCH --output={run_dir}/{job_name}_%j.out
        #SBATCH --error={run_dir}/{job_name}_%j.err
        #SBATCH --mail-user={email}

        source /central/groups/shapirolab/idev/installs/miniconda3/etc/profile.d/conda.sh
        conda activate {conda}

        if [ ! -f {run_dir}proteinmpnn_ddg_1.0.0_base.sif ]; then
            singularity pull {run_dir}proteinmpnn_ddg_1.0.0_base.sif docker://ghcr.io/peptoneltd/proteinmpnn_ddg:1.0.0_base
        fi

        export MPLBACKEND=Agg  # Set Matplotlib to use a non-interactive backend

        # singularity exec --nv {run_dir}proteinmpnn_ddg_1.0.0_base.sif \
        # /opt/conda/bin/python3 -c "import jax; print(jax.devices())"

        # Run the command
        singularity exec --nv --bind {run_dir}:/workspace/input {run_dir}proteinmpnn_ddg_1.0.0_base.sif /opt/conda/bin/python3 /app/proteinmpnn_ddg/predict.py \\
            --pdb_path /workspace/input/{os.path.basename(input_PDB_path)} \\
            --chains A \\
            --outpath /workspace/input/{output_basename} \\
            --seed 42 \\
            --model_name {model_type}
        """
        )

        # Write the script to a file
        slurm_script_path = os.path.join(run_dir, f"{job_name}.sh")
        with open(slurm_script_path, "w") as script_file:
            script_file.write(slurm_script)

        # Submit the SLURM job
        job_id = submit_slurm_job(slurm_script_path, dependencies)
        return job_id
    
    def parse_protein_mpnnddg_scores(self, input_file, output_file, positions=None, score_title="protein_mpnn"):
        """Parse the protein mpnn ddg scores and save to a file.

        Parameters
        ----------
        input_file : str
            Path to the input file containing the scores in .pt format.
        output_file : str
            Path to the output file where the parsed scores will be saved as a .csv file.
        positions : list, optional
            List of positions to consider for parsing, by default None, will autofill with self.mut_pos
        score_title : str, optional
            Title for the score column in the output file, by default "protein_mpnn_ddg"
        
        Returns
        -------
        None
            The function saves the parsed scores to the specified output file.
        """
        if positions is None:
            positions = self.mut_pos

        process_protein_mpnn_ddg(input_file=input_file, output_file=output_file, positions=positions, score_title=score_title)

        return
    
    def slurm_parse_protein_mpnnddg(self, job_name_str, input_file, output_file, positions=None, dependencies=None):
        """Submit a SLURM job to parse Protein MPNN DDG scores.
        
        Parameters
        ----------
        job_name_str : str
            Base name for the job
        input_file : str
            Path to the input CSV file
        output_file : str
            Path for the output prediction file
        positions : list, optional
            List of mutation positions to process
        dependencies : list, optional
            List of job IDs this job depends on
            
        Returns
        -------
        int
            Job ID of the submitted parsing job
        """
        job_name = f"parse_protein_mpnn_ddg_{job_name_str}"
        
        # Create SLURM script for parsing
        script_content = f"""#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --output={os.path.dirname(input_file)}/parse_protein_mpnn_ddg_%j.out
#SBATCH --error={os.path.dirname(input_file)}/parse_protein_mpnn_ddg_%j.err
#SBATCH --time=01:00:00
#SBATCH --partition=expansion
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1

# Activate conda environment
source ~/.bashrc
conda activate cloning_sandbox

# Run parsing
python -c "
import sys
sys.path.append('/resnick/groups/shapirolab/jkwon/MuteMe/muteme')
from muteme import MuteMe
import os

# Create MuteMe instance (minimal setup for parsing)
muteme = MuteMe(user_seq_id='{self.user_seq_id}', user_seq='{self.seq}')

# Parse Protein MPNN DDG scores
muteme.parse_protein_mpnnddg_scores(
    input_file='{input_file}',
    output_file='{output_file}',
    positions={positions}
)
print('Protein MPNN DDG parsing completed successfully')
"
"""
        
        slurm_script_path = os.path.join(os.path.dirname(input_file), f"{job_name}.sh")
        with open(slurm_script_path, 'w') as script_file:
            script_file.write(script_content.strip() + "\n")
        os.chmod(slurm_script_path, 0o755)
        
        job_id = submit_slurm_job(slurm_script_path, dependencies)
        return job_id

    def slurm_ligand_mpnn(self, job_name_str, outdir, package_bin, model_type, model_path, input_PDB_path, env_path, no_batches=10, dependencies=None):
        """Takes in a batch of"""

        job_name=f"ligand_mpnn_{job_name_str}"

        slurm_script = textwrap.dedent(f"""\
        #!/bin/bash
        #SBATCH --job-name={job_name}
        #SBATCH --time=2-00:00:00
        ## /SBATCH -p general
        #SBATCH --nodes=1
        #SBATCH --ntasks=1
        #SBATCH --cpus-per-task=16
        #SBATCH --mem=100G

        #SBATCH --output={outdir}/{job_name}_%j.out
        #SBATCH --error={outdir}/{job_name}_%j.err
        #SBATCH --mail-user=idev@caltech.edu


        # source activate {env_path}  # Load any required modules
        # Initialize conda and activate environment
        source /central/groups/shapirolab/idev/installs/miniconda3/etc/profile.d/conda.sh
        conda activate {env_path}

        #temp_dir=$(mktemp -d)

        #cd ${{temp_dir}}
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
        slurm_script_path = os.path.join(outdir, f"{job_name}.sh")
        with open(slurm_script_path, "w") as script_file:
            script_file.write(slurm_script)
 
        # Submit the SLURM job
        job_id = submit_slurm_job(slurm_script_path, dependencies)
        return job_id
    
    def parse_ligand_mpnn_scores(self, ligand_mpnn_intermediates_dir, output_file, positions=None, protein_seq=None, score_title="ligand_mpnn"):
        """Parse the ligand mpnn scores and save to a file.

        Parameters
        ----------
        ligand_mpnn_intermediates_dir : str
            Path to the directory containing the intermediate .pt files generated by LigandMPNN.
        output_file : str
            Path to the output file where the parsed scores will be saved as a .csv file.
        positions : list, optional
            List of positions to consider for parsing, by default None, will autofill with self.mut_pos
        protein_seq : str, optional
            The amino acid sequence of the protein, by default None, will autofill with self.seq
        score_title : str, optional
            Title for the score column in the output file, by default "ligand_mpnn"
        
        Returns
        -------
        None
            The function saves the parsed scores to the specified output file.
        """
        if positions is None:
            positions = self.mut_pos
        if protein_seq is None:
            protein_seq = self.seq
        
        pt_files = [os.path.join(ligand_mpnn_intermediates_dir, f) for f in os.listdir(ligand_mpnn_intermediates_dir) if f.endswith(".pt")]
        
        for input_file in pt_files:
            score_title_prefix = score_title + "_" + os.path.basename(input_file).replace(".pt", "")
            output_file_path = os.path.join(ligand_mpnn_intermediates_dir, os.path.basename(input_file).replace(".pt", ".csv"))
            process_ligandmpnn(input_file=input_file, output_file=output_file, positions=positions, protein_seq=protein_seq, score_title=score_title_prefix)

        csv_files = [os.path.join(ligand_mpnn_intermediates_dir, f) for f in os.listdir(ligand_mpnn_intermediates_dir) if f.endswith(".csv")]

        ligand_mpnn_df = pd.read_csv(self.dms_input_path)[["mutant"]]
        for csv in csv_files:
            csv_df = pd.read_csv(csv, index_col=False)
            
            # conduct the marginal transform
            non_logp_cols = [col for col in csv_df.columns if col != "mutant" and not col.endswith("logp")]


            ligand_mpnn_df = ligand_mpnn_df.merge(csv_df, on="mutant", how="left")
        
        ligand_mpnn_df.to_csv(output_file, index=False)


        return 

    def slurm_parse_ligand_mpnn(self, job_name_str, ligand_mpnn_intermediates_dir, output_file, positions=None, dependencies=None):
        """Submit a SLURM job to parse LigandMPNN scores.
        
        Parameters
        ----------
        job_name_str : str
            Base name for the job
        ligand_mpnn_intermediates_dir : str
            Directory containing LigandMPNN intermediate files
        output_file : str
            Path for the output prediction file
        positions : list, optional
            List of mutation positions to process
        dependencies : list, optional
            List of job IDs this job depends on
            
        Returns
        -------
        int
            Job ID of the submitted parsing job
        """
        job_name = f"parse_ligand_mpnn_{job_name_str}"
        
        # Create SLURM script for parsing
        script_content = f"""#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --output={ligand_mpnn_intermediates_dir}/parse_ligand_mpnn_%j.out
#SBATCH --error={ligand_mpnn_intermediates_dir}/parse_ligand_mpnn_%j.err
#SBATCH --time=01:00:00
#SBATCH --partition=expansion
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1

# Activate conda environment
source ~/.bashrc
conda activate cloning_sandbox

# Run parsing
python -c "
import sys
sys.path.append('/resnick/groups/shapirolab/jkwon/MuteMe/muteme')
from muteme import MuteMe
import os

# Create MuteMe instance (minimal setup for parsing)
muteme = MuteMe(user_seq_id='{self.user_seq_id}', user_seq='{self.seq}')

# Parse LigandMPNN scores
muteme.parse_ligand_mpnn_scores(
    ligand_mpnn_intermediates_dir='{ligand_mpnn_intermediates_dir}',
    output_file='{output_file}',
    positions={positions}
)
print('LigandMPNN parsing completed successfully')
"
"""
        
        slurm_script_path = os.path.join(ligand_mpnn_intermediates_dir, f"{job_name}.sh")
        with open(slurm_script_path, 'w') as script_file:
            script_file.write(script_content.strip() + "\n")
        os.chmod(slurm_script_path, 0o755)
        
        job_id = submit_slurm_job(slurm_script_path, dependencies)
        return job_id

    def slurm_progen_2_likelihood(self, job_name_str, env, model, progen_dir, out_dir, dependencies=None):
        """ Function to submit a SLURM job for scoring mutants using Progen2 likelihood model.
        Parameters
        ----------
        job_name_str : str
            String to be included in the job name for identification.
        env : str
            Conda environment to activate.
        model : str
            Name of Progen2 model.
        progen_dir : str
            Directory where the Progen2 scripts are located.
        out_dir : str
            Directory where the output files will be saved.
        dependencies : list, optional
            List of job IDs that this job depends on.

        Returns
        -------
        list
            List of job IDs for all submitted jobs
        """
        progen2_scores_dir = os.path.join(out_dir, "individual_scores")
        os.makedirs(progen2_scores_dir, exist_ok=True)

        progen2_likelihood_py = os.path.join(progen_dir, "likelihood.py")
        job_ids = []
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
            ##SBATCH --error={out_dir}/{job_name}_%j.err
            #SBATCH --mail-user=idev@caltech.edu

            cd {progen_dir}
            source /central/groups/shapirolab/idev/installs/miniconda3/etc/profile.d/conda.sh
            conda activate {env}

            python3 {progen2_likelihood_py} --model {model} --context "1{context}2" 

            """)
            # Write the script to a file
            slurm_script_path = os.path.join(out_dir, f"{job_name}.sh")
            with open(slurm_script_path, "w") as script_file:
                script_file.write(slurm_script)

            # Submit the SLURM job
            job_id = submit_slurm_job(slurm_script_path, dependencies)
            job_ids.append(job_id)

        return job_ids
    
    def parse_progen2_scores(self, model_outputs_dir, output_path):
        """Parse the Progen2 scores and save to a file.

        Parameters
        ----------
        model_outputs_dir : str
            Path to the directory containing the Progen2 model output files.
        output_path : str
            Path to the output file where the parsed scores will be saved as a .csv file.
        
        Returns
        -------
        None
            The function saves the parsed scores to the specified output file.
        """
        process_progen(model_outputs_dir=model_outputs_dir, output_path=output_path)

        return 

    def slurm_parse_progen2(self, job_name_str, model_outputs_dir, output_path, dependencies=None):
        """Submit a SLURM job to parse ProGen2 scores.
        
        Parameters
        ----------
        job_name_str : str
            Base name for the job
        model_outputs_dir : str
            Directory containing ProGen2 model output files
        output_path : str
            Path for the output prediction file
        dependencies : list, optional
            List of job IDs this job depends on
            
        Returns
        -------
        int
            Job ID of the submitted parsing job
        """
        job_name = f"parse_progen2_{job_name_str}"
        
        # Create SLURM script for parsing
        script_content = f"""#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --output={model_outputs_dir}/parse_progen2_%j.out
#SBATCH --error={model_outputs_dir}/parse_progen2_%j.err
#SBATCH --time=01:00:00
#SBATCH --partition=expansion
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1

# Activate conda environment
source ~/.bashrc
conda activate cloning_sandbox

# Run parsing
python -c "
import sys
sys.path.append('/resnick/groups/shapirolab/jkwon/MuteMe/muteme')
from muteme import MuteMe
import os

# Create MuteMe instance (minimal setup for parsing)
muteme = MuteMe(user_seq_id='{self.user_seq_id}', user_seq='{self.seq}')

# Parse ProGen2 scores
muteme.parse_progen2_scores(
    model_outputs_dir='{model_outputs_dir}',
    output_path='{output_path}'
)
print('ProGen2 parsing completed successfully')
"
"""
        
        slurm_script_path = os.path.join(model_outputs_dir, f"{job_name}.sh")
        with open(slurm_script_path, 'w') as script_file:
            script_file.write(script_content.strip() + "\n")
        os.chmod(slurm_script_path, 0o755)
        
        job_id = submit_slurm_job(slurm_script_path, dependencies)
        return job_id

    def slurm_process_esmc(self, job_name_str, esmc_intermediates_dir, esmc_output_prediction_path, dependencies=None):
        """Submit a SLURM job to process ESMC results.
        
        Parameters
        ----------
        job_name_str : str
            Base name for the job
        esmc_intermediates_dir : str
            Directory containing ESMC intermediate files
        esmc_output_prediction_path : str
            Path for the output prediction file
        dependencies : list, optional
            List of job IDs this job depends on
            
        Returns
        -------
        int
            Job ID of the submitted processing job
        """
        job_name = f"process_esmc_{job_name_str}"
        
        # Create SLURM script for processing
        script_content = f"""#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --output={esmc_intermediates_dir}/process_esmc_%j.out
#SBATCH --error={esmc_intermediates_dir}/process_esmc_%j.err
#SBATCH --time=01:00:00
#SBATCH --partition=expansion
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1

# Activate conda environment
source ~/.bashrc
conda activate cloning_sandbox

# Run processing
python -c "
import sys
sys.path.append('/resnick/groups/shapirolab/jkwon/MuteMe/muteme')
from muteme import MuteMe
import pandas as pd
import os

# Create MuteMe instance (minimal setup for processing)
muteme = MuteMe(user_seq_id='{self.user_seq_id}', user_seq='{self.seq}')

# Process ESMC results
esmc_df = pd.read_csv(muteme.dms_input_path)[['mutant']]
csv_path_list = [os.path.join('{esmc_intermediates_dir}', f) for f in os.listdir('{esmc_intermediates_dir}') if f.endswith('.csv')]

for csv in csv_path_list:
    csv_df = pd.read_csv(csv, index_col=False).drop(columns=['position_1_idx'])
    esmc_df = esmc_df.merge(csv_df, on='mutant', how='left')

esmc_df.to_csv('{esmc_output_prediction_path}', index=False)
print('ESMC processing completed successfully')
"
"""
        
        slurm_script_path = os.path.join(esmc_intermediates_dir, f"{job_name}.sh")
        with open(slurm_script_path, 'w') as script_file:
            script_file.write(script_content.strip() + "\n")
        os.chmod(slurm_script_path, 0o755)
        
        job_id = submit_slurm_job(slurm_script_path, dependencies)
        return job_id

    def slurm_process_esm1b(self, job_name_str, msa_intermediates_dir_list, esm1b_output_prediction_path, dependencies=None):
        """Submit a SLURM job to process ESM1B results.
        
        Parameters
        ----------
        job_name_str : str
            Base name for the job
        msa_intermediates_dir_list : list
            List of directories containing ESM1B intermediate files
        esm1b_output_prediction_path : str
            Path for the output prediction file
        dependencies : list, optional
            List of job IDs this job depends on
            
        Returns
        -------
        int
            Job ID of the submitted processing job
        """
        job_name = f"process_esm1b_{job_name_str}"
        
        # Create SLURM script for processing
        script_content = f"""#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --output={os.path.dirname(esm1b_output_prediction_path)}/process_esm1b_%j.out
#SBATCH --error={os.path.dirname(esm1b_output_prediction_path)}/process_esm1b_%j.err
#SBATCH --time=01:00:00
#SBATCH --partition=expansion
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1

# Activate conda environment
source ~/.bashrc
conda activate cloning_sandbox

# Run processing
python -c "
import sys
sys.path.append('/resnick/groups/shapirolab/jkwon/MuteMe/muteme')
from muteme import MuteMe
import pandas as pd
import os

# Create MuteMe instance (minimal setup for processing)
muteme = MuteMe(user_seq_id='{self.user_seq_id}', user_seq='{self.seq}')

# Process ESM1B results
msa_1b_df = pd.read_csv(muteme.dms_input_path)[['mutant']]
csv_path_list = []
for msa_intermediates_dir in {msa_intermediates_dir_list}:
    csv_path = [os.path.join(msa_intermediates_dir, f) for f in os.listdir(msa_intermediates_dir) if f.endswith('.csv')]
    csv_path_list.extend(csv_path)

for csv in csv_path_list:
    csv_df = pd.read_csv(csv, index_col=False).drop(columns=['position_1_idx'])
    msa_1b_df = msa_1b_df.merge(csv_df, on='mutant', how='left')

msa_1b_df.to_csv('{esm1b_output_prediction_path}', index=False)
print('ESM1B processing completed successfully')
"
"""
        
        slurm_script_path = os.path.join(os.path.dirname(esm1b_output_prediction_path), f"{job_name}.sh")
        with open(slurm_script_path, 'w') as script_file:
            script_file.write(script_content.strip() + "\n")
        os.chmod(slurm_script_path, 0o755)
        
        job_id = submit_slurm_job(slurm_script_path, dependencies)
        return job_id

    def slurm_esm_msa_1b_scoring(self, job_name_str, conda_env, msa_path, out_dir, model="esm_msa1b_t12_100M_UR50S", strategy="masked-marginals",  mut_col="mutant", msa_int=1024, offset=1, dependencies=None):
        job_name=f"esm_msa_1b_{job_name_str}"

        slurm_script = textwrap.dedent(f"""\
        #!/bin/bash
        #SBATCH --time=2:00:00
        #SBATCH --cpus-per-task=24
        #SBATCH --nodes=1
        #SBATCH --mem=100G
        ##SBATCH --gres=gpu:p100:1
        ##SBATCH --partition=gpu
        #SBATCH -J "esm_msa_1b"
        #SBATCH --mail-user=idev@caltech.edu
        #SBATCH --account=shapirolab

        #SBATCH --output={out_dir}/{job_name}_%j.out
        #SBATCH --error={out_dir}/{job_name}_%j.err

        source /central/groups/shapirolab/idev/installs/miniconda3/etc/profile.d/conda.sh
        conda activate {conda_env}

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
        slurm_script_path = os.path.join(out_dir, f"{job_name}.sh")
        with open(slurm_script_path, "w") as script_file:
            script_file.write(slurm_script)

        # Submit the SLURM job
        job_id = submit_slurm_job(slurm_script_path, dependencies)
        return job_id
    
    def slurm_format_tranception_msa(self, job_name_str, conda_env, msa_input, output_dir, theta=0.2, thresh_sequence_frac_gaps=0.5, thresh_focus_cols_frac_gaps=0.3, dependencies=None):
        job_name=f"tranception_msa_format_{job_name_str}"

        base_name = os.path.basename(msa_input).replace('.a3m', '')
        weights_path = os.path.join(output_dir, f"{base_name}_weights.npy")
        output_path = os.path.join(output_dir, f"{base_name}_focus_trimmed.a3m")

        slurm_script = textwrap.dedent(f"""\
        #!/bin/bash
        #SBATCH --time=2:00:00
        #SBATCH --cpus-per-task=24
        #SBATCH --nodes=1
        #SBATCH --mem=100G
        #SBATCH -J {job_name}
        #SBATCH --mail-user=idev@caltech.edu
        #SBATCH --account=shapirolab

        #SBATCH --output={output_dir}/{job_name}_%j.out
        #SBATCH --error={output_dir}/{job_name}_%j.err

        source /central/groups/shapirolab/idev/installs/miniconda3/etc/profile.d/conda.sh
        conda activate {conda_env}

        python {TRANCEPTION_FORMAT_PYTHON_SCRIPT} \
            --msa_input {msa_input} \
            --weights_path  {weights_path} \
            --output_path {output_path} \
            --theta {theta} \
            --thresh_sequence_frac_gaps {thresh_sequence_frac_gaps} \
            --thresh_focus_cols_frac_gaps {thresh_focus_cols_frac_gaps} \
                      """)
        # Write the script to a file
        slurm_script_path = os.path.join(output_dir, f"{job_name}.sh")
        with open(slurm_script_path, "w") as script_file:
            script_file.write(slurm_script)

        # Submit the SLURM job
        job_id = submit_slurm_job(slurm_script_path, dependencies)
        return weights_path, output_path, job_id
    
    def slurm_tranception_scoring(self, job_name_str, tranception_dir, conda_env, model_checkpoint, msa_path, msa_weights_path, msa_start, msa_end, out_dir, retrieval_inference_weight=0.6, dependencies=None):
        job_name=f"tranception_scoring_{job_name_str}"
        script_score_tranception = os.path.join(tranception_dir, "score_tranception_proteingym.py")
        dms_dir = os.path.dirname(self.dms_input_path)
        dms_filename = os.path.basename(self.dms_input_path)

        msa_dir = os.path.dirname(msa_path)
        msa_filename = os.path.basename(msa_path)
        msa_weights_dir = os.path.dirname(msa_weights_path)
        msa_weights_filename = os.path.basename(msa_weights_path)
        
        slurm_script = textwrap.dedent(f"""\
        #!/bin/bash
        #SBATCH --job-name={job_name}
        #SBATCH --time=2-00:00:00
        ## /SBATCH -p general
        #SBATCH --nodes=1
        #SBATCH --ntasks=1
        #SBATCH --cpus-per-task=16
        #SBATCH --mem=100G

        #SBATCH --output={out_dir}/{job_name}_%j.out
        #SBATCH --error={out_dir}/{job_name}_%j.err
        #SBATCH --mail-user=idev@caltech.edu

        source /central/groups/shapirolab/idev/installs/miniconda3/etc/profile.d/conda.sh
        conda activate {conda_env}  # Load any required modules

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
        slurm_script_path = os.path.join(out_dir, f"{job_name}.sh")
        with open(slurm_script_path, "w") as script_file:
            script_file.write(slurm_script)

        # Submit the SLURM job
        job_id = submit_slurm_job(slurm_script_path, dependencies)
        return job_id
    
    def slurm_tranception_autoregressive_scoring(self, job_name_str, tranception_dir, conda_env, model_checkpoint, out_dir, dependencies=None):
        job_name=f"tranception_scoring_{job_name_str}"
        script_score_tranception = os.path.join(tranception_dir, "score_tranception_proteingym.py")
        dms_dir = os.path.dirname(self.dms_input_path)
        dms_filename = os.path.basename(self.dms_input_path)
        
        slurm_script = textwrap.dedent(f"""\
        #!/bin/bash
        #SBATCH --job-name={job_name}
        #SBATCH --time=2-00:00:00
        ## /SBATCH -p general
        #SBATCH --nodes=1
        #SBATCH --ntasks=1
        #SBATCH --cpus-per-task=16
        #SBATCH --mem=100G

        #SBATCH --output={out_dir}/{job_name}_%j.out
        #SBATCH --error={out_dir}/{job_name}_%j.err
        #SBATCH --mail-user=idev@caltech.edu

        source /central/groups/shapirolab/idev/installs/miniconda3/etc/profile.d/conda.sh
        conda activate {conda_env}  # Load any required modules
        
        python3 {script_score_tranception} \
                        --checkpoint {model_checkpoint} \
                        --target_seq {self.seq} \
                        --DMS_data_folder {dms_dir} \
                        --DMS_file_name {dms_filename} \
                        --output_scores_folder {out_dir}

            """)
        # Write the script to a file
        slurm_script_path = os.path.join(out_dir, f"{job_name}.sh")
        with open(slurm_script_path, "w") as script_file:
            script_file.write(slurm_script)

        # Submit the SLURM job
        job_id = submit_slurm_job(slurm_script_path, dependencies)
        return job_id

    def parse_tranception_outputs(self, traception_msa_dir_list, output_path):  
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
                scores_df = scores_df.fillna(0.0)
                scores_df["position"] = scores_df["mutant"].str.extract(r"[\w]{1}(\d+)[\w]{1}")[0].astype(int)


                scores_df["logp"] = scores_df.groupby("position")["avg_score"].transform(lambda x: log_softmax_group(np.exp(x)))
                
                scores_df = scores_df[["mutant","avg_score", "logp"]].rename(columns={"avg_score":f"{msa_name}_{dir_name}_avg_score", "logp":f"{msa_name}_{dir_name}_logp"})
                all_scores_df = all_scores_df.merge(scores_df, on="mutant", how="left")
        
        all_scores_df.to_csv(output_path, index=False)

    def slurm_process_glm2(self, job_name_str, glm2_intermediates_dir, glm2_output_prediction_path, dependencies=None):
        """Submit a SLURM job to process GLM2 results.
        
        Parameters
        ----------
        job_name_str : str
            Base name for the job
        glm2_intermediates_dir : str
            Directory containing GLM2 intermediate files
        glm2_output_prediction_path : str
            Path for the output prediction file
        dependencies : list, optional
            List of job IDs this job depends on
            
        Returns
        -------
        int
            Job ID of the submitted processing job
        """
        job_name = f"process_glm2_{job_name_str}"
        
        # Create SLURM script for processing
        script_content = f"""#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --output={os.path.dirname(glm2_output_prediction_path)}/process_glm2_%j.out
#SBATCH --error={os.path.dirname(glm2_output_prediction_path)}/process_glm2_%j.err
#SBATCH --time=01:00:00
#SBATCH --partition=expansion
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1

# Activate conda environment
source ~/.bashrc
conda activate cloning_sandbox

# Run processing
python -c "
import sys
sys.path.append('/resnick/groups/shapirolab/jkwon/MuteMe/muteme')
import glob
import shutil
import os

# Copy prediction files
prediction_files = glob.glob(os.path.join('{glm2_intermediates_dir}', 'prediction*'))
if prediction_files:
    shutil.copy2(prediction_files[0], '{glm2_output_prediction_path}')
    print('GLM2 processing completed successfully')
else:
    print('No GLM2 prediction files found')
"
"""
        
        slurm_script_path = os.path.join(os.path.dirname(glm2_output_prediction_path), f"{job_name}.sh")
        with open(slurm_script_path, 'w') as script_file:
            script_file.write(script_content.strip() + "\n")
        os.chmod(slurm_script_path, 0o755)
        
        job_id = submit_slurm_job(slurm_script_path, dependencies)
        return job_id

    def slurm_glm2_embeddings(self, job_name, conda_env, input_path, output_dir, create_input=True, predict_script=GLM2_EMBEDDINGS_PYTHON_SCRIPT, dependencies=None):
        
        if create_input:
            # Create the input file for GLM2 embeddings
            with open(input_path, "w") as f:
                f.write("<+>" + str(self.seq))
        else:
            # Ensure the input file exists
            if not os.path.exists(input_path):
                raise FileNotFoundError(f"Input file {input_path} does not exist.")
        
        os.makedirs(output_dir, exist_ok=True)
        stdout_log = os.path.join(output_dir, f"{job_name}.out")
        stderr_log = os.path.join(output_dir, f"{job_name}.err")

        # Properly formatted SLURM script
        slurm_script = textwrap.dedent(f"""\
        #!/bin/bash
        #SBATCH --time=2-00:00:00
        #SBATCH --cpus-per-task=26
        #SBATCH --nodes=1
        #SBATCH --mem=64G
        #SBATCH -J {job_name}
        #SBATCH --gres=gpu:p100:1
        #SBATCH --partition=gpu
        #SBATCH --mail-user=idev@caltech.edu
        #SBATCH --mail-type=BEGIN
        #SBATCH --mail-type=END
        #SBATCH --mail-type=FAIL

        #SBATCH --output {stdout_log} # STDOUT
        #SBATCH --error={stderr_log} # STDERR


        source /central/groups/shapirolab/idev/installs/miniconda3/etc/profile.d/conda.sh
        conda activate {conda_env}

        
        python {predict_script} \\
            --input_file {input_path} \\
            --output_dir {output_dir} \\
            --dms_input_path {self.dms_input_path}
        """)

        slurm_script_path = os.path.join(output_dir, f"{job_name}.sh")

        # Ensure script is written with correct newlines
        with open(slurm_script_path, "w", newline="\n") as script_file:
            script_file.write(slurm_script.strip() + "\n")  # Strip any leading/trailing spaces & ensure a final newline

        # Submit the SLURM job
        job_id = submit_slurm_job(slurm_script_path, dependencies)
        return job_id


    # the following functions are used to modify the sequence to ensure that the TIS is out-of-frame and has the lowest efficiency possible
    def process_sequence(self, sequence_input=None):
        """
        Return the modfied sequence with lower efficiency (if any) of the nucleotide sequence.
        Loop through modify_TIS_in_frame() and modify_TIS_out_of_frame() to ensure there's no 
        out-of-frame internal AUG and that the expressional level is the lowest possible

        Parameters
        ----------
        None

        Returns
        -------
        replace_sequence : str
            String of modified sequences of the input sequence.

        Raises
        ------
        None

        """
        if sequence_input is None:
            replace_sequence = self.seq_nt
        else:
            replace_sequence = sequence_input
        self.round = 0
        self.error_list = []
        self.error_code = 0
        # Loop modify_TIS_out_of_frame() atleast 10 time
        while self.round <= 10:
            # Find modified sequence which is returned by modify_TIS_in_frame()
            replace_sequence = self.modify_TIS_out_of_frame(replace_sequence)

            self.round += 1
        
        # Return modified sequence along with error list
        return replace_sequence, self.error_list

    def modify_TIS_out_of_frame(self, sequence):
        '''
        Takes in sequence (str) and return modified sequence
        with lower TIS efficiency (str)

        Parameters
        ----------
            sequence : str

        Returns
        -------
            modified_sequence (str)
        '''
        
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

                    '''
                    # Find the difference between each pair of codons (old and new)

                    Why finding the difference instead of using the codon with highest fraction value?
                    - Because we want to keep the structure and the chemical property of the amino acids chain as close
                    to the original sequence as much as we can. 

                    Theory: Codon Usage Bias (also known as Codon Usage Optimization)
                    => the rare(r) the codon (the lower the fraction value), the longer it takes to bind with 
                    anti-codon during translation (which effect the way it folds -> chemical property), that's why we want to keep the
                    fraction value of the codon as close to the original codon as much as possible to not impact the behavior of the polypeptide
                    '''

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

            index = self.find_out_of_frame_list(sequence)

        return ''.join(new_seq)      

    def find_out_of_frame_list(self, sequence):
        """
        Takes in a sequence (str) and returns a list of indices where the out-of-frame AUG codon is found.

        Parameters
        ----------
        sequence : str
            The input sequence to search for AUG codons.

        Returns
        -------
        pos : list
            A list of integers representing the indices of out-of-frame AUG codons in the sequence.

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
        '''
        Takes in codon sequence and return the key (str) - amino acid

        Parameters
        ----------
            codon : str

        Returns
        -------
            key (str)

        '''
        key = ""

        for char, value in CODON_LIST.items():
            if codon in value:
                key = char
                break

        return key
    
    def get_alternative_codon(self, original_codon):
        '''
        Takes in original_codon (ex: 'GCC', 'GAG', 'TCA') then return:
            1. the codon which produce the key amino acid with highest fraction (other than the original codon itself)
            2. The fraction of that codon

        Sample code: get_aa_key('GCC')
        Output: 'GCT', 0.2301414614526459 

        Parameters
        ----------
            original_codon : str

        Returns
        -------
            codon (str)
            value (int)

        '''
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
        '''
        Raise error and append errors in error_list using 
        
        Format "error" (i - start index, j -  last index) so user can parse the list and get the index if needed
        Ex: AUG at [2] cannot be modified. Consider mutate/remove the sequence. (0, 1)

        Parameters
        ----------
            error : f string

        Returns
        -------
            warning

        '''
        error_message = error
        if self.round == 10 and error_message not in self.error_list:
            self.error_list.append(error_message) # Append error message to error_list
            warnings.warn(error_message)
 
    def run_renilla_luciferase_pipeline(self, exp_dir=None, run_models=None, run_type="slurm", environment_paths=None):
        """
        Orchestrates the complete Renilla luciferase mutation prediction pipeline.
        
        This function runs all prediction models for Renilla luciferase mutations,
        including Rosetta Cart ddG, LigandMPNN, Protein MPNN DDG, ProGen, ESMC,
        ESM1B, Tranception, and GLM2.
        
        Parameters
        ----------
        exp_dir : str, optional
            Base directory for the experiment. If None, uses default path.
        run_models : list, optional
            List of specific models to run. If None, runs all models.
            Options: ['rosetta', 'ligand_mpnn', 'protein_mpnn_ddg', 'progen', 'esmc', 'esm1b', 'tranception', 'glm2']
        run_type : str, default "slurm"
            Type of execution. Options: "slurm" or "local"
        environment_paths : dict, optional
            Dictionary containing paths to environments and packages. If None, uses default paths.
            Keys: 'rosetta_bin_path', 'ligand_mpnn_env', 'ligand_mpnn_bin', 'protein_mpnn_env',
                  'progen_dir_path', 'progen_env', 'emc_env', 'esmfold_env', 'tranception_bin',
                  'tranception_env', 'glm2_env'
            
        Returns
        -------
        dict
            Dictionary containing paths to all output files and intermediate directories
        """
        import os
        import shutil
        
        # Set up experiment directory structure
        if exp_dir is None:
            exp_dir = "/resnick/groups/shapirolab/idev/data/semper_mutate/MuteMe/experiments/ishaan_rluc"
        
        os.makedirs(exp_dir, exist_ok=True)
        
        input_dir = os.path.join(exp_dir, "inputs")
        os.makedirs(input_dir, exist_ok=True)
        
        intermed_dir = os.path.join(exp_dir, "intermediates")
        os.makedirs(intermed_dir, exist_ok=True)
        
        output_dir = os.path.join(exp_dir, "outputs")
        os.makedirs(output_dir, exist_ok=True)
        
        # Define all available models
        all_models = ['rosetta', 'ligand_mpnn', 'protein_mpnn_ddg', 'progen', 'esmc', 'esm1b', 'tranception', 'glm2']
        
        # Determine which models to run
        if run_models is None:
            models_to_run = all_models
        else:
            models_to_run = [model for model in run_models if model in all_models]
        
        # Environment and path definitions - use provided paths or defaults
        if environment_paths is None:
            environment_paths = {}
        
        rosetta_bin_path = environment_paths.get('rosetta_bin_path', 
            "/central/groups/shapirolab/idev/data/semper_mutate/packages/rosetta.source.release-371/main/source/bin")
        ligand_mpnn_env = environment_paths.get('ligand_mpnn_env', 
            "/central/groups/shapirolab/idev/installs/miniconda3/envs/ligandmpnn_env")
        ligand_mpnn_bin = environment_paths.get('ligand_mpnn_bin', 
            "/resnick/groups/shapirolab/idev/data/semper_mutate/packages/LigandMPNN")
        protein_mpnn_env = environment_paths.get('protein_mpnn_env', 
            "/central/groups/shapirolab/idev/installs/miniconda3/envs/proteinmpnn_ddg")
        progen_dir_path = environment_paths.get('progen_dir_path', 
            "/resnick/groups/shapirolab/idev/data/semper_mutate/packages/progen/progen2")
        progen_env = environment_paths.get('progen_env', 
            "/central/groups/shapirolab/idev/installs/miniconda3/envs/progen_env")
        emc_env = environment_paths.get('emc_env', 
            "/resnick/groups/shapirolab/jkwon/installs/miniconda3/envs/esmc_env")
        esmfold_env = environment_paths.get('esmfold_env', 
            "/central/groups/shapirolab/idev/installs/miniconda3/envs/esmfold")
        tranception_bin = environment_paths.get('tranception_bin', 
            "/resnick/groups/shapirolab/idev/data/semper_mutate/packages/Tranception")
        tranception_env = environment_paths.get('tranception_env', 
            "/central/groups/shapirolab/idev/installs/miniconda3/envs/tranception_env")
        glm2_env = environment_paths.get('glm2_env', 
            "/central/groups/shapirolab/idev/installs/miniconda3/envs/glm2_env")
        
        # Input file paths
        fasta_path = os.path.join(input_dir, "P27652_renilla_luc_nt.fa")
        mmcif_path_nosubstrate = os.path.join(input_dir, "chai_P27652_nosubstrate_prediction.cif")
        mmcif_path_substrate = os.path.join(input_dir, "chai_P27652_coelenterzine_h_prediction.cif")
        rosetta_relax_protocol_path = "/resnick/groups/shapirolab/idev/data/semper_mutate/MuteMe/muteme/vars/rosetta_relax_Frenz2020.xml"
        
        # MSA paths
        uniref_msa = os.path.join(input_dir, "colabfold_uniref.a3m")
        dmsa_msa = os.path.join(input_dir, "dMSA.a3m")
        uniref_1024_msa = os.path.join(input_dir, "colabfold_uniref_diverse_1024_lowercase_removed.a3m")
        dmsa_1024_msa = os.path.join(input_dir, "dMSA_diverse_1024_lowercase_removed.a3m")
        
        # Structure preparation
        pdb_path_nosubstrate = os.path.join(intermed_dir, "chai_P27652_nosubstrate_prediction.pdb")
        pdb_path_substrate = os.path.join(intermed_dir, "chai_P27652_coelenterzine_h_prediction.pdb")
        
        # Convert mmCIF to PDB
        if os.path.exists(mmcif_path_nosubstrate):
            convert_cif_to_pdb(input_cif_path=mmcif_path_nosubstrate, output_pdb_path=pdb_path_nosubstrate)
        if os.path.exists(mmcif_path_substrate):
            convert_cif_to_pdb(input_cif_path=mmcif_path_substrate, output_pdb_path=pdb_path_substrate)
        
        # Relax the no substrate PDB for Rosetta modeling
        relax_pdb_path_nosubstrate = os.path.join(intermed_dir, "chai_P27652_nosubstrate_prediction_0001.pdb")
        
        # Prepare nucleotide sequence and create DMS input
        if os.path.exists(fasta_path):
            nucleotide_record = list(SeqIO.parse(fasta_path, "fasta"))[0]
            print(f"Processing sequence: {nucleotide_record.id}")
            print(f"Sequence length: {len(nucleotide_record.seq)}")
        
        # Find methionines to mutate, exclude the N-terminal methionine
        idx_0_met_pos = self.identify_aa_fragments("M")[1:]  # Exclude first methionine
        print(f"Methionine positions to mutate: {idx_0_met_pos}")
        
        # Make DMS input file
        dms_input_path = os.path.join(intermed_dir, "dms_input.csv")
        self.make_dms_input(idx_0_met_pos, save_path=dms_input_path)
        
        # Initialize results dictionary
        results = {
            'experiment_dir': exp_dir,
            'input_dir': input_dir,
            'intermediate_dir': intermed_dir,
            'output_dir': output_dir,
            'dms_input_path': dms_input_path,
            'mutations': idx_0_met_pos,
            'outputs': {}
        }
        
        # Run Rosetta Cart ddG predictions
        if 'rosetta' in models_to_run:
            print("Running Rosetta Cart ddG predictions...")
            rosetta_compiled_dir = os.path.join(output_dir, "rosetta")
            os.makedirs(rosetta_compiled_dir, exist_ok=True)
            
            rosetta_intermediates_dir = os.path.join(intermed_dir, "rosetta")
            os.makedirs(rosetta_intermediates_dir, exist_ok=True)
            
            mut_file_dir = os.path.join(rosetta_intermediates_dir, "mut_files")
            os.makedirs(mut_file_dir, exist_ok=True)
            
            rosetta_raw_dir = os.path.join(rosetta_intermediates_dir, "raw_predictions")
            os.makedirs(rosetta_raw_dir, exist_ok=True)
            
            # Create single mutant files
            mut_file_idx_list, mut_file_paths_list = self.write_ddg_monomer_mut_files(output_dir=mut_file_dir, z=1)
            
            # Submit Rosetta jobs and collect job IDs
            rosetta_job_ids = []
            for i, mut_file_i in zip(mut_file_idx_list, mut_file_paths_list):
                job_id = self.slurm_franz_cartddg(
                    job_name_str="Rluc_DSM_cart_ddg",
                    batch=i,
                    cart_out_dir=rosetta_raw_dir,
                    rosetta_bin=rosetta_bin_path,
                    input_PDB_path=relax_pdb_path_nosubstrate,
                    iterations=5,
                    mutation_file=mut_file_i,
                    frag_nbrs=2
                )
                rosetta_job_ids.append(job_id)
            
            # Compile predictions - wait for all Rosetta jobs to complete
            self.slurm_post_process_calc_ddg(
                job_name_str="cartddg_compile",
                ddg_files_dir=rosetta_raw_dir,
                output_path=os.path.join(rosetta_compiled_dir, "prediction.csv"),
                dependencies=rosetta_job_ids
            )
            
            results['outputs']['rosetta'] = os.path.join(rosetta_compiled_dir, "prediction.csv")
        
        # Run LigandMPNN predictions
        if 'ligand_mpnn' in models_to_run:
            print("Running LigandMPNN predictions...")
            ligand_mpnn_intermediates_dir = os.path.join(intermed_dir, "ligand_mpnn")
            os.makedirs(ligand_mpnn_intermediates_dir, exist_ok=True)
            
            ligand_mpnn_out_dir = os.path.join(output_dir, "ligand_mpnn")
            os.makedirs(ligand_mpnn_out_dir, exist_ok=True)
            
            ligand_mpnn_pt_interm_path = os.path.join(
                ligand_mpnn_intermediates_dir, 
                os.path.basename(pdb_path_substrate).replace(".pdb", ".pt")
            )
            ligand_mpnn_prediction_path = os.path.join(ligand_mpnn_out_dir, "prediction.csv")
            
            # Run LigandMPNN
            self.slurm_ligand_mpnn(
                job_name_str=self.user_seq_id,
                outdir=ligand_mpnn_intermediates_dir,
                package_bin=ligand_mpnn_bin,
                model_type="ligand_mpnn",
                model_path="/resnick/groups/shapirolab/idev/data/semper_mutate/packages/LigandMPNN/model_params/ligandmpnn_v_32_020_25.pt",
                input_PDB_path=pdb_path_substrate,
                env_path=ligand_mpnn_env,
                no_batches=10
            )
            
            # Consolidate predictions
            self.parse_ligand_mpnn_scores(
                ligand_mpnn_intermediates_dir=ligand_mpnn_intermediates_dir,
                output_file=ligand_mpnn_prediction_path,
                positions=idx_0_met_pos
            )
            
            results['outputs']['ligand_mpnn'] = ligand_mpnn_prediction_path
        
        # Run Protein MPNN DDG predictions
        if 'protein_mpnn_ddg' in models_to_run:
            print("Running Protein MPNN DDG predictions...")
            protein_mpnn_ddg_intermediates_dir = os.path.join(intermed_dir, "protein_mpnn_ddg")
            os.makedirs(protein_mpnn_ddg_intermediates_dir, exist_ok=True)
            
            protein_mpnn_structure_file = os.path.join(protein_mpnn_ddg_intermediates_dir, os.path.basename(pdb_path_nosubstrate))
            shutil.copyfile(pdb_path_nosubstrate, protein_mpnn_structure_file)
            
            protein_mpnn_ddg_out_dir = os.path.join(output_dir, "protein_mpnn_ddg")
            os.makedirs(protein_mpnn_ddg_out_dir, exist_ok=True)
            
            intermediate_basename = "prediction_interm.csv"
            protein_mpnn_ddg_csv_interm_path = os.path.join(protein_mpnn_ddg_intermediates_dir, intermediate_basename)
            protein_mpnn_ddg_output_prediction_path = os.path.join(protein_mpnn_ddg_out_dir, "prediction.csv")
            
            # Run Protein MPNN DDG
            self.slurm_protein_mpnnddg_singularity(
                job_name_str="Rluc_protein_mpnn_ddg",
                email="idev@caltech.edu",
                run_dir=protein_mpnn_ddg_intermediates_dir,
                model_type="v_48_020",
                input_PDB_path=protein_mpnn_structure_file,
                output_basename=intermediate_basename,
                conda=protein_mpnn_env
            )
            
            # Parse results
            self.parse_protein_mpnnddg_scores(
                input_file=protein_mpnn_ddg_csv_interm_path,
                output_file=protein_mpnn_ddg_output_prediction_path,
                positions=idx_0_met_pos
            )
            
            results['outputs']['protein_mpnn_ddg'] = protein_mpnn_ddg_output_prediction_path
        
        # Run ProGen predictions
        if 'progen' in models_to_run:
            print("Running ProGen predictions...")
            progen_intermediates_dir = os.path.join(intermed_dir, "progen")
            os.makedirs(progen_intermediates_dir, exist_ok=True)
            
            progen_out_dir = os.path.join(output_dir, "progen")
            os.makedirs(progen_out_dir, exist_ok=True)
            
            progen_output_prediction_path = os.path.join(progen_out_dir, "prediction.csv")
            
            # Run ProGen
            self.slurm_progen_2_likelihood(
                job_name_str="rluc_progen2",
                env=progen_env,
                model="progen2-base",
                progen_dir=progen_dir_path,
                out_dir=progen_intermediates_dir
            )
            
            # Parse results
            self.parse_progen2_scores(
                model_outputs_dir=progen_intermediates_dir,
                output_path=progen_output_prediction_path
            )
            
            results['outputs']['progen'] = progen_output_prediction_path
        
        # Run ESMC predictions
        if 'esmc' in models_to_run:
            print("Running ESMC predictions...")
            esmc_intermediates_dir = os.path.join(intermed_dir, "esmc")
            os.makedirs(esmc_intermediates_dir, exist_ok=True)
            
            esmc_out_dir = os.path.join(output_dir, "esmc")
            os.makedirs(esmc_out_dir, exist_ok=True)
            
            esmc_output_prediction_path = os.path.join(esmc_out_dir, "prediction.csv")
            
            # Run ESMC
            esmc_job_id = self.slurm_esmc(
                job_name=self.user_seq_id,
                conda_env=emc_env,
                output_dir=esmc_intermediates_dir
            )
            
            # Process results
            esmc_df = pd.read_csv(self.dms_input_path)[["mutant"]]
            csv_path_list = [os.path.join(esmc_intermediates_dir, f) for f in os.listdir(esmc_intermediates_dir) if f.endswith(".csv")]
            
            for csv in csv_path_list:
                csv_df = pd.read_csv(csv, index_col=False).drop(columns=["position_1_idx"])
                esmc_df = esmc_df.merge(csv_df, on="mutant", how="left")
            
            esmc_df.to_csv(esmc_output_prediction_path, index=False)
            results['outputs']['esmc'] = esmc_output_prediction_path
        
        # Run ESM1B predictions
        if 'esm1b' in models_to_run:
            print("Running ESM1B predictions...")
            esm1b_intermediates_dir = os.path.join(intermed_dir, "esm1b")
            os.makedirs(esm1b_intermediates_dir, exist_ok=True)
            
            esm1b_out_dir = os.path.join(output_dir, "esm1b")
            os.makedirs(esm1b_out_dir, exist_ok=True)
            
            esm1b_output_prediction_path = os.path.join(esm1b_out_dir, "prediction.csv")
            
            # Process MSAs
            msa_intermediates_dir_list = []
            for msa_path in [uniref_1024_msa, dmsa_1024_msa]:
                msa_intermediates_dir = os.path.join(esm1b_intermediates_dir, os.path.basename(msa_path).replace(".a3m", ""))
                os.makedirs(msa_intermediates_dir, exist_ok=True)
                msa_intermediates_dir_list.append(msa_intermediates_dir)
            
            # Process results
            msa_1b_df = pd.read_csv(self.dms_input_path)[["mutant"]]
            csv_path_list = []
            for msa_intermediates_dir in msa_intermediates_dir_list:
                csv_path = [os.path.join(msa_intermediates_dir, f) for f in os.listdir(msa_intermediates_dir) if f.endswith(".csv")]
                csv_path_list.extend(csv_path)
            
            for csv in csv_path_list:
                csv_df = pd.read_csv(csv, index_col=False).drop(columns=["position_1_idx"])
                msa_1b_df = msa_1b_df.merge(csv_df, on="mutant", how="left")
            
            msa_1b_df.to_csv(esm1b_output_prediction_path, index=False)
            results['outputs']['esm1b'] = esm1b_output_prediction_path
        
        # Run Tranception predictions
        if 'tranception' in models_to_run:
            print("Running Tranception predictions...")
            tranception_intermediates_dir = os.path.join(intermed_dir, "tranception")
            os.makedirs(tranception_intermediates_dir, exist_ok=True)
            
            tranception_out_dir = os.path.join(output_dir, "tranception")
            os.makedirs(tranception_out_dir, exist_ok=True)
            
            tranception_output_prediction_path = os.path.join(tranception_out_dir, "prediction.csv")
            
            # Format MSAs for Tranception
            tranception_msa_dir_list = []
            tranception_msa_list = []
            tranception_weights_list = []
            tranception_format_job_ids = []
            
            for msa_path in [uniref_msa, dmsa_msa]:
                msa_intermediates_dir = os.path.join(tranception_intermediates_dir, os.path.basename(msa_path).replace(".a3m", ""))
                os.makedirs(msa_intermediates_dir, exist_ok=True)
                
                tranception_weights_path, tranception_msa_path, format_job_id = self.slurm_format_tranception_msa(
                    job_name_str=self.user_seq_id,
                    conda_env=tranception_env,
                    msa_input=uniref_msa,
                    output_dir=msa_intermediates_dir,
                    theta=0.2,
                    thresh_sequence_frac_gaps=0.5,
                    thresh_focus_cols_frac_gaps=0.3
                )
                
                tranception_msa_dir_list.append(msa_intermediates_dir)
                tranception_msa_list.append(tranception_msa_path)
                tranception_weights_list.append(tranception_weights_path)
                tranception_format_job_ids.append(format_job_id)
            
            # Run Tranception scoring
            tranception_scoring_job_ids = []
            for i, (msa_dir_path, trimmed_msa_path, weights_path) in enumerate(zip(tranception_msa_dir_list, tranception_msa_list, tranception_weights_list)):
                # Scoring depends on the corresponding format job
                scoring_job_id = self.slurm_tranception_scoring(
                    job_name_str=self.user_seq_id,
                    tranception_dir=tranception_bin,
                    conda_env=tranception_env,
                    model_checkpoint="/resnick/groups/shapirolab/idev/data/semper_mutate/packages/Tranception/Tranception_Large",
                    msa_path=trimmed_msa_path,
                    msa_weights_path=weights_path,
                    msa_start=1,
                    msa_end=len(self.seq),
                    out_dir=msa_dir_path,
                    dependencies=[tranception_format_job_ids[i]]
                )
                tranception_scoring_job_ids.append(scoring_job_id)
                
                # Autoregressive scoring depends on the regular scoring job
                self.slurm_tranception_autoregressive_scoring(
                    job_name_str=self.user_seq_id,
                    tranception_dir=tranception_bin,
                    conda_env=tranception_env,
                    model_checkpoint="/resnick/groups/shapirolab/idev/data/semper_mutate/packages/Tranception/Tranception_Large",
                    out_dir=msa_dir_path,
                    dependencies=[scoring_job_id]
                )
            
            # Parse results
            self.parse_tranception_outputs(tranception_msa_dir_list, tranception_output_prediction_path)
            results['outputs']['tranception'] = tranception_output_prediction_path
        
        # Run GLM2 predictions
        if 'glm2' in models_to_run:
            print("Running GLM2 predictions...")
            glm2_intermediates_dir = os.path.join(intermed_dir, "glm2")
            os.makedirs(glm2_intermediates_dir, exist_ok=True)
            
            glm2_out_dir = os.path.join(output_dir, "glm2")
            os.makedirs(glm2_out_dir, exist_ok=True)
            
            glm2_output_prediction_path = os.path.join(glm2_out_dir, "prediction.csv")
            
            # Run GLM2
            self.slurm_glm2_embeddings(
                job_name=self.user_seq_id,
                conda_env=glm2_env,
                input_path=os.path.join(input_dir, "glm2_P27652_renilla_luc.txt"),
                output_dir=glm2_intermediates_dir,
                create_input=True
            )
            
            # Copy prediction files
            import glob
            prediction_files = glob.glob(os.path.join(glm2_intermediates_dir, "prediction*"))
            if prediction_files:
                shutil.copy2(prediction_files[0], glm2_output_prediction_path)
            
            results['outputs']['glm2'] = glm2_output_prediction_path
        
        print(f"Pipeline completed. Results saved in: {exp_dir}")
        print("Output files:")
        for model, path in results['outputs'].items():
            print(f"  {model}: {path}")
        
        return results 

    def run_mutation_prediction_pipeline(self, exp_dir=None, run_models=None, run_type="slurm", 
                                       input_files=None, mutation_positions=None, amino_acid_to_mutate="M",
                                       environment_paths=None): # Get aminoacid to muate from the class instance 
        """
        Orchestrates a complete mutation prediction pipeline for any protein.
        
        Example usage with custom environment paths:
        environment_paths = {
            'rosetta_bin_path': '/path/to/rosetta/bin',
            'ligand_mpnn_env': '/path/to/ligandmpnn/env',
            'ligand_mpnn_bin': '/path/to/LigandMPNN',
            'protein_mpnn_env': '/path/to/proteinmpnn/env',
            'progen_dir_path': '/path/to/progen',
            'progen_env': '/path/to/progen/env',
            'emc_env': '/path/to/esmc/env',
            'esmfold_env': '/path/to/esmfold/env',
            'tranception_bin': '/path/to/Tranception',
            'tranception_env': '/path/to/tranception/env',
            'glm2_env': '/path/to/glm2/env'
        }
        muteme.run_mutation_prediction_pipeline(environment_paths=environment_paths)
        
        This function runs all prediction models for protein mutations,
        including Rosetta Cart ddG, LigandMPNN, Protein MPNN DDG, ProGen, ESMC,
        ESM1B, Tranception, and GLM2.
        
        Parameters
        ----------
        exp_dir : str, optional
            Base directory for the experiment. If None, uses default path.
        run_models : list, optional
            List of specific models to run. If None, runs all models.
            Options: ['rosetta', 'ligand_mpnn', 'protein_mpnn_ddg', 'progen', 'esmc', 'esm1b', 'tranception', 'glm2']
        run_type : str, default "slurm"
            Type of execution. Options: "slurm" or "local"
        input_files : dict, optional
            Dictionary containing input file paths. If None, uses default naming convention.
            Keys: 'fasta', 'mmcif_nosubstrate', 'mmcif_substrate', 'uniref_msa', 'dmsa_msa', 
                  'uniref_1024_msa', 'dmsa_1024_msa', 'glm2_input'
        mutation_positions : list, optional
            List of 0-indexed positions to mutate. If None, finds all positions of amino_acid_to_mutate.
        amino_acid_to_mutate : str, default "M"
            Amino acid to mutate. Only used if mutation_positions is None.
        environment_paths : dict, optional
            Dictionary containing paths to environments and packages. If None, uses default paths.
            Keys: 'rosetta_bin_path', 'ligand_mpnn_env', 'ligand_mpnn_bin', 'protein_mpnn_env',
                  'progen_dir_path', 'progen_env', 'emc_env', 'esmfold_env', 'tranception_bin',
                  'tranception_env', 'glm2_env'
            
        Returns
        -------
        dict
            Dictionary containing paths to all output files and intermediate directories
        """
        import os
        import shutil
        
        # Set up experiment directory structure
        if exp_dir is None:
            exp_dir = f"/resnick/groups/shapirolab/idev/data/semper_mutate/MuteMe/experiments/{self.user_seq_id}"
        
        os.makedirs(exp_dir, exist_ok=True)
        
        input_dir = os.path.join(exp_dir, "inputs")
        os.makedirs(input_dir, exist_ok=True)
        
        intermed_dir = os.path.join(exp_dir, "intermediates")
        os.makedirs(intermed_dir, exist_ok=True)
        
        output_dir = os.path.join(exp_dir, "outputs")
        os.makedirs(output_dir, exist_ok=True)
        
        # Define all available models
        all_models = ['rosetta', 'ligand_mpnn', 'protein_mpnn_ddg', 'progen', 'esmc', 'esm1b', 'tranception', 'glm2']
        
        # Determine which models to run
        if run_models is None:
            models_to_run = all_models
        else:
            models_to_run = [model for model in run_models if model in all_models]
        
        # Environment and path definitions - use provided paths or defaults
        if environment_paths is None:
            environment_paths = {}
        
        rosetta_bin_path = environment_paths.get('rosetta_bin_path', 
            "/central/groups/shapirolab/idev/data/semper_mutate/packages/rosetta.source.release-371/main/source/bin")
        ligand_mpnn_env = environment_paths.get('ligand_mpnn_env', 
            "/central/groups/shapirolab/idev/installs/miniconda3/envs/ligandmpnn_env")
        ligand_mpnn_bin = environment_paths.get('ligand_mpnn_bin', 
            "/resnick/groups/shapirolab/idev/data/semper_mutate/packages/LigandMPNN")
        protein_mpnn_env = environment_paths.get('protein_mpnn_env', 
            "/central/groups/shapirolab/idev/installs/miniconda3/envs/proteinmpnn_ddg")
        progen_dir_path = environment_paths.get('progen_dir_path', 
            "/resnick/groups/shapirolab/idev/data/semper_mutate/packages/progen/progen2")
        progen_env = environment_paths.get('progen_env', 
            "/central/groups/shapirolab/idev/installs/miniconda3/envs/progen_env")
        emc_env = environment_paths.get('emc_env', 
            "/central/groups/shapirolab/idev/installs/miniconda3/envs/esmc_env")
        esmfold_env = environment_paths.get('esmfold_env', 
            "/central/groups/shapirolab/idev/installs/miniconda3/envs/esmfold")
        tranception_bin = environment_paths.get('tranception_bin', 
            "/resnick/groups/shapirolab/idev/data/semper_mutate/packages/Tranception")
        tranception_env = environment_paths.get('tranception_env', 
            "/central/groups/shapirolab/idev/installs/miniconda3/envs/tranception_env")
        glm2_env = environment_paths.get('glm2_env', 
            "/central/groups/shapirolab/idev/installs/miniconda3/envs/glm2_env")
        # Put them in the config file
        # Input file paths - use provided files or default naming
        if input_files is None:
            input_files = {}
        
        fasta_path = input_files.get('fasta', os.path.join(input_dir, f"{self.user_seq_id}_nt.fa"))
        mmcif_path_nosubstrate = input_files.get('mmcif_nosubstrate', os.path.join(input_dir, f"{self.user_seq_id}_nosubstrate_prediction.cif"))
        mmcif_path_substrate = input_files.get('mmcif_substrate', os.path.join(input_dir, f"{self.user_seq_id}_substrate_prediction.cif"))
        rosetta_relax_protocol_path = "/resnick/groups/shapirolab/idev/data/semper_mutate/MuteMe/muteme/vars/rosetta_relax_Frenz2020.xml"
        
        # MSA paths
        uniref_msa = input_files.get('uniref_msa', os.path.join(input_dir, "colabfold_uniref.a3m"))
        dmsa_msa = input_files.get('dmsa_msa', os.path.join(input_dir, "dMSA.a3m"))
        uniref_1024_msa = input_files.get('uniref_1024_msa', os.path.join(input_dir, "colabfold_uniref_diverse_1024_lowercase_removed.a3m"))
        dmsa_1024_msa = input_files.get('dmsa_1024_msa', os.path.join(input_dir, "dMSA_diverse_1024_lowercase_removed.a3m"))
        
        # Structure preparation # Should be a done by user
        pdb_path_nosubstrate = os.path.join(intermed_dir, f"{self.user_seq_id}_nosubstrate_prediction.pdb")
        pdb_path_substrate = os.path.join(intermed_dir, f"{self.user_seq_id}_substrate_prediction.pdb")
        
        # Convert mmCIF to PDB or copy PDB files # Should be a done by user
        if os.path.exists(mmcif_path_nosubstrate):
            if mmcif_path_nosubstrate.endswith('.pdb'):
                copy_pdb_file(input_pdb_path=mmcif_path_nosubstrate, output_pdb_path=pdb_path_nosubstrate)
            else:
                convert_cif_to_pdb(input_cif_path=mmcif_path_nosubstrate, output_pdb_path=pdb_path_nosubstrate)
        if os.path.exists(mmcif_path_substrate):
            if mmcif_path_substrate.endswith('.pdb'):
                copy_pdb_file(input_pdb_path=mmcif_path_substrate, output_pdb_path=pdb_path_substrate)
            else:
                convert_cif_to_pdb(input_cif_path=mmcif_path_substrate, output_pdb_path=pdb_path_substrate)
        
        # Relax the no substrate PDB for Rosetta modeling # Should be a done by user
        relax_pdb_path_nosubstrate = os.path.join(intermed_dir, f"{self.user_seq_id}_nosubstrate_prediction_0001.pdb")
        
        # Prepare nucleotide sequence and create DMS input
        if os.path.exists(fasta_path):
            nucleotide_record = list(SeqIO.parse(fasta_path, "fasta"))[0]
            print(f"Processing sequence: {nucleotide_record.id}")
            print(f"Sequence length: {len(nucleotide_record.seq)}")
        
        # Determine mutation positions
        if mutation_positions is None:
            # Find all positions of the specified amino acid, exclude N-terminal if it's methionine
            all_positions = self.identify_aa_fragments(amino_acid_to_mutate)
            if amino_acid_to_mutate == "M" and all_positions and all_positions[0] == 0:
                # Exclude N-terminal methionine
                mutation_positions = all_positions[1:]
            else:
                mutation_positions = all_positions
        
        print(f"Positions to mutate ({amino_acid_to_mutate}): {mutation_positions}")
        
        # Make DMS input file # Should be a done by user
        dms_input_path = os.path.join(intermed_dir, "dms_input.csv")
        self.make_dms_input(mutation_positions, save_path=dms_input_path)
        
        # Initialize results dictionary
        results = {
            'experiment_dir': exp_dir,
            'input_dir': input_dir,
            'intermediate_dir': intermed_dir,
            'output_dir': output_dir,
            'dms_input_path': dms_input_path,
            'mutations': mutation_positions,
            'amino_acid_mutated': amino_acid_to_mutate,
            'outputs': {}
        }
        # Split it up into run jobs and parse jobs - run sections: curate the inputs, make the directories | parse sections:
        # the compiling thing - based on the dependencies | transception has two
        # Run Rosetta Cart ddG predictions
        if 'rosetta' in models_to_run:
            print("Running Rosetta Cart ddG predictions...")
            rosetta_compiled_dir = os.path.join(output_dir, "rosetta")
            os.makedirs(rosetta_compiled_dir, exist_ok=True)
            
            rosetta_intermediates_dir = os.path.join(intermed_dir, "rosetta")
            os.makedirs(rosetta_intermediates_dir, exist_ok=True)
            
            mut_file_dir = os.path.join(rosetta_intermediates_dir, "mut_files")
            os.makedirs(mut_file_dir, exist_ok=True)
            
            rosetta_raw_dir = os.path.join(rosetta_intermediates_dir, "raw_predictions")
            os.makedirs(rosetta_raw_dir, exist_ok=True)
            
            # Create single mutant files
            mut_file_idx_list, mut_file_paths_list = self.write_ddg_monomer_mut_files(output_dir=mut_file_dir, z=1)
            
            # Submit Rosetta jobs
            rosetta_job_ids = []
            for i, mut_file_i in zip(mut_file_idx_list, mut_file_paths_list):
                job_id = self.slurm_franz_cartddg(
                    job_name_str=f"{self.user_seq_id}_DSM_cart_ddg",
                    batch=i,
                    cart_out_dir=rosetta_raw_dir,
                    rosetta_bin=rosetta_bin_path,
                    input_PDB_path=relax_pdb_path_nosubstrate,
                    iterations=5,
                    mutation_file=mut_file_i,
                    frag_nbrs=2
                )
                rosetta_job_ids.append(job_id)
            
            # Compile predictions (depends on all Rosetta jobs)
            self.slurm_post_process_calc_ddg(
                job_name_str="cartddg_compile",
                ddg_files_dir=rosetta_raw_dir,
                output_path=os.path.join(rosetta_compiled_dir, "prediction.csv"),
                dependencies=rosetta_job_ids
            )
            
            results['outputs']['rosetta'] = os.path.join(rosetta_compiled_dir, "prediction.csv")
        
        # Run LigandMPNN predictions
        if 'ligand_mpnn' in models_to_run:
            print("Running LigandMPNN predictions...")
            ligand_mpnn_intermediates_dir = os.path.join(intermed_dir, "ligand_mpnn")
            os.makedirs(ligand_mpnn_intermediates_dir, exist_ok=True)
            
            ligand_mpnn_out_dir = os.path.join(output_dir, "ligand_mpnn")
            os.makedirs(ligand_mpnn_out_dir, exist_ok=True)
            
            ligand_mpnn_pt_interm_path = os.path.join(
                ligand_mpnn_intermediates_dir, 
                os.path.basename(pdb_path_substrate).replace(".pdb", ".pt")
            )
            ligand_mpnn_prediction_path = os.path.join(ligand_mpnn_out_dir, "prediction.csv")
            
            # Run LigandMPNN
            ligand_mpnn_job_id = self.slurm_ligand_mpnn(
                job_name_str=self.user_seq_id,
                outdir=ligand_mpnn_intermediates_dir,
                package_bin=ligand_mpnn_bin,
                model_type="ligand_mpnn",
                model_path="/resnick/groups/shapirolab/idev/data/semper_mutate/packages/LigandMPNN/model_params/ligandmpnn_v_32_020_25.pt",
                input_PDB_path=pdb_path_substrate,
                env_path=ligand_mpnn_env,
                no_batches=10,
                dependencies=None
            )
            
            # Consolidate predictions (runs locally after job completes)
            if run_type == "local":
                self.parse_ligand_mpnn_scores(
                    ligand_mpnn_intermediates_dir=ligand_mpnn_intermediates_dir,
                    output_file=ligand_mpnn_prediction_path,
                    positions=mutation_positions
                )
                results['outputs']['ligand_mpnn'] = ligand_mpnn_prediction_path
            else:
                # For slurm mode, submit parsing job with dependency
                ligand_mpnn_parse_job_id = self.slurm_parse_ligand_mpnn(
                    job_name_str=f"{self.user_seq_id}_ligand_mpnn_parse",
                    ligand_mpnn_intermediates_dir=ligand_mpnn_intermediates_dir,
                    output_file=ligand_mpnn_prediction_path,
                    positions=mutation_positions,
                    dependencies=[ligand_mpnn_job_id]
                )
                results['outputs']['ligand_mpnn'] = f"Parse job submitted: {ligand_mpnn_parse_job_id}"
        
        # Run Protein MPNN DDG predictions
        if 'protein_mpnn_ddg' in models_to_run:
            print("Running Protein MPNN DDG predictions...")
            protein_mpnn_ddg_intermediates_dir = os.path.join(intermed_dir, "protein_mpnn_ddg")
            os.makedirs(protein_mpnn_ddg_intermediates_dir, exist_ok=True)
            
            protein_mpnn_structure_file = os.path.join(protein_mpnn_ddg_intermediates_dir, os.path.basename(pdb_path_nosubstrate))
            shutil.copyfile(pdb_path_nosubstrate, protein_mpnn_structure_file)
            
            protein_mpnn_ddg_out_dir = os.path.join(output_dir, "protein_mpnn_ddg")
            os.makedirs(protein_mpnn_ddg_out_dir, exist_ok=True)
            
            intermediate_basename = "prediction_interm.csv"
            protein_mpnn_ddg_csv_interm_path = os.path.join(protein_mpnn_ddg_intermediates_dir, intermediate_basename)
            protein_mpnn_ddg_output_prediction_path = os.path.join(protein_mpnn_ddg_out_dir, "prediction.csv")
            
            # Run Protein MPNN DDG
            protein_mpnn_job_id = self.slurm_protein_mpnnddg_singularity(
                job_name_str=f"{self.user_seq_id}_protein_mpnn_ddg",
                email="idev@caltech.edu",
                run_dir=protein_mpnn_ddg_intermediates_dir,
                model_type="v_48_020",
                input_PDB_path=protein_mpnn_structure_file,
                output_basename=intermediate_basename,
                conda=protein_mpnn_env
            )
            
            # Parse results (runs locally after job completes)
            if run_type == "local":
                self.parse_protein_mpnnddg_scores(
                    input_file=protein_mpnn_ddg_csv_interm_path,
                    output_file=protein_mpnn_ddg_output_prediction_path,
                    positions=mutation_positions
                )
                results['outputs']['protein_mpnn_ddg'] = protein_mpnn_ddg_output_prediction_path
            else:
                # For slurm mode, submit parsing job with dependency
                protein_mpnn_parse_job_id = self.slurm_parse_protein_mpnnddg(
                    job_name_str=f"{self.user_seq_id}_protein_mpnn_ddg_parse",
                    input_file=protein_mpnn_ddg_csv_interm_path,
                    output_file=protein_mpnn_ddg_output_prediction_path,
                    positions=mutation_positions,
                    dependencies=[protein_mpnn_job_id]
                )
                results['outputs']['protein_mpnn_ddg'] = f"Parse job submitted: {protein_mpnn_parse_job_id}"
        
        # Run ProGen predictions
        if 'progen' in models_to_run:
            print("Running ProGen predictions...")
            progen_intermediates_dir = os.path.join(intermed_dir, "progen")
            os.makedirs(progen_intermediates_dir, exist_ok=True)
            
            progen_out_dir = os.path.join(output_dir, "progen")
            os.makedirs(progen_out_dir, exist_ok=True)
            
            progen_output_prediction_path = os.path.join(progen_out_dir, "prediction.csv")
            
            # Run ProGen
            progen_job_ids = self.slurm_progen_2_likelihood(
                job_name_str=f"{self.user_seq_id}_progen2",
                env=progen_env,
                model="progen2-base",
                progen_dir=progen_dir_path,
                out_dir=progen_intermediates_dir
            )
            
            # Parse results (runs locally after all ProGen jobs complete)
            if run_type == "local":
                self.parse_progen2_scores(
                    model_outputs_dir=progen_intermediates_dir,
                    output_path=progen_output_prediction_path
                )
                results['outputs']['progen'] = progen_output_prediction_path
            else:
                # For slurm mode, submit parsing job with dependency
                progen_parse_job_id = self.slurm_parse_progen2(
                    job_name_str=f"{self.user_seq_id}_progen_parse",
                    model_outputs_dir=progen_intermediates_dir,
                    output_path=progen_output_prediction_path,
                    dependencies=progen_job_ids
                )
                results['outputs']['progen'] = f"Parse job submitted: {progen_parse_job_id}"
        
        # Run ESMC predictions
        if 'esmc' in models_to_run:
            print("Running ESMC predictions...")
            esmc_intermediates_dir = os.path.join(intermed_dir, "esmc")
            os.makedirs(esmc_intermediates_dir, exist_ok=True)
            
            esmc_out_dir = os.path.join(output_dir, "esmc")
            os.makedirs(esmc_out_dir, exist_ok=True)
            
            esmc_output_prediction_path = os.path.join(esmc_out_dir, "prediction.csv")
            
            # Run ESMC
            esmc_job_id = self.slurm_esmc(
                job_name=self.user_seq_id,
                conda_env=emc_env,
                output_dir=esmc_intermediates_dir
            )
            
            # Process results
            if run_type == "local":
                esmc_df = pd.read_csv(self.dms_input_path)[["mutant"]]
                csv_path_list = [os.path.join(esmc_intermediates_dir, f) for f in os.listdir(esmc_intermediates_dir) if f.endswith(".csv")]
                
                for csv in csv_path_list:
                    csv_df = pd.read_csv(csv, index_col=False).drop(columns=["position_1_idx"])
                    esmc_df = esmc_df.merge(csv_df, on="mutant", how="left")
                
                esmc_df.to_csv(esmc_output_prediction_path, index=False)
                results['outputs']['esmc'] = esmc_output_prediction_path
            else:
                # For slurm mode, submit processing job with dependency
                esmc_process_job_id = self.slurm_process_esmc(
                    job_name_str=f"{self.user_seq_id}_esmc_process",
                    esmc_intermediates_dir=esmc_intermediates_dir,
                    esmc_output_prediction_path=esmc_output_prediction_path,
                    dependencies=[esmc_job_id]
                )
                results['outputs']['esmc'] = f"Process job submitted: {esmc_process_job_id}"
        
        # Run ESM1B predictions
        if 'esm1b' in models_to_run:
            print("Running ESM1B predictions...")
            esm1b_intermediates_dir = os.path.join(intermed_dir, "esm1b")
            os.makedirs(esm1b_intermediates_dir, exist_ok=True)
            
            esm1b_out_dir = os.path.join(output_dir, "esm1b")
            os.makedirs(esm1b_out_dir, exist_ok=True)
            
            esm1b_output_prediction_path = os.path.join(esm1b_out_dir, "prediction.csv")
            
            # Process MSAs
            msa_intermediates_dir_list = []
            esm1b_job_ids = []
            for msa_path in [uniref_1024_msa, dmsa_1024_msa]:
                msa_intermediates_dir = os.path.join(esm1b_intermediates_dir, os.path.basename(msa_path).replace(".a3m", ""))
                os.makedirs(msa_intermediates_dir, exist_ok=True)
                msa_intermediates_dir_list.append(msa_intermediates_dir)
                
                # Submit ESM1B job for this MSA
                esm1b_job_id = self.slurm_esm_msa_1b_scoring(
                    job_name_str=f"{self.user_seq_id}_{os.path.basename(msa_path).replace('.a3m', '')}",
                    conda_env=esmfold_env,
                    msa_path=msa_path,
                    out_dir=msa_intermediates_dir
                )
                esm1b_job_ids.append(esm1b_job_id)
            
            # Process results
            if run_type == "local":
                msa_1b_df = pd.read_csv(self.dms_input_path)[["mutant"]]
                csv_path_list = []
                for msa_intermediates_dir in msa_intermediates_dir_list:
                    csv_path = [os.path.join(msa_intermediates_dir, f) for f in os.listdir(msa_intermediates_dir) if f.endswith(".csv")]
                    csv_path_list.extend(csv_path)
                
                for csv in csv_path_list:
                    csv_df = pd.read_csv(csv, index_col=False).drop(columns=["position_1_idx"])
                    msa_1b_df = msa_1b_df.merge(csv_df, on="mutant", how="left")
                
                msa_1b_df.to_csv(esm1b_output_prediction_path, index=False)
                results['outputs']['esm1b'] = esm1b_output_prediction_path
            else:
                # For slurm mode, submit processing job with dependency
                esm1b_process_job_id = self.slurm_process_esm1b(
                    job_name_str=f"{self.user_seq_id}_esm1b_process",
                    msa_intermediates_dir_list=msa_intermediates_dir_list,
                    esm1b_output_prediction_path=esm1b_output_prediction_path,
                    dependencies=esm1b_job_ids
                )
                results['outputs']['esm1b'] = f"Process job submitted: {esm1b_process_job_id}"
        
        # Run Tranception predictions
        if 'tranception' in models_to_run:
            print("Running Tranception predictions...")
            tranception_intermediates_dir = os.path.join(intermed_dir, "tranception")
            os.makedirs(tranception_intermediates_dir, exist_ok=True)
            
            tranception_out_dir = os.path.join(output_dir, "tranception")
            os.makedirs(tranception_out_dir, exist_ok=True)
            
            tranception_output_prediction_path = os.path.join(tranception_out_dir, "prediction.csv")
            
            # Format MSAs for Tranception
            tranception_msa_dir_list = []
            tranception_msa_list = []
            tranception_weights_list = []
            tranception_format_job_ids = []
            
            for msa_path in [uniref_msa, dmsa_msa]:
                msa_intermediates_dir = os.path.join(tranception_intermediates_dir, os.path.basename(msa_path).replace(".a3m", ""))
                os.makedirs(msa_intermediates_dir, exist_ok=True)
                
                tranception_weights_path, tranception_msa_path, format_job_id = self.slurm_format_tranception_msa(
                    job_name_str=self.user_seq_id,
                    conda_env=tranception_env,
                    msa_input=uniref_msa,
                    output_dir=msa_intermediates_dir,
                    theta=0.2,
                    thresh_sequence_frac_gaps=0.5,
                    thresh_focus_cols_frac_gaps=0.3
                )
                
                tranception_msa_dir_list.append(msa_intermediates_dir)
                tranception_msa_list.append(tranception_msa_path)
                tranception_weights_list.append(tranception_weights_path)
                tranception_format_job_ids.append(format_job_id)
            # make tranception scoring dependent on the previous function - only tranception_scoring is dependent
            # Run Tranception scoring
            tranception_scoring_job_ids = []
            for i, (msa_dir_path, trimmed_msa_path, weights_path) in enumerate(zip(tranception_msa_dir_list, tranception_msa_list, tranception_weights_list)):
                # Scoring depends on the corresponding format job
                scoring_job_id = self.slurm_tranception_scoring(
                    job_name_str=self.user_seq_id,
                    tranception_dir=tranception_bin,
                    conda_env=tranception_env,
                    model_checkpoint="/resnick/groups/shapirolab/idev/data/semper_mutate/packages/Tranception/Tranception_Large",
                    msa_path=trimmed_msa_path,
                    msa_weights_path=weights_path,
                    msa_start=1,
                    msa_end=len(self.seq),
                    out_dir=msa_dir_path,
                    dependencies=[tranception_format_job_ids[i]]
                )
                tranception_scoring_job_ids.append(scoring_job_id)
                
                # Autoregressive scoring depends on the regular scoring job
                self.slurm_tranception_autoregressive_scoring(
                    job_name_str=self.user_seq_id,
                    tranception_dir=tranception_bin,
                    conda_env=tranception_env,
                    model_checkpoint="/resnick/groups/shapirolab/idev/data/semper_mutate/packages/Tranception/Tranception_Large",
                    out_dir=msa_dir_path,
                    # dependencies=[scoring_job_id]
                )
            
            # Parse results
            self.parse_tranception_outputs(tranception_msa_dir_list, tranception_output_prediction_path)
            results['outputs']['tranception'] = tranception_output_prediction_path
        
        # Run GLM2 predictions
        if 'glm2' in models_to_run:
            print("Running GLM2 predictions...")
            glm2_intermediates_dir = os.path.join(intermed_dir, "glm2")
            os.makedirs(glm2_intermediates_dir, exist_ok=True)
            
            glm2_out_dir = os.path.join(output_dir, "glm2")
            os.makedirs(glm2_out_dir, exist_ok=True)
            
            glm2_output_prediction_path = os.path.join(glm2_out_dir, "prediction.csv")
            
            # GLM2 input file path
            glm2_input_file = input_files.get('glm2_input', os.path.join(input_dir, f"glm2_{self.user_seq_id}.txt"))
            
            # Run GLM2
            glm2_job_id = self.slurm_glm2_embeddings(
                job_name=self.user_seq_id,
                conda_env=glm2_env,
                input_path=glm2_input_file,
                output_dir=glm2_intermediates_dir,
                create_input=True
            )
            
            # Copy prediction files
            if run_type == "local":
                import glob
                prediction_files = glob.glob(os.path.join(glm2_intermediates_dir, "prediction*"))
                if prediction_files:
                    shutil.copy2(prediction_files[0], glm2_output_prediction_path)
                results['outputs']['glm2'] = glm2_output_prediction_path
            else:
                # For slurm mode, submit processing job with dependency
                glm2_process_job_id = self.slurm_process_glm2(
                    job_name_str=f"{self.user_seq_id}_glm2_process",
                    glm2_intermediates_dir=glm2_intermediates_dir,
                    glm2_output_prediction_path=glm2_output_prediction_path,
                    dependencies=[glm2_job_id]
                )
                results['outputs']['glm2'] = f"Process job submitted: {glm2_process_job_id}"
        
        print(f"Pipeline completed. Results saved in: {exp_dir}")
        print("Output files:")
        for model, path in results['outputs'].items():
            print(f"  {model}: {path}")
        
        return results

        # for models that submit many jobs, implement a sleep timer/checker -> for Rosetta it'd submit 10 at a time and sleep in between
        # Rosetta and Progen -> both launch a bunch of jobs 


        # config and util file - example of DeepMSA | command headers
        # protein gen OCtober 1st - streamline



                        