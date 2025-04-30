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

import gemmi
import textwrap

BASE_DIR = os.path.dirname(__file__)


# Load codon dictionary
CODON_DICT_PATH = os.path.join(BASE_DIR, 'vars', 'codon_dict.pkl')
with open(CODON_DICT_PATH, 'rb') as file:
    CODON_DICT = pickle.load(file)

# CHECK THE CODON DICT IS IN ORDER OF INCREASING USAGE TO DECREASING FOR CODONS IN EACH AMINO ACID CATEGORY.
AMINO_ACIDS = ['A', 'R', 'N', 'D', 'C', 'E', 'Q', 'G', 'H', 'I', 'L', 'K', 'M', 'F', 'P', 'S', 'T', 'W', 'Y', 'V']

# Load codon list
CODON_LIST_PATH =  os.path.join(BASE_DIR, 'vars', 'codon_list.pkl')
with open(CODON_LIST_PATH, 'rb') as file:
    CODON_LIST = pickle.load(file)

ROSETTA_RELAX_XML_PATH = os.path.join(BASE_DIR, 'vars', 'rosetta_relax_Frenz2020.xml')

PARSE_CARTDDG_PATH = os.path.join(BASE_DIR, 'parse_cart_ddg.py')

# Helper Functions
def write_script(script_path, script_content):
    with open(script_path, "w", newline="\n") as script_file:
        script_file.write(script_content.strip() + "\n")
    os.chmod(script_path, 0o755)  # Make it executable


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


    source activate rosetta_cml  # Load any required modules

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


class MuteMe():
    """Class object 
    
    """

    def __init__(self, user_seq_id, user_seq):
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
            self.user_seq_id = user_seq_id
            self.seq_nt = user_seq.upper()
            self.seq = Seq(user_seq).translate().upper().replace("*", "")
            self.met_pos = self.identify_met_fragments()

    def identify_met_fragments(self):
        """Function identifies methionine positions in an amino acid sequence and also yields the sequences
        between methionine positions. 
        
        Parameters
        ----------
        seq : str
            Amino acid sequence of your protein of interest. Uppcase required

        Returns
        -------
        list
            List of 0-indexed positions of methiones. N-terminal methionine position is included in list.

        list
            List of strings of fragments between methionine positions.
        """

        # Find positions of Methionine ('M')
        met_pos = [i for i, aa in enumerate(self.seq) if aa == 'M']

        return met_pos

    def identify_aa_fragments(self, aa_char):
        # change name to identify_aa_positions
        """
        Identifies positions of a specified amino acid in a sequence and yields the sequences between occurrences.

        Parameters
        ----------
        aa_char : str
            Single-letter representation of the amino acid to find.

        Returns
        -------
        list
            List of 0-indexed positions of the specified amino acid.

        list
            List of fragments between the occurrences of the specified amino acid.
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
        
        # save only if string provided
        if save_path:
            dms_df.to_csv(save_path)
            
        self.dms_input = dms_df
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

    def slurm_franz_cartddg(self, job_name_str, batch, cart_out_dir, rosetta_bin, input_PDB_path, iterations, mutation_file, frag_nbrs):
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
        
        
        Returns
        -------
        str
            Path to the submitted SLURM script."""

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


        source activate rosetta_cml  # Load any required modules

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
        subprocess.run(["sbatch", slurm_script_path])

        return slurm_script_path
    
    def slurm_post_process_calc_ddg(self, job_name_str, ddg_files_dir, output_file_path):
        """Submits a SLURM job to process ddg files and calculate ddG values.
        Parameters
        ----------
        job_name_str : str
            String to be included in the job name for identification.
        ddg_files_dir : str
            Directory containing the ddg files to be processed.
        output_file_path : str
            Path to the output file where the processed ddG values will be saved.
            
        Returns
        -------
        str
            Path to the submitted SLURM script."""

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


        source activate rosetta_cml  # Load any required modules

        for score_file in {ddg_files_dir}/*.ddg; do
            # Get the base name of the file (without directory and extension)
            base_name=$(basename "${{score_file}}" .ddg)

            # Run the Python script
            echo "Processing $score_file..."

            python {PARSE_CARTDDG_PATH} "${{score_file}}" {output_file_path} {self.seq}
        done
        """)
        
        # Write the script to a file
        slurm_script_path = os.path.join(ddg_files_dir, f"{job_name}.sh")
        with open(slurm_script_path, "w") as script_file:
            script_file.write(slurm_script)

        # Submit the SLURM job
        subprocess.run(["sbatch", slurm_script_path])

        return slurm_script_path

    def esm2_score(self, job_name, model, email, sequence, dms_input_path, predict_script, output_dir, output_filename, conda_base, conda):
        os.makedirs(output_dir, exist_ok=True)
        stdout_log = os.path.join(output_dir, f"{job_name}.out")
        stderr_log = os.path.join(output_dir, f"{job_name}.err")
        error_log = os.path.join(output_dir, f"{job_name}_script_error.log")
        output_path = os.path.join(output_dir, output_filename)
        # Properly formatted SLURM script
        slurm_script = textwrap.dedent(f"""
        #!/bin/bash
        #SBATCH --time=2-00:00:00
        #SBATCH --cpus-per-task=26
        #SBATCH --nodes=1
        #SBATCH --mem=100G
        #SBATCH -J {job_name}
        #SBATCH --mail-user={email}
        #SBATCH --mail-type=BEGIN
        #SBATCH --mail-type=END
        #SBATCH --mail-type=FAIL

        # /SBATCH -p general # partition (queue)
        # /SBATCH -o {stdout_log} # STDOUT
        # /SBATCH -e {stderr_log} # STDERR

        set -x

        source {conda_base}
        conda activate {conda}

        MODEL={model}
        SEQ={sequence}
        DMS_IN={dms_input_path}
        MUT_COL="mutant"
        DMS_OUT={output_path}
        OFFSET=1
        STRATEGY="masked-marginals"

        export CUDA_VISIBLE_DEVICES=""
        python {predict_script} \
            --model-location $MODEL \
            --sequence $SEQ \
            --dms-input $DMS_IN \
            --mutation-col $MUT_COL \
            --dms-output $DMS_OUT \
            --offset-idx $OFFSET \
            --scoring-strategy $STRATEGY \
            --nogpu
            """)

        slurm_script_path = os.path.join(output_dir, f"{job_name}.sh")

        # Ensure script is written with correct newlines
        with open(slurm_script_path, "w", newline="\n") as script_file:
            script_file.write(slurm_script.strip() + "\n")  # Strip any leading/trailing spaces & ensure a final newline

        # Make the script executable (optional, but prevents permission issues)
        os.chmod(slurm_script_path, 0o755)

        # Submit the SLURM job
        subprocess.run(["sbatch", slurm_script_path])

        return slurm_script_path
    
    def slurm_protein_mpnnddg_singularity(job_name_str, email, input_dir, model_type, input_PDB_path, output_file, conda):
        """Takes in a batch of"""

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

        #SBATCH --output={input_dir}/{job_name}_%j.out
        #SBATCH --error={input_dir}/{job_name}_%j.err
        #SBATCH --mail-user={email}


        source activate {conda} 

        if [ ! -f {input_dir}proteinmpnn_ddg_1.0.0_base.sif ]; then
            singularity pull {input_dir}proteinmpnn_ddg_1.0.0_base.sif docker://ghcr.io/peptoneltd/proteinmpnn_ddg:1.0.0_base
        fi

        export MPLBACKEND=Agg  # Set Matplotlib to use a non-interactive backend

        # singularity exec --nv {input_dir}proteinmpnn_ddg_1.0.0_base.sif \
        # /opt/conda/bin/python3 -c "import jax; print(jax.devices())"


        # Run the command
        singularity exec --nv --bind {input_dir}:/workspace/input {input_dir}proteinmpnn_ddg_1.0.0_base.sif /opt/conda/bin/python3 /app/proteinmpnn_ddg/predict.py \\
            --pdb_path /workspace/input/{os.path.basename(input_PDB_path)} \\
            --chains A \\
            --outpath /workspace/input/{output_file} \\
            --seed 42 \\
            --model_name {model_type}

        """)
        # Write the script to a file
        slurm_script_path = os.path.join(input_dir, f"{job_name}.sh")
        with open(slurm_script_path, "w") as script_file:
            script_file.write(slurm_script)

        # Submit the SLURM job
        subprocess.run(["sbatch", slurm_script_path])

        return slurm_script_path
    
    
    
    def run_slurm_protein_mpnnddg(input_dirs, relaxed_PDB_path_list, job_name_str, email, input_dir, model_type, output_file, conda):
        for input_dir, input_pdb in zip(input_dirs, relaxed_PDB_path_list):
            slurm_protein_mpnnddg_singularity(job_name_str=job_name_str,
                                        email=email,
                                        input_dir = input_dir, 
                                        model_type = model_type, 
                                        input_PDB_path = input_pdb,
                                        output_file = output_file,
                                        conda=conda)