"""Standalone helper functions used by MuteMe: sbatch script writing,
structure-format conversion, MSA log-probability tables, and mutation-string
diffing."""

import os
import subprocess
import textwrap
from collections import Counter

import gemmi
import numpy as np
import pandas as pd
import torch
from Bio import AlignIO

AMINO_ACIDS = ['A', 'R', 'N', 'D', 'C', 'E', 'Q', 'G', 'H', 'I', 'L', 'K', 'M', 'F', 'P', 'S', 'T', 'W', 'Y', 'V']

BASE_DIR = os.path.dirname(__file__)
ROSETTA_RELAX_XML_PATH = os.path.join(BASE_DIR, 'vars', 'rosetta_relax_Frenz2020.xml')

def write_script(script_path, script_content):
    """Write a script to disk and mark it executable.

    Parameters
    ----------
    script_path : str
        Destination path for the script file.
    script_content : str
        Script contents. Leading/trailing whitespace is stripped and a
        single trailing newline is written.

    Returns
    -------
    None
    """
    with open(script_path, "w", newline="\n") as script_file:
        script_file.write(script_content.strip() + "\n")
    os.chmod(script_path, 0o755)  # Make it executable

def log_softmax_group(x):
    """Compute the log-softmax of a group of scores.

    Parameters
    ----------
    x : pandas.Series
        Numeric scores for one group (e.g. all mutants at one position).

    Returns
    -------
    numpy.ndarray
        Log-softmax-normalized scores, same length as `x`.
    """
    tensor = torch.tensor(x.values, dtype=torch.float32)
    return torch.nn.functional.log_softmax(tensor, dim=0).numpy()


# Structure Preparation
def convert_cif_to_pdb(input_cif_path, output_pdb_path):
    """Convert an mmCIF structure file to PDB format using Gemmi.

    Parameters
    ----------
    input_cif_path : str
        Path to the input mmCIF file.
    output_pdb_path : str
        Path to write the output PDB file.

    Returns
    -------
    None

    Notes
    -----
    Conversion errors are caught and printed rather than raised.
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

def slurm_franz_relax(job_name_str, relax_out_dir, rosetta_bin, input_PDB_path, relax_xml_path=ROSETTA_RELAX_XML_PATH, num_cyc=200, rosetta_cml="rosetta_cml"):
    """Submit a Rosetta FastRelax job for one structure via Slurm.

    Writes an sbatch script to `relax_out_dir` and submits it.

    Parameters
    ----------
    job_name_str : str
        Identifier used to name the job and its output files.
    relax_out_dir : str
        Directory for the generated sbatch script and Slurm logs.
    rosetta_bin : str
        Path to the directory containing the Rosetta binaries.
    input_PDB_path : str
        Path to the input structure to relax.
    relax_xml_path : str, optional
        Path to the Rosetta relax XML protocol. Defaults to
        `ROSETTA_RELAX_XML_PATH` (the Frenz 2020 protocol shipped with
        this package).
    num_cyc : int, optional
        Number of FastRelax cycles. Default is 200.
    rosetta_cml : str, optional
        Name of the Conda environment or module to load for Rosetta.
        Defaults to "rosetta_cml".

    Returns
    -------
    str
        Path to the generated sbatch script.
    """

    job_name=f"franz_relax_{job_name_str}"

    slurm_script = textwrap.dedent(f"""\
        #!/bin/bash
        #SBATCH --job-name={job_name}
        #SBATCH --time=2-00:00:00
        #SBATCH --nodes=1
        #SBATCH --ntasks=1
        #SBATCH --cpus-per-task=16
        #SBATCH --mem=64G

        #SBATCH --output={relax_out_dir}/{job_name}_%j.out
        #SBATCH --error={relax_out_dir}/{job_name}_%j.err

        source activate {rosetta_cml}  # Load any required modules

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
    """Build a per-position log-probability table from an MSA.

    Parameters
    ----------
    alignment_path : str
        Path to the multiple sequence alignment file, in a format
        readable by Biopython's `Bio.AlignIO` (FASTA).
    character_set : list of str, optional
        Characters (e.g. amino acids) to tabulate at each position.
        Defaults to `AMINO_ACIDS` (the 20 standard amino acids).

    Returns
    -------
    pandas.DataFrame
        Log-probability table with `character_set` as the index and one
        column per alignment position.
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

def get_mutation_string(wt_seq, mut_seq):
    """Find the differences between two equal-length sequences and represent them as a mutation string.

    Parameters
    ----------
    wt_seq : str
        Wild-type reference sequence.
    mut_seq : str
        Mutant sequence to compare against `wt_seq`.

    Returns
    -------
    str
        Comma-separated mutation string, e.g. "A3G,M14L", or "WT" if
        the sequences are identical.

    Raises
    ------
    ValueError
        If `wt_seq` and `mut_seq` are not the same length.
    """

    if len(wt_seq) != len(mut_seq):
        raise ValueError("Sequences must be the same length for substitution-based mutations.")
    
    mutations = []
    for i, (wt_aa, mut_aa) in enumerate(zip(wt_seq, mut_seq)):
        if wt_aa != mut_aa:
            mutations.append(f"{wt_aa}{i+1}{mut_aa}")  # +1 for 1-based indexing

    return ",".join(mutations) if mutations else "WT"