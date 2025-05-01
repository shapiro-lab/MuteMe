"""Main module."""

import os
import subprocess
import pickle
import itertools
from Bio.Seq import Seq
import pandas as pd



# Load codon dictionary
CODON_DICT_PATH = os.path.join("/central/groups/shapirolab/idev/data/semper_mutate/packages/", 'codon_dict.pkl')

with open(CODON_DICT_PATH, 'rb') as file:
    CODON_DICT = pickle.load(file)

# CHECK THE CODON DICT IS IN ORDER OF INCREASING USAGE TO DECREASING FOR CODONS IN EACH AMINO ACID CATEGORY.
AMINO_ACIDS = ['A', 'R', 'N', 'D', 'C', 'E', 'Q', 'G', 'H', 'I', 'L', 'K', 'M', 'F', 'P', 'S', 'T', 'W', 'Y', 'V']
# Load codon list
CODON_LIST_PATH = os.path.join("/central/groups/shapirolab/idev/data/semper_mutate/packages/", 'codon_list.pkl')
if not os.path.exists(CODON_LIST_PATH):
    raise FileNotFoundError(f"Codon list (.pkl) file not found: {CODON_LIST_PATH}")

with open(CODON_LIST_PATH, 'rb') as file:
    CODON_LIST = pickle.load(file)

if CODON_LIST == {}:
    raise ValueError("codon_list is empty")


NEB_EMAIL = "jkwon@caltch.edu"  # Replace with your email


class MuteMe():
    """Class object 
    
    """

    def __init__(self, user_seq):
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
            self.seq_nt = user_seq.upper()
            self.seq = Seq(user_seq).translate().upper()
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



    def mut_aa_combos(self, mut_pos):
        """Function generates all amino acid variants for an input sequence
        
        Parameters
        ----------
        met_pos : list
            List of methionine positions to be mutated

        Returns
        -------
        itertools.product
            itertools.product with all combinations of amino acid mutations of methionine positions.

        """
        number_met = len(mut_pos) - 1 # exclude the N-terminal amino acid
        combos_product = itertools.product(AMINO_ACIDS, repeat=number_met)
        return combos_product


    def mutate_aa_sequence(self, mut_pos):
        """Function generates all amino acid variants for an input sequence and returns a list of sequences
        
        Parameters
        ----------
        seq : str
            Amino acid sequence of your protein of interest.
        
        combo_product : itertools.product
            List of lists with all combinations of amino acid mutations of methionine positions."""
        
        if mut_pos[0] != 0:
            mut_pos = [0] + mut_pos

        string_splits = [-1] + mut_pos[1:] + [len(self.seq) ]

        fragments = [self.seq[string_splits[i]+1:string_splits[i + 1]] for i in range(len(string_splits) -1)]
        
        # Generate all combinations of
        combo_product = self.mut_aa_combos(mut_pos)
        variant_list = []
        for aa_combo in combo_product:
            print(aa_combo)
            aa_combo = list(aa_combo) + ['']
            mut_seq= "".join([val for pair in zip(fragments, aa_combo) for val in pair])
            variant_list.append(mut_seq)

        return variant_list

    def dms_input(self, mut_pos, save_path=False):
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
        seq_codons_list = []
        freq_list = []
        mut_type = []
        mut_nt_seq_list = []
        
        for pos in mut_pos:
            for aa in AMINO_ACIDS:
                
                mut_str = str(self.seq[pos]) + str(pos+1) + str(aa)
                mutations_list.append(mut_str)
                index_list.append(pos+1)


                pos_rec_start = max(pos*3 -9, 0) # need test case for this, WHAT IF METHIONINE IS SECOND AMINO ACID OR THIRD
                pos_rec_end = min(pos*3 + 12, len(self.seq_nt)) # need test case for this, WHAT IF METHIONINE IS LAST AMINO ACID

                mut_str_21 = self.seq_nt[pos_rec_start:pos_rec_end]

                old_combo = [self.seq_nt[pos*3-3:pos*3], self.seq_nt[pos*3:pos*3+3], self.seq_nt[pos*3+3:pos*3+6]]
                
                aa_up= self.seq[pos-1]
                aa_dn = self.seq[pos+1]
                
                # criteria for our recoding
                # 1. Does not add ATGs
                # 2. Requires the lowest number of changes
                # 3. Has a high frequency
                # 4. does not add a BsaI site or BsmBI site

                combinations = list(itertools.product(list(CODON_DICT[aa_up].items()), list(CODON_DICT[aa].items()), list(CODON_DICT[aa_dn].items())))
                
                # THIS FORMATTING WORKS FOR US BUT MAY NOT WORK FOR RLUC BUT MAY NOT WORK FOR EDGE CASES
                # self.seq_nt[pos_rec_start:pos*3-3], self.seq_nt[pos*3-3:pos*3], self.seq_nt[pos*3:pos*3+3], self.seq_nt[pos*3+3:pos*3+6], self.seq_nt[pos_rec_end-6:pos_rec_end]])
                # only choose combinations that do not create ATGs (consider 6 nucleotides on either side mutation site)
                filtered_combinations = [combo for combo in combinations 
                                         if 'ATG'not in ''.join([self.seq_nt[pos_rec_start:pos*3-3], combo[0][0], combo[1][0], combo[2][0], self.seq_nt[pos_rec_end-6:pos_rec_end]]) # ATG filter
                                         and 'GGTCTC'not in ''.join([self.seq_nt[pos_rec_start:pos*3-3], combo[0][0], combo[1][0], combo[2][0], self.seq_nt[pos_rec_end-6:pos_rec_end]]) # BsaI site fwd complement filter
                                         and 'GAGACC' not in ''.join([self.seq_nt[pos_rec_start:pos*3-3], combo[0][0], combo[1][0], combo[2][0], self.seq_nt[pos_rec_end-6:pos_rec_end]]) # BsaI site rev complement filter
                                         and 'CGTCTC' not in ''.join([self.seq_nt[pos_rec_start:pos*3-3], combo[0][0], combo[1][0], combo[2][0], self.seq_nt[pos_rec_end-6:pos_rec_end]]) # BsmBI site fwd complement filter
                                         and 'GAGACG' not in ''.join([self.seq_nt[pos_rec_start:pos*3-3], combo[0][0], combo[1][0], combo[2][0], self.seq_nt[pos_rec_end-6:pos_rec_end]]) # BsmBI site rev complement filter
                                         ]
                # see if there are any combinations availible for recoding
                
                if filtered_combinations == []: # no combos useful for recoding
                    print(f"there are no viable options for {mut_str}")
                    seq_codons_list.append("No combination without ATG or devoid of RE sites")
                    freq_list.append(0)
                    mut_type.append("NaN")
                    mut_nt_seq_list.append("NaN")
                
                else: # choose what codons will be used in the mutation
                    # easiest mutation is to keep everything the same and just change the codon of residue position of interest
                    combos_as_strings = [''.join([combo[0][0], combo[1][0], combo[2][0]]) for combo in filtered_combinations]
                    easy_mut = [self.seq_nt[pos*3-3:pos*3], list(CODON_DICT[aa])[0], self.seq_nt[pos*3+3:pos*3+6]]
                    easy_mut_str = ''.join(easy_mut)
                    
                    if easy_mut_str in combos_as_strings: # if easy mutations is in our useable list, then us it
                        easy_mut_idx = combos_as_strings.index(easy_mut_str)
                        seq_codons_list.append(easy_mut_str)
                        freq_list.append(self.calculate_codons_frequency(filtered_combinations[easy_mut_idx]))
                        mut_type.append("Easy, 3 bp change")
                        mut_nt_seq_list.append(self.seq_nt[0:pos*3-3] + easy_mut_str + self.seq_nt[pos_rec_end-6:])
                        continue

                    # Cases for changing one codon up or downstream of the mutation site or choosing the highest efficiency combination
                    sorted_combinations = sorted(filtered_combinations, key=self.calculate_codons_frequency, reverse=True) # sort all options by frequency
                    high_eff_combo = sorted_combinations[0]
                    main_combos = [high_eff_combo]

                    medium_mut_up = [combo for combo in sorted_combinations if combo[0][0] == self.seq_nt[pos*3-3:pos*3]] # WILL FAIL TEST CASE, the codon upstream of the mutation doesn't need to change, take highest efficnecy
                    if medium_mut_up != []:
                        if float(medium_mut_up[0][2][1]) > 0.2: # if the codon being replaced has an efficiency greater than 0.2, consider the recoding combo
                            main_combos += [(medium_mut_up[0])]

                    medium_mut_dn = [combo for combo in sorted_combinations if combo[2][0] == self.seq_nt[pos*3+3:pos*3+6]] # WILL FAIL TEST CASE, the codon downstream of the mutation doesn't need to change
                    if medium_mut_dn != []:
                        if float(medium_mut_dn[0][0][1]) > 0.2: # if the codon being replaced has an efficiency greater than 0.2, consider the recoding combo
                            main_combos += [(medium_mut_dn[0])]

                    # sort the final combos
                    sorted_main_combos = sorted(main_combos, key=self.calculate_codons_frequency, reverse=True)
                    
                    # make the final decision
                    if len(sorted_main_combos) > 1: # go for the 6 bp change
                        medium_mut_str = ''.join([sorted_main_combos[1][0][0], sorted_main_combos[1][1][0], sorted_main_combos[1][2][0]])
                        seq_codons_list.append(medium_mut_str)
                        freq_list.append(self.calculate_codons_frequency(sorted_main_combos[1]))
                        mut_type.append("Medium, 6 bp change")
                        mut_nt_seq_list.append(self.seq_nt[0:pos*3-3] + medium_mut_str + self.seq_nt[pos_rec_end-6:])
                    else: # if no medium mutations availible, go for highest efficiency
                        hard_mut_str = ''.join([sorted_main_combos[0][0][0], sorted_main_combos[0][1][0], sorted_main_combos[0][2][0]])
                        seq_codons_list.append(hard_mut_str)
                        freq_list.append(self.calculate_codons_frequency(sorted_main_combos[0]))
                        mut_type.append("Hard, 9 bp change")
                        mut_nt_seq_list.append(self.seq_nt[0:pos*3-3] + hard_mut_str + self.seq_nt[pos_rec_end-6:])
               


        dms_df = pd.DataFrame({'mutant' : mutations_list, "position_1_idx" : index_list, "recoded_nt_seq":seq_codons_list, "tri_codon_freq": freq_list, "mutation_difficulty":mut_type, "mutated_sequence": mut_nt_seq_list})
        
        # save only if string provided
        if save_path:
            dms_df.to_csv(save_path)
            
        
        return dms_df
    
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
        
        for pos in mut_pos:
            for aa in AMINO_ACIDS:
                
                mut_str = str(self.seq[pos]) + str(pos+1) + str(aa)
                mutations_list.append(mut_str)
                index_list.append(pos+1)
               

        dms_df = pd.DataFrame({'mutant' : mutations_list, "position_1_idx" : index_list})
        
        # save only if string provided
        if save_path:
            dms_df.to_csv(save_path)
            
        
        return dms_df

    def calculate_codons_frequency(self, combo):
        freq = 1 
        for codon in combo:
            freq = freq * float(codon[1])
        return freq

    def generate_primers(self, df, wt_F_primer, wt_R_primer, prim_mut_pos, polymerase, primer_conc):
        """ Function will take in forward and reverse primers and output a table for batch NEB
        
        Parameters:
        -----------
        df : pd.Dataframe
            Dataframe with your mutation information 
        
        wt_F_primer: str
            The forward primer for your PCR reaction that has your site of mutation. Preferred that there are 10 annealing bases on the 
            3' end of the primer and 10 annealing bases on the 5' end of the mutation site as well. User should provide this after careful analysis

        wt_R_primer: str
            The reverse primer for your PCR reaction.  User should provide this after careful analysis.

        prim_mut_pos: list
            List of integeres of the 0-indexed positions of the primer region you are willing to mutate. Use the 0-indexed positions
            of the first base and the last base of nucleotides that are availibe for mutation.
        """

        wt_F_primer = wt_F_primer.upper()
        wt_R_primer = wt_R_primer.upper()
        df['fwd_mut_primer'] = ""
        df['fwd_mut_primer_Tm'] = 0
        df['annealing_temp'] = 0.0
        df['rev_primer_Tm'] = 0
        df['fwd_primer_GC'] = 0.0
        df['rev_primer_GC'] = 0.0
        df['number_mutated_bases'] = 0
        df['pcr_qc'] = ""
        print("Mutatation window elidgible: " + wt_F_primer[prim_mut_pos[0]: prim_mut_pos[1]+1])

        for index, row in df.iterrows():
            mut_primer = wt_F_primer[:prim_mut_pos[0]] + row["recoded_nt_seq"] + wt_F_primer[prim_mut_pos[1]+1:]
            df.at[index, 'fwd_mut_primer'] =  mut_primer

            # if one of the mutations in your dataframe is just wild type, skip
            if df.at[index, 'tri_codon_freq'] == 0:
                continue

            annealing_bases_fwd = find_annealing_bases(wt_F_primer, mut_primer)
            df.at[index,'number_mutated_bases'] = len(wt_F_primer) - len(annealing_bases_fwd)

            # primer parameters for for assuming only annealing bases in fwd primer
            primer_params_anneal=get_primer_Tm(annealing_bases_fwd, wt_R_primer, polymerase, primer_conc)

            df.at[index, 'annealing_temp'] = primer_params_anneal[2]

            # primer parameters of full mutant primer sets, not just annealing bases
            primer_params_mut = get_primer_Tm(mut_primer, wt_R_primer, polymerase, primer_conc)

            df.at[index, 'fwd_mut_primer_Tm'] = primer_params_mut[0]       
            df.at[index, 'rev_primer_Tm'] = primer_params_mut[1]

            # consider annealing temp for only annealing bases in our final primer_params_mut
            primer_params_mut[2] = primer_params_anneal[2]

            # QC check for mutant primers with consideration for annealing bases only
            df.at[index, 'pcr_qc'] = pcr_primer_qc(primer_params_mut, mut_primer, wt_R_primer)

            df.at[index, 'fwd_primer_GC'] = primer_params_mut[3]
            df.at[index, 'rev_primer_GC'] = primer_params_mut[4]
            
            
        return df
    
    # def generate_deepmsa_sh(self, step_no, job_name, email, account, base_dir, input_dir, output_dir, conda):
    #     # sbatch after dependency : job number - ask chat
    #     if step_no == 1:
    #         job_name=f"step_1{job_name}"
    #         slurm_script = f"""\
    #         #!/bin/bash

    #         #SBATCH --time=1-00:00:00
    #         #SBATCH --cpus-per-task=20
    #         #SBATCH --nodes=1
    #         #SBATCH --mem=16G
    #         #SBATCH --gres=gpu:p100:1
    #         #SBATCH --partition=gpu
    #         #SBATCH -J {job_name}
    #         #SBATCH --mail-user={email}
    #         #SBATCH --account={account}

    #         #SBATCH --mail-type=BEGIN
    #         #SBATCH --mail-type=END
    #         #SBATCH --mail-type=FAIL


    #         ## /SBATCH -p general # partition (queue)
    #         ## /SBATCH -o slurm.%N.%j.out # STDOUT
    #         ## /SBATCH -e slurm.%N.%j.err # STDERR

    #         # cd {base_dir} 

    #         # use_anaconda3

    #         # source anaconda3/bin/activate {conda}

    #         python DeepMSA2_noIMG.py -i={input_dir} -o={output_dir}/{job_name} -run_type=sbatch
    #         """

    #     elif step_no == 2:
    #         job_name=f"step_2{job_name}"
    #         slurm_script = f"""\
    #         #!/bin/bash

    #         #SBATCH --time=1-00:00:00
    #         #SBATCH --cpus-per-task=20
    #         #SBATCH --nodes=1
    #         #SBATCH --mem=16G
    #         #SBATCH --gres=gpu:p100:1
    #         #SBATCH --partition=gpu
    #         #SBATCH -J {job_name}
    #         #SBATCH --mail-user={email}
    #         #SBATCH --account={account}

    #         #SBATCH --mail-type=BEGIN
    #         #SBATCH --mail-type=END
    #         #SBATCH --mail-type=FAIL


    #         ## /SBATCH -p general # partition (queue)
    #         ## /SBATCH -o slurm.%N.%j.out # STDOUT
    #         ## /SBATCH -e slurm.%N.%j.err # STDERR

    #         cd {base_dir}

    #         # use_anaconda3

    #         # source anaconda3/bin/activate {conda}

    #         python DeepMSA2_IMG.py -i={input_dir} -o={output_dir}/{job_name} -run_type=sbatch
    #         """        

    #     elif step_no == 3:
    #         job_name=f"step_3{job_name}"
    #         slurm_script = f"""\
    #         #!/bin/bash

    #         #SBATCH --time=1-00:00:00
    #         #SBATCH --cpus-per-task=20
    #         #SBATCH --nodes=1
    #         #SBATCH --mem=16G
    #         #SBATCH --gres=gpu:p100:1
    #         #SBATCH --partition=gpu
    #         #SBATCH -J {job_name}
    #         #SBATCH --mail-user={email}
    #         #SBATCH --account={account}

    #         #SBATCH --mail-type=BEGIN
    #         #SBATCH --mail-type=END
    #         #SBATCH --mail-type=FAIL


    #         ## /SBATCH -p general # partition (queue)
    #         ## /SBATCH -o slurm.%N.%j.out # STDOUT
    #         ## /SBATCH -e slurm.%N.%j.err # STDERR

    #         # cd {base_dir}

    #         # use_anaconda3

    #         # source anaconda3/bin/activate {conda}

    #         python MSA_selection.py -i={input_dir} -o={output_dir}/{job_name} -run_type=sbatch
    #         """

    #     slurm_script_path = os.path.join(output_dir, f"{job_name}.sh")
    #     with open(slurm_script_path, "w") as script_file:
    #         script_file.write(slurm_script)

    #     subprocess.run(["sbatch", slurm_script_path])
    #     # -- after okay
    #     # all jobs submitted at the same time but later jobs don't start 
    #     # until the previous jobs end

    #     return slurm_script_path

# fix step 2/3 sh files, think about the dependencies - have to depend on the jobs it submits
# detailed notes for how i am installing this
    def generate_deepmsa_sh(self, job_name, email, slurm_account, base_dir, input_dir, output_dir, conda_env_name):
        # make one directory for all the files, no seperate step 1/2/3 directory
        os.makedirs(output_dir, exist_ok=True)
        step_1_job_name = f"step_1_{job_name}"
        step_1_script_path = os.path.join(output_dir, f"{step_1_job_name}.sh")
        step_1_script = f"""
    #!/bin/bash
#SBATCH --time=01:00:00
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

source "{base_dir}/anaconda3/bin/activate" {conda_env_name}


python {base_dir}/DeepMSA2_noIMG.py -i={input_dir} -o={output_dir}/{step_1_job_name} -run_type=sbatch
    """
        step_2_job_name = f"step_2_{job_name}"
        step_2_script_path = os.path.join(output_dir, f"{step_2_job_name}.sh")
        step_2_script = f"""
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

source "{base_dir}/anaconda3/bin/activate" {conda_env_name}

# python {base_dir}/DeepMSA2_IMG.py -i={output_dir}/{step_1_job_name}/seq.fasta -o={output_dir}/{step_1_job_name} -run_type=sbatch
python {base_dir}/DeepMSA2_IMG.py -i={input_dir} -o={output_dir}/{step_1_job_name} -run_type=sbatch

    """
        step_3_job_name = f"step_3_{job_name}"
        step_3_script_path = os.path.join(output_dir, f"{step_3_job_name}.sh")
        step_3_script = f"""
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

source "{base_dir}/anaconda3/bin/activate" {conda_env_name}

python {base_dir}/MSA_selection.py -i={input_dir} -o={output_dir}/{step_1_job_name} -run_type=sbatch
    """
        def write_script(script_path, script_content):
            with open(script_path, "w", newline="\n") as script_file:
                script_file.write(script_content.strip() + "\n")
            os.chmod(script_path, 0o755)  # Make it executable

        # Write all scripts
        write_script(step_1_script_path, step_1_script)
        write_script(step_2_script_path, step_2_script)
        write_script(step_3_script_path, step_3_script)

        # # Submit Step 1 and capture its Job ID
        # step_1_submit = subprocess.run(["sbatch", step_1_script_path], capture_output=True, text=True)
        # step_1_job_id = step_1_submit.stdout.strip().split()[-1]  # Extracts job ID

        # # Submit Step 2, dependent on Step 1
        # step_2_submit = subprocess.run(["sbatch", f"--dependency=afterok:{step_1_job_id}", step_2_script_path], capture_output=True, text=True)
        # step_2_job_id = step_2_submit.stdout.strip().split()[-1]  # Extracts job ID

        # # Submit Step 3, dependent on Step 2
        # step_3_submit = subprocess.run(["sbatch", f"--dependency=afterok:{step_2_job_id}", step_3_script_path], capture_output=True, text=True)
        # step_3_job_id = step_3_submit.stdout.strip().split()[-1]  # Extracts job ID

        # print(f"Submitted Step 1: Job ID {step_1_job_id}")
        # print(f"Submitted Step 2: Job ID {step_2_job_id} (depends on Step 1)")
        # print(f"Submitted Step 3: Job ID {step_3_job_id} (depends on Step 2)")

        return step_1_script_path, step_2_script_path, step_3_script_path

        
    def esm2_score(self, job_name, model, email, sequence, dms_input_path, predict_script, output_dir, output_filename, conda_base, conda):
        os.makedirs(output_dir, exist_ok=True)
        stdout_log = os.path.join(output_dir, f"{job_name}.out")
        stderr_log = os.path.join(output_dir, f"{job_name}.err")
        error_log = os.path.join(output_dir, f"{job_name}_script_error.log")
        output_path = os.path.join(output_dir, output_filename)
        # Properly formatted SLURM script
        slurm_script = f"""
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
    """

        slurm_script_path = os.path.join(output_dir, f"{job_name}.sh")

        # Ensure script is written with correct newlines
        with open(slurm_script_path, "w", newline="\n") as script_file:
            script_file.write(slurm_script.strip() + "\n")  # Strip any leading/trailing spaces & ensure a final newline

        # Make the script executable (optional, but prevents permission issues)
        os.chmod(slurm_script_path, 0o755)

        # Submit the SLURM job
        subprocess.run(["sbatch", slurm_script_path])

        return slurm_script_path
    
    def esmc_score(self, job_name, model, email, input_fasta_path, codon_dict, base_dir, predict_script, output_dir, output_filename, conda_base, conda):
        os.makedirs(output_dir, exist_ok=True)
        stdout_log = os.path.join(output_dir, f"{job_name}.out")
        stderr_log = os.path.join(output_dir, f"{job_name}.err")
        error_log = os.path.join(output_dir, f"{job_name}_script_error.log")
        output_path = os.path.join(output_dir, output_filename)
        # Properly formatted SLURM script
        slurm_script = f"""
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

MODEL = {model}
BASE_DIR={base_dir}
INPUT_FASTA={input_fasta_path}
CODON_DIC="{codon_dict}"

export CUDA_VISIBLE_DEVICES=""
python {predict_script} \
    --model_name $MODEL \
    --base-dir $BASE_DIR \
    --input-fasta-path $INPUT_FASTA \
    --codon-dict $CODON_DIC 
    """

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

        slurm_script = f"""\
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

"""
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
    

    def slurm_ligand_mpnn(job_name_str, outdir, package_bin, model_type,model_path, input_PDB_path, no_batches=10):
        """Takes in a batch of"""

        job_name=f"ligand_mpnn_{job_name_str}"

        slurm_script = f"""\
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


source activate ligandmpnn_env  # Load any required modules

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
    """
        # Write the script to a file
        slurm_script_path = os.path.join(outdir, f"{job_name}.sh")
        with open(slurm_script_path, "w") as script_file:
            script_file.write(slurm_script)
 
        # Submit the SLURM job
        subprocess.run(["sbatch", slurm_script_path])

        return slurm_script_path
                    
                    