
import os
import pickle

import Bio 
from Bio.Seq import Seq
from Bio import SeqIO

from pydna.amplify import pcr
from Bio.SeqRecord import SeqRecord
from Bio.SeqFeature import SeqFeature, FeatureLocation  

from pydna.amplify import pcr

import primer3
import requests

NEB_EMAIL = "idev@caltech.edu"  # Replace with your email that is connected to the NEB website

def find_annealing_bases(template_region, primer):
        """Return the annealing bases between the primer binding region and the primer itself. Useful for mutational primers
        
        Parameters:
        ----------
        template_region: str
            The region on your template the primer will bind to

        primer: str
            The primer sequence.

        Returns:
        --------
        str
            The bases that anneal between the primer and the template
        
        """
        template_region = template_region.upper()
        primer = primer.upper()
        
        # Check if both strings are of equal length
        if len(template_region) != len(primer):
            raise ValueError("Strings must be of equal length.")
        
        # Use a list comprehension to find matching letters
        annealing_bases = [char1 for char1, char2 in zip(template_region, primer) if char1 == char2]
        
        return ''.join(annealing_bases)
    
def get_primer_Tm(p1, p2, reagent="q5hs-1", conc=0.5):
    """Use requests python library to get the Tms and annealing temperatures for a primer pair
    
    Parameters:
    -----------
    p1 : str
        Forward primer of PCR (assumed to contain only annealing base pairs to template)

    p2 : str
        Reverse primer of PCR (assumed to contain only annealing base pairs to template)

    regaent: str
        Polymerase used: onetaq_std, onetaq_gc, taq, phusion, q5, vent, lataq, hktaq

    conce: int
        Concentration (mM) of primer 

    Returns:
    -------
    list
        [Tm of primer 1, Tm of primer 2, Annealing Temperature, GC content primer 1, GC content primer 2, length_annealed_bases_1, length_annealed_bases_2]
    
    
    """
    # adapted from https://github.com/amoghpj/tmcalculator.el
    
    # Define the email and API base URL
    base_url = "https://tmapi.neb.com/tm/"
        # Build the API URL
    url = f"{base_url}{reagent}/{conc}/{p1}/{p2}?email={NEB_EMAIL}&fmt=long"
    
    # Make the GET request to NEB API
    response = requests.get(url)
    
    if response.status_code == 200:
        data = response.json()  # Parse JSON response
        tm1 = data['data']['tm1min'] # lower bound melting temp, useful for difficult primers
        tm2 = data['data']['tm2min'] # lower bound melting temp, useful for difficult primers
        ta = data['data']['ta'] # annealing temperature
        percGC1 = data['data']['p1'][0]['fgc'] # gc content
        percGC2 = data['data']['p2'][0]['fgc'] # gc content
        anneal_len1 = data['data']['p1'][0]['len'] # number of annealed bases
        anneal_len2= data['data']['p2'][0]['len'] # number of annealed bases
        output_params = [tm1, tm2, ta, percGC1, percGC2, anneal_len1, anneal_len2]
        return output_params
    else:
        return  ["error", "error", "error", "error", "error"]
    

def pcr_primer_qc(primer_params, fwd_primer, rev_primer, tm_gap_pref=5, anneal_range_pref=[55.0, 72.0], gc_range_pref=[0.4,0.6], dg_thresholds={"hairpin_dg": -3.0,  "homodimer_dg":-9.0, "heterodimer_dg": -9.0}):
    """Code to determine if your primers will do well in PCR by doing some QC checks/
    
    Parameters:
    -----------
    primer_params: list
        [Tm of primer 1 (int), Tm of primer 2 (int), Annealing Temperature (float), GC content primer 1 (float), GC content primer 2 (float), length_annealed_bases_1 (int), length_annealed_bases_2 (int)]
        
    anneal_range_pref: list
        Lower bound temp (float) and upper bound temp (float) for preferred primer annealing temperatures for your polymerase. Ex. For Q5: [55.0, 72.0]

    tm_gap_pref: int
        Max temperature difference allowed between primer Tms

    gc_range_pref: list
        lower bound (float) and upper bound (float) fractional GC contents preffer for primers Ex: [0.4, 0.6]

    Returns: str
    ------------
        quality control string with potential items to review
    """    
    if len(primer_params) != 7:
        return "Error: primer_params must contain exactly 7 elements."

    qc_issues = []
    
    # Check for primer Tms within preferred gap
    if abs(primer_params[0] - primer_params[1]) > tm_gap_pref:
        qc_issues.append(f"Primer Tm gap too large ({abs(primer_params[0] - primer_params[1])}°C).")
    
    # Check if annealing temperature is within the preferred range
    if not (anneal_range_pref[0] <= primer_params[2] <= anneal_range_pref[1]):
        qc_issues.append(f"Annealing temperature ({primer_params[2]}°C) outside preferred range ({anneal_range_pref}).")
    
    # Check GC content for primer 1
    if not (gc_range_pref[0] <= primer_params[3] <= gc_range_pref[1]):
        qc_issues.append(f"Fwd primer GC content ({primer_params[3]:.2f}) outside preferred range ({gc_range_pref}).")
    
    # Check GC content for primer 2
    if not (gc_range_pref[0] <= primer_params[4] <= gc_range_pref[1]):
        qc_issues.append(f"Rev primer GC content ({primer_params[4]:.2f}) outside preferred range ({gc_range_pref}).")
    
    # Check hairpin and homodimer of primer 1
    fwd_dg = evaluate_primer_dg(fwd_primer)
    if not (fwd_dg["hairpin_dg"] >= dg_thresholds["hairpin_dg"]):
        qc_issues.append(f"Fwd primer hairpin deltaG ({fwd_dg['hairpin_dg']:.2f}) outside preferred range ({dg_thresholds['hairpin_dg']}).")

    if not (fwd_dg["homodimer_dg"] >= dg_thresholds["homodimer_dg"]):
        qc_issues.append(f"Fwd primer homodimer deltaG ({fwd_dg['homodimer_dg']:.2f}) outside preferred range ({dg_thresholds['homodimer_dg']}).")

    
    # Check hairpin and homodimer of primer 2
    rev_dg = evaluate_primer_dg(rev_primer)
    if not (rev_dg["hairpin_dg"] >= dg_thresholds["hairpin_dg"]):
        qc_issues.append(f"Rev primer hairpin deltaG ({rev_dg['hairpin_dg']:.2f}) outside preferred range ({dg_thresholds['hairpin_dg']}).")

    if not (rev_dg["homodimer_dg"] >= dg_thresholds["homodimer_dg"]):
        qc_issues.append(f"Rev primer homodimer deltaG ({rev_dg['homodimer_dg']:.2f}) outside preferred range ({dg_thresholds['homodimer_dg']}).")
    
    # check for stable heterodimers
    pair_dg = evaluate_primer_pair_dg(fwd_primer, rev_primer)
    if not (pair_dg['heterodimer_dg'] >= dg_thresholds["heterodimer_dg"]):
        qc_issues.append(f"Primer pair heterodimer deltaG {pair_dg['heterodimer_dg']:.2f}) outside preferred range ({dg_thresholds['heterodimer_dg']}).")

    # Return the QC results
    if qc_issues:
        return "QC Issues:\n" + "\n".join(qc_issues)
    else:
        return ""
    

def evaluate_primer_dg(primer_sequence):
    """
    Evaluate a single primer for self-dimers and hairpins.
    Returns a dictionary with ΔG (kcal/mol) and Tm (C) for hairpin and self-dimer.
    """
    hairpin = primer3.bindings.calc_hairpin(primer_sequence.upper())
    homodimer = primer3.bindings.calc_homodimer(primer_sequence.upper())
    
    return {
        "hairpin_dg": hairpin.dg/1000,
        "hairpin_tm": hairpin.tm,
        "homodimer_dg": homodimer.dg/1000,
        "homodimer_tm": homodimer.tm,
    }

def evaluate_primer_pair_dg(fwd_primer, rev_primer):
    """
    Evaluate a primer pair for cross-dimers.
    Returns a dictionary with ΔG (kcal/mol) and Tm (C) values for heterodimer.
    """
    heterodimer = primer3.bindings.calc_heterodimer(fwd_primer.upper(), rev_primer.upper())
    
    return {
        "heterodimer_dg": heterodimer.dg/1000,
        "heterodimer_tm": heterodimer.tm,
    }

def site_directed_mutagenesis_plasmid(fwd_primer, rev_primer, template,name, outfile_path, limit=10):
    product = pcr(fwd_primer, rev_primer, template, limit=10)

    # Convert Amplicon to Biopython SeqRecord
    reset_index = len(template) - product.forward_primer.position + len(fwd_primer)
    product_record = SeqRecord(
        Seq(str(product.seq[reset_index:] + product.seq[0:reset_index])),  # Sequence of the amplified product
        id="",  # Unique identifier
        name=name,  # Descriptive name
        description="",
    )

    product_record.annotations["molecule_type"] = "DNA"

    # Copy annotations from template to product (amplicon)
    for feature in template.features:
        # Adjust the feature location according to the new PCR product sequence
        # PCR product's location should be shifted to match the template starting from position 0
        feature_location = feature.location
        new_location = FeatureLocation(
            feature_location.start,  # Subtract the size of the forward primer
            feature_location.end     # Subtract the size of the forward primer
        )
        # Create a new SeqFeature for the product
        new_feature = SeqFeature(
            new_location,
            type=feature.type,
            qualifiers=feature.qualifiers,
        )
        # Add the new feature to the product record
        product_record.features.append(new_feature)


    output_file = outfile_path
    with open(output_file, "w") as genbank_file:
        SeqIO.write(product_record, genbank_file, "genbank")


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