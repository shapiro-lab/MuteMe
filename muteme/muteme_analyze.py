import sys
import os

import pandas as pd
import numpy as np
import re
import seaborn as sns

from scipy.stats import spearmanr
from scipy.spatial.distance import squareform
from scipy.cluster import hierarchy
from matplotlib import pyplot as plt
from scipy.stats import zscore

from Bio.Seq import Seq
from aaindex import aaindex1
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


# Get the absolute path to the muteme directory
muteme_path = os.path.dirname(os.path.abspath(__file__))

# Add the parent directory of muteme to sys.path
sys.path.append(muteme_path)

# Now, import the function or class
import muteme_analyze_utils as mmutils

def check_mutation(wt_aa_seq, mut_aa_seq):
    """
    Find amino acid differences between a wild-type and mutant sequence.

    Parameters
    ----------
    wt_aa_seq : str
        Wild-type amino acid sequence.
    mut_aa_seq : str
        Mutant amino acid sequence, compared position by position against
        ``wt_aa_seq``

    Returns
    -------
    tuple of str
        One entry per differing position, formatted as ``"{wt}{1-based pos}{mut}"``.

    Raises
    ------
    ValueError
        If ``wt_aa_seq`` and ``mut_aa_seq`` differ in length.
    """
    if len(wt_aa_seq) != len(mut_aa_seq):
        raise ValueError(
            f"Length mismatch: wild-type is {len(wt_aa_seq)} aa, "
            f"mutant is {len(mut_aa_seq)} aa."
        )
    # check where the sequences differ
    differences = []
    for i in range(len(wt_aa_seq)):
        if wt_aa_seq[i] != mut_aa_seq[i]:
            differences.append(f"{wt_aa_seq[i]}{i+1}{mut_aa_seq[i]}")  # +1 for 1-based indexing
    return tuple(differences)


def muteme_analyze(EXP_DIR, dms_input_path, muteme_obj, models_list=None, final_model_set=None, remove_outliers=True, jaccard_bottom_perc=0.5, jaccard_top_perc=0.25, jaccard_dissim_top_perc=0.3, outlier_std_cutoff=2.0, bandit_factor=3):
    """Analysis of muteme pipeline outputs and predictions.
    
    Parameters
    ----------
    EXP_DIR : str
        Path to experiment directory where analysis outputs will be saved.
    dms_input_path : str
        Path to DMS input CSV file used for predictions.
    muteme_obj : Muteme
        Muteme object used for the experiment.
    models_list : list, optional
        List of model directories to include in analysis. If None, all models in output directory are used.
    final_model_set : list, optional
        List of final selected models for analysis. If None, models will be down-selected based on dissimilarity.
    remove_outliers : bool, optional
        Whether to remove outlier models based on bottom Jaccard overlap. Default is True.
    jaccard_bottom_perc : float, optional
        Percentile for bottom Jaccard overlap calculations. Default is 0.5 (50th percentile).
    jaccard_top_perc : float, optional
        Percentile for top Jaccard overlap calculations. Default is 0.25 (25th percentile).
    jaccard_dissim_top_perc : float, optional
        Percentile for top Jaccard dissimilarity calculations during model down-selection. Default is 0.3 (30th percentile).
    outlier_std_cutoff : float, optional
        Number of standard deviations to use for outlier detection based on mean bottom Jaccard overlap. Default is 2.0.
    bandit_factor : float, optional
        Factor to scale the standard deviation when selecting mutants for experimental testing. Default is 3.

    Returns
    -------
    pd.DataFrame
        One row per selected single or full mutant, with the recoded nucleotide
        and amino acid sequences and any QC errors.

    Notes
    -----
    Writes analysis CSVs and plots into subdirectories of ``EXP_DIR``.
    """

    # create file structure for analysis
    os.makedirs(EXP_DIR, exist_ok=True)
    INPUT_DIR = os.path.join(EXP_DIR, "inputs")
    os.makedirs(INPUT_DIR, exist_ok=True)

    INTERMED_DIR = os.path.join(EXP_DIR, "intermediates")
    os.makedirs(INTERMED_DIR, exist_ok=True)

    OUTPUT_DIR = os.path.join(EXP_DIR, "outputs")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    ANALYSIS_DIR = os.path.join(EXP_DIR, "analysis")
    os.makedirs(ANALYSIS_DIR, exist_ok=True)

    PLOT_DIR = os.path.join(ANALYSIS_DIR, "plots")
    os.makedirs(PLOT_DIR, exist_ok=True)

    SPEARMANR_DIR = os.path.join(PLOT_DIR, "spearmanr")
    os.makedirs(SPEARMANR_DIR, exist_ok=True)

    SPEARMANR_ALL_DIR = os.path.join(SPEARMANR_DIR, "all_models")
    os.makedirs(SPEARMANR_ALL_DIR, exist_ok=True)

    SPEARMANR_CLASS_DIR = os.path.join(SPEARMANR_DIR, "by_model_class")
    os.makedirs(SPEARMANR_CLASS_DIR, exist_ok=True)

    SPEARMAN_FINAL_DIR = os.path.join(SPEARMANR_DIR, "final_model_set")
    os.makedirs(SPEARMAN_FINAL_DIR, exist_ok=True)

    CLUSTERMAP_DIR = os.path.join(PLOT_DIR, "clustermaps")
    os.makedirs(CLUSTERMAP_DIR, exist_ok=True)

    CLUSTERMAP_ALL_DIR = os.path.join(CLUSTERMAP_DIR, "all_models")
    os.makedirs(CLUSTERMAP_ALL_DIR, exist_ok=True)

    CLUSTERMAP_CLASS_DIR = os.path.join(CLUSTERMAP_DIR, "by_model_class")
    os.makedirs(CLUSTERMAP_CLASS_DIR, exist_ok=True)

    CLUSTERMAP_FINAL_DIR = os.path.join(CLUSTERMAP_DIR, "final_model_set")
    os.makedirs(CLUSTERMAP_FINAL_DIR, exist_ok=True)

    JACCARD_DIR = os.path.join(PLOT_DIR, "jaccard")
    os.makedirs(JACCARD_DIR, exist_ok=True)

    JACCARD_BOTTOM_DIR = os.path.join(JACCARD_DIR, "bottom")
    os.makedirs(JACCARD_BOTTOM_DIR, exist_ok=True)

    JACCARD_ALL_BOTTOM_DIR = os.path.join(JACCARD_BOTTOM_DIR, "all_models")
    os.makedirs(JACCARD_ALL_BOTTOM_DIR, exist_ok=True)

    JACCARD_BOTTOM_CLASS_DIR = os.path.join(JACCARD_BOTTOM_DIR, "by_model_class")
    os.makedirs(JACCARD_BOTTOM_CLASS_DIR, exist_ok=True)

    JACCARD_BOTTOM_FINAL_DIR = os.path.join(JACCARD_BOTTOM_DIR, "final_model_set")
    os.makedirs(JACCARD_BOTTOM_FINAL_DIR, exist_ok=True)

    JACCARD_TOP_DIR = os.path.join(JACCARD_DIR, "top")
    os.makedirs(JACCARD_TOP_DIR, exist_ok=True)

    JACCARD_ALL_TOP_DIR = os.path.join(JACCARD_TOP_DIR, "all_models")
    os.makedirs(JACCARD_ALL_TOP_DIR, exist_ok=True)

    JACCARD_TOP_CLASS_DIR = os.path.join(JACCARD_TOP_DIR, "by_model_class")
    os.makedirs(JACCARD_TOP_CLASS_DIR, exist_ok=True)

    JACCARD_TOP_FINAL_DIR = os.path.join(JACCARD_TOP_DIR, "final_model_set")
    os.makedirs(JACCARD_TOP_FINAL_DIR, exist_ok=True)

    SCATTERPLOT_DIR = os.path.join(PLOT_DIR, "scatterplots")
    os.makedirs(SCATTERPLOT_DIR, exist_ok=True)

    PCA_DIR = os.path.join(PLOT_DIR, "pca")
    os.makedirs(PCA_DIR, exist_ok=True)

    PCA_FINAL_DIR = os.path.join(PCA_DIR, "final_model_set")
    os.makedirs(PCA_FINAL_DIR, exist_ok=True)

    #### MASTER RAW PREDICTIONS DATAFRAME #######
    # create concatenated dataframe of all model predictions
    print(f"Creating master dataframe of all model predictions in outputs directory:\n {OUTPUT_DIR}")
    master_df = pd.read_csv(dms_input_path)[["mutant"]]
    
    if models_list is not None:
        models_to_process = models_list
    else:
        models_to_process = os.listdir(OUTPUT_DIR)
    
    for dir in models_to_process:
        output_dir = os.path.join(OUTPUT_DIR, dir)
        if os.path.isdir(output_dir) and os.path.exists(os.path.join(output_dir, "prediction.csv")):
            master_df = master_df.merge(pd.read_csv(os.path.join(output_dir, "prediction.csv")), on="mutant", how="left")
        else:
            print(f"Skipping {output_dir}, no prediction.csv found.")

    for col in master_df.columns:
        if col == "mutant":
            continue
        n_missing = master_df[col].isna().sum()
        if n_missing > 0:
            print(f"Warning: {col} is missing predictions for {n_missing} mutants.")
   
    # keep the columns that have the words marginal, neg_ddg, logit_difference, avg_score and drop the columns that contain "position_" or "logp"
    cols = [col for col in master_df.columns if "logp" not in col]
    cols = [col for col in cols if "progen2_ll_sum_" not in col]
    cols = [col for col in cols if "position_" not in col]
    cols = [col for col in cols if ("marginal" in col)
            or ("neg_ddg" in col)
            or ("logit_difference" in col)
            or ("avg_score" in col)
            ]

    # keep only one tranception column without retrieval
    tranception_no_retrival_cols = [c for c in cols  if "no_retrieval" in c]
    if len(tranception_no_retrival_cols) >=1:
            cols = [c for c in cols if "no_retrieval" not in c]
            cols.append(tranception_no_retrival_cols[0])
    master_df = master_df[["mutant"]+cols]

    # save to file 
    master_df["position"] = master_df["mutant"].apply(lambda x: int(re.findall(r'\d+', x)[0]))
    master_df.to_csv(os.path.join(ANALYSIS_DIR, "raw_master_df.csv"), index=False)


    #### MASTER RANK PREDICTIONS DATAFRAME #######
    master_df = pd.read_csv(os.path.join(ANALYSIS_DIR, "raw_master_df.csv") )

    master_rank_df = master_df.copy()
    for col in master_rank_df.columns:
        if col not in ["mutant", "position"]:
            master_rank_df[col] = master_rank_df.groupby("position")[col].rank(method="first")

    master_rank_df.to_csv(os.path.join(ANALYSIS_DIR, "position_per_model_ranked_master_df.csv"), index=False)

    ##### MASTER RANK PREDICTIONS DATAFRAME OVER ALL MUTATIONS ######
    master_global_rank_df = master_df.copy()
    for col in master_global_rank_df.columns:
        if col not in ["mutant", "position"]:
            master_global_rank_df[col] = master_global_rank_df[col].rank(method="first")
    
    master_global_rank_df.to_csv(os.path.join(ANALYSIS_DIR, "global_per_model_ranked_master_df.csv"), index=False)

    #### MASTER Z-SCORED PREDICTIONS DATAFRAME #######
    # standardize scores with z-score standardization (all mutations at all positions for a given model)
    score_cols = master_df.columns.tolist()
    score_cols.remove("mutant")
    score_cols.remove("position")

    master_df[score_cols] = master_df[score_cols].apply(zscore, axis=0)

    master_df.to_csv(os.path.join(ANALYSIS_DIR, "global_per_model_zscored_master_df.csv"), index=False)

    # custom function to apply inside groupby
    def zscore_within_group(x):
        return (x - x.mean()) / x.std(ddof=0)

    # standardize scores with z-score standardization (per position for each model)
    for col in score_cols:
        master_df[col] = master_df.groupby("position")[col].transform(zscore_within_group)

    master_df.to_csv(os.path.join(ANALYSIS_DIR, "global_and_position_per_model_zscored_master_df.csv"), index=False)


    ####### MAKE PLOTS BASED ON GLOOBAL AND POSITION Z-SCORED DATAFRAME #########
    print("Making analysis plots based on global and position normalized data...")
    master_df = pd.read_csv(os.path.join(ANALYSIS_DIR, "global_and_position_per_model_zscored_master_df.csv") )

    
    # percentiles for jaccard overlap
    bottom_perc = jaccard_bottom_perc
    top_perc = jaccard_top_perc
    # all models together
    all_model_cols = master_df.columns.drop(["mutant", "position"]).tolist()


    corr_mat, _=spearmanr(master_df[all_model_cols].to_numpy(), axis =0)
    if np.ndim(corr_mat) == 0:
            corr_mat = np.array([[1.0, corr_mat], [corr_mat, 1.0]])
    save_path = os.path.join(SPEARMANR_ALL_DIR, "spearmanr_all_models.png")
    mmutils.plot_spearmanr(corr_mat, all_model_cols, subtitle="All Models", savepath=save_path)

    save_path = os.path.join(CLUSTERMAP_ALL_DIR, "clustermap_all_models.png")
    mmutils.plot_hierarchical_clustering(corr_mat, all_model_cols, subtitle="All Models", savepath=save_path)

    save_path = os.path.join(JACCARD_ALL_BOTTOM_DIR, "jaccard_bottom_all_models.png")
    bottom_jac_df = mmutils.calc_jaccard_matrix(master_df, all_model_cols, percentile=bottom_perc, mode="bottom")
    mmutils.plot_jaccard_matrix(bottom_jac_df, title=f"All models Jaccard Bottom {bottom_perc} Percentile", savepath=save_path)

    save_path = os.path.join(JACCARD_ALL_BOTTOM_DIR, f"all_models_jaccard_bottom_{bottom_perc}_mean_bar.png")
    mean_bottom_jac_df = mmutils.calc_mean_jaccard(bottom_jac_df)
    mmutils.plot_mean_jaccard(mean_bottom_jac_df, title=f"All Models Mean Jaccard Bottom {bottom_perc} Percentile", savepath=save_path)

    save_path = os.path.join(JACCARD_ALL_TOP_DIR, "jaccard_top_all_models.png")
    top_jac_df = mmutils.calc_jaccard_matrix(master_df, all_model_cols, percentile=top_perc, mode="top")
    mmutils.plot_jaccard_matrix(top_jac_df, title=f"All models Jaccard Top {top_perc} Percentile", savepath=save_path)

    save_path = os.path.join(JACCARD_ALL_TOP_DIR, f"all_models_jaccard_top_{top_perc}_mean_bar.png")
    mean_top_jac_df = mmutils.calc_mean_jaccard(top_jac_df)
    mmutils.plot_mean_jaccard(mean_top_jac_df, title=f"All Models Mean Jaccard Top {top_perc} Percentile", savepath=save_path)

    plt.close()

    ##### REMOVE MODELS WITH OUTLIER BEHAVIOR BASED ON BOTTOM JACCARD OVERLAP ######
    print("Identifying outlier models based on bottom jaccard overlap globally...")
    # determine if there are any outlier models based on mean bottom jaccard across all models
    # we use all models here, with diverse tasks/architectures. Because of this, we the bottom 50% of predictions
    bottom_jac_df = mmutils.calc_jaccard_matrix(master_df, all_model_cols, percentile=bottom_perc, mode="bottom")
    mean_bottom_jac_df = mmutils.calc_mean_jaccard(bottom_jac_df)
    outlier_dict = mmutils.flag_outlier_models(mean_bottom_jac_df, num_stds=outlier_std_cutoff)
    print(outlier_dict)

    print("Identifying model outliers by position...")
    # determine if there are any outlier models based on mean bottom jaccard per position
    # this is bonus information, we won't use it to remove models from analysis
    for position in master_df['position'].unique():
        pos_df = master_df[master_df['position'] == position]
        try:
            bottom_jac_df = mmutils.calc_jaccard_matrix(pos_df, all_model_cols, percentile=bottom_perc, mode="bottom")
            mean_bottom_jac_df = mmutils.calc_mean_jaccard(bottom_jac_df)
            outlier_dict_pos = mmutils.flag_outlier_models(mean_bottom_jac_df, num_stds=outlier_std_cutoff)
            print(f"Position {position} outlier models:")
            print(outlier_dict_pos)
        except ValueError as e:
            print(f"Skipping per-position outlier check for position {position}: {e}")

    if remove_outliers:
        print("Removing outlier models from further analysis based on global jaccard overlap...")
        # remove outlier models from further analysis
        outlier_models = [model for model in outlier_dict['outliers'].keys()]
        models_no_outliers = master_df.columns.drop(["mutant", "position",] + outlier_models).tolist()
    else:
        print("Retaining all models for further analysis...")
        models_no_outliers = master_df.columns.drop(["mutant", "position"]).tolist()
    print(f"Models retained for further analysis:  {models_no_outliers}")

    ###### MAKE PLOTS BY MODEL TYPE EXCLUDING OUTLIER ######
    # define the model classes
    print("Making analysis plots by model class excluding outlier models...")
    all_msa_cols = [c for c in models_no_outliers if "msa" in c or "retrieval_0." in c]
    msa_1b_cols = [c for c in all_msa_cols if "esm_msa1b" in c]
    tranception_msa_cols = [c for c in all_msa_cols if ("retrieval" in c) and ("1024" not in c)]
    print("Note: MSAs whose filename contains '1024' are treated as "
              "length-trimmed and excluded from the tranception_with_retrieval "
              "class. Short/trimmed MSAs must include '1024' in their filename to be correctly parsed.")
    LLM_cols = [c for c in models_no_outliers if ("esmc" in c) or ("glm2" in c) or ("progen" in c) or ("no_retrieval" in c) ]

    MLM_cols = [c for c in models_no_outliers if ("esmc" in c) or ("glm2" in c) ]
    AR_cols = [c for c in models_no_outliers if ("progen" in c) or ("no_retrieval" in c) ]

    structure_cols = [c for c in models_no_outliers if ("neg_ddg" in c) or ("logit_difference" in c) or ("ligand" in c) or ("protein_mpnn" in c) ]
    
    models_by_class = {"esm_msa_1b": [col for col in msa_1b_cols if col in models_no_outliers],
                        "tranception_with_retrieval" : [col for col in tranception_msa_cols if col in models_no_outliers],
                            "mlm_ar_methods": [col for col in LLM_cols if col in models_no_outliers],
                            "structure_methods" : [col for col in structure_cols if col in models_no_outliers]}
    
    # generate plots by model class
    for class_type, list_of_cols in models_by_class.items():
        print(class_type, list_of_cols)
        corr_mat, _=spearmanr(master_df[list_of_cols].to_numpy(), axis =0)
        # Ensure it's always 2D
        if np.ndim(corr_mat) == 0:
            corr_mat = np.array([[1.0, corr_mat], [corr_mat, 1.0]])
        save_path = os.path.join(SPEARMANR_CLASS_DIR, f"{class_type}_spearmanr.png")
        mmutils.plot_spearmanr(corr_mat, list_of_cols, subtitle=class_type, savepath=save_path)

        save_path = os.path.join(CLUSTERMAP_CLASS_DIR, f"{class_type}_clustermap.png")
        mmutils.plot_hierarchical_clustering(corr_mat, list_of_cols, subtitle=class_type, savepath=save_path)
        
        save_path = os.path.join(JACCARD_BOTTOM_CLASS_DIR, f"{class_type}_jaccard_bottom_{bottom_perc}_matrix.png")
        bottom_jac_df = mmutils.calc_jaccard_matrix(master_df, list_of_cols, percentile=bottom_perc, mode="bottom")
        mmutils.plot_jaccard_matrix(bottom_jac_df, title=f"{class_type} Jaccard Bottom {bottom_perc} Percentile", savepath=save_path)
        
        save_path = os.path.join(JACCARD_BOTTOM_CLASS_DIR, f"{class_type}_jaccard_bottom_{bottom_perc}_mean_bar.png")
        mean_bottom_jack_df = mmutils.calc_mean_jaccard(bottom_jac_df)
        mmutils.plot_mean_jaccard(mean_bottom_jack_df, title=f"{class_type} Mean Jaccard Bottom {bottom_perc} Percentile", savepath=save_path)

        save_path = os.path.join(JACCARD_TOP_CLASS_DIR, f"{class_type}_jaccard_top_{top_perc}_matrix.png")
        top_jac_df = mmutils.calc_jaccard_matrix(master_df, list_of_cols, percentile=top_perc, mode="top")
        mmutils.plot_jaccard_matrix(top_jac_df, title=f"{class_type} Jaccard Top {top_perc} Percentile", savepath=save_path)
        
        save_path = os.path.join(JACCARD_TOP_CLASS_DIR, f"{class_type}_jaccard_top_{top_perc}_mean_bar.png")
        mean_top_jack_df = mmutils.calc_mean_jaccard(top_jac_df)
        mmutils.plot_mean_jaccard(mean_top_jack_df, title=f"{class_type} Mean Jaccard Top {top_perc} Percentile", savepath=save_path)
        plt.close()

    
    if final_model_set is None:
        ##### DOWNSELECT TO TWO MODELS PER ARCHITECTURE #########
        print("Down-selecting to two models per architecture based on dissimilarity of predictions...\n")
        final_model_set = []
        
        # esm-msa1b msas
        # Remove predictions using msas with generally poor predictive behavior on very poor performing mutants
        bottom_jac_df = mmutils.calc_jaccard_matrix(master_df, msa_1b_cols, percentile=0.25, mode="bottom")
        mean_bottom_jac_df = mmutils.calc_mean_jaccard(bottom_jac_df)
        outlier_dict = mmutils.flag_outlier_models(mean_bottom_jac_df, num_stds=1, threshold=0.5)
        print("\n outliers for esm-msa1b will be removed from further analysis:")
        print(outlier_dict)
        

        for model in outlier_dict['outliers'].keys():
            if model in msa_1b_cols:
                msa_1b_cols.remove(model)

        dissim_df = mmutils.dissimilarity_top_percentile(master_df, msa_1b_cols, percentile=jaccard_dissim_top_perc, method="jaccard")

        top_models, _ = mmutils.cluster_representatives(dissim_df, n_clusters = 2)
        final_model_set.extend(top_models)
        
        print(f"keeping esm1b predictions: {top_models}")

        # Tranception with Retrieval
        # Remove predictions using msas with generally poor predictive behavior on very poor performing mutants
        bottom_jac_df = mmutils.calc_jaccard_matrix(master_df, tranception_msa_cols, percentile=0.25, mode="bottom")
        mean_bottom_jac_df = mmutils.calc_mean_jaccard(bottom_jac_df)
        outlier_dict = mmutils.flag_outlier_models(mean_bottom_jac_df, num_stds=1, threshold=0.5)
        print("\n outliers for Tranception with Retrieval will be removed from further analysis:")
        print(outlier_dict)
        

        for model in outlier_dict['outliers'].keys():
            if model in tranception_msa_cols:
                tranception_msa_cols.remove(model)

        dissim_df = mmutils.dissimilarity_top_percentile(master_df, tranception_msa_cols, percentile=jaccard_dissim_top_perc, method="jaccard")
        top_models, _ = mmutils.cluster_representatives(dissim_df, n_clusters=2)
        final_model_set.extend(top_models)
        print(f"\n keeping Tranception with Retrieval predictions: {top_models}")


        # down-select MLMs to top two
        # Remove predictions with very poor predictive behavior
        # more relaxed threshold for bottom percentile since these models are more diverse in task/architecture and not guided by MSAs of like sequences

        # with so few models, we do not incorporate outlier removal, but we check for it regardless
        bottom_jac_df = mmutils.calc_jaccard_matrix(master_df, MLM_cols, percentile=0.5, mode="bottom")
        mean_bottom_jac_df = mmutils.calc_mean_jaccard(bottom_jac_df)
        outlier_dict = mmutils.flag_outlier_models(mean_bottom_jac_df, num_stds=1, threshold=0.5)
        print("Any outliers for MLMs will be maintained in analysis since there are few to choose from")
        print(outlier_dict)
        
        dissim_df = mmutils.dissimilarity_top_percentile(master_df, MLM_cols, percentile=jaccard_dissim_top_perc, method="jaccard")
        top_models, _ = mmutils.cluster_representatives(dissim_df, n_clusters=2)
        final_model_set.extend(top_models)
        print(f"\n keeping MLM predictions: {top_models}")

        # Autoregressive models
        # Remove predictions with generally poor predictive behavior on very poor performing mutants
        # more relaxed threshold for bottom percentile since these models are more diverse in task/architecture and not guided by MSAs of like sequences

        # with so few models, we do not incorporate outlier removal, but we check for it regardless
        bottom_jac_df = mmutils.calc_jaccard_matrix(master_df, AR_cols, percentile=0.5, mode="bottom")
        mean_bottom_jac_df = mmutils.calc_mean_jaccard(bottom_jac_df)
        outlier_dict = mmutils.flag_outlier_models(mean_bottom_jac_df, num_stds=1, threshold=0.5)
        print("Any outliers for autoregressive models will be maintained in analysis since there are few to choose from")
        print(outlier_dict)

        dissim_df = mmutils.dissimilarity_top_percentile(master_df, AR_cols, percentile=jaccard_dissim_top_perc, method="jaccard")
        top_models, _ = mmutils.cluster_representatives(dissim_df, n_clusters=2)
        final_model_set.extend(top_models)
        print(f"\n keeping autoregressive predictions: {top_models}")

        # Structure methods
        # Remove predictions generally poor predictive behavior on very poor performing mutants
        # we won't drop structure based methods because there are so few, we will check for outliers though
        bottom_jac_df = mmutils.calc_jaccard_matrix(master_df, structure_cols, percentile=0.5, mode="bottom")
        mean_bottom_jac_df = mmutils.calc_mean_jaccard(bottom_jac_df)
        outlier_dict = mmutils.flag_outlier_models(mean_bottom_jac_df, num_stds=1, threshold=0.5)
        print("Outliers for structure based methods will be maintained in analysis")
        print(outlier_dict)

        dissim_df = mmutils.dissimilarity_top_percentile(master_df, structure_cols, percentile=jaccard_dissim_top_perc, method="jaccard")
        top_models, _ = mmutils.cluster_representatives(dissim_df, n_clusters=2)
        final_model_set.extend(top_models)
        print(f"\n keeping structure based method predictions: {top_models}")
        
    print(f"Final selected models: {final_model_set}")

    ##### CREATE PLOTS FOR FINAL MODEL SET ######## Uses Global Z-score normalization data, not with additional position normalization
    print("Creating analysis plots for final model set...")
    master_df = pd.read_csv(os.path.join(ANALYSIS_DIR, "global_per_model_zscored_master_df.csv"))[ final_model_set +["mutant", "position", ] ]
    missing = [c for c in final_model_set if master_df[c].isna().any()]
    if missing:
        raise ValueError(f"final_model_set columns contain NaN: {missing}. "
                         "Fix or drop these models before selection.")
    corr_mat, _=spearmanr(master_df[final_model_set].to_numpy(), axis =0)
    if np.ndim(corr_mat) == 0:
            corr_mat = np.array([[1.0, corr_mat], [corr_mat, 1.0]])
    save_path = os.path.join(SPEARMAN_FINAL_DIR, "spearmanr_final_models.png")
    mmutils.plot_spearmanr(corr_mat, final_model_set, subtitle="Final Models", savepath=save_path)

    save_path = os.path.join(CLUSTERMAP_FINAL_DIR, "clustermap_final_models.png")
    mmutils.plot_hierarchical_clustering(corr_mat, final_model_set, subtitle="Final Models", savepath=save_path)

    save_path = os.path.join(JACCARD_BOTTOM_FINAL_DIR, "jaccard_bottom_final_models.png")
    bottom_jac_df = mmutils.calc_jaccard_matrix(master_df, final_model_set, percentile=bottom_perc, mode="bottom")
    mmutils.plot_jaccard_matrix(bottom_jac_df, title=f"Final models Jaccard Bottom {bottom_perc} Percentile", savepath=save_path)

    save_path = os.path.join(JACCARD_BOTTOM_FINAL_DIR, f"final_models_jaccard_bottom_{bottom_perc}_mean_bar.png")
    mean_bottom_jac_df = mmutils.calc_mean_jaccard(bottom_jac_df)
    mmutils.plot_mean_jaccard(mean_bottom_jac_df, title=f"Final Models Mean Jaccard Bottom {bottom_perc} Percentile", savepath=save_path)

    save_path = os.path.join(JACCARD_TOP_FINAL_DIR, "jaccard_top_final_models.png")
    top_jac_df = mmutils.calc_jaccard_matrix(master_df, final_model_set, percentile=top_perc, mode="top")
    mmutils.plot_jaccard_matrix(top_jac_df, title=f"Final models Jaccard Top {top_perc} Percentile", savepath=save_path)

    save_path = os.path.join(JACCARD_TOP_FINAL_DIR, f"final_models_jaccard_top_{top_perc}_mean_bar.png")
    mean_top_jac_df = mmutils.calc_mean_jaccard(top_jac_df)
    mmutils.plot_mean_jaccard(mean_top_jac_df, title=f"Final Models Mean Jaccard Top {top_perc} Percentile", savepath=save_path)

    plt.close()

    ##### CREATE SCATTERPLOTS FOR FINAL MODEL SET #########
    print("Creating scatterplots for final model set...")
    # global and position normalized scatterplot
    master_df = pd.read_csv(os.path.join(ANALYSIS_DIR, "global_and_position_per_model_zscored_master_df.csv"))
    master_df = master_df[ final_model_set +["mutant", "position", ] ]
    # pick out score columns (already standardized)
    score_cols = [c for c in master_df.columns if c not in ["mutant", "position"]]

    # reshape into long form (tidy format)
    master_df = master_df.melt(
        id_vars=["mutant", "position"],
        value_vars=score_cols,
        var_name="model",
        value_name="score"
    )

    master_df = mmutils.model_type_metadata(master_df) # label the model types

    # scatter/jitter plot
    plt.figure(figsize=(16,6))
    sns.stripplot(
        data=master_df,
        x="mutant",
        y="score",
        dodge=True,       # separate models
        jitter=True,      # add horizontal jitter so points don't overlap
        alpha=0.7,        # transparency for readability
        size=4,
        hue="class"
    )

    plt.xticks(rotation=90)
    plt.xlabel("Mutation")
    plt.ylabel("Z-scored value")
    plt.title("Per-mutation scores across models (global and position normalized)")
    plt.tight_layout()

    save_path = os.path.join(SCATTERPLOT_DIR, "scatter_plot_final_model_set_global_and_position_norm.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    # global normalized scatterplot, no within position normalization.
    master_df = pd.read_csv(os.path.join(ANALYSIS_DIR, "global_per_model_zscored_master_df.csv"))[ final_model_set +["mutant", "position", ] ]

    score_cols = [c for c in master_df.columns if c not in ["mutant", "position"]]

    # reshape into long form (tidy format)
    master_df = master_df.melt(
        id_vars=["mutant", "position"],
        value_vars=score_cols,
        var_name="model",
        value_name="score"
    )

    master_df = mmutils.model_type_metadata(master_df) # label the model types

    # scatter/jitter plot
    plt.figure(figsize=(16,6))
    sns.stripplot(
        data=master_df,
        x="mutant",
        y="score",
        dodge=True,       # separate models
        jitter=True,      # add horizontal jitter so points don't overlap
        alpha=0.7,        # transparency for readability
        size=4,
        hue="class"
    )

    plt.xticks(rotation=90)
    plt.xlabel("Mutation")
    plt.ylabel("Z-scored value")
    plt.title("Per-mutation scores across models (global normalization only)")
    plt.tight_layout()

    save_path = os.path.join(SCATTERPLOT_DIR, "scatter_plot_final_model_set_global_norm_only.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.close()




    ##### SELECT MUTANTS #######
    print("Selecting single and full mutants for experimental testing...")
    print("Using global z-scored data for selection...not normalizing within position...")

    mutants_to_test = []
    ######## PICK MUTANTS BASED ON STATISTICAL BOUNDS ##########
     # compute statistical bounds for each mutant across all models
    stats_list = []
    for mutant in master_df['mutant'].unique():
        mut_df = master_df[master_df['mutant'] == mutant]
        bound_dict = {'mutant': mutant, 'position': mut_df['position'].values[0]}
        bound_dict.update(mmutils.compute_bounds(mut_df["score"], c=bandit_factor))
        
        stats_list.append(bound_dict)

    agg_predictions_df = pd.DataFrame(stats_list)
    # drop wildtype predictions 
    agg_predictions_df_no_wt = agg_predictions_df[~agg_predictions_df['mutant'].apply(lambda x: x[0] == x[-1])]


    for position in master_df['position'].unique():
        pos_df = agg_predictions_df_no_wt[agg_predictions_df_no_wt['position'] == position]
        for stat in agg_predictions_df_no_wt.columns.drop(['mutant', 'position']).tolist():
            top_mut = pos_df.sort_values(by=stat, ascending=False).reset_index(drop=True).loc[0, 'mutant']
            mutants_to_test.append({"mutant":top_mut, "reason": stat})
            print(f"Position {position} - Top mutant by {stat}: {top_mut}")


    top_dicts, wt_dict = mmutils.top_n_model_pos(master_df, n=4, remove_wt=True)
    print(top_dicts)
    wt_dict = {pos: wt_dict[pos][0] for pos in wt_dict}

    pca_df_list = mmutils.run_pca_on_mutants(top_dicts, add_aa=wt_dict, savedir=PCA_FINAL_DIR, plot=True)

    # select mutants based on PCA clustering for physio-chemical diversity, similarity to wildtype
    for pos, pca_df in pca_df_list:
        wt_res = wt_dict[pos][0]
        # compute pairwise distances between mutations on PCA plot
        dissim_df = pd.DataFrame(
            mmutils.pairwise_distances(pca_df[['PC1','PC2']].values, metric="euclidean"),
            index=pca_df['Amino Acid'],
            columns=pca_df['Amino Acid']
        )
        dissim_df = dissim_df.round(8)
        # cluster mutants based on distances
        reps, sum_df = mmutils.cluster_representatives(dissim_df, n_clusters=4)
        
        # summarize clusters and distances to WT residue
        sum_df = pca_df.merge(sum_df, left_on="Amino Acid", right_on="item", how="left")
        sum_df = sum_df.merge(dissim_df.loc[:, wt_res], left_on="Amino Acid", right_index=True, how="left").rename(columns={wt_res: f"distance_to_{wt_res}"})
        
        sum_df = sum_df.sort_values(by = ["Frequency", f"distance_to_{wt_res}"], ascending=[False, True])
        print(sum_df)
        # append the top two most frequently liked mutants at this position
        top_two_muts = sum_df[sum_df["Amino Acid"] != wt_res]["Amino Acid"].values[0:2]
        for top_mut in top_two_muts:
            mutants_to_test.append({"mutant" : f"{wt_res}{pos}{top_mut}", "reason": "top 4 across all models"})
            print(f"Position {pos} - Selected mutant: {wt_res}{pos}{top_mut}")


        # pick most similar physio-chemical mutant to WT residue
        physio_chem_mut = sum_df[sum_df["Amino Acid"] != wt_res].sort_values(by=f"distance_to_{wt_res}", ascending=True)["Amino Acid"].values[0]
        print(f"Position {pos} - Most similar physio-chemical mutant to WT residue is: {physio_chem_mut}")
        mutants_to_test.append({"mutant" : f"{wt_res}{pos}{physio_chem_mut}", "reason": "similar physio-chem to wt"})

        
        # sort by cluster, and then by frequency, and then by mean distance to center of cluster (provides most frequent and central member of each cluster)
        sum_df = sum_df.sort_values(by=["cluster", "Frequency", "mean_distance_in_cluster"], ascending=[True, False, True])
        
        wt_cluster_id = sum_df[sum_df["Amino Acid"] == wt_res]["cluster"].values[0]
        sum_df = sum_df[(sum_df["cluster"] != wt_cluster_id) & (sum_df["Frequency"] >= 4) & (sum_df["Amino Acid"] != wt_res)].drop_duplicates(subset=["cluster"])
        diverse_extra = sum_df.sort_values(by=f"distance_to_{wt_res}", ascending=False)["Amino Acid"]
        for div_ex in diverse_extra:
            mutants_to_test.append({"mutant" : f"{wt_res}{pos}{div_ex}", "reason": "diverse from wt"})
        
        print(f"Position {pos} - Most representative and diverse mutant to WT residue is: {diverse_extra.values}")
    
    
    
    ####### PICK FULL MUTANT CANDIDATES #########
    #Full mutant by model
    master_df = pd.read_csv(os.path.join(ANALYSIS_DIR, "global_per_model_zscored_master_df.csv"))

    score_cols = master_df.columns.tolist()
    score_cols = [c for c in score_cols if c not in ["mutant", "position"]]

    full_mut_list = []

    # for each model (regardless of whether it was used in the final model set), pick the highest scoring mutation at each position
    for col in score_cols:
        muts_by_model = []
        if master_df[col].isna().all():
            print(f"Warning: skipping full-mutant selection for {col}, all predictions are NaN.")
            continue
        for position in master_df['position'].unique():
            pos_df = master_df[master_df['position'] == position]
            # make sure it doesn't pick the wildtype mutation
            pos_df = pos_df[~pos_df['mutant'].apply(lambda x: x[0] == x[-1])]
            top_mut = pos_df.sort_values(by=col, ascending=False).reset_index(drop=True).loc[0, 'mutant']
            muts_by_model.append(top_mut)
        
        full_mut_list.append({"reason": col, "mutant": tuple(muts_by_model)})

    # mutant based on ranking consensus of the final model set on a per postition basis
    master_rank_df = pd.read_csv(os.path.join(ANALYSIS_DIR, "position_per_model_ranked_master_df.csv"))
    master_rank_df = master_rank_df[master_rank_df["mutant"].apply(lambda x: x[0] != x[-1])]
    master_rank_df = master_rank_df.set_index("mutant")
    master_rank_df["summed_score"] = master_rank_df[final_model_set].sum(axis=1)
    muts_by_model = master_rank_df.groupby("position")["summed_score"].idxmax().values.tolist()
    full_mut_list.append({"reason": "consensus_top_ranked", "mutant": tuple(muts_by_model)})

    # mutant based on ranking conensus at global level on the final model set
    master_global_rank_df = pd.read_csv(os.path.join(ANALYSIS_DIR, "global_per_model_ranked_master_df.csv"))
    master_global_rank_df = master_global_rank_df[master_global_rank_df["mutant"].apply(lambda x: x[0] != x[-1])]
    master_global_rank_df = master_global_rank_df.set_index("mutant")
    master_global_rank_df["summed_score"] = master_global_rank_df[final_model_set].sum(axis=1)
    muts_by_model = master_global_rank_df.groupby("position")["summed_score"].idxmax().values.tolist()
    full_mut_list.append({"reason": "global_consensus_top_ranked", "mutant": tuple(muts_by_model)})

    # by statistic
    for col in ['mean', 'ucb_ci', 'lcb_ci', 'ucb_bandit','lcb_bandit']:
        agg_predictions_df_no_wt = agg_predictions_df[~agg_predictions_df['mutant'].apply(lambda x: x[0] == x[-1])]
        muts_by_model = []
        for position in agg_predictions_df_no_wt['position'].unique():
            pos_df = agg_predictions_df_no_wt[agg_predictions_df_no_wt['position'] == position]
            top_mut = pos_df.sort_values(by=col, ascending=False).reset_index(drop=True).loc[0, 'mutant']
            muts_by_model.append(top_mut)
        
        full_mut_list.append({"reason": f"statistic_{col}", "mutant": tuple(muts_by_model)})

    # all leucine mutations --> easiest rational case
    full_mut_list.append({"reason": "all_leucine", "mutant": tuple([f"M{pos}L" for pos in master_rank_df['position'].unique()])}    )
    full_mut_df = pd.DataFrame(full_mut_list)
    full_mut_df = full_mut_df.groupby("mutant", as_index = False)["reason"].apply(lambda x: ",".join(x))


    # convert the model column to a list of models
    full_mut_df["reason"] = full_mut_df["reason"].apply(lambda x: x.split(","))

    for index, row in full_mut_df.iterrows():
        if set(row["reason"]).intersection(set(final_model_set)):
            full_mut_df.at[index, "in_final_model_set"] = True
        else:
            full_mut_df.at[index, "in_final_model_set"] = False


    full_mut_df.to_csv(os.path.join(ANALYSIS_DIR, "final_full_mutant_selections.csv"), index=False)


    ##### COMPILE ALL SINGLE MUTANT CANDIDATES ########
    
    single_mut_df = pd.DataFrame(mutants_to_test).groupby("mutant", as_index=False)["reason"].apply(lambda x: ",".join(x))
    
    # add single mutations from full predictions of models in final set
    single_muts_from_full_predictions = set([mut for tpl in full_mut_df[full_mut_df["in_final_model_set"]]["mutant"].tolist() for mut in tpl])
    single_muts_from_full_predictions_df = pd.DataFrame({"mutant": list(single_muts_from_full_predictions), "reason": "from full predictions of models in final set"})
    single_mut_df = pd.concat([single_muts_from_full_predictions_df, single_mut_df], axis=0).groupby("mutant", as_index=False)["reason"].apply(lambda x: ",".join(x))
    single_mut_df["mutant"] = single_mut_df["mutant"].apply(lambda x: (x,))
    single_mut_df["reason"] = single_mut_df["reason"].apply(lambda x: x.split(","))
    single_mut_df.to_csv(os.path.join(ANALYSIS_DIR, "final_single_mutant_selections.csv"), index=False)

    single_mut_df["mutant_type"] = "single"
    full_mut_df["mutant_type"] = "full"

    
    ### Combine all final mutant selections 
    combined_df = pd.concat([single_mut_df, full_mut_df], axis=0).reset_index(drop=True)

    for index, row in combined_df.iterrows():
        mut_list = [ i for i in row['mutant']]

        mut_nt = muteme_obj.generate_variant(mut_list)[0]
        mut_aa = Seq(mut_nt).translate(to_stop=True)

        combined_df.at[index, 'mut_nt_seq'] = mut_nt
        combined_df.at[index, 'mut_aa_seq'] = str(mut_aa)
        
        if check_mutation(str(muteme_obj.seq), str(mut_aa)) != row['mutant']:
            combined_df.at[index, 'qc_error'] = "mutation_incorrect"
        else:
            combined_df.at[index, 'qc_error'] = ""


        # if list is not empty, then there are out of frame atgs
        if muteme_obj.find_out_of_frame_list(mut_nt):
          
            combined_df.at[index, 'qc_error'] += ",out_of_frame_atg"

    combined_df.to_csv(os.path.join(ANALYSIS_DIR, "final_combined_mutant_selections.csv"), index=False)
    return combined_df



        

