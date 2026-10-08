import sys
import os
import subprocess
import Bio
from Bio import SeqIO
import Bio.Seq

from aaindex import aaindex1
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import pairwise_distances

import pandas as pd
import numpy as np

import seaborn as sns
import re
from scipy.stats import spearmanr
from scipy.spatial.distance import squareform
from scipy.cluster import hierarchy
from matplotlib import pyplot as plt
from scipy.cluster.hierarchy import fcluster
from scipy.stats import norm

import shutil

def model_type_metadata(df):
    """
    Label each model with its model family and class. This is a hardcoded
    implementation and can break if naming conventions are changed.

    Matches substrings of the ``model`` column to assign a ``class`` (for example
    "structure", "autoregressive", "MLM", "MSA") and a canonical ``model_name``.
    Models that match no known pattern get ``class="unknown"`` and keep their
    original name.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain a ``model`` column with one model identifier per row.

    Returns
    -------
    pd.DataFrame
        Copy of ``df`` with ``class`` and ``model_name`` columns added.
    """
    df= df.copy()
    for index, row in df.iterrows():
        if "mpnn" in row["model"]:
            df.at[index, "class"] = "structure"
            if "ligand" in row["model"]:
                df.at[index, "model_name"] = "ligand_mpnn"
            elif "ddg" in row["model"]:
                df.at[index, "model_name"] = "protein_mpnn_ddg"
            elif "protein" in row["model"]:
                df.at[index, "model_name"] = "protein_mpnn"
            else:
                df.at[index, "model_name"] = "unknown"

        elif "neg_ddg" in row["model"]:
            df.at[index, "class"] = "structure"
            df.at[index, "model_name"] = "rosetta_ddg"
            
        elif "no_retrieval" in row["model"]:
            df.at[index, "class"] = "autoregressive"
            df.at[index, "model_name"] = "tranception_no_retrieval"

        elif "progen" in row["model"]:
            df.at[index, "class"] = "autoregressive"
            df.at[index, "model_name"] = "progen2"

        elif "glm2" in row["model"]:
            df.at[index, "class"] = "MLM"
            df.at[index, "model_name"] = "glm2"

        elif "esmc" in row["model"]:
            df.at[index, "class"] = "MLM"
            df.at[index, "model_name"] = "esmc"
        
        elif "msa1b" in row["model"]:
            df.at[index, "class"] = "MSA"
            df.at[index, "model_name"] = "esm1b_msa"

        elif "retrieval_0." in row["model"]:
            df.at[index, "class"] = "MSA + Autoregressive"
            df.at[index, "model_name"] = "tranception_msa"

        else:
            df.at[index, "class"] = "unknown"
            df.at[index, "model_name"] = row["model"]
        
    return df

def plot_spearmanr(corr_mat, model_columns, subtitle="", savepath=None, ):
    """
    Plot a heatmap of pairwise Spearman rank correlations between models.

    Parameters
    ----------
    corr_mat : np.ndarray or pd.DataFrame
        Square matrix of Spearman correlations between models, ordered as in ``model_columns``.
    model_columns : list of str
        Model names used as x and y tick labels.
    subtitle : str, optional
        Appended to the plot title, by default "".
    savepath : str, optional
        If given, save the figure to this path and close it, by default None.

    Returns
    -------
    matplotlib.figure.Figure
        The figure containing the heatmap.
    """

    # Create the heatmap
    fig = plt.figure(figsize=(2*len(model_columns), 1*len(model_columns)))
    sns.heatmap(corr_mat, annot=True, fmt=".2f", cmap="inferno",
           xticklabels=model_columns, yticklabels=model_columns)
    plt.title(f"Spearman Rank Correlation: {subtitle}")
    if savepath:
        fig.savefig(savepath, bbox_inches="tight")
        plt.close(fig)   # prevent it from displaying in the notebook
    return fig

def calc_dissimilarity_mat(corr_mat):
    """
    Convert a correlation matrix to a dissimilarity matrix.

    Parameters
    ----------
    corr_mat : np.ndarray or pd.DataFrame
        Square matrix of Spearman correlations between models.

    Returns
    -------
    np.ndarray or pd.DataFrame
        Dissimilarity matrix, computed as ``1 - abs(corr_mat)``.
    """
    corr_mat_diag = corr_mat.copy()
    dissimilarity = 1 - np.abs(corr_mat_diag) 
    return dissimilarity

def plot_hierarchical_clustering(corr_mat, model_columns, subtitle="", savepath=None):
    """
    Cluster models by dissimilarity and plot the clustermap.

    Hierarchical clustering uses average linkage on the dissimilarity
    ``1 - abs(corr_mat)``, computed from Spearman correlations.

    Parameters
    ----------
    corr_mat : np.ndarray or pd.DataFrame
        Square matrix of Spearman correlations between models, ordered as in ``model_columns``.
    model_columns : list of str
        Model names used as tick labels. Requires at least two models.
    subtitle : str, optional
        Appended to the plot title, by default "".
    savepath : str, optional
        If given, save the figure to this path and close it, by default None.

    Returns
    -------
    seaborn.matrix.ClusterGrid
        The clustermap object.
    """
    
    corr_mat_diag = corr_mat.copy()
    dissimilarity = 1 - np.abs(corr_mat_diag) 

    condensed_dissimilarity = squareform(dissimilarity, checks=False)

    # Perform hierarchical clustering
    linkage = hierarchy.linkage(condensed_dissimilarity, method='average')

    g = sns.clustermap(dissimilarity, 
                    row_linkage=linkage,
                    col_linkage=linkage,
                    cmap="mako", 
                    figsize=(2*len(model_columns), 1*len(model_columns)),
                    xticklabels=model_columns,
                    yticklabels=model_columns,
                    )
    g.ax_heatmap.set_xticklabels(g.ax_heatmap.get_xticklabels(), fontsize=12)
    g.ax_heatmap.set_yticklabels(g.ax_heatmap.get_yticklabels(), fontsize=20)
    plt.suptitle("Clustermap of Model Dissimilarities", y=1.02)
    if savepath:
        g.savefig(savepath, bbox_inches="tight")
        plt.close(g.fig)   # 🔑 closes the figure so it doesn't render in notebook
    return g

def calc_jaccard_matrix(df, model_columns, percentile=0.25, mode="bottom"):
    """
    Compute Jaccard similarity matrix between models for top/bottom x% of mutants,
    using rank-based selection (ensures equal set sizes).

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing predictions with a 'mutant' column.
    model_columns : list of str
        Columns corresponding to different models.
    percentile : float, optional (default=0.25)
        Fraction (0–1) of mutants to keep.
        - If mode="bottom", 0.25 means bottom 25%.
        - If mode="top", 0.25 means top 25%.
    mode : str, optional (default="bottom")
        Whether to select "bottom" or "top" percentile.

    Returns
    -------
    pd.DataFrame
        Square dataframe (len(model_columns) x len(model_columns)) with
        Jaccard overlaps between each pair of models.
    """
    n = int(len(df) * percentile)
    if n == 0:
        raise ValueError("Percentile too small for dataset size, no mutants selected.")

    count_mat = np.zeros((len(model_columns), len(model_columns)))

    for i, col1 in enumerate(model_columns):
        for j, col2 in enumerate(model_columns):
            if mode == "bottom":
                set1 = set(df.nsmallest(n, col1)["mutant"])
                set2 = set(df.nsmallest(n, col2)["mutant"])
            elif mode == "top":
                set1 = set(df.nlargest(n, col1)["mutant"])
                set2 = set(df.nlargest(n, col2)["mutant"])
            else:
                raise ValueError("mode must be 'top' or 'bottom'")

            common = set1 & set2
            union = set1 | set2
            count_mat[i, j] = len(common) / len(union) if union else 0

    return pd.DataFrame(count_mat, index=model_columns, columns=model_columns)

def calc_mean_jaccard(jaccard_df):
    """
    Calculate mean Jaccard overlap per model from a Jaccard similarity matrix.

    Parameters
    ----------
    jaccard_df : pd.DataFrame
        Square dataframe of Jaccard overlaps (models x models).

    Returns
    -------
    pd.Series
        Mean Jaccard overlap for each model, indexed by model name.
    """
    mat = jaccard_df.to_numpy().astype(float).copy()
    
    # Ignore self-comparisons (diagonal)
    np.fill_diagonal(mat, np.nan)
    
    # Mean across rows, ignoring NaN diagonal
    mean_overlaps = np.nanmean(mat, axis=1)
    
    return pd.Series(mean_overlaps, index=jaccard_df.index, name="mean_jaccard")

def plot_jaccard_matrix(jaccard_df, title="", savepath=None):
    """
    Plot a heatmap of the Jaccard similarity matrix.

    Parameters
    ----------
    jaccard_df : pd.DataFrame
        Square dataframe of Jaccard overlaps.
    title : str, optional
        Title for the plot.
    savepath : str, optional
        If provided, save the plot instead of displaying it.

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, ax = plt.subplots(figsize=(2*len(jaccard_df), len(jaccard_df)))
    sns.heatmap(jaccard_df, annot=True, fmt=".2f", cmap="inferno",
                xticklabels=jaccard_df.columns, yticklabels=jaccard_df.index,
                ax=ax)
    ax.set_title(title)

    if savepath:
        fig.savefig(savepath, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()
    return fig

def plot_mean_jaccard(mean_jaccard_series, title="Mean Jaccard Overlap", savepath=None):
    """
    Plot mean Jaccard overlap per model as a bar plot.

    Parameters
    ----------
    mean_jaccard_series : pd.Series
        Series of mean Jaccard overlaps, indexed by model name.
    title : str, optional
        Plot title.
    savepath : str, optional
        If provided, save the figure instead of showing it.

    Returns
        -------
        matplotlib.figure.Figure
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x=mean_jaccard_series.index, y=mean_jaccard_series.values, ax=ax,)

    ax.set_ylabel("Mean Jaccard Overlap")
    ax.set_xlabel("Model")
    ax.set_ylim(0, 1)
    ax.set_title(title)
    plt.xticks(rotation=45, ha="right")

    if savepath:
        fig.savefig(savepath, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()
    return fig

def flag_outlier_models(mean_jaccard_series, num_stds=None, threshold=None):
    """
    Flag models with unusually low mean Jaccard overlap compared to the rest of the model corpus.

    A model is flagged if its mean overlap is below ``threshold``, below
    ``mean - num_stds * std``, or both when both are given.

    Parameters
    ----------
    mean_jaccard_series : pd.Series
        Mean Jaccard overlap per model, indexed by model name.
    num_stds : float, optional
        Flag models more than this many sample standard deviations below the mean.
    threshold : float, optional
        Flag models with mean overlap below this value.

    Returns
    -------
    dict
        ``"outliers"``: dict mapping flagged model names to their mean overlap,
        sorted ascending. ``"stats"``: dict with the thresholds and statistics used.

    Raises
    ------
    ValueError
        If neither ``num_stds`` nor ``threshold`` is given.
    """

    if threshold is None and num_stds is None:
        raise ValueError("Must provide either threshold or num_stds to flag outliers.")
    
    elif threshold is not None and num_stds is None:
        outliers = mean_jaccard_series[mean_jaccard_series < threshold]
        return {
            "outliers": outliers.sort_values().to_dict(),
            "stats": {"threshold": threshold}
        }
    elif threshold is None and num_stds is not None:
        mean_val = mean_jaccard_series.mean()
        std_val = mean_jaccard_series.std()
        
        cutoff = mean_val - num_stds * std_val
        outliers = mean_jaccard_series[mean_jaccard_series < cutoff]
        
        return {
            "outliers": outliers.sort_values().to_dict(),
            "stats": {"mean": mean_val, "std": std_val, "cutoff": cutoff}
        }
    elif threshold is not None and num_stds is not None:
        # identify potential outliers that are below the threshold
        # and then identify if they are also below the std-based cutoff
        outliers_thresh = mean_jaccard_series[mean_jaccard_series < threshold]

        mean_val = mean_jaccard_series.mean()
        std_val = mean_jaccard_series.std()
        
        cutoff = mean_val - num_stds * std_val
        outliers_std = mean_jaccard_series[mean_jaccard_series < cutoff]

        combined_outliers = outliers_thresh.index.intersection(outliers_std.index)
        combined_outliers = mean_jaccard_series.loc[combined_outliers].sort_values().to_dict()
        return {
            "outliers": combined_outliers,
            "stats": {"mean": mean_val, "std": std_val, "cutoff": cutoff, "threshold": threshold}
        }


def dissimilarity_top_percentile(df, model_columns, percentile=0.25, method="spearman"):
    """
    Compute pairwise model dissimilarity from per-position top-mutant overlap or rank correlation.

    For each position, the top ``percentile`` of mutants is selected per model. The
    dissimilarity is ``1 - Jaccard`` on those sets, or ``1 - Spearman`` on all mutants
    at that position, averaged across positions.

    Parameters
    ----------
    df : pd.DataFrame
        Must have columns ``"mutant"``, ``"position"``, and one column per model in
        ``model_columns``. Wild-type rows are ranked like any other mutant.
    model_columns : list of str
        Model columns to compare.
    percentile : float, optional
        Fraction of mutants per position kept for the Jaccard method, by default 0.25.
    method : {"spearman", "jaccard"}, optional
        Dissimilarity measure, by default "spearman".

    Returns
    -------
    pd.DataFrame
        Square dissimilarity matrix indexed by ``model_columns``.
    """
    # get number of mutants to keep per position
    grouped = df.groupby("position")
    n_keep = lambda g: max(1, int(len(g) * percentile))

    dissim = np.zeros((len(model_columns), len(model_columns)))

    for i, m1 in enumerate(model_columns):
        for j, m2 in enumerate(model_columns):
            if i == j:
                continue
            overlaps = []
            for _, g in grouped:
                n = n_keep(g)
                top1 = set(g.nlargest(n, m1)["mutant"])
                top2 = set(g.nlargest(n, m2)["mutant"])
                if method == "jaccard":
                    score = 1 - (len(top1 & top2) / len(top1 | top2))
                elif method == "spearman":
                    rho, _ = spearmanr(g[m1], g[m2])
                    score = 1 - rho
                overlaps.append(score)
            dissim[i, j] = np.nanmean(overlaps)
    
    return pd.DataFrame(dissim, index=model_columns, columns=model_columns)

def cluster_representatives(dissim_df, n_clusters=2, method="distance"):
    """
    Cluster models hierarchically and pick a medoid representative per cluster.

    Uses average linkage on ``dissim_df``. With ``method="distance"`` the tree is
    cut at the height between the merges that produce ``n_clusters`` and
    ``n_clusters - 1`` clusters, so the count can differ if merge heights tie.

    Parameters
    ----------
    dissim_df : pd.DataFrame
        Square dissimilarity matrix (models x models).
    n_clusters : int, optional
        Number of clusters to form, by default 2.
    method : {"distance", "maxclust"}, optional
        How to cut the tree, by default "distance".

    Returns
    -------
    representatives : list
        Medoid model per cluster.
    cluster_df : pd.DataFrame
        Columns ``"item"``, ``"cluster"``, and ``"mean_distance_in_cluster"``, one row
        per model. The mean includes the zero self-distance.
    """

    if len(dissim_df) <= n_clusters:
        representatives = list(dissim_df.index)
        cluster_df = pd.DataFrame({
            "item": dissim_df.index,
            "cluster": range(1, len(dissim_df) + 1),
            "mean_distance_in_cluster": 0.0
        })
        return representatives, cluster_df

    # Hierarchical clustering
    condensed = squareform(dissim_df.values, checks=True)
    Z = hierarchy.linkage(condensed, method="average")

    if method == "distance":
        cut_height = (Z[-n_clusters, 2] + Z[-(n_clusters - 1), 2]) / 2
        labels = fcluster(Z, t=cut_height, criterion="distance")
    
    elif method == "maxclust":
        labels = fcluster(Z, t=n_clusters, criterion="maxclust")
    
    representatives = []
    cluster_rows = []
    
    for cluster_id in np.unique(labels):
        members = dissim_df.index[labels == cluster_id]
        if len(members) == 0:
            continue
        
        if len(members) == 1:
            rep = members[0]
        else:
            # average distance within cluster (medoid)
            sub = dissim_df.loc[members, members].mean(axis=1)
            rep = sub.idxmin()
        
        representatives.append(rep)
        
        # store distances for all members
        for m in members:
            mean_dist = dissim_df.loc[m, members].mean()
            cluster_rows.append((m, cluster_id, mean_dist))
    
    cluster_df = pd.DataFrame(cluster_rows, columns=["item", "cluster", "mean_distance_in_cluster"])
    return representatives, cluster_df

def compute_bounds(values, alpha=0.05, c=1.0):
    """
    Compute mean and upper/lower bounds across model predictions for one mutation.

    Two kinds of bounds are returned. The ``ci`` bounds are a confidence interval
    for the mean, ``mean ± z * std / sqrt(n)``, with ``z`` set by ``alpha``. The
    ``bandit`` bounds are an exploration band, ``mean ± c * std``, which reflects
    the spread of the predictions rather than the uncertainty in their mean.

    Parameters
    ----------
    values : array-like of float
        Predictions from different models for the same mutation. Must contain at
        least two values; NaN values are not allowed.
    alpha : float, optional
        Significance level for the confidence interval. The default 0.05 gives a
        95% interval.
    c : float, optional
        Multiplier on the standard deviation for the bandit bounds, by default 1.0.

    Returns
    -------
    dict
        ``"mean"``: mean of ``values``.
        ``"ucb_ci"``, ``"lcb_ci"``: upper and lower confidence-interval bounds.
        ``"ucb_bandit"``, ``"lcb_bandit"``: upper and lower bandit bounds.

    Raises
    ------
    ValueError
        If ``values`` has fewer than two entries.
    """
    values = np.asarray(values, dtype=float)
    mean = np.mean(values)
    std = np.std(values, ddof=1)
    n = len(values)

    se = std / np.sqrt(n)
    z = norm.ppf(1 - alpha/2)
    margin_ci = z * se

    margin_bandit = c * std

    
    return {
        "mean": mean,
        "ucb_ci": mean + margin_ci,
        "lcb_ci": mean - margin_ci,
        "ucb_bandit": mean + margin_bandit,
        "lcb_bandit": mean - margin_bandit

    }


# prep the aadindex data for use in plotting.
dict_list = []
for cat in aaindex1.categories:
    dict_list.append(aaindex1[cat].values)
    
aaindex1_df = pd.DataFrame(dict_list)

aaindex1_df = aaindex1_df.drop(columns = ["-"])
aaindex1_mat = aaindex1_df.to_numpy()

aaindex1_mat = aaindex1_mat.transpose()
scaler = StandardScaler()
aaindex1_mat = scaler.fit_transform(aaindex1_mat)

aa_list = aaindex1_df.columns.tolist()

aa_dict = {}
for i in range(0,20):
    aa_dict[aa_list[i]] = i

aa_size_dict = aaindex1["BIGC670101"].values.copy()

sizes = [aa_size_dict[aa] for aa in aa_size_dict]

for aa in aa_size_dict:
    aa_size_dict[aa] = np.exp((aa_size_dict[aa])/(max(sizes))*5)

aa_prop_dict = aaindex1["ZIMJ680104"].values.copy()

values = [aa_prop_dict[aa] for aa in aa_prop_dict]

aa_polar_dict = {}

for aa in aa_size_dict:
    aa_polar_dict[aa] = aa_prop_dict[aa] #np.exp((aa_prop_dict[aa])/(max(values))*5)

aa_polar_dict.pop('-')

def top_n_model_pos(df, n, remove_wt=False):
    """
    Count how often each mutant ranks in the top ``n`` of any model, per position.

    For each position, takes the top ``n`` mutants by score from each model and
    counts, for every mutant, how many models include it.

    Parameters
    ----------
    df : pd.DataFrame
        Must have columns ``"mutant"``, ``"position"``, ``"model"``, and ``"score"``.
    n : int
        Number of top mutants to take from each model.
    remove_wt : bool, optional
        If True, exclude wild-type mutants from the counts, by default False.

    Returns
    -------
    mutant_count_by_pos : dict
        Maps each position to a dict of mutant -> model count, sorted by count descending.
    wt_residues : dict
        Maps each position to its wild-type mutant string, for example ``"A14A"``.
    """
    mutant_count_by_pos = {}
    models_list = df["model"].unique().tolist()
    wt_residues = {}
    # over each position
    for pos in df["position"].sort_values(ascending=True).unique():
        pos_df = df[df["position"] == pos]
        # get wildtype residue for the position
        wt_mut = pos_df[pos_df['mutant'].apply(lambda x: x[0] == x[-1])]["mutant"].values[0]
        wt_residues[int(pos)] = wt_mut
        if remove_wt:
            pos_df = pos_df[~pos_df['mutant'].apply(lambda x: x[0] == x[-1])]

        pos_lib = []
        # for each model, get top n mutants
        for model in models_list:
            model_df = pos_df[pos_df["model"] == model].sort_values(by="score", ascending=False).reset_index(drop=True)
            pos_lib = pos_lib + model_df.head(n)["mutant"].tolist()
        
        # unique mutants for the position in top n of any model
        set_mut = set(pos_lib)

        # count occurrences of each mutant in top n across models
        mut_count_dict = {}
        for i in set_mut:
            mut_count_dict[i] = 0
        
        # tally counts
        for i in pos_lib:
            mut_count_dict[i] += 1
        
        mut_count_dict = dict(sorted(mut_count_dict.items(), key=lambda item: item[1], reverse=True))
        mutant_count_by_pos[int(pos)] = mut_count_dict

    return  mutant_count_by_pos, wt_residues

def pca_plot(mat, aa_list, count_list, property_dict_1, property_dict_2, title, plot=False, savepath=None):
    """
    Project amino acid property profiles to 2D with PCA and optionally plot them.

    Each point is one amino acid. Marker size comes from ``property_dict_1`` and
    marker color from ``property_dict_2``. The PCA is fit only on the amino acids
    passed in, so the axes differ between calls and should not be compared across
    positions.

    Parameters
    ----------
    mat : np.ndarray
        Standardized property profiles, one row per amino acid in ``aa_list``.
        Requires at least two rows.
    aa_list : list of str
        One-letter amino acid codes, in the same order as the rows of ``mat``.
    count_list : list of int
        Count to annotate each amino acid with, such as how many models ranked it.
    property_dict_1 : dict
        Maps amino acid code to the value used for marker size.
    property_dict_2 : dict
        Maps amino acid code to the value used for marker color.
    title : str
        Plot title.
    plot : bool, optional
        If True, draw the plot, by default False.
    savepath : str, optional
        If given, save the plot to this path, by default None.

    Returns
    -------
    pd.DataFrame
        One row per amino acid with columns ``PC1``, ``PC2``, ``Amino Acid``,
        ``Frequency``, ``Property 1``, and ``Property 2``.
    """
    pca = PCA(n_components=2)  # Reduce to 2 principal components
    principal_components = pca.fit_transform(mat)
    property_1_list = [property_dict_1[aa] for aa in aa_list]
    property_2_list = [property_dict_2[aa] for aa in aa_list]
    df_pca = pd.DataFrame(data=principal_components, columns=['PC1', 'PC2'])
    df_pca['Amino Acid'] = aa_list
    df_pca['Frequency'] = count_list 
    df_pca["Property 1"] = property_1_list
    df_pca["Property 2"] = property_2_list

    if plot:
        # Plot PCA results
        plt.figure(figsize=(12, 10))
        scatter = plt.scatter(df_pca['PC1'], df_pca['PC2'], c=df_pca['Property 2'], cmap='viridis', vmin=2, vmax=11, edgecolors="k", s=df_pca["Property 1"])
        plt.title(title)
        cbar = plt.colorbar(scatter)
        cbar.set_label('Property 2 of Amino Acid')
        # Annotate amino acids on the plot
        for i, (aa,ct) in enumerate(zip(aa_list, count_list)):
            txt = f"{aa}, {ct}"
            plt.annotate(txt, (df_pca['PC1'][i], df_pca['PC2'][i]), fontsize=12)

        if savepath:
            plt.savefig(savepath, bbox_inches="tight")

        plt.close()
    return df_pca


def run_pca_on_mutants(mutant_count_by_pos, add_aa=None, plot=False, savedir=None):
    """
    Run PCA on the amino acid profiles of the mutants at each position.

    For each position, the amino acids in ``mutant_count_by_pos`` are projected to
    2D with ``pca_plot``. The PCA is fit separately for each position.

    Parameters
    ----------
    mutant_count_by_pos : dict
        Maps each position to a dict of mutant string -> count, as returned by
        ``top_n_model_pos``. The amino acid is the last character of each mutant.
    add_aa : dict, optional
        Maps each position to a one-letter amino acid code (for example, the wild
        type) that is added to the plot with a count of 0 if it isn't already
        present. Every position in ``mutant_count_by_pos`` must have an entry.
        By default None.
    plot : bool, optional
        If True, draw the plots. By default False.
    savedir : str, optional
        If given, save one ``pca_position_<pos>.png`` per position in this
        directory. Saving only happens when ``plot`` is True. By default None.

    Returns
    -------
    list of tuple
        ``(position, df_pca)`` for each position, where ``df_pca`` is the DataFrame
        returned by ``pca_plot``.
    """
    pca_df_list = []
    for pos in mutant_count_by_pos:
        mutants = [key for key in mutant_count_by_pos[pos]]
        counts = [mutant_count_by_pos[pos][key] for key in mutant_count_by_pos[pos]]
        position = pos
        num_muts = len(counts)
        aa_to_consider = [m[-1] for m in mutants]
        
        if add_aa is not None:
            if add_aa[pos] not in aa_to_consider:
                aa_to_consider.append(add_aa[pos])
                counts.append(0)
        
        aa_index = [aa_dict[aa] for aa in aa_to_consider]

        pca_mat = aaindex1_mat[aa_index]

        if savedir is not None:
            savepath = os.path.join(savedir, f"pca_position_{position}.png")

        df_pca = pca_plot(pca_mat, aa_to_consider, counts, aa_size_dict, aa_polar_dict, title=f"Position {position}: {num_muts} mutants ", plot=plot, savepath=savepath)
        
        pca_df_list.append((pos, df_pca))
    return pca_df_list

