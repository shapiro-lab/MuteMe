"""Compare a containerized demo run against the committed demo outputs.

Columns are judged by one of three standards, because not every arm in this
pipeline is deterministic:

deterministic
    Value comparison against a tolerance. CPU float reduction order changes
    the last digits, so bit-identity is not the standard; the measured ESM-C
    noise floor was 5.15e-05, hence a 1e-03 band.

stochastic
    LigandMPNN, all ProteinMPNN arms and Rosetta cartesian_ddg each draw a
    random seed: `score.py` never passes `--seed` and its default 0 is falsy,
    and the Rosetta command line sets neither `-run:constant_seed` nor
    `-run:jran`. These cannot be value-matched even in principle, so they are
    judged on Spearman rank correlation instead.

expected_change
    Columns whose committed values are known to be wrong, where a difference
    is the correct outcome rather than a regression. The demo's Tranception
    runs predate the MSA width guard and were scored against a focus-trimmed
    MSA while declaring full-length coordinates.

Usage
-----
    python compare_runs.py --reference <dir> --candidate <dir> --out <md>
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

TOLERANCE = 1e-3
RANK_FLOOR = 0.95

# Unseeded arms only. LigandMPNN and the ProteinMPNN monomer arm both go
# through LigandMPNN score.py, which never passes --seed (its default 0 is
# falsy), and the Rosetta command line sets neither -run:constant_seed nor
# -run:jran. ProteinMPNN-ddG is deliberately NOT here: that arm passes
# --seed 42, so protein_mpnn_logit_difference{,_ddg} are deterministic.
# "rosetta/" catches the raw `ddg` column in rosetta/prediction.csv. It is the
# same unseeded quantity as neg_ddg -- neg_ddg = -ddg, one sign flip at
# parse_cart_ddg.py:86 -- but the bare name "ddg" matches no marker, so it was
# being judged deterministic against a 1e-3 tolerance and failed at 1.795 REU
# while neg_ddg passed on rank beside it. Matching the arm by path rather than
# by column name keeps the two consistent and cannot catch
# protein_mpnn_logit_difference_ddg, which does pass --seed 42.
STOCHASTIC_MARKERS = ("ligand_mpnn", "protein_mpnn_monomer", "neg_ddg", "rosetta/")
# "full_mask" alone was too broad here. The only full mask column with a known
# problem is esmc_600m_full_mask_marginal, whose generating code was deleted and
# which is not in the committed master table at all. The five
# esm_msa1b_*_full_mask_marginal columns are ordinary deterministic columns, and
# matching them on "full_mask" would have let a real regression in any of them
# report as "changed as expected".
EXPECTED_CHANGE_MARKERS = ("Tranception", "esmc_600m_full_mask")


def classify(column):
    """Returns the comparison standard for a column.

    Parameters
    ----------
    column : str

    Returns
    -------
    str
        One of "stochastic", "expected_change", "deterministic".
    """
    if any(marker in column for marker in STOCHASTIC_MARKERS):
        return "stochastic"
    if any(marker in column for marker in EXPECTED_CHANGE_MARKERS):
        return "expected_change"
    return "deterministic"


def compare(reference_df, candidate_df):
    """Compares every shared numeric column.

    Returns
    -------
    pandas.DataFrame
        One row per column, with the verdict.
    """
    merged = reference_df.merge(candidate_df, on="mutant", suffixes=("_ref", "_cand"))
    rows = []

    shared = [c for c in reference_df.columns
              if c != "mutant" and c in candidate_df.columns]

    for column in shared:
        ref = numeric(merged[f"{column}_ref"])
        cand = numeric(merged[f"{column}_cand"])
        both = ref.notna() & cand.notna()

        if both.sum() == 0:
            rows.append({"column": column, "standard": classify(column),
                         "n": 0, "max_abs_diff": np.nan, "spearman": np.nan,
                         "verdict": "NO OVERLAP"})
            continue

        ref, cand = ref[both], cand[both]
        max_diff = float((cand - ref).abs().max())
        rho = float(spearmanr(ref, cand).statistic) if both.sum() > 2 else np.nan

        standard = classify(column)
        if standard == "deterministic":
            verdict = "pass" if max_diff <= TOLERANCE else "FAIL"
        elif standard == "stochastic":
            verdict = "pass" if (not np.isnan(rho) and rho >= RANK_FLOOR) else "FAIL"
        else:
            verdict = "changed as expected" if max_diff > TOLERANCE else "unchanged (check)"

        rows.append({"column": column, "standard": standard, "n": int(both.sum()),
                     "max_abs_diff": max_diff, "spearman": rho, "verdict": verdict})

    only_ref = sorted(set(reference_df.columns) - set(candidate_df.columns) - {"mutant"})
    only_cand = sorted(set(candidate_df.columns) - set(reference_df.columns) - {"mutant"})
    return pd.DataFrame(rows), only_ref, only_cand


KEY_CANDIDATES = ("mutant", "mutation", "mutant_name", "mutations")

# Above this many comparable columns a file is reported as one aggregate row.
# The gLM2 token probability table alone is one column per residue, which would
# bury every other arm in 335 lines of the same verdict.
AGGREGATE_ABOVE = 12


def numeric(series):
    """Coerces a column to float for differencing.

    `pd.api.types.is_numeric_dtype` reports True for bool, and subtracting two
    boolean Series raises TypeError rather than giving 0/1. Selection files carry
    exactly such a column (`in_final_model_set`), so booleans are cast rather
    than skipped -- a flag that flips between runs is a difference worth seeing.
    """
    if series.dtype == bool:
        return series.astype("float64")
    return pd.to_numeric(series, errors="coerce")


def find_key(left, right):
    """Returns a column usable to align two prediction tables, or None.

    Falls back to None when the two share no id column, in which case the
    caller aligns by row order, which is only safe when the lengths match.
    """
    for name in KEY_CANDIDATES:
        if name in left.columns and name in right.columns:
            return name
    return None


def compare_intermediates(reference_root, candidate_root, label=""):
    """Compares every per arm prediction csv the two runs have in common.

    The master table is built by one notebook cell, so a failure anywhere in
    that cell leaves it holding only the columns merged before the error. The
    first containerized run compared 5 columns out of 32 for exactly that
    reason, while five arms had in fact written correct predictions to disk.
    Reading the per arm files directly does not depend on that cell.

    Parameters
    ----------
    reference_root, candidate_root : str
        The two `intermediates/` directories.

    Returns
    -------
    pandas.DataFrame
        One row per shared numeric column, with the file it came from.
    """
    rows = []
    for folder, _dirs, files in os.walk(reference_root):
        for name in sorted(files):
            if not name.endswith(".csv"):
                continue
            rel = os.path.relpath(os.path.join(folder, name), reference_root)
            other = os.path.join(candidate_root, rel)
            shown = os.path.join(label, rel) if label else rel
            if not os.path.exists(other):
                continue
            try:
                left = pd.read_csv(os.path.join(reference_root, rel))
                right = pd.read_csv(other)
            except Exception as err: # a truncated or empty csv is a result too
                rows.append({"file": shown, "column": "-", "standard": "-", "n": 0,
                             "max_abs_diff": np.nan, "spearman": np.nan,
                             "verdict": f"UNREADABLE ({type(err).__name__})"})
                continue

            key = find_key(left, right)
            if key is not None:
                merged = left.merge(right, on=key, suffixes=("_ref", "_cand"))
                suffix_ref, suffix_cand = "_ref", "_cand"
            elif len(left) == len(right):
                merged = pd.concat([left.add_suffix("_ref"),
                                    right.add_suffix("_cand")], axis=1)
                suffix_ref, suffix_cand = "_ref", "_cand"
            else:
                rows.append({"file": shown, "column": "-", "standard": "-", "n": 0,
                             "max_abs_diff": np.nan, "spearman": np.nan,
                             "verdict": f"UNALIGNABLE ({len(left)} vs {len(right)} rows)"})
                continue

            shared = [c for c in left.columns
                      if c in right.columns and c != key
                      and pd.api.types.is_numeric_dtype(left[c])]

            file_rows = []
            for column in shared:
                ref = numeric(merged[f"{column}{suffix_ref}"])
                cand = numeric(merged[f"{column}{suffix_cand}"])
                both = ref.notna() & cand.notna()
                if both.sum() == 0:
                    continue
                ref, cand = ref[both], cand[both]
                max_diff = float((cand - ref).abs().max())
                rho = (float(spearmanr(ref, cand).statistic)
                       if both.sum() > 2 and ref.std() > 0 else np.nan)

                standard = classify(f"{shown}/{column}")
                if standard == "deterministic":
                    verdict = "pass" if max_diff <= TOLERANCE else "FAIL"
                elif standard == "stochastic":
                    verdict = ("pass" if (not np.isnan(rho) and rho >= RANK_FLOOR)
                               else "FAIL")
                else:
                    verdict = ("changed as expected" if max_diff > TOLERANCE
                               else "unchanged (check)")

                file_rows.append({"file": shown, "column": column, "standard": standard,
                                  "n": int(both.sum()), "max_abs_diff": max_diff,
                                  "spearman": rho, "verdict": verdict})

            rows.extend(collapse(shown, file_rows))

    return pd.DataFrame(rows)


def collapse(rel, file_rows):
    """Reduces a very wide file's per column rows to a single summary row.

    Returns the rows unchanged when the file has few enough columns to list.
    The summary keeps the worst value of each statistic, so a single bad column
    in a wide table still shows up rather than being averaged away.
    """
    if len(file_rows) <= AGGREGATE_ABOVE:
        return file_rows

    verdicts = {r["verdict"] for r in file_rows}
    worst = max(r["max_abs_diff"] for r in file_rows)
    rhos = [r["spearman"] for r in file_rows if not pd.isna(r["spearman"])]

    return [{
        "file": rel,
        "column": f"{len(file_rows)} columns, worst of each",
        "standard": file_rows[0]["standard"],
        "n": min(r["n"] for r in file_rows),
        "max_abs_diff": worst,
        "spearman": min(rhos) if rhos else np.nan,
        "verdict": "pass" if verdicts == {"pass"} else "/".join(sorted(verdicts)),
    }]


def main():
    p = argparse.ArgumentParser(description="Compare containerized run to committed outputs")

    p.add_argument("--reference", required=True,
                   help="Directory holding the committed raw_master_df.csv")

    p.add_argument("--candidate", required=True,
                   help="Directory holding the new raw_master_df.csv")

    p.add_argument("--out", required=True,
                   help="Path for the markdown report")

    p.add_argument("--reference-intermediates", required=True,
                   help="Committed intermediates/ directory")

    p.add_argument("--candidate-intermediates", required=True,
                   help="New intermediates/ directory")

    # The Rosetta ddg post processing writes its parsed csv to outputs/, not to
    # intermediates/, so walking only the latter misses the one arm whose seed
    # behaviour is most visible in the values.
    p.add_argument("--reference-outputs", default=None,
                   help="Committed outputs/ directory")

    p.add_argument("--candidate-outputs", default=None,
                   help="New outputs/ directory")

    # The selection files in analysis/ are the pipeline's actual deliverable, and
    # only raw_master_df.csv was being read out of that directory. A rerun that
    # matched every score column could still have selected a different set of
    # mutants and nothing would have said so.
    p.add_argument("--reference-analysis", default=None,
                   help="Committed analysis/ directory")

    p.add_argument("--candidate-analysis", default=None,
                   help="New analysis/ directory")

    args = p.parse_args()

    ref_path = os.path.join(args.reference, "raw_master_df.csv")
    cand_path = os.path.join(args.candidate, "raw_master_df.csv")

    # A missing or partial master table is not fatal. It is built by a single
    # notebook cell, and the per arm comparison below does not depend on it.
    have_master = os.path.exists(ref_path) and os.path.exists(cand_path)
    if have_master:
        reference_df = pd.read_csv(ref_path)
        candidate_df = pd.read_csv(cand_path)
        table, only_ref, only_cand = compare(reference_df, candidate_df)
    else:
        for path in (ref_path, cand_path):
            if not os.path.exists(path):
                print(f"no master table at {path}, per arm comparison only",
                      file=sys.stderr)
        reference_df = candidate_df = pd.DataFrame()
        table = pd.DataFrame(columns=["column", "standard", "n",
                                      "max_abs_diff", "spearman", "verdict"])
        only_ref, only_cand = [], []

    per_arm = compare_intermediates(args.reference_intermediates,
                                    args.candidate_intermediates,
                                    label="intermediates")

    for ref, cand, label in (
            (args.reference_outputs, args.candidate_outputs, "outputs"),
            (args.reference_analysis, args.candidate_analysis, "analysis"),
    ):
        if ref and cand:
            per_arm = pd.concat(
                [per_arm, compare_intermediates(ref, cand, label=label)],
                ignore_index=True)

    with open(args.out, "w") as handle:
        handle.write("# Containerized rerun vs committed demo outputs\n\n")
        if have_master:
            handle.write(f"- reference : `{ref_path}` ({len(reference_df)} rows)\n")
            handle.write(f"- candidate : `{cand_path}` ({len(candidate_df)} rows)\n")
        else:
            handle.write("- no master table in both runs; per arm files only\n")
        handle.write(f"- tolerance : {TOLERANCE:g} absolute for deterministic arms\n")
        handle.write(f"- rank floor: {RANK_FLOOR} Spearman for stochastic arms\n\n")

        for standard in ("deterministic", "stochastic", "expected_change"):
            block = table[table["standard"] == standard]
            if block.empty:
                continue
            handle.write(f"## {standard}\n\n")
            handle.write("| column | n | max abs diff | spearman | verdict |\n")
            handle.write("|---|---|---|---|---|\n")
            for _, r in block.iterrows():
                rho = "-" if np.isnan(r["spearman"]) else f"{r['spearman']:.6f}"
                diff = "-" if np.isnan(r["max_abs_diff"]) else f"{r['max_abs_diff']:.3e}"
                handle.write(f"| `{r['column']}` | {r['n']} | {diff} | {rho} | {r['verdict']} |\n")
            handle.write("\n")

        if only_ref:
            handle.write("## Columns only in the committed run\n\n")
            for c in only_ref:
                handle.write(f"- `{c}`\n")
            handle.write("\n")
        if only_cand:
            handle.write("## Columns only in the new run\n\n")
            for c in only_cand:
                handle.write(f"- `{c}`\n")
            handle.write("\n")

        if not per_arm.empty:
            handle.write("## Per arm prediction files\n\n")
            handle.write("Read straight from `intermediates/`, so these do not "
                         "depend on the master table cell.\n\n")
            for standard in ("deterministic", "stochastic", "expected_change", "-"):
                block = per_arm[per_arm["standard"] == standard]
                if block.empty:
                    continue
                handle.write(f"### {standard}\n\n")
                handle.write("| file | column | n | max abs diff | spearman | verdict |\n")
                handle.write("|---|---|---|---|---|---|\n")
                for _, r in block.iterrows():
                    rho = "-" if pd.isna(r["spearman"]) else f"{r['spearman']:.6f}"
                    diff = "-" if pd.isna(r["max_abs_diff"]) else f"{r['max_abs_diff']:.3e}"
                    handle.write(f"| `{r['file']}` | `{r['column']}` | {r['n']} "
                                 f"| {diff} | {rho} | {r['verdict']} |\n")
                handle.write("\n")

        failures = table[table["verdict"] == "FAIL"]
        arm_failures = per_arm[per_arm["verdict"].astype(str).str.startswith(
            ("FAIL", "UNREADABLE", "UNALIGNABLE"))] if not per_arm.empty else per_arm
        handle.write(f"## Summary\n\n{len(failures)} failing column(s) "
                     f"out of {len(table)} in the master table, and "
                     f"{len(arm_failures)} out of {len(per_arm)} in the per arm "
                     f"files.\n")

    if not table.empty:
        print(table.to_string(index=False))
    if not per_arm.empty:
        print()
        print(per_arm.to_string(index=False))
    print(f"\nreport: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
