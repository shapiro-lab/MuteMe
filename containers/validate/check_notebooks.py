"""Audits each demo notebook's per-protein inputs before a run.

A protein's notebook is a copy of another protein's with the inputs swapped, so
the failure mode is a stale value that still resolves: a fasta belonging to the
previous protein, a gLM2 segment index off by one, a model name in
`final_model_set` whose MSA was never generated. None of those raise where the
mistake is made. A gLM2 index pointing at the wrong segment produces a complete,
plausible set of scores for a different protein.

Every check is read only and resolves paths exactly as the notebook does.

Usage
-----
    python validate/check_notebooks.py                 # all of demo/*/
    python validate/check_notebooks.py --target gvpw   # one target
    python validate/check_notebooks.py --quiet          # findings only

Exits non-zero if any notebook has a finding.
"""
import argparse
import glob
import json
import os
import re
import sys

from Bio import SeqIO

GLM2_SPLIT = re.compile(r"<[+-]>")


def code_of(nb_path):
    """Returns every code cell of a notebook joined into one string."""
    with open(nb_path) as handle:
        nb = json.load(handle)
    return "\n".join("".join(c["source"]) for c in nb["cells"]
                     if c["cell_type"] == "code")


def protein_segments(path):
    """Returns the gLM2 input's protein segments in the order the model sees them.

    The input is a genomic context: `<+>`/`<->` separated segments, amino acids
    upper case and nucleotides lower. protein_index indexes the protein segments
    only. Verified against gvpn, whose sequence matches index 6 uniquely, which
    is the index its validated notebook uses.
    """
    with open(path) as handle:
        text = handle.read().strip()
    return [s for s in GLM2_SPLIT.split(text) if s and s.isupper()]


def resolve(expr, notebook_dir, input_dir):
    """Resolves the simple os.path.join forms the notebooks use, or None."""
    match = re.search(r'os\.path\.join\(\s*(INPUT_DIR|NOTEBOOK_DIR)\s*,\s*(.+?)\)', expr)
    if match:
        parts = re.findall(r'"([^"]+)"', match.group(2))
        base = input_dir if match.group(1) == "INPUT_DIR" else notebook_dir
        return os.path.join(base, *parts) if parts else None
    literal = re.fullmatch(r'\s*"([^"]+)"\s*', expr)
    return literal.group(1) if literal else None


def audit(nb_path, siblings=()):
    """Returns a list of finding strings for one notebook.

    `siblings` are the other target names, used to tell "this fasta belongs to
    another protein" from "this fasta is named after a database accession".
    """
    target = os.path.basename(os.path.dirname(nb_path))
    base = target.replace("_6mer", "")
    notebook_dir = os.path.dirname(nb_path)
    input_dir = os.path.join(notebook_dir, "inputs")
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(nb_path))))
    src = code_of(nb_path)
    findings = []

    # --- where does the notebook import muteme from?
    #
    # The worst case is not a crash. An absolute path into another checkout
    # imports a different copy of the pipeline, and if that copy predates the
    # containerization then MUTEME_USE_CONTAINERS is simply ignored: the run
    # succeeds, against the host conda envs, reporting nothing unusual.
    for literal in re.findall(r'sys\.path\.append\(\s*os\.path\.abspath\(\s*([A-Za-z_]\w*)\s*\)', src):
        assign = re.search(rf'^\s*{literal}\s*=\s*"([^"]+)"', src, re.M)
        if assign and os.path.isabs(assign.group(1)):
            path = assign.group(1)
            inside = os.path.abspath(path).startswith(repo + os.sep)
            findings.append(
                f"imports muteme from an absolute path {'inside' if inside else 'OUTSIDE'} "
                f"this repository: {path}"
                + ("" if inside else " -- that copy has no container support, so "
                                   "MUTEME_USE_CONTAINERS would be ignored"))

    if "MUTEME_ROOT" not in src:
        findings.append("no MUTEME_ROOT; the notebook cannot be relocated and does not "
                        "pick up the repository it sits in")
    elif "environ.get" not in src:
        findings.append("MUTEME_ROOT is hardcoded; the notebook only runs at one depth")

    # --- fasta: exists, and translates to this protein
    match = re.search(r'fasta_path\s*=\s*(.+)', src)
    aa_seq = None
    if not match:
        findings.append("no fasta_path")
    else:
        path = resolve(match.group(1), notebook_dir, input_dir)
        if not path or not os.path.exists(path):
            available = sorted(f for f in os.listdir(input_dir)
                               if f.endswith((".fa", ".fasta"))) if os.path.isdir(input_dir) else []
            findings.append(f"fasta missing: {path}; available: {available}")
        else:
            name = os.path.basename(path)
            # Only a complaint when it names a DIFFERENT target. A fasta named
            # after an accession (P27652_renilla_luc_nt.fa) is fine.
            others = [s for s in siblings if s != base and s in name]
            if others:
                findings.append(f"fasta {name} names another target: {others}")
            aa_seq = str(list(SeqIO.parse(path, "fasta"))[0].seq.translate(to_stop=True))

    # --- gLM2: does protein_index select this protein?
    index_match = re.search(r'glm2_protein_index\s*=\s*(\d+)', src)
    input_match = re.search(r'glm2_input_path\s*=\s*(.+)', src)
    if index_match and input_match:
        index = int(index_match.group(1))
        path = resolve(input_match.group(1), notebook_dir, input_dir)
        if not path or not os.path.exists(path):
            findings.append(f"glm2 input missing: {path}")
        else:
            if not path.startswith(os.path.abspath(notebook_dir)) and os.path.isabs(path):
                findings.append("glm2 input is an absolute path outside the demo directory")
            segments = protein_segments(path)
            if index >= len(segments):
                findings.append(f"glm2_protein_index {index} out of range ({len(segments)} segments)")
            elif aa_seq and segments[index] != aa_seq:
                where = [i for i, s in enumerate(segments) if s == aa_seq]
                findings.append(
                    f"glm2_protein_index {index} selects a {len(segments[index])} aa segment, "
                    f"but this protein is {len(aa_seq)} aa"
                    + (f" and sits at index {where[0]}" if where else " and is not in the file"))

    # --- structures: how many, and is the index unambiguous
    structures = os.path.join(input_dir, "structures")
    pdbs = sorted(f for f in os.listdir(structures)
                  if f.endswith(".pdb")) if os.path.isdir(structures) else []
    indices = {int(i) for i in re.findall(r"structure_files\[(\d+)\]", src)}
    if not pdbs:
        findings.append("no .pdb in inputs/structures")
    elif len(pdbs) > 1 and indices:
        findings.append(f"{len(pdbs)} pdbs and structure_files is indexed by position "
                        f"{sorted(indices)}; os.listdir order is not guaranteed, select by name")
    for i in indices:
        if i >= len(pdbs):
            findings.append(f"structure_files[{i}] out of range ({len(pdbs)} pdb)")
    if pdbs and "6mer" in target and not any("6mer" in p for p in pdbs):
        findings.append("target is a 6mer but no 6mer pdb present")

    # --- multimer target must use the multimer mutfile writer
    if "6mer" in target and "write_ddg_monomer_mut_files" in src:
        findings.append("6mer target uses write_ddg_monomer_mut_files; "
                        "cartesian_ddg would mutate one chain only")

    # --- a resume slice left in the cartddg loop silently drops batches
    slice_match = re.search(r"zip\(\s*mut_file_idx_list\[(\d+):\]", src)
    if slice_match:
        findings.append(f"cartddg loop slices [{slice_match.group(1)}:]; "
                        f"the index list is 1-based, so batches "
                        f"1..{slice_match.group(1)} are skipped")

    # --- final_model_set names another protein, or an MSA that is not present
    model_match = re.search(r"final_model_set\s*=\s*\[(.*?)\]", src, re.S)
    if model_match:
        names = re.findall(r"'([^']+)'", model_match.group(1))
        for name in names:
            if re.search(r"gvp[a-z]|rluc|renilla", name) and base not in name:
                findings.append(f"final_model_set names another protein: {name}")
        needed = set()
        for name in names:
            for pattern in (rf"({base}_[a-z_0-9]+?)_Tranception",
                            rf"UR50S_({base}_[a-z_0-9]+?)_(?:single|full)_mask"):
                found = re.search(pattern, name)
                if found:
                    needed.add(found.group(1))
        present = set()
        for sub in ("original", "short"):
            msa_dir = os.path.join(input_dir, "msas", sub)
            if os.path.isdir(msa_dir):
                present |= {f[:-4] for f in os.listdir(msa_dir) if f.endswith(".a3m")}
        for name in sorted(needed - present):
            findings.append(f"final_model_set needs MSA '{name}' but no such .a3m is present")

    # --- a name used but never defined is a NameError at run time
    for name in ("rosetta_bin_path",):
        if f"{name}=" in src.replace(" ", "") and not re.search(rf"^\s*{name}\s*=", src, re.M):
            findings.append(f"{name} is passed but never defined")

    return findings


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo-dir", default=None,
                        help="default: demo/ beside the repository root")
    parser.add_argument("--target", default=None, help="audit one target only")
    parser.add_argument("--quiet", action="store_true", help="print only findings")
    args = parser.parse_args(argv)

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    demo_dir = args.demo_dir or os.path.join(os.path.dirname(here), "demo")

    pattern = os.path.join(demo_dir, args.target or "*", "*.ipynb")
    notebooks = sorted(p for p in glob.glob(pattern) if "_executed" not in p)
    if not notebooks:
        print(f"no notebooks under {pattern}", file=sys.stderr)
        return 2

    siblings = sorted({os.path.basename(os.path.dirname(p)).replace("_6mer", "")
                       for p in notebooks})

    total = 0
    for nb_path in notebooks:
        findings = audit(nb_path, siblings)
        total += len(findings)
        shown = os.path.relpath(nb_path, os.path.dirname(demo_dir))
        if findings:
            print(f"{shown}")
            for finding in findings:
                print(f"    {finding}")
        elif not args.quiet:
            print(f"{shown}\n    ok")

    print()
    print(f"{len(notebooks)} notebook(s) checked, {total} finding(s)")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
