"""Splits a conda env yml into its conda half and its pip requirements.

micromamba runs a yml's pip section as a subprocess and does not propagate a
pip failure into its own exit status, so a build whose entire pip section died
still exits 0 and ships an image holding every conda package and no pip package
at all. Splitting the file lets the pip install run as its own build step,
where a failure is fatal.

Usage
-----
    python split_env_yml.py env.yml conda-env.yml pip-reqs.txt

Parameters
----------
env.yml : path
    A `conda env export` style yml, read only.
conda-env.yml : path
    Written. The input with its `pip:` section removed.
pip-reqs.txt : path
    Written. One pip requirement per line, flag lines (`-f`,
    `--extra-index-url`) carried through verbatim since pip reads those from a
    requirements file. Empty if the yml has no pip section.

Notes
-----
The section ends at the first line indented no deeper than its entries, which
keeps a pip section that is not last from swallowing the conda deps after it.
A comment or a blank line inside the section does not end it -- an awk one
liner that treated a comment as the end was how this logic first went wrong,
since the comments explaining two non-PyPI pins sit inside the pip sections.
"""
import re
import sys

PIP_HEADER = re.compile(r"^(\s*)-\s*pip:\s*$")
ENTRY = re.compile(r"^(\s*)-\s*(.*?)\s*$")


def indent_of(line):
    """Returns the number of leading spaces on a line."""
    return len(line) - len(line.lstrip(" "))


def split(lines):
    """Separates the pip section from everything else.

    Returns
    -------
    (list of str, list of str)
        The conda lines and the pip requirement strings.
    """
    conda, reqs = [], []
    in_pip, entry_indent = False, None

    for line in lines:
        if not in_pip:
            if PIP_HEADER.match(line):
                in_pip, entry_indent = True, None
            else:
                conda.append(line)
            continue

        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue # a comment or blank line does not end the section

        match = ENTRY.match(line)
        if match is None:
            in_pip = False
            conda.append(line)
            continue

        if entry_indent is None:
            entry_indent = indent_of(line)

        if indent_of(line) >= entry_indent:
            reqs.append(match.group(2))
        else:
            in_pip = False # dedented back out to the conda deps
            conda.append(line)

    return conda, reqs


def main(argv):
    src, conda_out, reqs_out = argv[1], argv[2], argv[3]
    with open(src) as handle:
        conda, reqs = split(handle.read().splitlines(keepends=True))

    with open(conda_out, "w") as handle:
        handle.writelines(conda)
    with open(reqs_out, "w") as handle:
        handle.writelines(req + "\n" for req in reqs)

    print(f"[split_env_yml] {src}: {len(conda)} conda lines, {len(reqs)} pip requirements")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
