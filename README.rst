======
MuteMe
======

MuteMe is a Python package for zero-shot prediction of protein mutation effects using a
variety of computational models, including MSA transformers, protein language models, and
structure-based methods. Depending on the chosen prediction model, mutation scoring requires the
user to provide a protein sequence, a multiple sequence alignment (MSA), and/or a protein structure.

MuteMe was developed and validated for scoring mutations of internal methionines to other amino
acids. Mutating internal methionines allows scanning ribosomes to bypass the start codon these
residues encode, freeing the ribosome to initiate translation at a downstream start codon. This
enables efficient multi-protein expression from a single mRNA transcript in mammalian cells.

.. figure:: docs/muteme_pipeline_overview.png
   :alt: MuteMe pipeline overview
   :align: center
   :width: 100%
Citation
--------
This package is described in:

    <FILL IN: preprint/manuscript citation>

If you use MuteMe, please cite the above and the original publication(s) describing the model(s) you used for zero-shot prediction:

    <FILL IN: Zenodo (or equivalent) DOI, created at or before submission>

System requirements
--------------------
* **OS**: developed and tested on Linux (via the Caltech HPC cluster). Not tested on
  macOS or Windows.
* **Python**: 3.9 (see ``environments/muteme.yml``). This is the base environment.
* **Hardware**: the core package (``muteme_env``) requires no GPU and runs on a standard laptop or
  desktop. Several of the optional scoring models do require a GPU for practical runtimes (see the
  table below).
* **Job scheduler**: the original implementation used Slurm for parallel job submission on a
  shared HPC cluster. Slurm is a convenience for scaling up runs, not a requirement — 
  scoring scripts are also availible in command line implementations. They can be run directly from the command line.
  See /demo/gvpn/for an example jupyter notebook that uses Slurm for job submission.

Installation
------------
**Step 1 — core package (required).** Create the base environment and install MuteMe's own
orchestration and analysis code. No GPU is required for this step.

.. code-block:: bash

    conda env create -f environments/muteme.yml
    conda activate muteme_env

This is sufficient to construct a ``MuteMe`` object. Each model will need its own per-model environment
as described in the next section.

**Step 2 — per-model environment setup.** Each prediction model has its own environment and is
needed only if you intend to run that model. MuteMe runs every model inside a
container by default (``USE_CONTAINERS = 1`` in ``muteme/config.py``), so building
the images is the recommended path: see
`the container guide <containers/CONTAINERS_README.md>`_. Remember to install the required package directories
for Tranception, Progen2, LigandMPNN, and Rosetta and provide the paths in the **config.py** file.

To use conda environments instead, set ``USE_CONTAINERS = 0`` and install only the
ones you need, as described by the original implementation guides.

Yaml files for each environment are provided in the ``environments/`` directory.
These are also the source the container images are built from. They may be used to
recreate the environments exactly as used in the original implementation, but may
break for some users based on their system configuration.

.. list-table::
   :header-rows: 1

   * - Model
     - Conda env
     - GPU required?
     - Setup
   * - ESM-MSA-1b
     - ``esmfold_env``
     - No (CPU scripts used in this implementation)
     - See https://github.com/facebookresearch/ESM
   * - ESMC
     - ``esmc_env``
     - No (CPU scripts used in this implementation)
     - See https://github.com/evolutionaryscale/esm
   * - GLM2
     - ``glm2_env``
     - Yes
     - ``pip install torch transformers``
   * - ProGen2
     - ``progen_env``
     -  No (CPU scripts used in this implementation)
     - See https://github.com/enijkamp/progen2
   * - Tranception
     - ``tranception_env``
     - No (CPU scripts used in this implementation)
     - See https://github.com/OATML-Markslab/Tranception and install the desired model checkpoint
   * - LigandMPNN/ProteinMPNN
     - ``ligandmpnn_env``
     - No (CPU scripts used in this implementation)
     - See https://github.com/dauparas/LigandMPNN
   * - ProteinMPNN-ddG
     - ``proteinmpnn_ddg``
     - Yes
     - See https://github.com/PeptoneLtd/proteinmpnn_ddg
   * - Rosetta Cartesian ddG
     - ``rosetta_cml``
     - No (CPU scripts used in this implementation)
     - See https://docs.rosettacommons.org/demos/latest/tutorials/install_build/install_build



Regardless of whether you use containers or conda environments, you should update the **config.py** file accordingly. You will need to install
the package directories for Tranception, Progen2, LigandMPNN, and Rosetta and provide the paths in the **config.py** file. These packages contain scoring
scripts and protocols adapted by MuteMe for scoring and analysis.

**Expected runtime**: Runtimes will depend on the models used, the computational resources available, and the parallelization strategy employed. 
Longest single-mutant prediction times will typically be dominated by Rosetta cartesian_ddG calculations, which
can be particularly time-consuming, often exceeding 30 minutes per mutant on a standard CPU machine.

Estimated runtimes for each model are provided for GvpN in the demo notebook.


Usage
-----
For a full example of the end-to-end MuteMe workflow — library design, Slurm-based scoring across
multiple models, and downstream analysis — see``demo/gvpn/demo_gvpn.ipynb``.

License
-------
MuteMe is distributed under the MIT License.

Credits
-------
This package was created with Cookiecutter_ and the `audreyr/cookiecutter-pypackage`_ project
template.

.. _Cookiecutter: https://github.com/audreyr/cookiecutter
.. _`audreyr/cookiecutter-pypackage`: https://github.com/audreyr/cookiecutter-pypackage
