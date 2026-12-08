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

    https://www.biorxiv.org/content/10.64898/2026.12.01.767726v1

If you use MuteMe, please cite the above and the original publication(s) describing the model(s) you used for zero-shot prediction:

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

**Step 2 - install selected packages and model checkpoints**
The following repositories should be cloned. The packages contain scripts that are used by MuteMe.
Model checkpoints may need to be downloaded for some of these packages.

.. code-block:: bash

    git clone https://github.com/OATML-Markslab/Tranception.git

.. code-block:: bash

    # rertrieve the model checkpoint
    cd Tranception
    curl -o Tranception_Large_checkpoint.zip https://marks.hms.harvard.edu/tranception/Tranception_Large_checkpoint.zip
    unzip Tranception_Large_checkpoint.zip
    rm Tranception_Large_checkpoint.zip

.. code-block:: bash

    git clone https://github.com/salesforce/progen
    cd progen/progen2

.. code-block:: bash

    # rertrieve the checkpoint
    model=progen2-base
    wget -P checkpoints/${model} https://storage.googleapis.com/sfr-progen-research/checkpoints/${model}.tar.gz
    tar -xvf checkpoints/${model}/${model}.tar.gz -C checkpoints/${model}/

.. code-block:: bash

    git clone https://github.com/dauparas/LigandMPNN.git
    cd LigandMPNN

.. code-block:: bash

    # retrieve the model parameters
    mkdir -p model_params
    wget -q https://files.ipd.uw.edu/pub/ligandmpnn/ligandmpnn_v_32_020_25.pt -O model_params/ligandmpnn_v_32_020_25.pt
    wget -q https://files.ipd.uw.edu/pub/ligandmpnn/proteinmpnn_v_48_020.pt -O model_params/proteinmpnn_v_48_020.pt

For Rosetta, you must also install the source. Please follow the installation instructions at https://docs.rosettacommons.org/demos/latest/tutorials/install_build/install_build
Once you have downloaded the Rosetta source bundle, you can follow the steps at the link, some of which are reproduced below:

.. code-block:: bash

    tar -xvjf /path/to/source/rosetta_src_3.14_bundle.tar.bz2
    cd rosetta*/main/source
    ./scons.py -j <number_of_cores_to_use> mode=release bin
    # you will need to use python version 3.9 for the rosetta build.

**Step 3 - update the config.py**
Once all packages in **Step 2** have been downloaded and/or installed as described, continue to the **config.py** and update the paths
to the package directories.

.. code-block:: bash

    TRANCEPTION_DIR = "/path/to/Tranception"
    PROGEN_DIR_PATH = "/path/to/progen/progen2"
    LIGAND_MPNN_BIN = "/path/to/LigandMPNN"
    ROSETTA_BIN_PATH = "/path/to/rosetta.source.release-371/main/source/bin"

Also update the following paths in the **config.py** file:

.. code-block:: bash

    # Your conda base path
    CONDA_BASE="/path/to/conda"
    # You model cache path
    MODEL_CACHE = "/path/to/MuteMe/model_cache"
    # Allocation/charge account.
    SLURM_ACCOUNT = "CHANGEME"
    # Job notification
    SLURM_MAIL_USER = "CHANGEME@email.edu"

    # You should also double check the slurm directives in config.py are to your liking.
    # These may need to be updated based on your specific cluster configuration.

**Step 4 — per-model environment setup.** Each prediction model has its own environment and is
needed only if you intend to run that model. MuteMe runs every model inside a
container by default (``USE_CONTAINERS = 1`` in ``muteme/config.py``), so building
the images is the recommended path: see
`the container guide <containers/CONTAINERS_README.md>`_. Remember to install the required package directories
for Tranception, Progen2, LigandMPNN, and Rosetta and provide the paths in the **config.py** file.

We recommend you go the container guide now and follow the remaining installation instructions there. 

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
multiple models, and downstream analysis — see `the GvpN demo notebook <demo/gvpn/demo_gvpn.ipynb>`_.

License
-------
MuteMe is distributed under the MIT License.

Credits
-------
This package was created with Cookiecutter_ and the `audreyr/cookiecutter-pypackage`_ project
template.

.. _Cookiecutter: https://github.com/audreyr/cookiecutter
.. _`audreyr/cookiecutter-pypackage`: https://github.com/audreyr/cookiecutter-pypackage
