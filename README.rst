======
MuteMe
======

MuteMe is a Python package for conducting zero-shot prediction of protein mutations using a
variety of computational models in the protein design space. The models implemented in MuteMe include
MSA transformers, protein language models, and structure-based methods. Mutation predictions require the user to
provide a protein sequence, MSA, and/or structural inputs depending on the chosen prediction model.

MuteMe is thoroughly validated for the mutation of methionines within proteins to other amino acids. Mutation of methionines internal to a protein
to other amino acids allows scanning ribosomes to bypass the start codon encoded by these methionines. This in turn frees up
these scanning ribosomes to initiate translation at downstream start codons. Overall, efficient mutation of internal methionines streamlines
multi-protein expression from single mRNA transcripts in mammalian cells.

Model predictions in MuteMe are currently 

This package is described in the preprint: 

Installation
------------
MuteMe can be installed using the following procedures. The original implementation of MuteMe was conducted on the Caltech 
HPC cluster, allowing for job scheduling and parallel execution of computational tasks using slurm. You will need to install a series
of environements and dependencies before using the package. 

muteme_env:
    description: Environment needed to execute functions in MuteMe.
    installation: None
    yaml path: environments/muteme.yml

emc_env:
    description: Environment needed to run ESMC.
    installation: Refer to the setup guide at https://github.com/Biohub/esm
    considerations:
    yaml path: environments/emc.yml

glm2_env:
    description: Environment needed to run GLM2.
    installation: pip install torch transformers
    considerations: None
    yaml path: environments/glm2.yml

progen_env:
    description: Environment needed to run ProGen.
    installation: Refer to the setup guide at https://github.com/enijkamp/progen2
    considerations: None
    yaml path: environments/progen2.yml

tranception_env:
    description: Environment needed to run Tranception.
    installation: Refer to the setup guide at https://github.com/OATML-Markslab/Tranception
    considerations: None
    yaml path: environments/tranception.yml

esmfold_env:
    description: Environment needed to run ESM MSA 1b.
    installation: Refer to the setup guide at https://github.com/facebookresearch/ESM
    considerations: None
    yaml path: environments/esmfold.yml

ligandmpnn_env:
    description: Environment needed to run LigandMPNN.
    installation: Refer to the setup guide at https://github.com/dauparas/LigandMPNN
    considerations: None
    yaml path: environments/ligand_mpnn.yml

proteinmpnn_ddg_env:
    description: Environment needed to run ProteinMPNN-ddg.
    installation: Refer to the setup guide at https://github.com/PeptoneLtd/proteinmpnn_ddg
    considerations: None
    yaml path: environments/proteinmpnn_ddg.yml

rosetta_cml:
    description: Environment needed to run Rosetta CML.
    installation: Refer to the setup guide at https://docs.rosettacommons.org/demos/latest/tutorials/install_build/install_build
    considerations: None
    yaml path: environments/rosetta_cml.yml

To do: under considerations, provide any special bin notes, scripts that will be used, gpu requirements, etc.

Usage
-----
Example usage of the MuteMe workflow can be viewed in experiments/ishaan_rluc_102925/20251029_rluc.ipynb.
The runtime of the notebook will depend on the resources availible through your job scheduler, the model being used, and the size of the input data.
Runtimes for a single-mutant prediction using Rosetta Cartesian ddG can exceed 30 minutes.

Cleanup
-------
* [1 hr] Create a file tree structure of the project so you know where everything is
* [1 hr] Check for harcoded paths in scripts and update them to use relative paths or environment variables where appropriate.
* [1 hr] Check that all bins and environments are variables and are not hardcoded.
* [1 hr] Remove any dead files and/or code.
* [4 hr] Code review of muteme.py. Stopping and conducting code review on each script called by the workflow.
* [0.5 hr] Documentation for the class object `MuteMe` in muteme.py.
* [1 hr] Add installation instructions for muteme_env and update considerations
* [Stretch] [8 hr] Test cases for all functions in muteme.py. As well as full pipeline tests using rluc
* [Stretch] [8 hr] Dockerize the installation
* [Stretch] [8 hr] Support for both slurm and local runtimes


* Free software: MIT license

Credits
-------

This package was created with Cookiecutter_ and the `audreyr/cookiecutter-pypackage`_ project template.

.. _Cookiecutter: https://github.com/audreyr/cookiecutter
.. _`audreyr/cookiecutter-pypackage`: https://github.com/audreyr/cookiecutter-pypackage
