# Analysis scripts

Slurm submission scripts for the Python analysis notebooks.

## Setup

1. Download [mosaic.sif](https://zenodo.org/records/23871617/files/mosaic.sif?download=1) and save it in `envs/containers/`.
2. Set `PROJECT` to the project root in each script.
3. Select the notebooks to run in `NOTEBOOKS`.
4. Adjust the Slurm settings for your computing environment.

## Execution

Submit the scripts in the following order from the project root.

| Step | Command |
| --- | --- |
| Preprocessing | `sbatch scripts/01_Run_preprocessing_notebooks.sh` |
| Protein filtering | `sbatch scripts/02_Run_protein_filtering_notebooks.sh` |
| Sample analysis | `sbatch scripts/03_Run_sample_analysis_notebooks.sh` |

Check the execution logs and output files before proceeding to the next step.
