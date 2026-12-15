# Analysis scripts

Slurm submission scripts for the Python analysis notebooks (`Notebooks/`) and R scripts for the manuscript figures and downstream analyses (`manuscript/`).

## Setup

1. Download [mosaic.sif](https://zenodo.org/records/23871617/files/mosaic.sif?download=1) and `renv.sif` from Zenodo and save them in `envs/containers/`.
2. Set `PROJECT` to the project root in each script under `scripts/Notebooks/`.
3. Select the notebooks to run in `NOTEBOOKS`.
4. Adjust the Slurm settings for your computing environment.

## Execution

### 1. Python notebooks

Submit the scripts in the following order from the project root.

| Step | Command |
| --- | --- |
| Preprocessing | `sbatch scripts/Notebooks/01_Run_preprocessing_notebooks.sh` |
| Protein filtering | `sbatch scripts/Notebooks/02_Run_protein_filtering_notebooks.sh` |
| Sample analysis | `sbatch scripts/Notebooks/03_Run_sample_analysis_notebooks.sh` |

Check the execution logs and output files before proceeding to the next step.

### 2. Manuscript R scripts

Once all Python notebooks have completed, run the R scripts in `scripts/manuscript/` (using `envs/containers/renv.sif`) to reproduce the manuscript figures and analyses.