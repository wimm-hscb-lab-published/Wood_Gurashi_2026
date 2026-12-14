# Analysis scripts

Run the following scripts in order from the project root.

| Step | Script |
| --- | --- |
| Preprocessing | `01_Run_preprocessing_notebooks.sh` |
| Protein filtering | `02_Run_protein_filtering_notebooks.sh` |
| Sample analysis | `03_Run_sample_analysis_notebooks.sh` |

Set `PROJECT` and select the notebooks before submission.

Example:

```bash
sbatch scripts/01_Run_preprocessing_notebooks.sh
```

[Python packages](pipelines/README.md)
