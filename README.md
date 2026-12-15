# Single-cell multiomic profiling reveals distinct clonal architectures in TP53-mutated myeloid neoplasms

![Python](https://img.shields.io/badge/Python-mosaic-blue?style=flat&logo=python)
![R](https://img.shields.io/badge/R-4.x-blue?style=flat&logo=R)
[![GEO](https://img.shields.io/badge/GEO-GSE344978-lightgrey?style=flat)](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE344978)

This repository contains the code for analysing single-cell DNA and protein data from 20 patients with *TP53*-mutated myelodysplastic syndrome (MDS). We used the Tapestri platform to distinguish clones with monoallelic and biallelic *TP53* alterations, identify associated copy number changes and reconstruct how the clones evolved.

## Where to start

Download the H5 files from [GEO GSE344978](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE344978). Choose the files that match the analysis you want to reproduce.

| Goal | Input | Start here |
| --- | --- | --- |
| Repeat patient assignment for pooled samples | Run-level DNA and protein H5 files | `notebooks/01_preprocessing/` |
| Repeat filtering and patient analyses using the deposited cell assignments | Patient-level H5 files for each time point | `notebooks/02_protein_filtering/` |

GEO also provides raw FASTQ files for each Tapestri library. The original analysis used the online Tapestri Pipeline for alignment, barcode calling and genotyping. All genomic coordinates use **hg19**.

## Study design

The study included 22 samples from 20 patients across 12 Tapestri runs. Patients 15 and 20 each provided a baseline sample and a follow-up sample.

For pooled runs, we used germline genotypes to assign cells to patients. **Donor labels apply only within a run.** Use the patient ID to match samples across runs and to the manuscript. For example, Patient 15 is Donor B in MDS009 and Donor A in MDS011.

<details>
<summary>View all 22 samples by experiment, donor and patient ID</summary>

| Experiment | Donor | Patient ID | Time point |
|------------|-------|------------|-----------|
| MDS001 | Donor A | Patient 03 | Baseline |
| MDS001 | Donor B | Patient 02 | Baseline |
| MDS001 | Donor C | Patient 01 | Baseline |
| MDS002 | Donor A | Patient 06 | Baseline |
| MDS002 | Donor B | Patient 08 | Baseline |
| MDS002 | Donor C | Patient 07 | Baseline |
| MDS003 | Donor A | Patient 05 | Baseline |
| MDS003 | Donor B | Patient 04 | Baseline |
| MDS005 | Donor A | Patient 10 | Baseline |
| MDS005 | Donor B | Patient 09 | Baseline |
| MDS006 | Donor A | Patient 11 | Baseline |
| MDS006 | Donor B | Patient 12 | Baseline |
| MDS007 | Donor A | Patient 13 | Baseline |
| MDS008 | Donor A | Patient 14 | Baseline |
| MDS009 | Donor A | Patient 16 | Baseline |
| MDS009 | Donor B | Patient 15 | Baseline |
| MDS010 | Donor A | Patient 17 | Baseline |
| MDS010 | Donor B | Patient 18 | Baseline |
| MDS011 | Donor A | Patient 15 | Follow-up |
| MDS011 | Donor B | Patient 19 | Baseline |
| pMDS001 | Donor A | Patient 20 | Baseline |
| pMDS002 | Donor A | Patient 20 | Follow-up |

</details>

## Software

Use Apptainer or Singularity to run the analysis containers.

| Environment | Setup |
| --- | --- |
| Python with Mission Bio Mosaic (`missionbio.mosaic-base`) | Download [mosaic.sif from Zenodo](https://zenodo.org/records/23871617/files/mosaic.sif?download=1) and save it as `envs/containers/mosaic.sif` in the repository. |
| R | Download [renv.sif from Zenodo](https://zenodo.org/records/23871617/files/renv.sif?download=1) and save it as `envs/containers/renv.sif` in the repository. |

## Analysis workflow

| Step | Analysis | Location |
| --- | --- | --- |
| 1. Preprocessing | Assign cells in pooled runs to patients by germline genotype. | `notebooks/01_preprocessing/` |
| 2. Protein filtering | Filter protein measurements. | `notebooks/02_protein_filtering/` |
| 3. Patient analysis | Determine *TP53* allelic state, assess copy number changes, identify clonotypes and reconstruct clonal phylogenies. | `notebooks/03_sample_analysis/` |
| 4. Cohort analysis | Combine patient results and generate manuscript figures. | `scripts/manuscript/` (organised by figure panel) |

Quality control covers cells, variants and protein measurements. The experiment settings are in `metadata/`. The cohort summary tables are in `cohort_metadata/`.

See `01_Preprocessing_Docs.md` for preprocessing methods. For package-specific instructions, see the README files for `DNA_Utils`, `CNV_Utils`, `LOH_Pipeline` and `PRO_Utils` in `scripts/pipelines/`.

## Reproducibility checks

**Check patient assignments before export.** Small numerical differences between computers can affect clustering. If you repeat demultiplexing, verify each cluster against the germline genotypes and the sample table above. Compare the cell barcodes assigned to each patient with those in the corresponding GEO H5 file. Matching cell counts alone cannot confirm that the same cells were assigned.

To keep the original patient assignments, start with the patient-level H5 files from GEO. This skips demultiplexing.

### Python computing environment

The Slurm script `scripts/01_Run_preprocessing_notebooks.sh` runs the preprocessing notebooks with Papermill inside `mosaic.sif`.

| Setting | Value used in the study |
| --- | --- |
| Slurm partition | `long` |
| Resources per job | 8 CPU cores and 160 GB RAM |
| Node processor | AMD EPYC 7713 (64 cores) |
| Thread limits | `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and `NUMBA_NUM_THREADS` each set to `8` |
| Python hash seed | `PYTHONHASHSEED=42` |
| PCA, UMAP and clustering | `random_state=1337` |

Each notebook records the node, CPU model and thread settings in `notebooks/<step>/logs/<notebook>.log`. Use these logs to compare runs.

## Authors

- **Amy Wood** — Experimental science
- **Kristian Gurashi** — Computational analysis

Both authors contributed equally as first authors.

**Adam J. Mead** and **Onima Chowdhury** are joint senior and corresponding authors.

For questions about the computational analysis, contact [Kristian Gurashi](mailto:kristian.gurashi@ndcls.ox.ac.uk).

## Citation

Wood A, Gurashi K, …, Mead AJ, Chowdhury O. *Single-cell multiomic profiling reveals distinct clonal architectures in TP53-mutated myeloid neoplasms.* Manuscript in preparation.

<!-- Add the graphical abstract when available. -->

## License

[CC BY 4.0](LICENSE)