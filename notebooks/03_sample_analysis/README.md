# 3. Sample analysis

Run one notebook per donor and experiment to analyse cell types, variants, clones and copy number changes.

**Input** — Protein-filtered H5 file.

Review the cells marked `INPUT REQUIRED` for sample-specific settings.

## Requirements

| Resource folder | Contents |
| --- | --- |
| `resources/common_mutations/` | Common genetic variants |
| `resources/references/` | Cytobands |
| `resources/genome/hg19/` | Genome annotation |
| `resources/blacklists/` | Genomic exclusion regions |

**Output** — `results/per_sample/<EXPERIMENT>/<donor>/`

[Previous step](../02_protein_filtering/README.md)
