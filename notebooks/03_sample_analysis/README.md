# 3. Sample analysis

Run one notebook per donor and experiment.

## Analysis

- Cell-type annotation
- Germline and somatic variant identification
- Clonal annotation and reconstruction
- Copy number analysis
- Loss of heterozygosity analysis
- Clone size and variant allele frequency estimation

## Inputs

Use the protein-filtered H5 file from the previous step.

Review the notebook cells marked `INPUT REQUIRED` for sample-specific settings.

## Requirements

| Resource folder | Contents |
| --- | --- |
| `resources/common_mutations/` | Common genetic variants |
| `resources/references/` | Cytoband annotations |
| `resources/genome/hg19/` | Reference genome annotations |
| `resources/blacklists/` | Genomic exclusion regions |

Variant annotation requires network access.

## Outputs

Sample-specific tables and plots are saved in `results/per_sample/<EXPERIMENT>/<donor>/`.

[Previous step: Protein filtering](../02_protein_filtering/README.md)
