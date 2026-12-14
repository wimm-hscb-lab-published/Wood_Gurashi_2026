# 2. Protein filtering

Run one notebook per experiment to identify and remove cells with unusually high protein read counts.

The filtering threshold is calculated independently for each donor.

## Inputs and outputs

| File | Filename |
| --- | --- |
| Input | `<donor>_protein_unfiltered.dna+protein.h5` |
| Output | `<donor>_protein_filtered.dna+protein.h5` |

The filtered H5 file is saved in the same directory as the input file.

BAM demultiplexing is optional.

[Next step: Sample analysis](../03_sample_analysis/README.md)
