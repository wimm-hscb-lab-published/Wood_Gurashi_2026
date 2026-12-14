# 1. Preprocessing

Run one notebook per Tapestri experiment to assign cells to donors, remove low-quality cells and export individual donor H5 files.

## Inputs

Check the experiment configuration in `metadata/<EXPERIMENT>/experiment_config.yml`.

| Run type | Input folder |
| --- | --- |
| Multiplexed | `processed_data/h5/<EXPERIMENT>/multiplexed/` |
| Single donor | `processed_data/h5/<EXPERIMENT>/` |

## Outputs

One `<donor>_protein_unfiltered.dna+protein.h5` file per donor.

Review donor assignments before proceeding.

[Next step: Protein filtering](../02_protein_filtering/README.md)
