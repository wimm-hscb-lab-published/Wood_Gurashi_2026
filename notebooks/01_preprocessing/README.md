# 1. Preprocessing

Run one notebook per experiment to assign cells to donors and remove low-quality cells.

1. Check `metadata/<EXPERIMENT>/experiment_config.yml`.
2. Place the run H5 in the appropriate folder.
3. Review `label_map` and `final_label_map` before export.

| Run | Input folder |
| --- | --- |
| Multiplexed | `processed_data/h5/<EXPERIMENT>/multiplexed/` |
| Single donor | `processed_data/h5/<EXPERIMENT>/` |

**Output** — One `<donor>_protein_unfiltered.dna+protein.h5` per donor.

[MDS001 example](01_Preprocessing_MDS001.ipynb) · [Next step](../02_protein_filtering/README.md)
