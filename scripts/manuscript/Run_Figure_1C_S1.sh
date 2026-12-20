#!/usr/bin/env bash
#SBATCH --job-name=fig1c_protein_embedding
#SBATCH --cpus-per-task=10
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=Figure_1C-%j.log

set -euo pipefail

PROJECT="/project/meadlab/shared/MDS_TP53_Data_Check"
SIF="$PROJECT/envs/containers/renv.sif"
RMD="$PROJECT/scripts/manuscript/Figure_1C_S1.Rmd"
OUT_DIR="$PROJECT/results/figures"
INTEGRATED_DIR="$PROJECT/results/integrated"

# Figure_1C_S1.Rmd saves its figures to this hard-coded folder of the original
# project. If the Rmd still contains it, the folder is mapped onto $OUT_DIR
# inside the container, so the figures land in this project and the original
# project is never written to.
LEGACY_FIG_DIR="/project/meadlab/shared/02__Projects/02b__Tapestri/results/figures"

RUNTIME=$(command -v apptainer || command -v singularity) || {
  echo "ERROR: Load Apptainer or Singularity first." >&2
  exit 1
}

# Experiment/donor folders read by Figure_1C_S1.Rmd (22 samples)
SAMPLES=(
  MDS001/Donor_A MDS001/Donor_B MDS001/Donor_C
  MDS002/Donor_A MDS002/Donor_B MDS002/Donor_C
  MDS003/Donor_A MDS003/Donor_B
  MDS005/Donor_A MDS005/Donor_B
  MDS006/Donor_A MDS006/Donor_B
  MDS007/Donor_A
  MDS008/Donor_A
  MDS009/Donor_A MDS009/Donor_B
  MDS010/Donor_A MDS010/Donor_B
  MDS011/Donor_A MDS011/Donor_B
  pMDS001/Donor_A
  pMDS002/Donor_A
)

# Pre-flight checks: report every missing input, then stop
inputs=("$SIF" "$RMD")
for s in "${SAMPLES[@]}"; do
  inputs+=(
    "$PROJECT/results/per_sample/$s/dna_cnv/matrices/All_aberrancies.csv"
    "$PROJECT/results/per_sample/$s/protein/matrices/protein_read_counts/Filtered/raw_read_counts_all_cells.csv"
  )
done

missing=0
for f in "${inputs[@]}"; do
  [[ -r "$f" && -s "$f" ]] || { echo "ERROR: Missing or empty input: $f" >&2; missing=1; }
done
(( missing == 0 )) || exit 1

mkdir -p "$OUT_DIR/Additional" "$INTEGRATED_DIR"

work_tmp=$(mktemp -d "${TMPDIR:-/tmp}/fig1c-run.XXXXXX")
trap 'rm -rf "$work_tmp"' EXIT

# Outputs must be newer than this marker to count as produced by this run
stamp="$work_tmp/.run-start"
touch "$stamp"

binds=(--bind "$PROJECT" --bind "$work_tmp:/tmp")
if [[ "$OUT_DIR" != "$LEGACY_FIG_DIR" ]] && grep -Fq "$LEGACY_FIG_DIR" "$RMD"; then
  echo "NOTE: $RMD saves to $LEGACY_FIG_DIR; mapping that path onto $OUT_DIR."
  binds+=(--bind "$OUT_DIR:$LEGACY_FIG_DIR")
fi

"$RUNTIME" exec --cleanenv --containall \
  "${binds[@]}" \
  --home "$work_tmp" \
  --pwd "$PROJECT" \
  "$SIF" Rscript --vanilla - "$RMD" "$OUT_DIR" <<'RS'
args <- commandArgs(trailingOnly = TRUE)
rmd_abs <- normalizePath(args[1], mustWork = TRUE)
out_dir <- normalizePath(args[2], mustWork = TRUE)

options(bitmapType = "cairo")

# Fail now, not hours in, if a package the Rmd needs is missing from the image
needed <- c(
  "rmarkdown", "rmdformats", "knitr", "Seurat", "future", "ggplot2", "dplyr",
  "harmony", "unikn", "RColorBrewer", "yarrr", "scales", "ggsci", "cluster",
  "patchwork", "purrr", "networkD3", "FNN", "ggthemes", "colorspace", "MASS",
  "ggdendro", "gtable", "qs"
)
absent <- needed[!vapply(needed, requireNamespace, logical(1), quietly = TRUE)]
if (length(absent) > 0) {
  stop("Packages missing from the container: ", paste(absent, collapse = ", "))
}
stopifnot(isTRUE(capabilities("cairo")))

# FindClusters(algorithm = 4) is Leiden and needs a backend inside the image
leiden_ok <- requireNamespace("leidenbase", quietly = TRUE) ||
  (requireNamespace("reticulate", quietly = TRUE) &&
     isTRUE(tryCatch(reticulate::py_module_available("leidenalg"), error = function(e) FALSE)))
if (!leiden_ok) {
  message("WARNING: no Leiden backend found (R 'leidenbase' or Python 'leidenalg'). ",
          "FindClusters(algorithm = 4) may fail.")
}

# Allow rstudioapi::getSourceEditorContext()$path to work outside RStudio
if (requireNamespace("rstudioapi", quietly = TRUE)) {
  ns <- asNamespace("rstudioapi")
  unlockBinding("getSourceEditorContext", ns)
  assign("getSourceEditorContext", function(id = NULL) list(path = rmd_abs), envir = ns)
  lockBinding("getSourceEditorContext", ns)
}

# Ensure RStudio Server's bundled pandoc is found if not already on PATH
if (!rmarkdown::pandoc_available()) {
  candidates <- c(
    "/usr/lib/rstudio-server/bin/quarto/bin/tools/x86_64",
    "/usr/lib/rstudio-server/bin/quarto/bin/tools",
    "/usr/lib/rstudio-server/bin/pandoc"
  )
  hit <- candidates[file.exists(file.path(candidates, "pandoc"))][1]
  if (!is.na(hit)) Sys.setenv(RSTUDIO_PANDOC = hit)
}
stopifnot(rmarkdown::pandoc_available())

rmarkdown::render(
  input             = rmd_abs,
  output_dir        = out_dir,
  intermediates_dir = tempdir(),
  envir             = new.env(parent = globalenv()),
  quiet             = FALSE
)
RS

# Verify expected outputs: present, non-empty, and written by this run
expected=(
  "$OUT_DIR/Fig_1C.pdf"
  "$OUT_DIR/Fig_1C.png"
  "$OUT_DIR/Fig_1C_outlined.pdf"
  "$OUT_DIR/Fig_1C_outlined.png"
  "$OUT_DIR/Fig_S1.pdf"
  "$OUT_DIR/Fig_S1.png"
  "$OUT_DIR/Additional/UMAP_celltypes_merged_labels_no_legend.pdf"
  "$OUT_DIR/Additional/UMAP_celltypes_merged_labels_no_legend.png"
  "$OUT_DIR/Figure_1C.html"
  "$INTEGRATED_DIR/Protein_base_embedding.rds"
)

failed=0
for out_file in "${expected[@]}"; do
  if [[ ! -s "$out_file" ]]; then
    echo "ERROR: Expected output missing: $out_file" >&2; failed=1
  elif [[ ! "$out_file" -nt "$stamp" ]]; then
    echo "ERROR: Output not updated by this run: $out_file" >&2; failed=1
  fi
done
(( failed == 0 )) || exit 1

echo "Done. Outputs written to:"
printf '  %s\n' "${expected[@]}"
