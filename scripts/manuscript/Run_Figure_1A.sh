#!/usr/bin/env bash
#SBATCH --job-name=fig1a_oncoprint
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=Figure_1A-%j.log

set -euo pipefail

PROJECT="/project/meadlab/shared/MDS_TP53_Data_Check"
SIF="$PROJECT/envs/containers/renv.sif"
RMD="$PROJECT/scripts/manuscript/Figure_1A.Rmd"
OUT_DIR="$PROJECT/results/figures"

RUNTIME=$(command -v apptainer || command -v singularity) || {
  echo "ERROR: Load Apptainer or Singularity first." >&2
  exit 1
}

# Pre-flight checks
for f in \
  "$SIF" \
  "$RMD" \
  "$PROJECT/cohort_metadata/Cohort_clinical_metadata.csv" \
  "$PROJECT/cohort_metadata/Cohort_mutation_metadata.csv" \
  "$PROJECT/cohort_metadata/Cohort_laboratory_data.csv" \
  "$PROJECT/cohort_metadata/Cohort_single_cell_metadata.csv" \
  "$PROJECT/cohort_metadata/Cohort_number_TP53_mutations.csv"
do
  [[ -r "$f" && -s "$f" ]] || { echo "ERROR: Missing or empty input: $f" >&2; exit 1; }
done

mkdir -p "$OUT_DIR/Additional"

work_tmp=$(mktemp -d "${TMPDIR:-/tmp}/fig1a-run.XXXXXX")
trap 'rm -rf "$work_tmp"' EXIT

"$RUNTIME" exec --cleanenv --containall \
  --bind "$PROJECT" \
  --bind "$work_tmp:/tmp" \
  --home "$work_tmp" \
  --pwd "$PROJECT" \
  "$SIF" Rscript --vanilla - "$RMD" "$OUT_DIR" <<'RS'
args <- commandArgs(trailingOnly = TRUE)
rmd_abs <- normalizePath(args[1], mustWork = TRUE)
out_dir <- normalizePath(args[2], mustWork = TRUE)

options(bitmapType = "cairo")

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

# Verify expected outputs
for out_file in "$OUT_DIR/Fig_1A.pdf" "$OUT_DIR/Fig_1A.png" "$OUT_DIR/Figure_1A.html"; do
  [[ -s "$out_file" ]] || { echo "ERROR: Expected output missing: $out_file" >&2; exit 1; }
done

echo "Done. Outputs written to:"
echo "  $OUT_DIR/Fig_1A.pdf"
echo "  $OUT_DIR/Fig_1A.png"
echo "  $OUT_DIR/Figure_1A.html"
echo "  $OUT_DIR/Additional/Oncoprint_PT*.{pdf,png}"