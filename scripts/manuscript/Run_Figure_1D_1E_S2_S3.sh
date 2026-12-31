#!/usr/bin/env bash
#SBATCH --job-name=fig1d_1e_s2_dna_integration
#SBATCH --cpus-per-task=10
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=Figure_1D_1E_S2_S3-%j.log

set -euo pipefail

PROJECT="/project/meadlab/shared/MDS_TP53_Data_Check"
SIF="$PROJECT/envs/containers/renv.sif"
RMD="$PROJECT/scripts/manuscript/Figure_1D_1E_S2_S3.Rmd"
OUT_DIR="$PROJECT/results/figures"
INTEGRATED_DIR="$PROJECT/results/integrated"
SUMMARY_DIR="$PROJECT/results/summaries"
HTO_DIR="$PROJECT/resources/HTO_barcodes"

# Figure_1D_1E_S2_S3.Rmd reads the HTO barcodes from, and saves summaries and
# figures to, hard-coded folders of the original project. If the Rmd still
# contains that project path, it is mapped onto $PROJECT inside the container,
# so every file is read from and written to this project and the original
# project is never touched.
LEGACY_PROJECT="/project/meadlab/shared/02__Projects/02b__Tapestri"

# The Rmd loads Python (anndata, for the .h5ad export with sceasy) from this
# hard-coded conda environment. If the Rmd still contains it, the environment
# is mounted read-only at the same path inside the container.
SCEASY_ENV="/project/meadlab/kgurashi/miniconda3/envs/sceasy"

RUNTIME=$(command -v apptainer || command -v singularity) || {
  echo "ERROR: Load Apptainer or Singularity first." >&2
  exit 1
}

# Experiment/donor folders read by Figure_1D_1E_S2_S3.Rmd (22 samples)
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
EMBEDDING="$INTEGRATED_DIR/Protein_base_embedding.rds"   # made by Run_Figure_1C_S1.sh
inputs=(
  "$SIF" "$RMD" "$EMBEDDING"
  "$HTO_DIR/PT19_MDS011_HTO_positive_barcodes.csv"
  "$HTO_DIR/PT20_pMDS001_HTO_positive_barcodes.csv"
)
for s in "${SAMPLES[@]}"; do
  inputs+=(
    "$PROJECT/results/per_sample/$s/dna_cnv/matrices/All_aberrancies.csv"
    "$PROJECT/results/per_sample/$s/dna_cnv/variants/all_variants/NGT_all_variants.csv"
    "$PROJECT/results/per_sample/$s/dna_cnv/variants/all_variants/variant_metadata_all_variants.csv"
  )
done

missing=0
for f in "${inputs[@]}"; do
  [[ -r "$f" && -s "$f" ]] || { echo "ERROR: Missing or empty input: $f" >&2; missing=1; }
done
[[ -s "$EMBEDDING" ]] || echo "HINT: Run Run_Figure_1C_S1.sh first; it writes $EMBEDDING." >&2

conda_env="none"
if [[ -r "$RMD" ]] && grep -Fq "$SCEASY_ENV" "$RMD"; then
  if [[ -x "$SCEASY_ENV/bin/python" ]]; then
    conda_env="$SCEASY_ENV"
  else
    echo "ERROR: Conda environment missing or not readable: $SCEASY_ENV" >&2; missing=1
  fi
fi
(( missing == 0 )) || exit 1

mkdir -p "$OUT_DIR/Additional" "$INTEGRATED_DIR" "$SUMMARY_DIR"

work_tmp=$(mktemp -d "${TMPDIR:-/tmp}/fig1d-run.XXXXXX")
trap 'rm -rf "$work_tmp"' EXIT

# Outputs must be newer than this marker to count as produced by this run
stamp="$work_tmp/.run-start"
touch "$stamp"

binds=(--bind "$PROJECT" --bind "$work_tmp:/tmp")
if [[ "$PROJECT" != "$LEGACY_PROJECT" ]] && grep -Fq "$LEGACY_PROJECT" "$RMD"; then
  echo "NOTE: $RMD uses paths in $LEGACY_PROJECT; mapping that folder onto $PROJECT."
  binds+=(--bind "$PROJECT:$LEGACY_PROJECT")
fi
if [[ "$conda_env" != "none" ]]; then
  echo "NOTE: $RMD uses the conda environment $conda_env; mounting it read-only."
  binds+=(--bind "$conda_env:$conda_env:ro")
fi

"$RUNTIME" exec --cleanenv --containall \
  "${binds[@]}" \
  --home "$work_tmp" \
  --pwd "$PROJECT" \
  "$SIF" Rscript --vanilla - "$RMD" "$OUT_DIR" "$conda_env" <<'RS'
args <- commandArgs(trailingOnly = TRUE)
rmd_abs   <- normalizePath(args[1], mustWork = TRUE)
out_dir   <- normalizePath(args[2], mustWork = TRUE)
conda_env <- args[3]

options(bitmapType = "cairo")

# Fail now, not hours in, if a package the Rmd needs is missing from the image
needed <- c(
  "rmarkdown", "rmdformats", "knitr", "rstudioapi", "reticulate", "sceasy",
  "Seurat", "future", "ggplot2", "dplyr", "harmony", "unikn", "RColorBrewer",
  "yarrr", "scales", "ggsci", "qs", "data.table", "officer", "flextable",
  "patchwork", "ComplexHeatmap", "circlize", "colorspace", "MASS", "miloR",
  "SingleCellExperiment", "ggbeeswarm"
)
absent <- needed[!vapply(needed, requireNamespace, logical(1), quietly = TRUE)]
if (length(absent) > 0) {
  stop("Packages missing from the container: ", paste(absent, collapse = ", "))
}
stopifnot(isTRUE(capabilities("cairo")))

if (!requireNamespace("ggrastr", quietly = TRUE)) {
  message("NOTE: 'ggrastr' is not in the container. UMAP points stay vector in the PDFs.")
}

# sceasy::convertFormat(to = "anndata") needs the Python module 'anndata'.
# Same call as in the Rmd, so the Rmd's own call later changes nothing.
if (conda_env != "none") {
  reticulate::use_condaenv(conda_env)
  if (!reticulate::py_module_available("anndata")) {
    stop("Python module 'anndata' cannot be loaded from ", conda_env)
  }
} else {
  message("NOTE: the Rmd does not use the expected conda environment. ",
          "The Python module 'anndata' was not checked.")
}

# Allow rstudioapi::getSourceEditorContext()$path to work outside RStudio
ns <- asNamespace("rstudioapi")
unlockBinding("getSourceEditorContext", ns)
assign("getSourceEditorContext", function(id = NULL) list(path = rmd_abs), envir = ns)
lockBinding("getSourceEditorContext", ns)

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
  "$OUT_DIR/Fig_1D.pdf"
  "$OUT_DIR/Fig_1D.png"
  "$OUT_DIR/Fig_1E.pdf"
  "$OUT_DIR/Fig_1E.png"
  "$OUT_DIR/Fig_S2.pdf"
  "$OUT_DIR/Fig_S2.png"
  "$OUT_DIR/Additional/Fig_1D_no_legend.pdf"
  "$OUT_DIR/Additional/Fig_1D_no_legend.png"
  "$OUT_DIR/Additional/SC_vs_Bulk_VAF/VAFs_correlation.pdf"
  "$OUT_DIR/Additional/SC_vs_Bulk_VAF/VAFs_correlation.png"
  "$OUT_DIR/Additional/SC_vs_Bulk_VAF/scVAF_vs_bulkVAF_residuals_all_mutations.csv"
  "$OUT_DIR/$(basename "${RMD%.*}").html"
  "$INTEGRATED_DIR/DNA_Integrated.rds"
  "$SUMMARY_DIR/mutation_summary_per_sample.csv"
  "$SUMMARY_DIR/genotyping_per_variant.csv"
  "$SUMMARY_DIR/genotyping_per_sample.csv"
  "$SUMMARY_DIR/clones_per_sample.csv"
  "$SUMMARY_DIR/Per_patient_genotyping_summary.pptx"
)

failed=0
for out_file in "${expected[@]}"; do
  if [[ ! -s "$out_file" ]]; then
    echo "ERROR: Expected output missing: $out_file" >&2; failed=1
  elif [[ ! "$out_file" -nt "$stamp" ]]; then
    echo "ERROR: Output not updated by this run: $out_file" >&2; failed=1
  fi
done

# Per-sample figures: the file names depend on the data, so each folder must
# hold at least one PDF written by this run
per_sample_dirs=(
  "$OUT_DIR/Additional/Mutations"
  "$OUT_DIR/Additional/Clones"
  "$OUT_DIR/Additional/Comutations"
)
for d in "${per_sample_dirs[@]}"; do
  n_new=0
  if [[ -d "$d" ]]; then
    n_new=$(find "$d" -maxdepth 1 -type f -name '*.pdf' -newer "$stamp" | wc -l)
  fi
  if (( n_new == 0 )); then
    echo "ERROR: No PDF written by this run in: $d" >&2; failed=1
  else
    echo "$d: $n_new PDF file(s) written by this run"
  fi
done
(( failed == 0 )) || exit 1

echo "Done. Outputs written to:"
printf '  %s\n' "${expected[@]}" "${per_sample_dirs[@]}"
