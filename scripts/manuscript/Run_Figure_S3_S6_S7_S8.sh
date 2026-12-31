#!/usr/bin/env bash
#SBATCH --job-name=figs3_s6_s7_s8
#SBATCH --cpus-per-task=10
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=Figure_S3_S6_S7_S8-%j.log

set -euo pipefail

PROJECT="/project/meadlab/shared/MDS_TP53_Data_Check"
SIF="$PROJECT/envs/containers/renv.sif"
RMD="$PROJECT/scripts/manuscript/Figure_S3_S6_S7_S8.Rmd"
OUT_DIR="$PROJECT/results/figures"
INTEGRATED_DIR="$PROJECT/results/integrated"

# If the Rmd still contains the hard-coded path of the original project, it is
# mapped onto $PROJECT inside the container, so every file is read from and
# written to this project and the original project is never touched.
LEGACY_PROJECT="/project/meadlab/shared/02__Projects/02b__Tapestri"

RUNTIME=$(command -v apptainer || command -v singularity) || {
  echo "ERROR: Load Apptainer or Singularity first." >&2
  exit 1
}

# Pre-flight checks: report every missing input, then stop
INTEGRATED="$INTEGRATED_DIR/DNA_Integrated.rds"   # made by the Figure 1D/1E/S2 job
inputs=("$SIF" "$RMD" "$INTEGRATED")

missing=0
for f in "${inputs[@]}"; do
  [[ -r "$f" && -s "$f" ]] || { echo "ERROR: Missing or empty input: $f" >&2; missing=1; }
done
[[ -s "$INTEGRATED" ]] || echo "HINT: Run the Figure 1D/1E/S2 job first; it writes $INTEGRATED." >&2
(( missing == 0 )) || exit 1

mkdir -p "$OUT_DIR"

work_tmp=$(mktemp -d "${TMPDIR:-/tmp}/figs3-run.XXXXXX")
trap 'rm -rf "$work_tmp"' EXIT

# Outputs must be newer than this marker to count as produced by this run
stamp="$work_tmp/.run-start"
touch "$stamp"

binds=(--bind "$PROJECT" --bind "$work_tmp:/tmp")
if [[ "$PROJECT" != "$LEGACY_PROJECT" ]] && grep -Fq "$LEGACY_PROJECT" "$RMD"; then
  echo "NOTE: $RMD uses paths in $LEGACY_PROJECT; mapping that folder onto $PROJECT."
  binds+=(--bind "$PROJECT:$LEGACY_PROJECT")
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

# Fail now if a package the Rmd needs is missing from the image
needed <- c(
  "rmarkdown", "rmdformats", "knitr", "rstudioapi", "Seurat", "future",
  "ggplot2", "dplyr", "harmony", "unikn", "RColorBrewer", "yarrr", "scales",
  "ggsci", "qs", "patchwork", "colorspace"
)
absent <- needed[!vapply(needed, requireNamespace, logical(1), quietly = TRUE)]
if (length(absent) > 0) {
  stop("Packages missing from the container: ", paste(absent, collapse = ", "))
}
stopifnot(isTRUE(capabilities("cairo")))

if (!requireNamespace("ggrastr", quietly = TRUE)) {
  message("NOTE: 'ggrastr' is not in the container. UMAP points stay vector in the PDFs.")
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
  "$OUT_DIR/Fig_S3.pdf"
  "$OUT_DIR/Fig_S3.png"
  "$OUT_DIR/Fig_S6_PT13_clone_lineage_composition.csv"
  "$OUT_DIR/Fig_S7_PT17_clone_lineage_composition.csv"
  "$OUT_DIR/Fig_S8_PT08_clone_lineage_composition.csv"
  "$OUT_DIR/$(basename "${RMD%.*}").html"
)

failed=0
for out_file in "${expected[@]}"; do
  if [[ ! -s "$out_file" ]]; then
    echo "ERROR: Expected output missing: $out_file" >&2; failed=1
  elif [[ ! "$out_file" -nt "$stamp" ]]; then
    echo "ERROR: Output not updated by this run: $out_file" >&2; failed=1
  fi
done

# One image per clone: the file names depend on the data, so each figure must
# have at least one PDF and one PNG written by this run
clone_figs=(Fig_S6_PT13 Fig_S7_PT17 Fig_S8_PT08)
for fig in "${clone_figs[@]}"; do
  for ext in pdf png; do
    n_new=$(find "$OUT_DIR" -maxdepth 1 -type f -size +0 -name "${fig}_clone[0-9]*.$ext" -newer "$stamp" | wc -l)
    if (( n_new == 0 )); then
      echo "ERROR: No $ext written by this run for: $fig" >&2; failed=1
    else
      echo "$fig: $((n_new)) $ext file(s) written by this run"
    fi
  done
  # Clone images left by an earlier run (e.g. clones that were since renamed)
  n_old=$(find "$OUT_DIR" -maxdepth 1 -type f -name "${fig}_clone[0-9]*" ! -newer "$stamp" | wc -l)
  (( n_old == 0 )) || echo "WARNING: $fig: $((n_old)) older clone image(s) not updated by this run in $OUT_DIR" >&2
done
(( failed == 0 )) || exit 1

echo "Done. Outputs written to:"
printf '  %s\n' "${expected[@]}"
printf '  %s\n' "${clone_figs[@]/#/$OUT_DIR/}" | sed 's/$/_clone*.pdf and .png/'
