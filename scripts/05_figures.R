# 05_figures.R
#
# Redraws every figure (PNG and PDF) from the saved results, without refitting
# anything, and copies the PDFs into the report's figures/ folder. Handy after
# changing a figure: rerunning scripts 01 and 02 takes over an hour, this
# takes a few seconds.
#
# Run from the project root after scripts 01-04:
#   Rscript scripts/05_figures.R
# Package: ggplot2.


# ---- Shared helpers from scripts 01-04 --------------------------------------

# Finds a sibling script whether this file is run with Rscript or source().
locate_script <- function(name) {
  this_file <- tryCatch(sys.frame(1)$ofile, error = function(e) NULL)
  if (is.null(this_file)) {
    arg <- grep("^--file=", commandArgs(FALSE), value = TRUE)
    if (length(arg)) this_file <- sub("^--file=", "", arg[1])
  }
  paths <- c(if (length(this_file)) file.path(dirname(this_file), name),
             name, file.path("scripts", name))
  found <- paths[file.exists(paths)]
  if (!length(found)) stop("Cannot find ", name, "; keep the scripts together in one folder.")
  found[1]
}
source(locate_script("03_descriptive_statistics.R"), local = TRUE)
source(locate_script("04_pool_selection.R"), local = TRUE)


# ---- Main -------------------------------------------------------------------

draw_all_figures <- function(results = "results",
                             figures = file.path("LLM_Evaluation", "figures")) {
  library(ggplot2)

  # The descriptive figures come straight from the data (no model involved).
  run_descriptives(file.path(results, "descriptive"))

  # Measurement: the saved full-data fit holds the draws needed for the
  # trace and rank plots.
  meas <- file.path(results, "measurement")
  fit <- readRDS(file.path(meas, "probit_all.rds"))
  plot_dimension_selection(fit$selection, meas)
  plot_loglik_trace(fit, meas)
  plot_worst_parameters(fit, fit$diagnostics, meas)
  magnitude <- read.csv(file.path(meas, "family_loadings_varimax.csv"),
                        row.names = 1, check.names = FALSE)
  plot_family_loadings(as.matrix(magnitude), meas)
  plot_latent_profiles(fit, fit$varimax_rotation, meas)

  # Prediction, with and without the supplementary specifications.
  for (dir in c("prediction", "prediction_extensions")) {
    path <- file.path(results, dir)
    if (!file.exists(file.path(path, "prediction_metrics.csv"))) next
    plot_prediction(read.csv(file.path(path, "prediction_metrics.csv")),
                    read.csv(file.path(path, "routing_metrics.csv")), path)
  }

  # Selection within candidate pools.
  pools <- file.path(results, "pool_selection")
  plot_pools(read.csv(file.path(pools, "pool_selection_summary.csv")),
             read.csv(file.path(pools, "pool_selection_by_task_group.csv")), pools)

  # Copy the PDFs into the report folder. The extension figures share names
  # with the main prediction figures, so they get a prefix.
  dir.create(figures, recursive = TRUE, showWarnings = FALSE)
  pdfs <- list.files(results, pattern = "\\.pdf$", recursive = TRUE, full.names = TRUE)
  pdfs <- pdfs[!grepl("archive", pdfs)]
  target <- ifelse(grepl("prediction_extensions", pdfs),
                   paste0("extensions_", basename(pdfs)), basename(pdfs))
  stopifnot(!anyDuplicated(target))
  file.copy(pdfs, file.path(figures, target), overwrite = TRUE)
  message("Copied ", length(pdfs), " PDF figures to ", figures)
  invisible(target)
}

if (sys.nframe() == 0L) draw_all_figures()
