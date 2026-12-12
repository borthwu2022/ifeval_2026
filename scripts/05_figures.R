# 05_figures.R
#
# Redraws every figure (PNG and PDF) from the saved results, without refitting
# anything, and copies the PDFs into the report's figures/ folder. Handy after
# changing a figure: rerunning script 01 takes the better part of an hour,
# this takes a few seconds.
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

  # Dimension selection and the three final models.
  meas <- file.path(results, "measurement")
  gaps <- read.csv(file.path(meas, "cv_dimension_selection.csv"))
  chosen <- read.csv(file.path(meas, "selected_dimensions.csv"))
  plot_dimension_selection(gaps, chosen[chosen$model %in% gaps$model, ], meas)
  model_dirs <- list.files(meas, pattern = "^model_", full.names = TRUE)
  for (dir in model_dirs) plot_model(readRDS(file.path(dir, "fit_summary.rds")), dir)

  # Test-set predictions and selection.
  pred <- file.path(results, "prediction")
  plot_prediction(read.csv(file.path(pred, "prediction_metrics.csv")),
                  read.csv(file.path(pred, "routing_metrics.csv")), pred)

  # Selection within candidate pools.
  pools <- file.path(results, "pool_selection")
  plot_pools(read.csv(file.path(pools, "pool_selection_summary.csv")),
             read.csv(file.path(pools, "pool_selection_by_task_group.csv")), pools)

  # Replace the PDFs in the report folder. Figures of the fitted models share
  # names across models, so they get the model as a prefix (T_probit_trace.pdf).
  dir.create(figures, recursive = TRUE, showWarnings = FALSE)
  file.remove(list.files(figures, pattern = "\\.pdf$", full.names = TRUE))
  pdfs <- unlist(lapply(c("descriptive", "measurement", "prediction", "pool_selection"),
    function(d) list.files(file.path(results, d), pattern = "\\.pdf$",
                           recursive = TRUE, full.names = TRUE)))
  model <- ifelse(grepl("model_[A-Z]", pdfs), sub(".*model_([A-Z]).*", "\\1_", pdfs), "")
  target <- paste0(model, basename(pdfs))
  stopifnot(!anyDuplicated(target))
  file.copy(pdfs, file.path(figures, target), overwrite = TRUE)
  message("Copied ", length(pdfs), " PDF figures to ", figures)
  invisible(target)
}

if (sys.nframe() == 0L) draw_all_figures()
