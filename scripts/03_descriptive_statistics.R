# 03_descriptive_statistics.R
#
# Descriptive statistics for the response matrix and the prompt metadata:
# success rates by LLM, prompt, instruction type, family and count, plus a
# few checks on how the prompt-level predictors overlap. No model is fit.
#
# Run from the project root:
#   Rscript scripts/03_descriptive_statistics.R
# Results go to results/descriptive/. Package: ggplot2.


# ---- Shared helpers from script 01 ------------------------------------------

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
source(locate_script("01_irt_measurement.R"), local = TRUE)


# ---- Main analysis ----------------------------------------------------------

run_descriptives <- function(out = file.path("results", "descriptive")) {
  library(ggplot2)
  dir.create(out, recursive = TRUE, showWarnings = FALSE)
  Y <- read_ifeval()
  meta <- read_metadata(colnames(Y))
  X <- as.matrix(meta$types)
  G <- as.matrix(meta$families)
  m <- meta$count
  n <- nrow(Y); J <- ncol(Y)

  summary <- data.frame(n_models = n, n_prompts = J, n_cells = n * J,
                        n_instruction_types = ncol(X), n_families = ncol(G),
                        mean_success_rate = mean(Y),
                        min_model_success = min(rowMeans(Y)),
                        median_model_success = median(rowMeans(Y)),
                        max_model_success = max(rowMeans(Y)),
                        oracle_success_rate = mean(apply(Y, 2, max)))
  write.csv(summary, file.path(out, "data_summary.csv"), row.names = FALSE)

  model <- data.frame(model = rownames(Y), n_pass = rowSums(Y), success_rate = rowMeans(Y))
  model <- model[order(-model$success_rate, model$model), ]
  model$rank <- seq_len(n)
  write.csv(model, file.path(out, "model_success_rates.csv"), row.names = FALSE)

  prompt <- data.frame(item_id = colnames(Y), instruction_count = unname(m),
                       n_pass = colSums(Y), success_rate = colMeans(Y))
  write.csv(prompt, file.path(out, "prompt_success_rates.csv"), row.names = FALSE)

  # Success for a category is the strict whole-prompt pass rate over the
  # prompts that contain it. A prompt can contain several categories.
  category_summary <- function(A, label) {
    k <- colSums(A)
    passed <- colSums(Y %*% A)
    ans <- data.frame(category = colnames(A), n_prompts = as.integer(k),
                      share_prompts = k / J, n_model_prompt_pairs = n * k,
                      success_rate = passed / (n * k))
    names(ans)[1] <- label
    ans
  }
  by_type <- category_summary(X, "instruction_type")
  by_family <- category_summary(G, "instruction_family")
  write.csv(by_type, file.path(out, "instruction_type_summary.csv"), row.names = FALSE)
  write.csv(by_family, file.path(out, "instruction_family_summary.csv"), row.names = FALSE)

  by_count <- do.call(rbind, lapply(sort(unique(m)), function(k) {
    j <- m == k
    data.frame(instruction_count = k, n_prompts = sum(j),
               share_prompts = mean(j), success_rate = mean(Y[, j, drop = FALSE]))
  }))
  write.csv(by_count, file.path(out, "instruction_count_summary.csv"), row.names = FALSE)

  # The same rates for each LLM separately.
  model_category <- function(A, label) {
    P <- sweep(Y %*% A, 2, colSums(A), "/")
    ans <- data.frame(model = rep(rownames(Y), ncol(A)),
                      category = rep(colnames(A), each = n),
                      success_rate = as.vector(P))
    names(ans)[2] <- label
    ans
  }
  model_type <- model_category(X, "instruction_type")
  model_family <- model_category(G, "instruction_family")
  write.csv(model_type, file.path(out, "model_by_instruction_type.csv"), row.names = FALSE)
  write.csv(model_family, file.path(out, "model_by_instruction_family.csv"), row.names = FALSE)

  model_count <- do.call(rbind, lapply(sort(unique(m)), function(k)
    data.frame(model = rownames(Y), instruction_count = k,
               success_rate = rowMeans(Y[, m == k, drop = FALSE]))))
  write.csv(model_count, file.path(out, "model_by_instruction_count.csv"), row.names = FALSE)

  # Is instruction count redundant given the type indicators? Only if no
  # prompt repeats a type, so check the rank instead of assuming it.
  Q <- cbind(n2 = as.integer(m == 2), n3 = as.integer(m == 3))
  W <- cbind(X, Q)
  rank_check <- data.frame(n_columns_with_intercept = ncol(W) + 1L,
                           rank = qr(cbind(1, W))$rank,
                           n_prompts_with_repeated_type = sum(rowSums(X) != m),
                           exact_count_identity = all(rowSums(X) == m))
  write.csv(rank_check, file.path(out, "predictor_rank.csv"), row.names = FALSE)
  write.csv(as.data.frame.matrix(table(distinct_types = rowSums(X), instruction_count = m)),
            file.path(out, "instruction_count_vs_distinct_types.csv"))
  write.csv(cor(W), file.path(out, "prompt_predictor_correlations.csv"))
  write.csv(crossprod(X), file.path(out, "instruction_type_cooccurrence.csv"))

  # Figures.
  p <- ggplot(model, aes(success_rate)) +
    geom_histogram(binwidth = 0.05, boundary = 0, fill = "steelblue4", colour = "white") +
    geom_vline(xintercept = mean(Y), linetype = "dashed") +
    scale_x_continuous(labels = scales::label_percent(), breaks = seq(0, 1, 0.2)) +
    theme_bw() + labs(x = "LLM strict success rate", y = "Number of LLMs")
  save_plot(p, file.path(out, "model_success_distribution"))

  top <- head(model, 20)
  p <- ggplot(top, aes(reorder(model, success_rate), success_rate)) +
    geom_col(fill = "steelblue4") + coord_flip() +
    scale_y_continuous(limits = c(0, 1), labels = scales::label_percent()) +
    theme_bw() + labs(x = NULL, y = "Strict success rate")
  save_plot(p, file.path(out, "top_20_models"), 8, 6)

  p <- ggplot(by_family, aes(reorder(instruction_family, n_prompts), n_prompts)) +
    geom_col(fill = "steelblue4") + coord_flip() + theme_bw() +
    labs(x = NULL, y = "Number of prompts")
  save_plot(p, file.path(out, "instruction_family_frequency"), 7, 4.5)

  p <- ggplot(by_type, aes(reorder(instruction_type, success_rate), success_rate)) +
    geom_col(fill = "steelblue4") + coord_flip() +
    scale_y_continuous(limits = c(0, 1), labels = scales::label_percent()) +
    theme_bw() + labs(x = NULL, y = "Strict success rate")
  save_plot(p, file.path(out, "success_by_instruction_type"), 9, 8)

  p <- ggplot(model_family, aes(reorder(instruction_family, success_rate, median),
                               success_rate)) +
    geom_boxplot(fill = "lightsteelblue", outlier.alpha = 0.4) + coord_flip() +
    scale_y_continuous(labels = scales::label_percent()) +
    theme_bw() + labs(x = NULL, y = "LLM strict success rate")
  save_plot(p, file.path(out, "success_by_instruction_family"), 8, 5)

  # Boxes show the spread across LLMs; red points are the pooled rates.
  p <- ggplot(model_count, aes(factor(instruction_count), success_rate)) +
    geom_boxplot(fill = "lightsteelblue", outlier.alpha = 0.4) +
    geom_point(data = by_count, aes(factor(instruction_count), success_rate),
               colour = "firebrick", size = 3) +
    scale_y_continuous(labels = scales::label_percent()) +
    theme_bw() + labs(x = "Number of instructions", y = "LLM strict success rate")
  save_plot(p, file.path(out, "success_by_instruction_count"))

  p <- ggplot(by_count, aes(factor(instruction_count), n_prompts)) +
    geom_col(fill = "steelblue4", width = 0.65) +
    geom_text(aes(label = n_prompts), vjust = -0.3) + theme_bw() +
    labs(x = "Number of instructions", y = "Number of prompts")
  save_plot(p, file.path(out, "instruction_count_frequency"))

  # The top 20 LLMs by overall rate do not all share the same family profile.
  hm <- model_family[model_family$model %in% top$model, ]
  hm$model <- factor(hm$model, levels = rev(top$model))
  p <- ggplot(hm, aes(instruction_family, model, fill = success_rate)) +
    geom_tile(colour = "white", linewidth = 0.25) +
    scale_fill_viridis_c(limits = c(0, 1), labels = scales::label_percent()) +
    theme_bw() + theme(axis.text.x = element_text(angle = 45, hjust = 1)) +
    labs(x = NULL, y = NULL, fill = "Pass rate")
  save_plot(p, file.path(out, "top_models_family_heatmap"), 10, 7)

  print(summary)
  print(by_count)
  print(rank_check)
  invisible(list(summary = summary, model = model, by_type = by_type,
                 by_family = by_family, by_count = by_count))
}

if (sys.nframe() == 0L) run_descriptives()
