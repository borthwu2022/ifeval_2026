# Task 4: model selection within restricted candidate pools of LLMs.
# Run from the project root after script 02. Reads the out-of-fold predictions
# written by script 02 and the two data CSVs; no model is refit.
# Package: ggplot2.
#
# Across all 122 LLM entries, the best overall LLM passes 97% of prompts, so
# selection rules have almost no room to improve on it. A user typically picks
# among the models they can access, so we also evaluate every rule within
# smaller candidate pools:
#   - random pools of m LLMs (the same pool for every prompt), averaged over
#     many random draws;
#   - all LLMs except the top k by overall training success rate, with the
#     ranking taken from each outer fold's training prompts only.
# Within a pool, each rule picks the LLM with the highest score for the prompt,
# breaking ties by the training-fold overall rate, exactly as in script 02.
# Intervals are 95% paired bootstrap intervals over prompts, conditional on the
# cross-validated predictions and on the drawn pools (Appendix H.3).

# Find the companion scripts whether invoked by Rscript or source().
script_file <- tryCatch(sys.frame(1)$ofile, error = function(e) NULL)
if (is.null(script_file)) {
  script_arg <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  if (length(script_arg)) script_file <- sub("^--file=", "", script_arg[1])
}
candidates <- c(if (length(script_file)) file.path(dirname(script_file), "02_logistic_prediction.R"),
                "02_logistic_prediction.R", file.path("scripts", "02_logistic_prediction.R"))
prediction_script <- candidates[file.exists(candidates)][1]
if (is.na(prediction_script)) stop("Keep the R scripts in the same directory.")
source(prediction_script, local = TRUE)

# Chosen LLM for every prompt. `members` lists, for each outer fold, the row
# indices of the LLMs in the pool; `rates` holds the training-fold overall rates.
pool_choice <- function(S, members, rates, fold) {
  chosen <- integer(ncol(S))
  for (k in names(members)) {
    j <- which(fold == as.integer(k))
    idx <- members[[k]]
    chosen[j] <- idx[choose_llm(S[idx, j, drop = FALSE], rates[idx, j[1]])]
  }
  chosen
}

main_pools <- function(pred_dir = file.path("results", "prediction"),
                       out = file.path("results", "pool_selection"),
                       sizes = c(5, 10, 20), n_pools = 400, exclude_top = c(10, 30),
                       kappa = 10, B = 2000, seed = 2026) {
  library(ggplot2)
  dir.create(out, recursive = TRUE, showWarnings = FALSE)
  Y <- read_ifeval(); n <- nrow(Y); J <- ncol(Y)
  md <- read_metadata(colnames(Y))
  p <- read.csv(file.path(pred_dir, "out_of_fold_predictions.csv"), check.names = FALSE)
  as_mat <- function(x) matrix(x, n, J, dimnames = dimnames(Y))
  stopifnot(nrow(p) == n * J, identical(p$model[seq_len(n)], rownames(Y)),
            identical(p$prompt[seq(1, n * J, by = n)], colnames(Y)),
            all(as_mat(p$observed) == Y))
  fold <- p$outer_fold[seq(1, n * J, by = n)]
  folds <- as.character(sort(unique(fold)))
  R <- as_mat(p$historical_rate)

  # Historical instruction-type scores (Appendix H.2), from training prompts only.
  H <- matrix(NA_real_, n, J, dimnames = dimnames(Y))
  for (k in as.integer(folds)) {
    tr <- fold != k; te <- fold == k
    H[, te] <- historical_type_scores(Y[, tr, drop = FALSE], md$types[tr, , drop = FALSE],
                                      md$types[te, , drop = FALSE], kappa)
  }
  specs <- setdiff(names(p), c("model", "prompt", "outer_fold", "observed", "historical_rate"))
  scores <- c(list(best_overall = R, historical_type = H),
              setNames(lapply(specs, function(s) as_mat(p[[s]])), specs))

  # Candidate pools: lists of per-fold member sets.
  same_everywhere <- function(idx) setNames(rep(list(idx), length(folds)), folds)
  set.seed(seed)
  configs <- list(list(label = "All LLMs", size = n, sets = list(same_everywhere(seq_len(n)))))
  for (m in sizes)
    configs[[length(configs) + 1L]] <- list(label = paste("Random", m), size = m,
      sets = lapply(seq_len(n_pools), function(r) same_everywhere(sort(sample.int(n, m)))))
  for (k_top in exclude_top) {
    members <- lapply(folds, function(k) {
      r <- R[, which(fold == as.integer(k))[1]]
      sort(setdiff(seq_len(n), order(-r)[seq_len(k_top)]))
    })
    configs[[length(configs) + 1L]] <- list(label = paste("Excluding top", k_top),
      size = n - k_top, sets = list(setNames(members, folds)))
  }

  set.seed(seed + 1L)
  boot_idx <- matrix(sample.int(J, J * B, replace = TRUE), J, B)
  boot_ci <- function(d) unname(quantile(colMeans(matrix(d[boot_idx], nrow = J)), c(0.025, 0.975)))

  summary_rows <- by_prompt <- list()
  for (cfg in configs) {
    message("Evaluating pool: ", cfg$label)
    policies <- c(names(scores), "oracle")
    pass <- setNames(lapply(policies, function(x) numeric(J)), policies)  # mean success per prompt
    per_pool <- matrix(NA_real_, length(cfg$sets), length(policies), dimnames = list(NULL, policies))
    n_selected <- setNames(numeric(length(policies)), policies)
    for (r in seq_along(cfg$sets)) {
      members <- cfg$sets[[r]]
      for (pol in names(scores)) {
        chosen <- pool_choice(scores[[pol]], members, R, fold)
        y <- Y[cbind(chosen, seq_len(J))]
        pass[[pol]] <- pass[[pol]] + y
        per_pool[r, pol] <- mean(y)
        n_selected[pol] <- n_selected[pol] + length(unique(chosen))
      }
      y <- vapply(seq_len(J), function(j) max(Y[members[[as.character(fold[j])]], j]), numeric(1))
      pass$oracle <- pass$oracle + y
      per_pool[r, "oracle"] <- mean(y)
    }
    S <- length(cfg$sets)
    pass <- lapply(pass, function(x) x / S)
    summary_rows[[cfg$label]] <- do.call(rbind, lapply(policies, function(pol) {
      d_best <- pass[[pol]] - pass$best_overall
      d_hist <- pass[[pol]] - pass$historical_type
      ci_best <- boot_ci(d_best); ci_hist <- boot_ci(d_hist)
      data.frame(pool = cfg$label, pool_size = cfg$size, n_pools = S, policy = pol,
                 success_rate = mean(pass[[pol]]),
                 gain_vs_best_overall = mean(d_best),
                 ci_lower_vs_best_overall = ci_best[1], ci_upper_vs_best_overall = ci_best[2],
                 gain_vs_historical_type = mean(d_hist),
                 ci_lower_vs_historical_type = ci_hist[1], ci_upper_vs_historical_type = ci_hist[2],
                 share_pools_better_than_best = mean(per_pool[, pol] > per_pool[, "best_overall"] + 1e-12),
                 share_pools_worse_than_best = mean(per_pool[, pol] < per_pool[, "best_overall"] - 1e-12),
                 mean_models_selected = if (pol == "oracle") NA_real_ else n_selected[[pol]] / S)
    }))
    by_prompt[[cfg$label]] <- data.frame(pool = cfg$label, prompt = colnames(Y), outer_fold = fold,
                                         as.data.frame(pass, check.names = FALSE), check.names = FALSE)
  }
  summary <- do.call(rbind, summary_rows); rownames(summary) <- NULL
  write.csv(summary, file.path(out, "pool_selection_summary.csv"), row.names = FALSE)
  bp <- do.call(rbind, by_prompt)
  write.csv(bp, file.path(out, "pool_selection_by_prompt.csv"), row.names = FALSE)

  # Breakdown by kind of task: prompts grouped by the instruction families they
  # contain and by instruction count. A prompt counts in every family it
  # contains, so family groups overlap and are not independent effects.
  # Intervals resample prompts within each group.
  policies_all <- c(names(scores), "oracle")
  counts <- sort(unique(md$count))
  grouping <- c(
    lapply(setNames(colnames(md$families), colnames(md$families)), function(f)
      list(type = "instruction family", ids = colnames(Y)[md$families[, f] == 1])),
    lapply(setNames(counts, paste(counts, ifelse(counts == 1, "instruction", "instructions"))),
           function(k) list(type = "instruction count", ids = colnames(Y)[md$count == k])))
  set.seed(seed + 2L)
  breakdown <- list()
  for (label in names(by_prompt)) for (g in names(grouping)) {
    x <- bp[bp$pool == label & bp$prompt %in% grouping[[g]]$ids, ]
    m <- nrow(x)
    bi <- matrix(sample.int(m, m * B, replace = TRUE), m, B)
    ci <- function(d) unname(quantile(colMeans(matrix(d[bi], nrow = m)), c(0.025, 0.975)))
    for (pol in setdiff(policies_all, "best_overall")) {
      d_best <- x[[pol]] - x$best_overall
      d_hist <- x[[pol]] - x$historical_type
      cb <- ci(d_best); ch <- ci(d_hist)
      breakdown[[length(breakdown) + 1L]] <- data.frame(
        pool = label, group_type = grouping[[g]]$type, group = g, n_prompts = m, policy = pol,
        success_rate = mean(x[[pol]]), best_overall_success = mean(x$best_overall),
        gain_vs_best_overall = mean(d_best),
        ci_lower_vs_best_overall = cb[1], ci_upper_vs_best_overall = cb[2],
        gain_vs_historical_type = mean(d_hist),
        ci_lower_vs_historical_type = ch[1], ci_upper_vs_historical_type = ch[2])
    }
  }
  breakdown <- do.call(rbind, breakdown)
  write.csv(breakdown, file.path(out, "pool_selection_by_task_group.csv"), row.names = FALSE)

  fam <- breakdown[breakdown$group_type == "instruction family" &
                   breakdown$policy %in% c("historical_type", "M3_skills_interactions"), ]
  fam$pool <- factor(fam$pool, levels = names(by_prompt))
  fam$group <- factor(fam$group, levels = rev(colnames(md$families)))
  p <- ggplot(fam, aes(group, gain_vs_best_overall, colour = policy)) +
    geom_hline(yintercept = 0, linetype = "dashed") +
    geom_pointrange(aes(ymin = ci_lower_vs_best_overall, ymax = ci_upper_vs_best_overall),
                    position = position_dodge(width = 0.6), size = 0.3) +
    coord_flip() + facet_wrap(~ pool, ncol = 3) +
    scale_y_continuous(labels = scales::label_percent()) + theme_bw() +
    labs(x = NULL, y = "Gain vs. best overall LLM in pool (95% paired bootstrap)",
         colour = "Selection rule")
  save_plot(p, file.path(out, "pool_selection_by_family.png"), 12, 7)

  # Consistency check: the all-LLM pool must reproduce script 02's routing results.
  routing_path <- file.path(pred_dir, "routing_metrics.csv")
  if (file.exists(routing_path)) {
    rm_02 <- read.csv(routing_path)
    all_pool <- summary[summary$pool == "All LLMs", ]
    shared <- intersect(rm_02$policy, all_pool$policy)
    gap <- max(abs(rm_02$success_rate[match(shared, rm_02$policy)] -
                   all_pool$success_rate[match(shared, all_pool$policy)]))
    if (gap > 1e-12) warning("All-LLM pool differs from routing_metrics.csv by ", gap)
    else message("All-LLM pool matches script 02's routing_metrics.csv")
  }

  plot_df <- summary[!summary$policy %in% c("best_overall", "oracle"), ]
  plot_df$pool <- factor(plot_df$pool, levels = names(summary_rows))
  p <- ggplot(plot_df, aes(pool, gain_vs_best_overall, colour = policy)) +
    geom_hline(yintercept = 0, linetype = "dashed") +
    geom_pointrange(aes(ymin = ci_lower_vs_best_overall, ymax = ci_upper_vs_best_overall),
                    position = position_dodge(width = 0.6)) +
    scale_y_continuous(labels = scales::label_percent()) + theme_bw() +
    theme(axis.text.x = element_text(angle = 20, hjust = 1)) +
    labs(x = "Candidate pool", y = "Gain vs. best overall LLM in pool (95% paired bootstrap)",
         colour = "Selection rule")
  save_plot(p, file.path(out, "pool_selection_gain.png"), 9, 5)
  print(summary[, c("pool", "policy", "success_rate", "gain_vs_best_overall",
                    "ci_lower_vs_best_overall", "ci_upper_vs_best_overall",
                    "gain_vs_historical_type", "ci_lower_vs_historical_type",
                    "ci_upper_vs_historical_type")], digits = 3)
  invisible(summary)
}

if (sys.nframe() == 0L) main_pools()
