# 04_pool_selection.R
#
# Model selection within restricted candidate pools.
#
# Across all 122 LLM entries the best overall LLM already passes 97% of the
# prompts, which leaves a selection rule almost nothing to improve on. In
# practice a user chooses among the models they can actually use, so we also
# compare the selection rules inside smaller pools:
#   - random pools of m LLMs (one pool for all prompts), averaged over many
#     random draws;
#   - all LLMs except the top k by overall training success, with the ranking
#     taken from each outer fold's training prompts.
# Inside a pool, every rule picks the LLM with the highest score for the
# prompt and breaks ties by overall training rate, exactly as in script 02.
# Finally, the gains are broken down by instruction family and count.
#
# Intervals are 95% paired bootstrap intervals over prompts. They are
# conditional on the cross-validated predictions and on the drawn pools.
#
# Run from the project root after script 02:
#   Rscript scripts/04_pool_selection.R
# Nothing is refit; the script reads results/prediction/out_of_fold_predictions.csv
# and the two data files. Results go to results/pool_selection/. Package: ggplot2.


# ---- Shared helpers from scripts 01 and 02 ----------------------------------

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
source(locate_script("02_logistic_prediction.R"), local = TRUE)


# ---- Choosing within a pool -------------------------------------------------

# The LLM each prompt gets under one rule. `members` lists, for every outer
# fold, the row indices of the LLMs in the pool; `rates` holds the overall
# training rates used to break ties.
pool_choice <- function(S, members, rates, fold) {
  chosen <- integer(ncol(S))
  for (k in names(members)) {
    j <- which(fold == as.integer(k))
    idx <- members[[k]]
    chosen[j] <- idx[choose_llm(S[idx, j, drop = FALSE], rates[idx, j[1]])]
  }
  chosen
}


# ---- Figures ----------------------------------------------------------------

# Gains over the best LLM in each pool, overall and by instruction family,
# drawn from the saved pool_selection_summary.csv and
# pool_selection_by_task_group.csv tables.
plot_pools <- function(summary, breakdown, out) {
  pools <- unique(summary$pool)
  rules <- setdiff(unique(summary$policy), c("best_overall", "oracle"))
  gains <- summary[summary$policy %in% rules, ]
  gains$pool <- factor(gains$pool, levels = pools)
  gains$rule <- factor(pretty_rule(gains$policy), levels = pretty_rule(rules))
  p <- ggplot(gains, aes(pool, gain_vs_best_overall, colour = rule)) +
    geom_hline(yintercept = 0, linetype = "dashed") +
    geom_pointrange(aes(ymin = ci_lower_vs_best_overall, ymax = ci_upper_vs_best_overall),
                    position = position_dodge(width = 0.6)) +
    scale_y_continuous(labels = scales::label_percent()) + theme_bw() +
    theme(axis.text.x = element_text(angle = 20, hjust = 1)) +
    labs(x = "Candidate pool", y = "Gain vs. best overall LLM in pool (95% paired bootstrap)",
         colour = "Selection rule")
  save_plot(p, file.path(out, "pool_selection_gain"), 9, 5)

  fam <- breakdown[breakdown$group_type == "instruction family" &
                     breakdown$policy %in% c("historical_type", "M3_skills_interactions"), ]
  fam$pool <- factor(fam$pool, levels = pools)
  fam$group <- factor(fam$group, levels = rev(sort(unique(fam$group))))
  fam$rule <- pretty_rule(fam$policy)
  p <- ggplot(fam, aes(group, gain_vs_best_overall, colour = rule)) +
    geom_hline(yintercept = 0, linetype = "dashed") +
    geom_pointrange(aes(ymin = ci_lower_vs_best_overall, ymax = ci_upper_vs_best_overall),
                    position = position_dodge(width = 0.6), size = 0.3) +
    coord_flip() + facet_wrap(~ pool, ncol = 3) +
    scale_y_continuous(labels = scales::label_percent()) + theme_bw() +
    theme(legend.position = "bottom") +
    labs(x = NULL, y = "Gain vs. best overall LLM in pool (95% paired bootstrap)",
         colour = "Selection rule")
  save_plot(p, file.path(out, "pool_selection_by_family"), 11, 7.5)
}


# ---- Main analysis ----------------------------------------------------------

run_pool_selection <- function(pred_dir = file.path("results", "prediction"),
                               out = file.path("results", "pool_selection"),
                               sizes = c(5, 10, 20), n_pools = 400,
                               exclude_top = c(10, 30), kappa = 10, B = 2000,
                               seed = 2026) {
  library(ggplot2)
  dir.create(out, recursive = TRUE, showWarnings = FALSE)
  Y <- read_ifeval()
  n <- nrow(Y); J <- ncol(Y)
  meta <- read_metadata(colnames(Y))

  preds <- read.csv(file.path(pred_dir, "out_of_fold_predictions.csv"), check.names = FALSE)
  as_matrix <- function(x) matrix(x, n, J, dimnames = dimnames(Y))
  stopifnot(nrow(preds) == n * J,
            identical(preds$model[seq_len(n)], rownames(Y)),
            identical(preds$prompt[seq(1, n * J, by = n)], colnames(Y)),
            all(as_matrix(preds$observed) == Y))
  fold <- preds$outer_fold[seq(1, n * J, by = n)]
  folds <- as.character(sort(unique(fold)))
  R <- as_matrix(preds$historical_rate)

  # Historical-rate-by-type scores, from each fold's training prompts only.
  H <- matrix(NA_real_, n, J, dimnames = dimnames(Y))
  for (k in as.integer(folds)) {
    train <- fold != k; test <- fold == k
    H[, test] <- historical_type_scores(Y[, train, drop = FALSE],
                                        meta$types[train, , drop = FALSE],
                                        meta$types[test, , drop = FALSE], kappa)
  }
  specs <- setdiff(names(preds), c("model", "prompt", "outer_fold", "observed", "historical_rate"))
  scores <- c(list(best_overall = R, historical_type = H),
              setNames(lapply(specs, function(s) as_matrix(preds[[s]])), specs))

  # Candidate pools. Each pool is a list of member sets, one per outer fold.
  same_in_every_fold <- function(idx) setNames(rep(list(idx), length(folds)), folds)
  set.seed(seed)
  pools <- list(list(label = "All LLMs", size = n, sets = list(same_in_every_fold(seq_len(n)))))
  for (m in sizes) {
    pools[[length(pools) + 1L]] <- list(
      label = paste("Random", m), size = m,
      sets = lapply(seq_len(n_pools), function(r) same_in_every_fold(sort(sample.int(n, m)))))
  }
  for (k_top in exclude_top) {
    members <- lapply(folds, function(k) {
      r <- R[, which(fold == as.integer(k))[1]]
      sort(setdiff(seq_len(n), order(-r)[seq_len(k_top)]))
    })
    pools[[length(pools) + 1L]] <- list(label = paste("Excluding top", k_top),
                                        size = n - k_top, sets = list(setNames(members, folds)))
  }

  set.seed(seed + 1L)
  boot_idx <- matrix(sample.int(J, J * B, replace = TRUE), J, B)
  boot_ci <- function(d) {
    unname(quantile(colMeans(matrix(d[boot_idx], nrow = J)), c(0.025, 0.975)))
  }

  # For every pool type: the mean success of each rule on each prompt,
  # averaged over the random draws of the pool.
  policies <- c(names(scores), "oracle")
  summary_rows <- by_prompt <- list()
  for (pool in pools) {
    message("Evaluating pool: ", pool$label)
    pass <- setNames(lapply(policies, function(x) numeric(J)), policies)
    per_pool <- matrix(NA_real_, length(pool$sets), length(policies),
                       dimnames = list(NULL, policies))
    n_selected <- setNames(numeric(length(policies)), policies)
    for (r in seq_along(pool$sets)) {
      members <- pool$sets[[r]]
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
    S <- length(pool$sets)
    pass <- lapply(pass, function(x) x / S)

    summary_rows[[pool$label]] <- do.call(rbind, lapply(policies, function(pol) {
      d_best <- pass[[pol]] - pass$best_overall
      d_hist <- pass[[pol]] - pass$historical_type
      ci_best <- boot_ci(d_best); ci_hist <- boot_ci(d_hist)
      data.frame(pool = pool$label, pool_size = pool$size, n_pools = S, policy = pol,
                 success_rate = mean(pass[[pol]]),
                 gain_vs_best_overall = mean(d_best),
                 ci_lower_vs_best_overall = ci_best[1], ci_upper_vs_best_overall = ci_best[2],
                 gain_vs_historical_type = mean(d_hist),
                 ci_lower_vs_historical_type = ci_hist[1], ci_upper_vs_historical_type = ci_hist[2],
                 share_pools_better_than_best =
                   mean(per_pool[, pol] > per_pool[, "best_overall"] + 1e-12),
                 share_pools_worse_than_best =
                   mean(per_pool[, pol] < per_pool[, "best_overall"] - 1e-12),
                 mean_models_selected = if (pol == "oracle") NA_real_ else n_selected[[pol]] / S)
    }))
    by_prompt[[pool$label]] <- data.frame(pool = pool$label, prompt = colnames(Y),
                                          outer_fold = fold,
                                          as.data.frame(pass, check.names = FALSE),
                                          check.names = FALSE)
  }
  summary <- do.call(rbind, summary_rows)
  rownames(summary) <- NULL
  write.csv(summary, file.path(out, "pool_selection_summary.csv"), row.names = FALSE)
  by_prompt_all <- do.call(rbind, by_prompt)
  write.csv(by_prompt_all, file.path(out, "pool_selection_by_prompt.csv"), row.names = FALSE)

  # The all-LLM pool must reproduce script 02's routing results exactly.
  routing_path <- file.path(pred_dir, "routing_metrics.csv")
  if (file.exists(routing_path)) {
    routing <- read.csv(routing_path)
    all_pool <- summary[summary$pool == "All LLMs", ]
    shared <- intersect(routing$policy, all_pool$policy)
    gap <- max(abs(routing$success_rate[match(shared, routing$policy)] -
                     all_pool$success_rate[match(shared, all_pool$policy)]))
    if (gap > 1e-12) {
      warning("The all-LLM pool differs from routing_metrics.csv by ", gap)
    } else {
      message("The all-LLM pool matches script 02's routing_metrics.csv")
    }
  }

  # Where does choosing by task help? Group prompts by the instruction
  # families they contain and by instruction count. A prompt counts toward
  # every family it contains, so the family groups overlap. Intervals
  # resample prompts within each group.
  counts <- sort(unique(meta$count))
  groups <- c(
    lapply(setNames(colnames(meta$families), colnames(meta$families)), function(f)
      list(type = "instruction family", ids = colnames(Y)[meta$families[, f] == 1])),
    lapply(setNames(counts, paste(counts, ifelse(counts == 1, "instruction", "instructions"))),
           function(k) list(type = "instruction count", ids = colnames(Y)[meta$count == k])))
  set.seed(seed + 2L)
  breakdown <- list()
  for (label in names(by_prompt)) for (g in names(groups)) {
    x <- by_prompt_all[by_prompt_all$pool == label & by_prompt_all$prompt %in% groups[[g]]$ids, ]
    m <- nrow(x)
    group_idx <- matrix(sample.int(m, m * B, replace = TRUE), m, B)
    group_ci <- function(d) {
      unname(quantile(colMeans(matrix(d[group_idx], nrow = m)), c(0.025, 0.975)))
    }
    for (pol in setdiff(policies, "best_overall")) {
      d_best <- x[[pol]] - x$best_overall
      d_hist <- x[[pol]] - x$historical_type
      ci_best <- group_ci(d_best); ci_hist <- group_ci(d_hist)
      breakdown[[length(breakdown) + 1L]] <- data.frame(
        pool = label, group_type = groups[[g]]$type, group = g, n_prompts = m, policy = pol,
        success_rate = mean(x[[pol]]), best_overall_success = mean(x$best_overall),
        gain_vs_best_overall = mean(d_best),
        ci_lower_vs_best_overall = ci_best[1], ci_upper_vs_best_overall = ci_best[2],
        gain_vs_historical_type = mean(d_hist),
        ci_lower_vs_historical_type = ci_hist[1], ci_upper_vs_historical_type = ci_hist[2])
    }
  }
  breakdown <- do.call(rbind, breakdown)
  write.csv(breakdown, file.path(out, "pool_selection_by_task_group.csv"), row.names = FALSE)

  plot_pools(summary, breakdown, out)
  print(summary[, c("pool", "policy", "success_rate", "gain_vs_best_overall",
                    "ci_lower_vs_best_overall", "ci_upper_vs_best_overall",
                    "gain_vs_historical_type", "ci_lower_vs_historical_type",
                    "ci_upper_vs_historical_type")], digits = 3)
  invisible(summary)
}

if (sys.nframe() == 0L) run_pool_selection()
