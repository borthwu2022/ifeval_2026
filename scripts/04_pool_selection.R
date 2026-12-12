# 04_pool_selection.R
#
# Model selection within restricted candidate pools, on the test prompts.
#
# When every benchmarked LLM is available, the strongest one may already pass
# nearly every prompt and leave a selection rule little to improve on. In
# practice a user chooses among the models they can actually use, so we also
# compare the selection rules inside smaller pools:
#   - random pools of m LLMs (one pool for all test prompts), averaged over
#     many random draws;
#   - all LLMs except the top k by overall success on the training prompts.
# Inside a pool, every rule picks the LLM with the highest score for the
# prompt and breaks ties by overall training rate, exactly as in script 02.
# Finally, the gains are broken down by instruction family and count.
#
# Intervals are 95% paired bootstrap intervals over test prompts. They are
# conditional on the fitted models and on the drawn pools.
#
# Run from the project root after script 02:
#   Rscript scripts/04_pool_selection.R
# Nothing is refit; the script reads results/prediction/test_predictions.csv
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
source(locate_script("02_irt_prediction.R"), local = TRUE)


# ---- Choosing within a pool -------------------------------------------------

# The LLM each test prompt gets under one rule, choosing among `members`.
pool_choice <- function(S, members, rates) {
  members[choose_llm(S[members, , drop = FALSE], rates[members])]
}


# ---- Figures ----------------------------------------------------------------

# Gains over the best LLM in each pool, overall and by instruction family,
# drawn from the saved pool_selection_summary.csv and
# pool_selection_by_task_group.csv tables.
plot_pools <- function(summary, breakdown, out, family_rules = c("historical_type", "T")) {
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
    labs(x = "Candidate pool", y = "Gain vs. best LLM in pool (95% paired bootstrap)",
         colour = "Selection rule")
  save_plot(p, file.path(out, "pool_selection_gain"), 9, 5)

  fam <- breakdown[breakdown$group_type == "instruction family" &
                     breakdown$policy %in% family_rules, ]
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
    labs(x = NULL, y = "Gain vs. best LLM in pool (95% paired bootstrap)",
         colour = "Selection rule")
  save_plot(p, file.path(out, "pool_selection_by_family"), 11, 7.5)
}


# ---- Main analysis ----------------------------------------------------------

run_pool_selection <- function(meas = file.path("results", "measurement"),
                               pred_dir = file.path("results", "prediction"),
                               out = file.path("results", "pool_selection"),
                               sizes = c(5, 10, 20), n_pools = 400,
                               exclude_top = c(10, 30), kappa = 10, B = 2000,
                               seed = 2026) {
  library(ggplot2)
  dir.create(out, recursive = TRUE, showWarnings = FALSE)
  Y <- read_ifeval()
  meta <- read_metadata(colnames(Y))
  sp <- read_split(meas)
  n <- nrow(Y)
  Ytr <- Y[, sp$train, drop = FALSE]
  Yte <- Y[, sp$test, drop = FALSE]
  J <- ncol(Yte)

  preds <- read.csv(file.path(pred_dir, "test_predictions.csv"), check.names = FALSE,
                    stringsAsFactors = FALSE)
  stopifnot(nrow(preds) == n * J, identical(preds$model[seq_len(n)], rownames(Y)),
            identical(preds$prompt[seq(1, n * J, by = n)], sp$test),
            all(matrix(preds$observed, n, J) == Yte))
  specs <- setdiff(names(preds), c("model", "prompt", "observed", "historical_rate"))
  rates <- historical_rate(Ytr)
  H <- historical_type_scores(Ytr, meta$types[sp$train, , drop = FALSE],
                              meta$types[sp$test, , drop = FALSE], kappa)
  scores <- c(list(best_overall = matrix(rates, n, J), historical_type = H),
              setNames(lapply(specs, function(s) matrix(preds[[s]], n, J)), specs))

  # Candidate pools: lists of member sets (row indices of Y).
  set.seed(seed)
  pools <- list(list(label = "All LLMs", size = n, sets = list(seq_len(n))))
  for (m in sizes) {
    pools[[length(pools) + 1L]] <- list(label = paste("Random", m), size = m,
      sets = lapply(seq_len(n_pools), function(r) sort(sample.int(n, m))))
  }
  for (k_top in exclude_top) {
    pools[[length(pools) + 1L]] <- list(label = paste("Excluding top", k_top), size = n - k_top,
      sets = list(sort(setdiff(seq_len(n), order(-rates)[seq_len(k_top)]))))
  }

  set.seed(seed + 1L)
  boot_idx <- matrix(sample.int(J, J * B, replace = TRUE), J, B)

  # For every pool type: the mean success of each rule on each test prompt,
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
        chosen <- pool_choice(scores[[pol]], members, rates)
        y <- Yte[cbind(chosen, seq_len(J))]
        pass[[pol]] <- pass[[pol]] + y
        per_pool[r, pol] <- mean(y)
        n_selected[pol] <- n_selected[pol] + length(unique(chosen))
      }
      y <- apply(Yte[members, , drop = FALSE], 2, max)
      pass$oracle <- pass$oracle + y
      per_pool[r, "oracle"] <- mean(y)
    }
    S <- length(pool$sets)
    pass <- lapply(pass, function(x) x / S)

    summary_rows[[pool$label]] <- do.call(rbind, lapply(policies, function(pol) {
      b_best <- boot_summary(pass[[pol]] - pass$best_overall, boot_idx)
      b_hist <- boot_summary(pass[[pol]] - pass$historical_type, boot_idx)
      data.frame(pool = pool$label, pool_size = pool$size, n_pools = S, policy = pol,
                 success_rate = mean(pass[[pol]]),
                 gain_vs_best_overall = b_best[["estimate"]],
                 ci_lower_vs_best_overall = b_best[["ci_lower"]],
                 ci_upper_vs_best_overall = b_best[["ci_upper"]],
                 gain_vs_historical_type = b_hist[["estimate"]],
                 ci_lower_vs_historical_type = b_hist[["ci_lower"]],
                 ci_upper_vs_historical_type = b_hist[["ci_upper"]],
                 share_pools_better_than_best =
                   mean(per_pool[, pol] > per_pool[, "best_overall"] + 1e-12),
                 share_pools_worse_than_best =
                   mean(per_pool[, pol] < per_pool[, "best_overall"] - 1e-12),
                 mean_models_selected = if (pol == "oracle") NA_real_ else n_selected[[pol]] / S)
    }))
    by_prompt[[pool$label]] <- data.frame(pool = pool$label, prompt = sp$test,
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

  # Where does choosing by task help? Group the test prompts by the
  # instruction families they contain and by instruction count. A prompt
  # counts toward every family it contains, so the family groups overlap.
  # Intervals resample prompts within each group.
  fam <- meta$families[sp$test, , drop = FALSE]
  count <- meta$count[sp$test]
  counts <- sort(unique(count))
  groups <- c(
    lapply(setNames(colnames(fam), colnames(fam)), function(f)
      list(type = "instruction family", ids = sp$test[fam[, f] == 1])),
    lapply(setNames(counts, paste(counts, ifelse(counts == 1, "instruction", "instructions"))),
           function(k) list(type = "instruction count", ids = sp$test[count == k])))
  set.seed(seed + 2L)
  breakdown <- list()
  for (label in names(by_prompt)) for (g in names(groups)) {
    x <- by_prompt_all[by_prompt_all$pool == label & by_prompt_all$prompt %in% groups[[g]]$ids, ]
    m <- nrow(x)
    if (!m) next
    group_idx <- matrix(sample.int(m, m * B, replace = TRUE), m, B)
    for (pol in setdiff(policies, "best_overall")) {
      b_best <- boot_summary(x[[pol]] - x$best_overall, group_idx)
      b_hist <- boot_summary(x[[pol]] - x$historical_type, group_idx)
      breakdown[[length(breakdown) + 1L]] <- data.frame(
        pool = label, group_type = groups[[g]]$type, group = g, n_prompts = m, policy = pol,
        success_rate = mean(x[[pol]]), best_overall_success = mean(x$best_overall),
        gain_vs_best_overall = b_best[["estimate"]],
        ci_lower_vs_best_overall = b_best[["ci_lower"]],
        ci_upper_vs_best_overall = b_best[["ci_upper"]],
        gain_vs_historical_type = b_hist[["estimate"]],
        ci_lower_vs_historical_type = b_hist[["ci_lower"]],
        ci_upper_vs_historical_type = b_hist[["ci_upper"]])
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
