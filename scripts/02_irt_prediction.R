# 02_irt_prediction.R
#
# Test-set evaluation. Script 01 fitted models U, C and T to the training
# prompts and predicted the 107 test prompts from their instructions alone.
# Here we look at the test outcomes for the first and only time:
#   - log loss and Brier score of each model and of the historical success
#     rate, with paired bootstrap intervals for the differences;
#   - which LLM each model would pick for each test prompt, compared with the
#     best overall LLM and the historical rate-by-type benchmark.
#
# Run from the project root after script 01:
#   Rscript scripts/02_irt_prediction.R
# Nothing is refit. Results go to results/prediction/. Package: ggplot2.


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
source(locate_script("01_irt_model.R"), local = TRUE)


# ---- Benchmarks and selection -----------------------------------------------

# The "historical rate by type" benchmark: each LLM's training pass rate on
# prompts containing each instruction type, shrunk toward its overall rate
# with weight kappa, then averaged over the types in the new prompt. A ranking
# score, not a calibrated probability of passing every instruction.
historical_type_scores <- function(Ytr, Xtr, Xte, kappa = 10) {
  rates <- historical_rate(Ytr)
  n_t <- colSums(Xtr)
  s_it <- Ytr %*% Xtr
  r_it <- sweep(s_it + kappa * rates, 2, n_t + kappa, "/")
  n_type <- rowSums(Xte)
  score <- sweep(r_it %*% t(Xte), 2, pmax(n_type, 1), "/")
  if (any(n_type == 0)) score[, n_type == 0] <- rates
  score
}

# For each prompt (column of P), the LLM with the highest score; ties go to
# the LLM with the higher overall training rate.
choose_llm <- function(P, rates) {
  vapply(seq_len(ncol(P)), function(j) {
    tied <- which(P[, j] >= max(P[, j]) - 1e-12)
    tied[which.max(rates[tied])]
  }, integer(1))
}

# Mean and 95% paired bootstrap interval of prompt-level differences. `idx`
# holds the bootstrap samples of prompt positions, one column per replicate.
boot_summary <- function(diff, idx) {
  boot <- colMeans(matrix(diff[idx], nrow = nrow(idx)))
  ci <- unname(quantile(boot, c(0.025, 0.975)))
  c(estimate = mean(diff), ci_lower = ci[1], ci_upper = ci[2])
}

# The training and test prompts chosen by script 01.
read_split <- function(meas = file.path("results", "measurement")) {
  sp <- read.csv(file.path(meas, "prompt_split.csv"), stringsAsFactors = FALSE)
  list(train = sp$item_id[sp$set == "train"], test = sp$item_id[sp$set == "test"])
}

# Test predictions of U, C and T as LLM x prompt matrices.
read_test_predictions <- function(path, Y, test) {
  preds <- read.csv(path, check.names = FALSE, stringsAsFactors = FALSE)
  n <- nrow(Y)
  stopifnot(nrow(preds) == n * length(test),
            identical(preds$model[seq_len(n)], rownames(Y)),
            identical(preds$prompt[seq(1, nrow(preds), by = n)], test))
  specs <- setdiff(names(preds), c("model", "prompt", "observed", "historical_rate"))
  lapply(setNames(specs, specs), function(s)
    matrix(preds[[s]], n, length(test), dimnames = list(rownames(Y), test)))
}


# ---- Figures ----------------------------------------------------------------

# Test-set losses and realized selection success, drawn from the saved
# prediction_metrics.csv and routing_metrics.csv tables.
plot_prediction <- function(metrics, routes, out) {
  long <- rbind(data.frame(specification = metrics$specification,
                           metric = "Log loss", value = metrics$log_loss),
                data.frame(specification = metrics$specification,
                           metric = "Brier score", value = metrics$brier))
  long$label <- pretty_rule(long$specification)
  p <- ggplot(long, aes(reorder(label, value), value)) +
    geom_col(fill = "steelblue4", width = 0.7) + coord_flip() +
    facet_wrap(~ metric, scales = "free_x") + theme_bw() +
    labs(x = NULL, y = "Test-set loss")
  save_plot(p, file.path(out, "prediction_performance"), 9, 4)

  routes$label <- pretty_rule(routes$policy)
  p <- ggplot(routes, aes(reorder(label, success_rate), success_rate)) +
    geom_col(fill = "steelblue4", width = 0.7) + coord_flip() +
    scale_y_continuous(limits = c(0, 1), labels = scales::label_percent()) +
    theme_bw() + labs(x = NULL, y = "Realized success rate on test prompts")
  save_plot(p, file.path(out, "routing_success"), 8, 4)

  gains <- routes[!routes$policy %in% c("best_overall", "oracle"), ]
  p <- ggplot(gains, aes(reorder(label, gain_vs_best_overall), gain_vs_best_overall)) +
    geom_hline(yintercept = 0, linetype = "dashed") +
    geom_pointrange(aes(ymin = ci_lower_vs_best_overall, ymax = ci_upper_vs_best_overall)) +
    coord_flip() + theme_bw() +
    scale_y_continuous(labels = scales::label_percent()) +
    labs(x = NULL, y = "Gain vs. best overall LLM (95% paired bootstrap interval)")
  save_plot(p, file.path(out, "routing_gain"), 8, 4)
}


# ---- Main analysis ----------------------------------------------------------

run_prediction <- function(meas = file.path("results", "measurement"),
                           out = file.path("results", "prediction"),
                           kappa = 10, B = 2000, seed = 404) {
  library(ggplot2)
  dir.create(out, recursive = TRUE, showWarnings = FALSE)
  Y <- read_ifeval()
  meta <- read_metadata(colnames(Y))
  sp <- read_split(meas)
  n <- nrow(Y); models <- rownames(Y)
  Ytr <- Y[, sp$train, drop = FALSE]
  Yte <- Y[, sp$test, drop = FALSE]
  J <- ncol(Yte)

  # Probabilities: the smoothed historical rate on the training prompts
  # (the same for every test prompt) and the three models.
  rates <- historical_rate(Ytr)
  pred <- c(list(historical_rate = matrix(rates, n, J, dimnames = dimnames(Yte))),
            read_test_predictions(file.path(meas, "test_predictions.csv"), Y, sp$test))
  stopifnot(all(vapply(pred, function(P) all(is.finite(P)), logical(1))))

  probs <- data.frame(model = rep(models, times = J), prompt = rep(sp$test, each = n),
                      observed = as.vector(Yte))
  for (s in names(pred)) probs[[s]] <- as.vector(pred[[s]])
  write.csv(probs, file.path(out, "test_predictions.csv"), row.names = FALSE)

  set.seed(seed)
  boot_idx <- matrix(sample.int(J, J * B, replace = TRUE), J, B)

  # Losses, and paired bootstrap intervals for differences between models
  # (prompt-level average losses, resampling test prompts).
  metrics <- do.call(rbind, lapply(names(pred), function(s)
    data.frame(specification = s, log_loss = log_loss(Yte, pred[[s]]),
               brier = mean((Yte - pred[[s]])^2))))
  write.csv(metrics, file.path(out, "prediction_metrics.csv"), row.names = FALSE)
  prompt_loss <- lapply(pred, function(P) list(log_loss = prompt_log_loss(Yte, P),
                                               brier = colMeans((Yte - P)^2)))
  pairs <- rbind(c("C", "U"), c("T", "C"), c("T", "U"),
                 c("U", "historical_rate"), c("C", "historical_rate"),
                 c("T", "historical_rate"))
  pairs <- pairs[pairs[, 1] %in% names(pred) & pairs[, 2] %in% names(pred), , drop = FALSE]
  # Skip pairs with identical predictions (C is U when CV picks d = 1 for C).
  same <- apply(pairs, 1, function(p) identical(pred[[p[1]]], pred[[p[2]]]))
  pairs <- pairs[!same, , drop = FALSE]
  loss_diffs <- do.call(rbind, lapply(seq_len(nrow(pairs)), function(r) {
    do.call(rbind, lapply(c("log_loss", "brier"), function(metric) {
      d <- prompt_loss[[pairs[r, 1]]][[metric]] - prompt_loss[[pairs[r, 2]]][[metric]]
      data.frame(comparison = paste(pairs[r, 1], "-", pairs[r, 2]), metric = metric,
                 as.list(boot_summary(d, boot_idx)))
    }))
  }))
  write.csv(loss_diffs, file.path(out, "prediction_loss_differences.csv"), row.names = FALSE)

  # Which LLM each rule picks for each test prompt, and whether it passed.
  specs <- setdiff(names(pred), "historical_rate")
  policies <- c("best_overall", "historical_type", specs)
  H <- historical_type_scores(Ytr, meta$types[sp$train, , drop = FALSE],
                              meta$types[sp$test, , drop = FALSE], kappa)
  winners <- c(list(best_overall = rep(unname(which.max(rates)), J),
                    historical_type = choose_llm(H, rates)),
               lapply(pred[specs], choose_llm, rates = rates))
  route <- data.frame(prompt = sp$test)
  for (policy in policies) {
    route[[paste0(policy, "_model")]] <- models[winners[[policy]]]
    route[[paste0(policy, "_pass")]] <- Yte[cbind(winners[[policy]], seq_len(J))]
  }
  route$oracle_pass <- apply(Yte, 2, max)
  write.csv(route, file.path(out, "routing_by_prompt.csv"), row.names = FALSE)

  # Realized success and paired bootstrap intervals over test prompts,
  # conditional on the fitted rules.
  routes <- do.call(rbind, lapply(c(policies, "oracle"), function(policy) {
    pass <- route[[paste0(policy, "_pass")]]
    row <- data.frame(policy = policy, success_rate = mean(pass),
      n_models_selected = if (policy == "oracle") NA_integer_ else
        length(unique(route[[paste0(policy, "_model")]])))
    for (ref in c("best_overall", "historical_type")) {
      b <- boot_summary(pass - route[[paste0(ref, "_pass")]], boot_idx)
      row[[paste0("gain_vs_", ref)]] <- b[["estimate"]]
      row[[paste0("ci_lower_vs_", ref)]] <- b[["ci_lower"]]
      row[[paste0("ci_upper_vs_", ref)]] <- b[["ci_upper"]]
    }
    row
  }))
  write.csv(routes, file.path(out, "routing_metrics.csv"), row.names = FALSE)

  picked <- do.call(rbind, lapply(policies, function(policy) {
    tab <- sort(table(route[[paste0(policy, "_model")]]), decreasing = TRUE)
    data.frame(policy = policy, model = names(tab), n_prompts = as.integer(tab))
  }))
  write.csv(picked, file.path(out, "routing_model_frequencies.csv"), row.names = FALSE)

  plot_prediction(metrics, routes, out)
  print(metrics, digits = 4)
  print(loss_diffs, digits = 3)
  print(routes, digits = 3)
  invisible(list(metrics = metrics, loss_diffs = loss_diffs, routes = routes))
}

if (sys.nframe() == 0L) run_prediction()
