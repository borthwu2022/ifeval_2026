# Task 2: ridge logistic prediction and model selection for unseen prompts.
# Run from the project root. Source 01 for reusable IRT functions.
# Packages: truncnorm, posterior, glmnet, ggplot2.
# The five outer folds run in parallel (see default_cores() in script 01);
# use options(ifeval.cores = 1) for a sequential run with identical results.

# Find the companion script whether invoked by Rscript or source().
script_file <- tryCatch(sys.frame(1)$ofile, error = function(e) NULL)
if (is.null(script_file)) {
  script_arg <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  if (length(script_arg)) script_file <- sub("^--file=", "", script_arg[1])
}
candidates <- c(if (length(script_file)) file.path(dirname(script_file), "01_irt_measurement.R"),
                "01_irt_measurement.R", file.path("scripts", "01_irt_measurement.R"))
measurement_script <- candidates[file.exists(candidates)][1]
if (is.na(measurement_script)) stop("Keep the three R scripts in the same directory.")
source(measurement_script, local = TRUE)

historical_rate <- function(y) (rowSums(y) + 0.5) / (ncol(y) + 1)

# Rows follow column-major ordering of the response matrix: all LLMs per prompt.
# Extension specifications (include_extensions = TRUE):
#   M2_rate_and_skills:      M2 plus the historical logit rate (Appendix E).
#   M3_count_interactions:   scores interacted with types and count indicators (Appendix E).
#   M3_family_interactions:  scores interacted with the 9 instruction families
#                            instead of the 25 types (fewer interaction terms).
make_design <- function(spec, ids, F, rates, types, count, families = NULL) {
  n <- nrow(F)
  i <- rep(seq_len(n), times = length(ids))
  j <- rep(ids, each = n)
  X <- as.matrix(types[j, , drop = FALSE])
  colnames(X) <- paste0("type_", make.names(colnames(X), unique = TRUE))
  q <- cbind(n2 = as.integer(count[j] == 2),
             n3 = as.integer(count[j] == 3))
  skill <- F[i, , drop = FALSE]
  rate <- qlogis(rates[i])
  if (spec == "M1_rate") return(cbind(historical_logit = rate, X, q))

  W <- cbind(skill, X, q)
  if (spec == "M2_rate_and_skills") W <- cbind(historical_logit = rate, W)
  if (spec %in% c("M3_skills_interactions", "M3_count_interactions",
                  "M3_family_interactions")) {
    interacted <- switch(spec,
      M3_count_interactions = cbind(X, q),
      M3_family_interactions = {
        stopifnot(!is.null(families))
        G <- as.matrix(families[j, , drop = FALSE])
        colnames(G) <- paste0("family_", make.names(colnames(G), unique = TRUE))
        G
      },
      X)
    for (h in seq_len(ncol(skill))) {
      A <- sweep(interacted, 1, skill[, h], "*")
      colnames(A) <- paste0(colnames(skill)[h], "_by_", colnames(interacted))
      W <- cbind(W, A)
    }
  }
  W
}

# Remove predictors constant in the relevant training set, not validation/test.
design_pair <- function(spec, train_ids, test_ids, F, rates, types, count, families = NULL) {
  Xtr <- make_design(spec, train_ids, F, rates, types, count, families)
  Xte <- make_design(spec, test_ids, F, rates, types, count, families)
  active <- apply(Xtr, 2, function(x) var(x) > 0)
  list(train = Xtr[, active, drop = FALSE], test = Xte[, active, drop = FALSE])
}

# Prompt-grouped inner CV. The outer-training IRT scores and selected d stay
# fixed for computational tractability; historical rates are recomputed within
# each inner training fold. No outer-test responses enter either stage.
tune_ridge <- function(spec, Ytr, F, types, count, inner_fold, lambda_grid,
                       families = NULL) {
  losses <- matrix(NA_real_, length(unique(inner_fold)), length(lambda_grid))
  weights <- numeric(nrow(losses))
  for (r in seq_len(nrow(losses))) {
    train_ids <- colnames(Ytr)[inner_fold != r]
    val_ids <- colnames(Ytr)[inner_fold == r]
    yi <- Ytr[, train_ids, drop = FALSE]
    rates <- historical_rate(yi)
    X <- design_pair(spec, train_ids, val_ids, F, rates, types, count, families)
    fit <- glmnet::glmnet(X$train, as.vector(yi), family = "binomial",
                          alpha = 0, lambda = lambda_grid, standardize = TRUE)
    P <- as.matrix(predict(fit, newx = X$test, s = lambda_grid, type = "response"))
    P <- pmin(pmax(P, 1e-12), 1 - 1e-12)
    yy <- as.vector(Ytr[, val_ids, drop = FALSE])
    losses[r, ] <- -colMeans(yy * log(P) + (1 - yy) * log1p(-P))
    weights[r] <- length(yy)
  }
  loss <- colSums(losses * weights) / sum(weights)
  best <- which.min(loss)
  list(lambda = lambda_grid[best],
       tuning = data.frame(lambda = lambda_grid, inner_logloss = loss,
                           selected = seq_along(lambda_grid) == best))
}

# Historical specialization: whole-prompt success rates pooled across types,
# shrunk toward each model's overall rate. These are ranking scores, not
# calibrated probabilities of satisfying every instruction.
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

choose_llm <- function(P, rates) {
  vapply(seq_len(ncol(P)), function(j) {
    candidates <- which(P[, j] >= max(P[, j]) - 1e-12)
    candidates[which.max(rates[candidates])]
  }, integer(1))
}

score <- function(y, p) c(log_loss = log_loss(y, p), brier = mean((y - p)^2))

# Cache only fold-specific estimates/diagnostics; rerunning logistic regression
# does not require another Gibbs fit. The cache is checked against Ytr/settings.
outer_irt <- function(Ytr, fold, cache_dir, d_grid, selection_iter,
                      selection_burn, selection_thin, fit_iter, fit_burn,
                      fit_thin, fit_chains_n, n_masks, reuse_cache, cores = 1L) {
  path <- file.path(cache_dir, paste0("fold_", fold, ".rds"))
  settings <- list(d_grid = d_grid, selection_iter = selection_iter,
                   selection_burn = selection_burn, selection_thin = selection_thin,
                   fit_iter = fit_iter, fit_burn = fit_burn, fit_thin = fit_thin,
                   chains = fit_chains_n, n_masks = n_masks,
                   sampler = "px_scale")
  if (reuse_cache && file.exists(path)) {
    obj <- readRDS(path)
    if (identical(obj$Ytr, Ytr) && identical(obj$settings, settings)) {
      message("Using cached IRT estimates for fold ", fold)
      return(obj)
    }
  }
  ds <- select_dimension(Ytr, d_grid, seed = 1000 + fold,
                         n_iter = selection_iter, burn = selection_burn,
                         thin = selection_thin, n_masks = n_masks, cores = cores)
  fit <- fit_chains(Ytr, ds$d, chains = fit_chains_n, seed = 2000 + 10L * fold,
                    n_iter = fit_iter, burn = fit_burn, thin = fit_thin, cores = cores)
  diag <- diagnose_chains(fit)
  trace <- do.call(rbind, lapply(seq_along(fit$chains), function(c) {
    x <- fit$chains[[c]]
    data.frame(chain = c, iteration = seq_along(x$loglik), loglik = x$loglik)
  }))
  obj <- list(Ytr = Ytr, settings = settings, d = ds$d, selection = ds,
              F = fit$F, diagnostics = diag, trace = trace)
  saveRDS(obj, path)
  obj
}

main_task2 <- function(out = file.path("results", "prediction"), d_grid = 1:6,
                       selection_iter = 1000, selection_burn = 400, selection_thin = 10,
                       fit_iter = 2000, fit_burn = 700, fit_thin = 10,
                       fit_chains_n = 2, n_masks = 1, reuse_cache = TRUE,
                       include_extensions = FALSE, kappa = 10, B = 2000,
                       lambda_grid = exp(seq(log(10), log(1e-5), length.out = 60)),
                       cores = default_cores(1L)) {
  library(ggplot2)
  dir.create(out, recursive = TRUE, showWarnings = FALSE)
  cache_dir <- file.path(out, "outer_irt")
  dir.create(cache_dir, showWarnings = FALSE)
  Y <- read_ifeval()
  n <- nrow(Y); J <- ncol(Y)
  models <- rownames(Y); ids <- colnames(Y)
  md <- read_metadata(ids)
  types <- as.matrix(md$types); count <- md$count
  families <- as.matrix(md$families)

  # Prompt-level train/test split: all outcomes for a prompt are held out together.
  set.seed(2026)
  outer <- integer(J)
  outer[sample.int(J)] <- rep(1:5, length.out = J)
  names(outer) <- ids
  write.csv(data.frame(item_id = ids, outer_fold = outer),
            file.path(out, "outer_folds.csv"), row.names = FALSE)

  specs <- c("M1_rate", "M2_skills_additive", "M3_skills_interactions")
  if (include_extensions) specs <- c(specs, "M2_rate_and_skills", "M3_count_interactions",
                                     "M3_family_interactions")
  policies <- c("best_overall", "historical_type", specs)
  pred <- setNames(lapply(c("historical_rate", specs), function(x)
    matrix(NA_real_, n, J, dimnames = dimnames(Y))), c("historical_rate", specs))
  winners <- setNames(lapply(policies, function(x) setNames(rep(NA_integer_, J), ids)),
                      policies)
  # One outer fold: IRT on the outer training prompts, then ridge tuning and
  # prediction for each specification. Folds are independent and each sets its
  # own seeds, so they can run in parallel without changing the results.
  run_fold <- function(k, irt_cores = 1L) {
    train_ids <- ids[outer != k]; test_ids <- ids[outer == k]
    Ytr <- Y[, train_ids, drop = FALSE]
    message("\nOuter fold ", k, ": ", length(train_ids), " training prompts")

    # Dimension selection and IRT fitting are repeated on the outer training data.
    obj <- outer_irt(Ytr, k, cache_dir, d_grid, selection_iter,
                     selection_burn, selection_thin, fit_iter, fit_burn,
                     fit_thin, fit_chains_n, n_masks, reuse_cache, cores = irt_cores)
    F <- obj$F
    rates <- historical_rate(Ytr)
    ans <- list(
      k = k, test_ids = test_ids,
      fold_summary = data.frame(outer_fold = k, d = obj$d,
        n_train = length(train_ids), n_test = length(test_ids),
        chains = fit_chains_n, retained_per_chain = length(seq(fit_burn + 1, fit_iter, by = fit_thin))),
      dimensions = cbind(outer_fold = k, obj$selection$scores),
      mask_scores = cbind(outer_fold = k, obj$selection$by_mask),
      tolerances = cbind(outer_fold = k, obj$selection$sensitivity),
      all_diag = cbind(outer_fold = k, obj$diagnostics),
      diag_summary = cbind(outer_fold = k, summarize_diagnostics(obj$diagnostics)),
      traces = cbind(outer_fold = k, obj$trace),
      dimension_traces = cbind(outer_fold = k, obj$selection$traces),
      pred = list(), winners = list(), tuning = list())

    set.seed(3000 + k)
    inner <- sample(rep(1:4, length.out = length(train_ids)))
    ans$pred$historical_rate <- matrix(rates, n, length(test_ids))
    ans$winners$best_overall <- rep(unname(which.max(rates)), length(test_ids))
    H <- historical_type_scores(Ytr, types[train_ids, , drop = FALSE],
                                types[test_ids, , drop = FALSE], kappa)
    ans$winners$historical_type <- choose_llm(H, rates)

    for (spec in specs) {
      message("  Fold ", k, ": fitting ", spec)
      tuned <- tune_ridge(spec, Ytr, F, types, count, inner, lambda_grid, families)
      ans$tuning[[spec]] <- cbind(outer_fold = k, specification = spec, tuned$tuning)
      X <- design_pair(spec, train_ids, test_ids, F, rates, types, count, families)
      fit <- glmnet::glmnet(X$train, as.vector(Ytr), family = "binomial",
                            alpha = 0, lambda = lambda_grid, standardize = TRUE)
      P <- matrix(as.numeric(predict(fit, newx = X$test, s = tuned$lambda,
                                     type = "response")), n, length(test_ids))
      ans$pred[[spec]] <- P
      ans$winners[[spec]] <- choose_llm(P, rates)
      rm(X, fit); gc(verbose = FALSE)
    }
    message("Outer fold ", k, " finished")
    ans
  }

  # Parallelize across folds (each fold's IRT then runs on one core); with a
  # single core everything runs sequentially as before. Folds without cached
  # IRT estimates are dispatched first because they are the longest tasks.
  # Each worker holds one fold's design matrices (roughly 0.5 GB at peak).
  cached <- vapply(1:5, function(k) reuse_cache &&
                     file.exists(file.path(cache_dir, paste0("fold_", k, ".rds"))), logical(1))
  fold_order <- c(which(!cached), which(cached))
  results <- if (cores > 1L) {
    message("Running outer folds on ", min(cores, 5L), " worker processes")
    par_lapply(fold_order, function(k) run_fold(k, irt_cores = 1L), cores)
  } else {
    lapply(fold_order, function(k) run_fold(k, irt_cores = cores))
  }
  results <- results[order(fold_order)]

  fold_summary <- lapply(results, "[[", "fold_summary")
  dimensions <- lapply(results, "[[", "dimensions")
  mask_scores <- lapply(results, "[[", "mask_scores")
  tolerances <- lapply(results, "[[", "tolerances")
  all_diag <- lapply(results, "[[", "all_diag")
  diag_summary <- lapply(results, "[[", "diag_summary")
  traces <- lapply(results, "[[", "traces")
  dimension_traces <- lapply(results, "[[", "dimension_traces")
  tuning <- unlist(lapply(results, "[[", "tuning"), recursive = FALSE)
  for (res in results) {
    for (nm in names(pred)) pred[[nm]][, res$test_ids] <- res$pred[[nm]]
    for (policy in policies) winners[[policy]][res$test_ids] <- res$winners[[policy]]
  }

  # Keep exact fold membership, dimension choices, and tuning paths reproducible.
  outputs <- list(cv_fold_summary = fold_summary, cv_dimension_selection = dimensions,
    cv_dimension_by_mask = mask_scores, cv_dimension_sensitivity = tolerances,
    cv_penalty_tuning = tuning, cv_convergence_diagnostics = all_diag,
    cv_convergence_summary = diag_summary, cv_irt_traces = traces,
    cv_dimension_traces = dimension_traces)
  for (nm in names(outputs))
    write.csv(do.call(rbind, outputs[[nm]]), file.path(out, paste0(nm, ".csv")),
              row.names = FALSE)
  stopifnot(all(vapply(pred, function(P) all(is.finite(P)), logical(1))))

  metrics <- do.call(rbind, lapply(names(pred), function(spec)
    data.frame(specification = spec, as.list(score(Y, pred[[spec]])))))
  fold_metrics <- do.call(rbind, lapply(1:5, function(k) {
    j <- outer == k
    do.call(rbind, lapply(names(pred), function(spec)
      data.frame(outer_fold = k, specification = spec,
        as.list(score(Y[, j, drop = FALSE], pred[[spec]][, j, drop = FALSE])))))
  }))
  write.csv(metrics, file.path(out, "prediction_metrics.csv"), row.names = FALSE)
  write.csv(fold_metrics, file.path(out, "prediction_metrics_by_fold.csv"), row.names = FALSE)

  probs <- data.frame(model = rep(models, times = J), prompt = rep(ids, each = n),
                      outer_fold = rep(unname(outer), each = n), observed = as.vector(Y))
  for (spec in names(pred)) probs[[spec]] <- as.vector(pred[[spec]])
  write.csv(probs, file.path(out, "out_of_fold_predictions.csv"), row.names = FALSE)

  # Evaluate the exact same held-out prompts under every selection rule.
  route <- data.frame(prompt = ids, outer_fold = unname(outer))
  for (policy in policies) {
    selected <- unname(winners[[policy]][ids])
    route[[paste0(policy, "_model")]] <- models[selected]
    route[[paste0(policy, "_pass")]] <- Y[cbind(selected, seq_len(J))]
  }
  route$oracle_pass <- apply(Y, 2, max)
  write.csv(route, file.path(out, "routing_by_prompt.csv"), row.names = FALSE)

  # Paired prompt bootstrap, conditional on the fitted cross-validation rules.
  set.seed(404)
  boot_idx <- matrix(sample.int(J, J * B, replace = TRUE), J, B)
  comparators <- c("best_overall", "historical_type")
  all_policies <- c(policies, "oracle")
  routes <- do.call(rbind, lapply(all_policies, function(policy) {
    pass <- route[[paste0(policy, "_pass")]]
    ans <- data.frame(policy = policy, success_rate = mean(pass),
      n_models_selected = if (policy == "oracle") NA_integer_ else
        length(unique(route[[paste0(policy, "_model")]])))
    for (ref in comparators) {
      diff <- pass - route[[paste0(ref, "_pass")]]
      boot <- colMeans(matrix(diff[boot_idx], nrow = J))
      intervals <- unname(quantile(boot, c(0.025, 0.975)))
      ans[[paste0("gain_vs_", ref)]] <- mean(diff)
      ans[[paste0("ci_lower_vs_", ref)]] <- intervals[1]
      ans[[paste0("ci_upper_vs_", ref)]] <- intervals[2]
    }
    ans
  }))
  write.csv(routes, file.path(out, "routing_metrics.csv"), row.names = FALSE)
  fold_routes <- do.call(rbind, lapply(1:5, function(k) {
    j <- route$outer_fold == k
    do.call(rbind, lapply(all_policies, function(policy) {
      pass <- route[[paste0(policy, "_pass")]][j]
      data.frame(outer_fold = k, policy = policy, success_rate = mean(pass),
                 gain_vs_best_overall = mean(pass - route$best_overall_pass[j]),
                 gain_vs_historical_type = mean(pass - route$historical_type_pass[j]),
                 n_models_selected = if (policy == "oracle") NA_integer_ else
                   length(unique(route[[paste0(policy, "_model")]][j])))
    }))
  }))
  write.csv(fold_routes, file.path(out, "routing_metrics_by_fold.csv"), row.names = FALSE)
  selected_models <- do.call(rbind, lapply(policies, function(policy) {
    z <- sort(table(route[[paste0(policy, "_model")]]), decreasing = TRUE)
    data.frame(policy = policy, model = names(z), n_prompts = as.integer(z))
  }))
  write.csv(selected_models, file.path(out, "routing_model_frequencies.csv"), row.names = FALSE)

  # Figure-ready comparisons.
  long <- rbind(data.frame(specification = metrics$specification,
                           metric = "Log loss", value = metrics$log_loss),
                data.frame(specification = metrics$specification,
                           metric = "Brier score", value = metrics$brier))
  p <- ggplot(long, aes(reorder(specification, value), value)) +
    geom_col(fill = "steelblue4", width = 0.7) + coord_flip() +
    facet_wrap(~ metric, scales = "free_x") + theme_bw() +
    labs(x = NULL, y = "Out-of-fold loss")
  save_plot(p, file.path(out, "prediction_performance.png"), 9, 5)
  p <- ggplot(routes, aes(reorder(policy, success_rate), success_rate)) +
    geom_col(fill = "steelblue4", width = 0.7) + coord_flip() +
    scale_y_continuous(limits = c(0, 1), labels = scales::label_percent()) +
    theme_bw() + labs(x = NULL, y = "Realized success rate")
  save_plot(p, file.path(out, "routing_success.png"), 8, 5)
  plot_gain <- routes[routes$policy != "best_overall" & routes$policy != "oracle", ]
  p <- ggplot(plot_gain, aes(reorder(policy, gain_vs_best_overall), gain_vs_best_overall)) +
    geom_hline(yintercept = 0, linetype = "dashed") +
    geom_pointrange(aes(ymin = ci_lower_vs_best_overall, ymax = ci_upper_vs_best_overall)) +
    coord_flip() + theme_bw() +
    scale_y_continuous(labels = scales::label_percent()) +
    labs(x = NULL, y = "Gain vs. best overall (95% paired bootstrap interval)")
  save_plot(p, file.path(out, "routing_gain.png"), 8, 5)
  print(metrics); print(routes)
  ds <- do.call(rbind, diag_summary)
  if (any(ds$n_rhat_ge_1.01 > 0 | ds$n_rhat_unavailable > 0 |
          ds$n_ess_bulk_lt_400 > 0 | ds$n_ess_tail_lt_400 > 0 |
          ds$n_ess_unavailable > 0)) {
    warning("At least one outer IRT fit needs diagnostic attention. See cv_convergence_summary.csv.")
  }
  invisible(list(predictions = pred, routes = routes, metrics = metrics))
}

if (sys.nframe() == 0L) main_task2()
