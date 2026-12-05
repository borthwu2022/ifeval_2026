# 02_logistic_prediction.R
#
# Prediction stage. Can we predict how the benchmarked LLMs will do on prompts
# they have never seen, and does that help pick an LLM for a new prompt?
#
# The prompts are split into five outer folds. In each fold we redo the
# measurement stage (dimension selection and the probit fit) on the training
# prompts only, tune three ridge logistic regressions by four-fold
# prompt-grouped CV, and predict the held-out prompts:
#   M1  historical success rate + instruction types + instruction count
#   M2  latent scores instead of the historical rate
#   M3  M2 plus latent score x instruction type interactions
# Each model then picks, for every held-out prompt, the LLM with the highest
# predicted probability, and we compare those picks with simple benchmarks.
#
# Run from the project root:
#   Rscript scripts/02_logistic_prediction.R               # results/prediction/
#   Rscript scripts/02_logistic_prediction.R --extensions  # results/prediction_extensions/
# The second call adds the supplementary specifications and reuses the
# probit fits cached by the first (results/prediction/outer_irt), so only the
# ridge regressions are refit.
#
# Packages: truncnorm, posterior, glmnet, ggplot2. The outer folds run in
# parallel; options(ifeval.cores = 1) gives the same numbers sequentially.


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


# ---- Design matrices --------------------------------------------------------

# Smoothed overall success rate of each LLM, so that its logit stays finite.
historical_rate <- function(y) (rowSums(y) + 0.5) / (ncol(y) + 1)

# One row per (LLM, prompt) pair, LLMs varying fastest within each prompt
# (the column-major order of the response matrix).
#
# Besides M1-M3 there are three supplementary specifications:
#   M2_rate_and_skills      M2 plus the historical logit rate
#   M3_count_interactions   scores interacted with types and instruction count
#   M3_family_interactions  scores interacted with the 9 families instead of
#                           the 25 types (far fewer interaction terms)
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
    moderators <- switch(spec,
      M3_count_interactions = cbind(X, q),
      M3_family_interactions = {
        stopifnot(!is.null(families))
        G <- as.matrix(families[j, , drop = FALSE])
        colnames(G) <- paste0("family_", make.names(colnames(G), unique = TRUE))
        G
      },
      X)
    for (h in seq_len(ncol(skill))) {
      A <- sweep(moderators, 1, skill[, h], "*")
      colnames(A) <- paste0(colnames(skill)[h], "_by_", colnames(moderators))
      W <- cbind(W, A)
    }
  }
  W
}

# Training and test designs. Columns that are constant in the training set
# (an instruction type that never appears there, say) are dropped from both.
design_pair <- function(spec, train_ids, test_ids, F, rates, types, count, families = NULL) {
  X_train <- make_design(spec, train_ids, F, rates, types, count, families)
  X_test <- make_design(spec, test_ids, F, rates, types, count, families)
  active <- apply(X_train, 2, function(x) var(x) > 0)
  list(train = X_train[, active, drop = FALSE], test = X_test[, active, drop = FALSE])
}


# ---- Ridge tuning -----------------------------------------------------------

# Choose the ridge penalty by prompt-grouped inner CV. To keep the run time
# manageable, the latent scores (and the chosen d) from the outer training set
# stay fixed across inner folds; historical rates are recomputed in each inner
# training fold. Outer test prompts are never touched.
tune_ridge <- function(spec, Ytr, F, types, count, inner_fold, lambda_grid,
                       families = NULL) {
  losses <- matrix(NA_real_, length(unique(inner_fold)), length(lambda_grid))
  weights <- numeric(nrow(losses))
  for (r in seq_len(nrow(losses))) {
    train_ids <- colnames(Ytr)[inner_fold != r]
    val_ids <- colnames(Ytr)[inner_fold == r]
    y_train <- Ytr[, train_ids, drop = FALSE]
    rates <- historical_rate(y_train)
    X <- design_pair(spec, train_ids, val_ids, F, rates, types, count, families)
    fit <- glmnet::glmnet(X$train, as.vector(y_train), family = "binomial",
                          alpha = 0, lambda = lambda_grid, standardize = TRUE)
    P <- as.matrix(predict(fit, newx = X$test, s = lambda_grid, type = "response"))
    P <- pmin(pmax(P, 1e-12), 1 - 1e-12)
    y_val <- as.vector(Ytr[, val_ids, drop = FALSE])
    losses[r, ] <- -colMeans(y_val * log(P) + (1 - y_val) * log1p(-P))
    weights[r] <- length(y_val)
  }
  loss <- colSums(losses * weights) / sum(weights)
  best <- which.min(loss)
  list(lambda = lambda_grid[best],
       tuning = data.frame(lambda = lambda_grid, inner_logloss = loss,
                           selected = seq_along(lambda_grid) == best))
}


# ---- Selection rules --------------------------------------------------------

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

probability_scores <- function(y, p) c(log_loss = log_loss(y, p), brier = mean((y - p)^2))


# ---- Probit fits for the outer folds ----------------------------------------

# Dimension selection and the probit fit on one fold's training prompts. The
# result is cached, since it is by far the slowest step. A cached fit is only
# reused if the training data and the sampler settings match and the cached
# hold-out losses pick the same d under the requested tolerance.
#
# The fold fits align their draws by rotation only (no centering). That does
# not change any fitted probability, and it is how the cross-validation
# results in results/prediction were produced.
outer_irt <- function(Ytr, fold, cache_dir, d_grid, tolerance, selection_iter,
                      selection_burn, selection_thin, fit_iter, fit_burn,
                      fit_thin, fit_chains_n, n_masks, reuse_cache, cores = 1L) {
  path <- file.path(cache_dir, paste0("fold_", fold, ".rds"))
  settings <- list(d_grid = d_grid, selection_iter = selection_iter,
                   selection_burn = selection_burn, selection_thin = selection_thin,
                   fit_iter = fit_iter, fit_burn = fit_burn, fit_thin = fit_thin,
                   chains = fit_chains_n, n_masks = n_masks, sampler = "px_scale")
  if (reuse_cache && file.exists(path)) {
    cached <- readRDS(path)
    losses <- cached$selection$scores
    d_wanted <- min(losses$d[losses$heldout_logloss <= min(losses$heldout_logloss) + tolerance])
    if (identical(cached$Ytr, Ytr) && identical(cached$settings, settings) &&
        cached$d == d_wanted) {
      message("Using the cached probit fit for fold ", fold)
      return(cached)
    }
  }
  sel <- select_dimension(Ytr, d_grid, seed = 1000 + fold, tolerance = tolerance,
                          n_iter = selection_iter, burn = selection_burn,
                          thin = selection_thin, n_masks = n_masks, cores = cores)
  fit <- fit_chains(Ytr, sel$d, chains = fit_chains_n, seed = 2000 + 10L * fold,
                    n_iter = fit_iter, burn = fit_burn, thin = fit_thin, cores = cores,
                    center = FALSE)
  trace <- do.call(rbind, lapply(seq_along(fit$chains), function(c) {
    chain <- fit$chains[[c]]
    data.frame(chain = c, iteration = seq_along(chain$loglik), loglik = chain$loglik)
  }))
  obj <- list(Ytr = Ytr, settings = settings, d = sel$d, selection = sel,
              F = fit$F, diagnostics = diagnose_chains(fit), trace = trace)
  dir.create(cache_dir, recursive = TRUE, showWarnings = FALSE)
  saveRDS(obj, path)
  obj
}


# ---- Figures ----------------------------------------------------------------

# Out-of-fold losses and realized selection success, drawn from the saved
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
    labs(x = NULL, y = "Out-of-fold loss")
  save_plot(p, file.path(out, "prediction_performance"), 9, 5)

  routes$label <- pretty_rule(routes$policy)
  p <- ggplot(routes, aes(reorder(label, success_rate), success_rate)) +
    geom_col(fill = "steelblue4", width = 0.7) + coord_flip() +
    scale_y_continuous(limits = c(0, 1), labels = scales::label_percent()) +
    theme_bw() + labs(x = NULL, y = "Realized success rate")
  save_plot(p, file.path(out, "routing_success"), 8, 5)

  gains <- routes[!routes$policy %in% c("best_overall", "oracle"), ]
  p <- ggplot(gains, aes(reorder(label, gain_vs_best_overall), gain_vs_best_overall)) +
    geom_hline(yintercept = 0, linetype = "dashed") +
    geom_pointrange(aes(ymin = ci_lower_vs_best_overall, ymax = ci_upper_vs_best_overall)) +
    coord_flip() + theme_bw() +
    scale_y_continuous(labels = scales::label_percent()) +
    labs(x = NULL, y = "Gain vs. best overall LLM (95% paired bootstrap interval)")
  save_plot(p, file.path(out, "routing_gain"), 8, 5)
}


# ---- Main analysis ----------------------------------------------------------

run_prediction <- function(out = file.path("results", "prediction"), d_grid = 1:6,
                           tolerance = 0.002, selection_iter = 1000,
                           selection_burn = 400, selection_thin = 10,
                           fit_iter = 2000, fit_burn = 700, fit_thin = 10,
                           fit_chains_n = 2, n_masks = 1, reuse_cache = TRUE,
                           cache_dir = file.path(out, "outer_irt"),
                           include_extensions = FALSE, kappa = 10, B = 2000,
                           lambda_grid = exp(seq(log(10), log(1e-5), length.out = 60)),
                           cores = default_cores(1L)) {
  library(ggplot2)
  dir.create(out, recursive = TRUE, showWarnings = FALSE)
  Y <- read_ifeval()
  n <- nrow(Y); J <- ncol(Y)
  models <- rownames(Y); ids <- colnames(Y)
  meta <- read_metadata(ids)
  types <- as.matrix(meta$types)
  count <- meta$count
  families <- as.matrix(meta$families)

  # Outer folds split prompts, not cells: a held-out prompt loses all 122 of
  # its outcomes at once.
  set.seed(2026)
  outer <- integer(J)
  outer[sample.int(J)] <- rep(1:5, length.out = J)
  names(outer) <- ids
  write.csv(data.frame(item_id = ids, outer_fold = outer),
            file.path(out, "outer_folds.csv"), row.names = FALSE)

  specs <- c("M1_rate", "M2_skills_additive", "M3_skills_interactions")
  if (include_extensions) {
    specs <- c(specs, "M2_rate_and_skills", "M3_count_interactions", "M3_family_interactions")
  }
  policies <- c("best_overall", "historical_type", specs)
  pred <- setNames(lapply(c("historical_rate", specs), function(x)
    matrix(NA_real_, n, J, dimnames = dimnames(Y))), c("historical_rate", specs))
  winners <- setNames(lapply(policies, function(x) setNames(rep(NA_integer_, J), ids)),
                      policies)

  # Everything for one outer fold. Folds are independent and seed themselves,
  # so they can run in parallel without changing the results.
  run_fold <- function(k, irt_cores = 1L) {
    train_ids <- ids[outer != k]; test_ids <- ids[outer == k]
    Ytr <- Y[, train_ids, drop = FALSE]
    message("\nOuter fold ", k, ": ", length(train_ids), " training prompts")

    irt <- outer_irt(Ytr, k, cache_dir, d_grid, tolerance, selection_iter,
                     selection_burn, selection_thin, fit_iter, fit_burn,
                     fit_thin, fit_chains_n, n_masks, reuse_cache, cores = irt_cores)
    F <- irt$F
    rates <- historical_rate(Ytr)
    ans <- list(
      k = k, test_ids = test_ids,
      fold_summary = data.frame(outer_fold = k, d = irt$d,
        n_train = length(train_ids), n_test = length(test_ids), chains = fit_chains_n,
        retained_per_chain = length(seq(fit_burn + 1, fit_iter, by = fit_thin))),
      dimensions = cbind(outer_fold = k, irt$selection$scores),
      mask_scores = cbind(outer_fold = k, irt$selection$by_mask),
      tolerances = cbind(outer_fold = k, irt$selection$sensitivity),
      all_diag = cbind(outer_fold = k, irt$diagnostics),
      diag_summary = cbind(outer_fold = k, summarize_diagnostics(irt$diagnostics)),
      traces = cbind(outer_fold = k, irt$trace),
      dimension_traces = cbind(outer_fold = k, irt$selection$traces),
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
    message("Outer fold ", k, " done")
    ans
  }

  # One worker per fold (each fold's probit fits then run sequentially), or
  # everything in this process when only one core is available. Folds without
  # a cached probit fit go first because they take longest. A worker holds
  # one fold's design matrices, roughly 0.5 GB at peak.
  cached <- vapply(1:5, function(k) reuse_cache &&
                     file.exists(file.path(cache_dir, paste0("fold_", k, ".rds"))), logical(1))
  fold_order <- c(which(!cached), which(cached))
  results <- if (cores > 1L) {
    message("Running the outer folds on ", min(cores, 5L), " worker processes")
    par_lapply(fold_order, function(k) run_fold(k, irt_cores = 1L), cores)
  } else {
    lapply(fold_order, function(k) run_fold(k, irt_cores = cores))
  }
  results <- results[order(fold_order)]

  for (res in results) {
    for (nm in names(pred)) pred[[nm]][, res$test_ids] <- res$pred[[nm]]
    for (policy in policies) winners[[policy]][res$test_ids] <- res$winners[[policy]]
  }

  # Fold-level records: membership, chosen dimensions, tuning paths, and the
  # probit diagnostics.
  fold_tables <- c("fold_summary", "dimensions", "mask_scores", "tolerances",
                   "tuning", "all_diag", "diag_summary", "traces", "dimension_traces")
  file_names <- c("cv_fold_summary", "cv_dimension_selection", "cv_dimension_by_mask",
                  "cv_dimension_sensitivity", "cv_penalty_tuning",
                  "cv_convergence_diagnostics", "cv_convergence_summary",
                  "cv_irt_traces", "cv_dimension_traces")
  for (t in seq_along(fold_tables)) {
    pieces <- lapply(results, "[[", fold_tables[t])
    if (fold_tables[t] == "tuning") pieces <- unlist(pieces, recursive = FALSE)
    write.csv(do.call(rbind, pieces), file.path(out, paste0(file_names[t], ".csv")),
              row.names = FALSE)
  }
  stopifnot(all(vapply(pred, function(P) all(is.finite(P)), logical(1))))

  # Probability scores, pooled and by fold.
  metrics <- do.call(rbind, lapply(names(pred), function(spec)
    data.frame(specification = spec, as.list(probability_scores(Y, pred[[spec]])))))
  fold_metrics <- do.call(rbind, lapply(1:5, function(k) {
    j <- outer == k
    do.call(rbind, lapply(names(pred), function(spec)
      data.frame(outer_fold = k, specification = spec,
                 as.list(probability_scores(Y[, j, drop = FALSE],
                                            pred[[spec]][, j, drop = FALSE])))))
  }))
  write.csv(metrics, file.path(out, "prediction_metrics.csv"), row.names = FALSE)
  write.csv(fold_metrics, file.path(out, "prediction_metrics_by_fold.csv"), row.names = FALSE)

  probs <- data.frame(model = rep(models, times = J), prompt = rep(ids, each = n),
                      outer_fold = rep(unname(outer), each = n), observed = as.vector(Y))
  for (spec in names(pred)) probs[[spec]] <- as.vector(pred[[spec]])
  write.csv(probs, file.path(out, "out_of_fold_predictions.csv"), row.names = FALSE)

  # Which LLM each rule picks for each held-out prompt, and whether it passed.
  route <- data.frame(prompt = ids, outer_fold = unname(outer))
  for (policy in policies) {
    picked <- unname(winners[[policy]][ids])
    route[[paste0(policy, "_model")]] <- models[picked]
    route[[paste0(policy, "_pass")]] <- Y[cbind(picked, seq_len(J))]
  }
  route$oracle_pass <- apply(Y, 2, max)
  write.csv(route, file.path(out, "routing_by_prompt.csv"), row.names = FALSE)

  # Paired bootstrap over prompts. It is conditional on the fitted rules: the
  # cross-validation itself is not repeated.
  set.seed(404)
  boot_idx <- matrix(sample.int(J, J * B, replace = TRUE), J, B)
  baselines <- c("best_overall", "historical_type")
  all_policies <- c(policies, "oracle")
  routes <- do.call(rbind, lapply(all_policies, function(policy) {
    pass <- route[[paste0(policy, "_pass")]]
    row <- data.frame(policy = policy, success_rate = mean(pass),
      n_models_selected = if (policy == "oracle") NA_integer_ else
        length(unique(route[[paste0(policy, "_model")]])))
    for (ref in baselines) {
      diff <- pass - route[[paste0(ref, "_pass")]]
      boot <- colMeans(matrix(diff[boot_idx], nrow = J))
      ci <- unname(quantile(boot, c(0.025, 0.975)))
      row[[paste0("gain_vs_", ref)]] <- mean(diff)
      row[[paste0("ci_lower_vs_", ref)]] <- ci[1]
      row[[paste0("ci_upper_vs_", ref)]] <- ci[2]
    }
    row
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

  picked_models <- do.call(rbind, lapply(policies, function(policy) {
    tab <- sort(table(route[[paste0(policy, "_model")]]), decreasing = TRUE)
    data.frame(policy = policy, model = names(tab), n_prompts = as.integer(tab))
  }))
  write.csv(picked_models, file.path(out, "routing_model_frequencies.csv"), row.names = FALSE)

  plot_prediction(metrics, routes, out)
  print(metrics)
  print(routes)
  if (needs_attention(do.call(rbind, lapply(results, "[[", "diag_summary")))) {
    warning("At least one outer-fold probit fit needs a closer look; ",
            "see cv_convergence_summary.csv.")
  }
  invisible(list(predictions = pred, routes = routes, metrics = metrics))
}

if (sys.nframe() == 0L) {
  if ("--extensions" %in% commandArgs(trailingOnly = TRUE)) {
    run_prediction(out = file.path("results", "prediction_extensions"),
                   include_extensions = TRUE,
                   cache_dir = file.path("results", "prediction", "outer_irt"))
  } else {
    run_prediction()
  }
}
