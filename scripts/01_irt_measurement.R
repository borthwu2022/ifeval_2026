# 01_irt_measurement.R
#
# Measurement stage. We fit a multidimensional probit IRT model to the
# 122 x 534 pass/fail matrix by Gibbs sampling, pick the number of latent
# dimensions on a random 10% hold-out, refit the chosen model on every cell
# with four chains, check convergence, and summarize the loadings by
# instruction family.
#
# Run from the project root:
#   Rscript scripts/01_irt_measurement.R
# Results go to results/measurement/. Scripts 02-04 source this file for its
# helper functions; sourcing it does not start the analysis.
#
# Packages: truncnorm, posterior, ggplot2 (parallel ships with R).
#
# Fits that do not depend on each other (candidate dimensions, chains,
# cross-validation folds) run on a local cluster. Each fit sets its own seed,
# so the numbers do not depend on how many workers there are. Use
# options(ifeval.cores = 1) to run everything in one process.


# ---- Parallel helpers -------------------------------------------------------

# The Gibbs sampler is light on memory, so it can use every physical core;
# the ridge regressions in script 02 are heavier and leave one core free.
default_cores <- function(reserve = 0L) {
  k <- getOption("ifeval.cores")
  if (is.null(k)) k <- parallel::detectCores(logical = FALSE) - reserve
  if (length(k) != 1L || is.na(k)) k <- 1L
  max(1L, as.integer(k))
}

# lapply() that farms the work out to `cores` worker processes. The workers
# get copies of every function defined next to this one, but not of global
# data, so FUN has to carry its data in its closure (define it inside the
# calling function).
par_lapply <- function(X, FUN, cores = 1L) {
  cores <- min(as.integer(cores), length(X))
  if (is.na(cores) || cores <= 1L) return(lapply(X, FUN))
  cl <- parallel::makeCluster(cores, outfile = "")
  on.exit(parallel::stopCluster(cl), add = TRUE)
  env <- environment(par_lapply)
  funs <- Filter(function(name) is.function(get(name, envir = env)), ls(env))
  parallel::clusterExport(cl, funs, envir = env)
  parallel::parLapplyLB(cl, X, FUN)
}


# ---- Data -------------------------------------------------------------------

# The two CSV files live in data_raw/ (or, failing that, the project root).
data_path <- function(name) {
  paths <- c(file.path("data_raw", name), name)
  paths <- paths[file.exists(paths)]
  if (!length(paths)) stop("Cannot find ", name)
  paths[1]
}

# Binary response matrix: one row per LLM entry, one column per prompt.
read_ifeval <- function(path = data_path("openeval_ifeval_only_binary_matrix.csv")) {
  raw <- read.csv(path, check.names = FALSE)
  y <- as.matrix(raw[, setdiff(names(raw), "model_name"), drop = FALSE])
  storage.mode(y) <- "numeric"
  rownames(y) <- raw$model_name
  stopifnot(!anyNA(y), all(y %in% 0:1),
            !anyDuplicated(rownames(y)), !anyDuplicated(colnames(y)))
  y
}

# Prompt metadata: indicators for the 25 instruction types and 9 families,
# plus the number of instructions in each prompt (1 to 3).
read_metadata <- function(ids, path = data_path("openeval_item_instruction_metadata_long.csv")) {
  meta <- read.csv(path, stringsAsFactors = FALSE)
  meta <- meta[meta$item_id %in% ids, ]
  stopifnot(setequal(meta$item_id, ids))
  item <- factor(meta$item_id, levels = ids)
  types <- as.matrix(1L * (table(item, meta$instruction_id) > 0))
  families <- as.matrix(1L * (table(item, meta$instruction_family) > 0))
  rownames(types) <- ids
  rownames(families) <- ids
  count <- setNames(as.integer(table(item)), ids)
  stopifnot(all(count %in% 1:3))
  list(meta = meta, types = types, families = families, count = count)
}


# ---- Gibbs sampler ----------------------------------------------------------

# One posterior draw of B in the Gaussian regression Z = X B + E, with
# E ~ N(0, I) and prior B ~ N(0, I / prec). Every column of Z is a separate
# regression on the same X, so they share one Cholesky factor.
draw_regression <- function(X, Z, prec) {
  R <- chol(crossprod(X) + diag(prec, ncol(X)))
  M <- backsolve(R, forwardsolve(t(R), crossprod(X, Z)))
  M + backsolve(R, matrix(rnorm(length(M)), nrow(M)))
}

# Orthogonal Procrustes: the rotation Q minimizing ||F Q - F_ref||.
rotation <- function(F, F_ref) {
  s <- svd(crossprod(F, F_ref))
  s$u %*% t(s$v)
}

log_loss <- function(y, p) {
  p <- pmin(pmax(p, 1e-12), 1 - 1e-12)
  -mean(y * log(p) + (1 - y) * log1p(-p))
}

# Nine cells we track draw by draw for the diagnostics: weak, middling and
# strong LLMs crossed with hard, middling and easy prompts.
representative_cells <- function(y) {
  ii <- order(rowMeans(y, na.rm = TRUE))[unique(round(seq(1, nrow(y), length.out = 3)))]
  jj <- order(colMeans(y, na.rm = TRUE))[unique(round(seq(1, ncol(y), length.out = 3)))]
  grid <- as.matrix(expand.grid(i = ii, j = jj))
  grid[!is.na(y[grid]), , drop = FALSE]
}

# Albert-Chib Gibbs sampler for the probit factor model. Cells set to NA are
# treated as missing: their utilities are drawn without truncation, which is
# how the dimension-selection hold-out works.
#
# With px_scale = TRUE each iteration also takes a parameter-expansion step
# (Liu and Wu 1999; Liu and Sabatti 2000). After the prompt parameters are
# drawn, prompt j's utilities, intercept and loadings are all multiplied by a
# common factor g_j drawn from its exact conditional. The move leaves the
# posterior unchanged but lets the prompt parameters travel faster; on the
# full data it raised the effective sample size of eta_ij by about 1.7 times
# at the median and 3 times at the 10th percentile. px_scale = FALSE gives
# the plain sampler.
#
# center = TRUE centers the scores of each retained draw before aligning it
# (see below); center = FALSE aligns by rotation only.
fit_mvprobit <- function(y, d, n_iter = 3000, burn = 1000, thin = 5,
                         save_draws = TRUE, cells = representative_cells(y),
                         px_scale = TRUE, center = TRUE) {
  stopifnot(d >= 1, burn < n_iter, thin >= 1)
  n <- nrow(y); J <- ncol(y)

  # Small random scores and loadings to start; intercepts start at the probit
  # of each prompt's pass rate. Row j of B holds (a_j, lambda_j).
  F <- matrix(rnorm(n * d, sd = 0.5), n, d)
  a <- qnorm(pmin(pmax(colMeans(y, na.rm = TRUE), 0.02), 0.98))
  a[!is.finite(a)] <- 0
  B <- cbind(a, matrix(rnorm(J * d, sd = 0.1), J, d))

  keep <- seq.int(burn + 1L, n_iter, by = thin)
  S <- length(keep)
  loglik <- numeric(n_iter)
  P_sum <- matrix(0, n, J)
  F_sum <- matrix(0, n, d)
  B_sum <- matrix(0, J, d + 1L)
  if (save_draws) {
    F_draws <- array(NA_real_, c(S, n, d))
    B_draws <- array(NA_real_, c(S, J, d + 1L))
    P_draws <- matrix(NA_real_, S, nrow(cells))
  }

  pass <- which(y == 1); fail <- which(y == 0); missing <- which(is.na(y))
  s <- 0L
  for (it in seq_len(n_iter)) {
    # 1. Utilities, truncated to agree with the observed outcome.
    mu <- cbind(1, F) %*% t(B)
    Z <- matrix(0, n, J)
    if (length(pass)) Z[pass] <- truncnorm::rtruncnorm(length(pass), 0, Inf, mu[pass], 1)
    if (length(fail)) Z[fail] <- truncnorm::rtruncnorm(length(fail), -Inf, 0, mu[fail], 1)
    if (length(missing)) Z[missing] <- rnorm(length(missing), mu[missing], 1)

    # 2. Prompt intercepts and loadings (prior variance 4).
    B <- t(draw_regression(cbind(1, F), Z, prec = 1 / 4))

    # 2b. Rescale each prompt. Scaling its n utilities and d + 1 parameters by
    # g_j has Jacobian g_j^(n + d + 1); combined with the N(0, 4I) prior and
    # the Haar measure dg / g, this gives g_j^2 ~ Gamma((n + d + 1) / 2,
    # rate = Q_j / 2), where Q_j is the residual plus prior sum of squares.
    if (px_scale) {
      X <- cbind(1, F)
      Q <- colSums((Z - X %*% t(B))^2) + rowSums(B^2) / 4
      g <- sqrt(rgamma(J, shape = (n + d + 1) / 2, rate = Q / 2))
      Z <- sweep(Z, 2, g, "*")
      B <- B * g
    }

    # 3. LLM scores (standard normal prior).
    F <- t(draw_regression(B[, -1, drop = FALSE], t(Z) - B[, 1], prec = 1))

    eta <- cbind(1, F) %*% t(B)
    loglik[it] <- sum(pnorm(eta[pass], log.p = TRUE)) +
      sum(pnorm(eta[fail], lower.tail = FALSE, log.p = TRUE))

    if (it %in% keep) {
      s <- s + 1L
      P <- pnorm(eta)
      P_sum <- P_sum + P

      # Summaries only; the chain itself is left alone. The prior pins down
      # the location of the latent space only loosely and it drifts slowly,
      # so we center the scores (f_i - fbar) and fold the shift into the
      # intercepts (a_j + lambda_j' fbar), which leaves every eta_ij as it
      # was. Then we rotate onto the first retained draw.
      fbar <- if (center) colMeans(F) else numeric(d)
      Fc <- sweep(F, 2, fbar)
      if (s == 1L) F_ref <- Fc
      Q <- rotation(Fc, F_ref)
      F_aligned <- Fc %*% Q
      B_aligned <- cbind(B[, 1] + B[, -1, drop = FALSE] %*% fbar,
                         B[, -1, drop = FALSE] %*% Q)
      F_sum <- F_sum + F_aligned
      B_sum <- B_sum + B_aligned

      if (save_draws) {
        F_draws[s, , ] <- F_aligned
        B_draws[s, , ] <- B_aligned
        P_draws[s, ] <- P[cells]
      }
    }
  }

  result <- list(F = F_sum / S, B = B_sum / S, P = P_sum / S,
                 loglik = loglik, keep = keep, cells = cells)
  if (save_draws) {
    result$F_draws <- F_draws
    result$B_draws <- B_draws
    result$P_draws <- P_draws
  }
  result
}

# Run several chains and rotate them all onto the first one. Scores and
# loadings always get the same rotation, so the fitted values do not change.
fit_chains <- function(y, d, chains = 2, seed = 20261,
                       n_iter = 3000, burn = 1000, thin = 5, cores = 1L,
                       center = TRUE) {
  cells <- representative_cells(y)
  fits <- par_lapply(seq_len(chains), function(c) {
    set.seed(seed + c - 1L)
    message("Gibbs chain ", c, " of ", chains, ", d = ", d)
    fit_mvprobit(y, d, n_iter, burn, thin, cells = cells, center = center)
  }, cores)

  n <- nrow(y); J <- ncol(y)
  S <- length(fits[[1]]$keep)
  F_ref <- fits[[1]]$F
  for (c in seq_along(fits)) {
    fit <- fits[[c]]
    Q <- rotation(fit$F, F_ref)
    fit$F <- fit$F %*% Q
    fit$B[, -1] <- fit$B[, -1, drop = FALSE] %*% Q
    for (s in seq_len(S)) {
      fit$F_draws[s, , ] <- matrix(fit$F_draws[s, , ], n, d) %*% Q
      fit$B_draws[s, , -1] <- matrix(fit$B_draws[s, , -1], J, d) %*% Q
    }
    fits[[c]] <- fit
  }

  F <- Reduce("+", lapply(fits, "[[", "F")) / chains
  B <- Reduce("+", lapply(fits, "[[", "B")) / chains
  P <- Reduce("+", lapply(fits, "[[", "P")) / chains
  dimnames(F) <- list(rownames(y), paste0("f", seq_len(d)))
  dimnames(B) <- list(colnames(y), c("intercept", colnames(F)))
  dimnames(P) <- dimnames(y)
  list(d = d, F = F, B = B, P = P, chains = fits,
       cells = cells, success = rowMeans(y, na.rm = TRUE))
}


# ---- Convergence diagnostics ------------------------------------------------

# x has one column per chain and one row per retained draw.
scalar_diagnostics <- function(x) {
  sd_x <- sd(as.vector(x))
  mcse <- posterior::mcse_mean(x)
  c(rhat = if (ncol(x) >= 2L) posterior::rhat(x) else NA_real_,
    ess_bulk = posterior::ess_bulk(x), ess_tail = posterior::ess_tail(x),
    mcse_mean = mcse, posterior_sd = sd_x,
    relative_mcse = if (is.finite(sd_x) && sd_x > 0) mcse / sd_x else NA_real_)
}

# Lay out the retained draws of each chain by parameter group: scores,
# loadings, intercepts, the nine tracked fitted probabilities and the
# log likelihood.
diagnostic_draws <- function(fit) {
  n <- nrow(fit$F); J <- nrow(fit$B); d <- fit$d
  S <- length(fit$chains[[1]]$keep)
  cell_names <- if (nrow(fit$cells)) {
    paste(rownames(fit$F)[fit$cells[, 1]], rownames(fit$B)[fit$cells[, 2]], sep = " | ")
  } else character()
  draws <- lapply(fit$chains, function(chain) {
    scores <- matrix(chain$F_draws, S, n * d)
    B <- matrix(chain$B_draws, S, J * (d + 1L))
    list(scores = scores,
         loadings = B[, -seq_len(J), drop = FALSE],
         intercepts = B[, seq_len(J), drop = FALSE],
         fitted_probabilities = chain$P_draws,
         log_likelihood = matrix(chain$loglik[chain$keep], ncol = 1L))
  })
  labels <- list(
    scores = as.vector(outer(rownames(fit$F), colnames(fit$F), paste, sep = ":")),
    loadings = as.vector(outer(rownames(fit$B), colnames(fit$F), paste, sep = ":")),
    intercepts = rownames(fit$B),
    fitted_probabilities = cell_names,
    log_likelihood = "observed-response log likelihood")
  list(draws = draws, labels = labels)
}

diagnose_chains <- function(fit) {
  obj <- diagnostic_draws(fit)
  do.call(rbind, lapply(names(obj$labels), function(group) {
    labels <- obj$labels[[group]]
    if (!length(labels)) return(NULL)
    stats <- t(vapply(seq_along(labels), function(k) {
      x <- do.call(cbind, lapply(obj$draws, function(chain) chain[[group]][, k]))
      scalar_diagnostics(x)
    }, numeric(6)))
    colnames(stats) <- c("rhat", "ess_bulk", "ess_tail", "mcse_mean",
                         "posterior_sd", "relative_mcse")
    data.frame(group = group, parameter = labels, stats, row.names = NULL)
  }))
}

summarize_diagnostics <- function(diag) {
  finite_max <- function(x) if (any(is.finite(x))) max(x[is.finite(x)]) else NA_real_
  finite_min <- function(x) if (any(is.finite(x))) min(x[is.finite(x)]) else NA_real_
  do.call(rbind, lapply(split(diag, diag$group), function(x) {
    data.frame(group = x$group[1], n_parameters = nrow(x),
               max_rhat = finite_max(x$rhat),
               median_rhat = median(x$rhat, na.rm = TRUE),
               n_rhat_ge_1.01 = sum(x$rhat >= 1.01, na.rm = TRUE),
               n_rhat_unavailable = sum(!is.finite(x$rhat)),
               min_ess_bulk = finite_min(x$ess_bulk),
               median_ess_bulk = median(x$ess_bulk, na.rm = TRUE),
               min_ess_tail = finite_min(x$ess_tail),
               n_ess_bulk_lt_400 = sum(x$ess_bulk < 400, na.rm = TRUE),
               n_ess_tail_lt_400 = sum(x$ess_tail < 400, na.rm = TRUE),
               n_ess_unavailable = sum(!is.finite(x$ess_bulk) | !is.finite(x$ess_tail)),
               n_mcse_unavailable = sum(!is.finite(x$mcse_mean)),
               max_relative_mcse = finite_max(x$relative_mcse))
  }))
}

needs_attention <- function(summary) {
  any(summary$n_rhat_ge_1.01 > 0 | summary$n_rhat_unavailable > 0 |
        summary$n_ess_bulk_lt_400 > 0 | summary$n_ess_tail_lt_400 > 0 |
        summary$n_ess_unavailable > 0)
}


# ---- Choosing the number of dimensions --------------------------------------

# Hide a random 10% of the observed cells, fit every candidate d on the rest,
# and score the hidden cells by log loss. All candidates see the same mask.
# We keep the smallest d whose loss is within `tolerance` of the best one.
# n_masks > 1 repeats the exercise on fresh masks and averages the losses.
select_dimension <- function(y, d_grid = 1:4, seed = 2026,
                             n_iter = 1200, burn = 400, thin = 10,
                             tolerance = 0.002, n_masks = 1, cores = 1L) {
  observed <- which(!is.na(y))
  hidden <- lapply(seq_len(n_masks), function(r) {
    set.seed(seed + 10000L * (r - 1L))
    observed[sample.int(length(observed), max(1L, round(0.10 * length(observed))))]
  })

  # Each (mask, d) fit has its own seed, so the fits can run in parallel.
  tasks <- expand.grid(d = d_grid, r = seq_len(n_masks))
  res <- par_lapply(seq_len(nrow(tasks)), function(k) {
    r <- tasks$r[k]; d <- tasks$d[k]
    message("Dimension selection: mask ", r, ", d = ", d)
    y_fit <- y
    y_fit[hidden[[r]]] <- NA_real_
    set.seed(seed + 10000L * (r - 1L) + 100L + d)
    fit <- fit_mvprobit(y_fit, d, n_iter, burn, thin, save_draws = FALSE)
    list(score = data.frame(mask = r, d = d, n_heldout = length(hidden[[r]]),
                            heldout_logloss = log_loss(y[hidden[[r]]], fit$P[hidden[[r]]])),
         trace = data.frame(mask = r, d = d, iteration = seq_len(n_iter), loglik = fit$loglik))
  }, cores)

  by_mask <- do.call(rbind, lapply(res, "[[", "score"))
  scores <- aggregate(heldout_logloss ~ d, by_mask, mean)
  chosen <- function(tol) {
    min(scores$d[scores$heldout_logloss <= min(scores$heldout_logloss) + tol])
  }
  sensitivity <- data.frame(tolerance = c(0, 0.001, 0.002, 0.005))
  sensitivity$d <- vapply(sensitivity$tolerance, chosen, numeric(1))
  list(d = chosen(tolerance), scores = scores, by_mask = by_mask,
       sensitivity = sensitivity, traces = do.call(rbind, lapply(res, "[[", "trace")))
}


# ---- Figures ----------------------------------------------------------------

# Every figure is written twice: a PNG for quick viewing and a PDF for the
# paper. `file` is the path without an extension.
save_plot <- function(plot, file, width = 7, height = 4.5) {
  ggplot2::ggsave(paste0(file, ".png"), plot, width = width, height = height, dpi = 300)
  ggplot2::ggsave(paste0(file, ".pdf"), plot, width = width, height = height)
}

# Readable names for the prediction models and selection rules in figures.
rule_labels <- c(
  historical_rate = "Historical rate",
  best_overall = "Best overall LLM",
  historical_type = "Historical rate by type",
  M1_rate = "M1: historical rate",
  M2_skills_additive = "M2: latent scores",
  M3_skills_interactions = "M3: scores × types",
  M2_rate_and_skills = "M2 + historical rate",
  M3_count_interactions = "M3 + scores × count",
  M3_family_interactions = "Scores × families",
  oracle = "Oracle")

pretty_rule <- function(x) {
  x <- as.character(x)
  ifelse(x %in% names(rule_labels), unname(rule_labels[x]), x)
}

# The figure functions below take saved results, so script 05 can redraw
# every figure without refitting anything.

# Held-out log loss by number of dimensions; `sel` is select_dimension()'s output.
plot_dimension_selection <- function(sel, out) {
  p <- ggplot(sel$by_mask, aes(d, heldout_logloss, group = mask)) +
    geom_line(alpha = 0.35) +
    geom_line(data = sel$scores, aes(group = 1), linewidth = 0.8, colour = "steelblue4") +
    geom_point(data = sel$scores, aes(group = 1), colour = "steelblue4", size = 2) +
    geom_vline(xintercept = sel$d, linetype = "dashed") +
    scale_x_continuous(breaks = sel$scores$d) +
    labs(x = "Latent dimensions", y = "Held-out log loss") + theme_bw()
  save_plot(p, file.path(out, "dimension_selection"))
}

# Observed-response log likelihood over all iterations, one line per chain.
plot_loglik_trace <- function(fit, out) {
  burn <- fit$chains[[1]]$keep[1] - 1L
  trace <- do.call(rbind, lapply(seq_along(fit$chains), function(c) {
    chain <- fit$chains[[c]]
    data.frame(chain = factor(c), iteration = seq_along(chain$loglik), loglik = chain$loglik)
  }))
  p <- ggplot(trace, aes(iteration, loglik, colour = chain)) +
    geom_line(alpha = 0.7) +
    geom_vline(xintercept = burn, linetype = "dashed") +
    labs(x = "Gibbs iteration", y = "Observed-response log likelihood", colour = "Chain") +
    theme_bw()
  save_plot(p, file.path(out, "probit_trace"))
}

# Mean absolute rotated loading by instruction family (rows) and dimension.
plot_family_loadings <- function(magnitude, out) {
  heat <- as.data.frame(as.table(magnitude))
  names(heat) <- c("family", "dimension", "loading")
  p <- ggplot(heat, aes(dimension, family, fill = loading)) +
    geom_tile(colour = "white") +
    geom_text(aes(label = sprintf("%.2f", loading)), size = 3) +
    scale_fill_gradient(low = "white", high = "steelblue4") + theme_bw() +
    labs(x = "Rotated dimension", y = NULL, fill = "Mean |loading|")
  save_plot(p, file.path(out, "family_loadings_varimax"), 7, 5)
}

# LLMs on the first two varimax-rotated dimensions.
plot_latent_profiles <- function(fit, rotmat, out) {
  if (fit$d < 2L) return(invisible(NULL))
  points <- data.frame(fit$F %*% rotmat, success = fit$success)
  names(points)[1:2] <- c("X1", "X2")
  p <- ggplot(points, aes(x = X1, y = X2, colour = success)) +
    geom_point(size = 2) +
    scale_colour_viridis_c(labels = scales::label_percent()) + theme_bw() +
    labs(x = "Rotated dimension 1", y = "Rotated dimension 2", colour = "Success rate")
  save_plot(p, file.path(out, "latent_profiles_varimax"))
}

# Trace and rank plots for the worst-mixing parameter (largest R-hat) in each
# group, rotation-invariant quantities included.
plot_worst_parameters <- function(fit, diag, out) {
  obj <- diagnostic_draws(fit)
  worst <- do.call(rbind, lapply(split(diag, diag$group), function(x) {
    if (all(!is.finite(x$rhat))) return(NULL)
    x[which.max(replace(x$rhat, !is.finite(x$rhat), -Inf)), , drop = FALSE]
  }))
  if (is.null(worst) || !nrow(worst)) return(invisible(NULL))

  draws <- do.call(rbind, lapply(seq_len(nrow(worst)), function(h) {
    group <- worst$group[h]
    k <- match(worst$parameter[h], obj$labels[[group]])
    do.call(rbind, lapply(seq_along(fit$chains), function(c)
      data.frame(group = group, chain = factor(c), iteration = fit$chains[[c]]$keep,
                 draw = obj$draws[[c]][[group]][, k])))
  }))
  p <- ggplot(draws, aes(iteration, draw, colour = chain)) +
    geom_line(alpha = 0.65) +
    facet_wrap(~ group, scales = "free_y", ncol = 2) + theme_bw() +
    labs(x = "Retained iteration", y = "Posterior draw", colour = "Chain")
  save_plot(p, file.path(out, "diagnostic_traces"), 9, 7)

  draws$rank <- ave(draws$draw, draws$group, FUN = rank)
  p <- ggplot(draws, aes(rank, fill = chain)) +
    geom_histogram(bins = 20, position = "dodge") +
    facet_wrap(~ group, scales = "free", ncol = 2) + theme_bw() +
    labs(x = "Pooled rank", y = "Frequency", fill = "Chain")
  save_plot(p, file.path(out, "diagnostic_rank_plots"), 9, 7)
}


# ---- Main analysis ----------------------------------------------------------

run_measurement <- function(out = file.path("results", "measurement"), chains = 4,
                            n_iter = 5000, burn = 1000, thin = 10,
                            n_masks = 1, d_grid = 1:6, tolerance = 0.002,
                            selection_iter = 1200, selection_burn = 400,
                            selection_thin = 10, cores = default_cores(0L)) {
  library(ggplot2)
  dir.create(out, recursive = TRUE, showWarnings = FALSE)
  Y <- read_ifeval()
  meta <- read_metadata(colnames(Y))

  # How many dimensions?
  sel <- select_dimension(Y, d_grid, tolerance = tolerance, n_iter = selection_iter,
                          burn = selection_burn, thin = selection_thin,
                          n_masks = n_masks, cores = cores)
  write.csv(sel$scores, file.path(out, "dimension_selection.csv"), row.names = FALSE)
  write.csv(sel$by_mask, file.path(out, "dimension_selection_by_mask.csv"), row.names = FALSE)
  write.csv(sel$sensitivity, file.path(out, "dimension_tolerance_sensitivity.csv"), row.names = FALSE)
  write.csv(sel$traces, file.path(out, "dimension_selection_traces.csv"), row.names = FALSE)
  plot_dimension_selection(sel, out)
  message("Selected d = ", sel$d)

  # Full-data fit at the chosen dimension, and its diagnostics.
  fit <- fit_chains(Y, sel$d, chains, n_iter = n_iter, burn = burn, thin = thin,
                    cores = cores)
  diag <- diagnose_chains(fit)
  diag_summary <- summarize_diagnostics(diag)
  write.csv(diag, file.path(out, "convergence_diagnostics.csv"), row.names = FALSE)
  write.csv(diag_summary, file.path(out, "convergence_summary.csv"), row.names = FALSE)
  print(diag_summary)
  if (needs_attention(diag_summary)) {
    warning("Some convergence diagnostics need a closer look; ",
            "consider more chains or longer runs.")
  }

  plot_loglik_trace(fit, out)
  plot_worst_parameters(fit, diag, out)

  write.csv(data.frame(model = rownames(fit$F), fit$F),
            file.path(out, "latent_skills.csv"), row.names = FALSE)
  write.csv(data.frame(item_id = rownames(fit$B), fit$B),
            file.path(out, "prompt_loadings.csv"), row.names = FALSE)

  # Varimax is for interpretation only; the prediction stage uses the aligned,
  # unrotated scores. unclass() drops the "loadings" class, which write.csv()
  # cannot handle.
  L <- fit$B[, -1, drop = FALSE]
  vr <- if (fit$d > 1L) varimax(L) else list(loadings = L, rotmat = diag(1))
  L_rot <- unclass(vr$loadings)
  colnames(L_rot) <- colnames(L)

  # Average loading over the prompts that contain each instruction family.
  family_means <- function(x) {
    means <- vapply(seq_len(ncol(meta$families)), function(t)
      colMeans(x[meta$families[, t] == 1, , drop = FALSE]), numeric(fit$d))
    means <- t(matrix(means, nrow = fit$d))
    dimnames(means) <- list(colnames(meta$families), colnames(L))
    means
  }
  signed <- family_means(L)
  magnitude <- family_means(abs(L_rot))
  write.csv(data.frame(instruction_family = rownames(signed), signed),
            file.path(out, "family_loadings.csv"), row.names = FALSE)
  write.csv(data.frame(instruction_family = rownames(magnitude), magnitude),
            file.path(out, "family_loadings_varimax.csv"), row.names = FALSE)
  write.csv(data.frame(item_id = rownames(L), L_rot),
            file.path(out, "prompt_loadings_varimax.csv"), row.names = FALSE)

  plot_family_loadings(magnitude, out)
  plot_latent_profiles(fit, vr$rotmat, out)

  fit$selection <- sel
  fit$diagnostics <- diag
  fit$varimax_rotation <- vr$rotmat
  saveRDS(fit, file.path(out, "probit_all.rds"))
  invisible(fit)
}

if (sys.nframe() == 0L) run_measurement()
