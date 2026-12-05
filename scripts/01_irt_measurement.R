# Task 1: multidimensional probit IRT, dimension selection and measurement.
# Run from the project root (CSV files in data_raw/ or the project root).
# Also sourced by scripts 02 and 03; sourcing does not run the analysis.
# Packages: truncnorm, posterior, ggplot2 (parallel ships with base R).
# Independent fits (candidate dimensions, chains, outer folds) run on a local
# PSOCK cluster. Every fit sets its own seed, so results do not depend on the
# number of workers. Override the default with options(ifeval.cores = k).

# Gibbs workers are light on memory and use every physical core (reserve = 0);
# the ridge stage in script 02 keeps one core free (reserve = 1).
default_cores <- function(reserve = 0L) {
  k <- getOption("ifeval.cores")
  if (is.null(k)) k <- parallel::detectCores(logical = FALSE) - reserve
  if (length(k) != 1L || is.na(k)) k <- 1L
  max(1L, as.integer(k))
}

# lapply() over independent tasks, on `cores` worker processes when cores > 1.
# Workers receive every function defined alongside this one (scripts 01-03).
# FUN must carry its data in its closure (define it inside a function), because
# global variables other than functions are not copied to the workers.
par_lapply <- function(X, FUN, cores = 1L) {
  cores <- min(as.integer(cores), length(X))
  if (is.na(cores) || cores <= 1L) return(lapply(X, FUN))
  cl <- parallel::makeCluster(cores, outfile = "")
  on.exit(parallel::stopCluster(cl), add = TRUE)
  env <- environment(par_lapply)
  funs <- Filter(function(n) is.function(get(n, envir = env)), ls(env))
  parallel::clusterExport(cl, funs, envir = env)
  parallel::parLapplyLB(cl, X, FUN)
}

data_path <- function(name) {
  p <- c(file.path("data_raw", name), name)
  p <- p[file.exists(p)]
  if (!length(p)) stop("File not found: ", name)
  p[1]
}

read_ifeval <- function(path = data_path("openeval_ifeval_only_binary_matrix.csv")) {
  raw <- read.csv(path, check.names = FALSE)
  y <- as.matrix(raw[, setdiff(names(raw), "model_name"), drop = FALSE])
  storage.mode(y) <- "numeric"
  rownames(y) <- raw$model_name
  stopifnot(!anyNA(y), all(y %in% 0:1), !anyDuplicated(rownames(y)),
            !anyDuplicated(colnames(y)))
  y
}

read_metadata <- function(ids, path = data_path("openeval_item_instruction_metadata_long.csv")) {
  meta <- read.csv(path, stringsAsFactors = FALSE)
  meta <- meta[meta$item_id %in% ids, ]
  stopifnot(setequal(meta$item_id, ids))
  item <- factor(meta$item_id, levels = ids)
  types <- as.matrix(1L * (table(item, meta$instruction_id) > 0))
  families <- as.matrix(1L * (table(item, meta$instruction_family) > 0))
  rownames(types) <- ids
  rownames(families) <- ids
  m <- setNames(as.integer(table(item)), ids)
  stopifnot(all(m %in% 1:3))
  list(meta = meta, types = types, families = families, count = m)
}

# Conjugate Gaussian regression: Z = X B + E, B ~ N(0, prec^{-1} I).
draw_regression <- function(X, Z, prec) {
  R <- chol(crossprod(X) + diag(prec, ncol(X)))
  M <- backsolve(R, forwardsolve(t(R), crossprod(X, Z)))
  M + backsolve(R, matrix(rnorm(length(M)), nrow(M)))
}

# Orthogonal Procrustes: min || F Q - F_ref ||_F^2, Q'Q = I.
rotation <- function(F, F_ref) {
  s <- svd(crossprod(F, F_ref))
  s$u %*% t(s$v)
}

log_loss <- function(y, p) {
  p <- pmin(pmax(p, 1e-12), 1 - 1e-12)
  -mean(y * log(p) + (1 - y) * log1p(-p))
}

# Representative observed cells: low/middle/high historical rates and
# easy/middle/hard prompts. Selection uses only the input training matrix.
representative_cells <- function(y) {
  ii <- order(rowMeans(y, na.rm = TRUE))[unique(round(seq(1, nrow(y), length.out = 3)))]
  jj <- order(colMeans(y, na.rm = TRUE))[unique(round(seq(1, ncol(y), length.out = 3)))]
  grid <- as.matrix(expand.grid(i = ii, j = jj))
  grid[!is.na(y[grid]), , drop = FALSE]
}

# Gibbs sampler with a marginal-augmentation (PX-DA) step (Liu and Wu 1999;
# Liu and Sabatti 2000): after the prompt-parameter update, each prompt's
# utilities and parameters are rescaled, (Z[, j], a_j, lambda_j) -> g_j (Z[, j], a_j, lambda_j),
# with g_j drawn from its exact conditional. The rescaling leaves the posterior
# and priors unchanged; it only speeds up mixing (on the full data it raised the
# median ESS of eta_ij by about 1.7x and the 10th-percentile ESS by about 3x).
# Set px_scale = FALSE for the plain Albert-Chib sampler.
fit_mvprobit <- function(y, d, n_iter = 3000, burn = 1000, thin = 5,
                         save_draws = TRUE, cells = representative_cells(y),
                         px_scale = TRUE) {
  stopifnot(d >= 1, burn < n_iter, thin >= 1)
  n <- nrow(y); J <- ncol(y)
  F <- matrix(rnorm(n * d, sd = 0.5), n, d)
  a <- qnorm(pmin(pmax(colMeans(y, na.rm = TRUE), 0.02), 0.98))
  a[!is.finite(a)] <- 0
  B <- cbind(a, matrix(rnorm(J * d, sd = 0.1), J, d))
  keep <- seq.int(burn + 1L, n_iter, by = thin)
  S <- length(keep)
  loglik <- numeric(n_iter)
  P_sum <- matrix(0, n, J)
  F_sum <- matrix(0, n, d); B_sum <- matrix(0, J, d + 1L)
  if (save_draws) {
    F_draws <- array(NA_real_, c(S, n, d))
    B_draws <- array(NA_real_, c(S, J, d + 1L))
    P_draws <- matrix(NA_real_, S, nrow(cells))
  }

  pass <- which(y == 1); fail <- which(y == 0); missing <- which(is.na(y))
  s <- 0L
  for (it in seq_len(n_iter)) {
    mu <- cbind(1, F) %*% t(B)
    Z <- matrix(0, n, J)

    # Albert-Chib augmentation; missing cells are sampled without truncation.
    if (length(pass)) Z[pass] <- truncnorm::rtruncnorm(length(pass), 0, Inf, mu[pass], 1)
    if (length(fail)) Z[fail] <- truncnorm::rtruncnorm(length(fail), -Inf, 0, mu[fail], 1)
    if (length(missing)) Z[missing] <- rnorm(length(missing), mu[missing], 1)

    B <- t(draw_regression(cbind(1, F), Z, prec = 1 / 4))
    if (px_scale) {
      # Scaling the n utilities and d + 1 parameters of prompt j by g_j has
      # Jacobian g_j^(n + d + 1); with Haar measure dg/g and the N(0, 4I) prior,
      # g_j^2 ~ Gamma((n + d + 1) / 2, rate = Q_j / 2) exactly.
      X <- cbind(1, F)
      Q <- colSums((Z - X %*% t(B))^2) + rowSums(B^2) / 4
      g <- sqrt(rgamma(J, shape = (n + d + 1) / 2, rate = Q / 2))
      Z <- sweep(Z, 2, g, "*")
      B <- B * g
    }
    F <- t(draw_regression(B[, -1, drop = FALSE], t(Z) - B[, 1], prec = 1))

    eta <- cbind(1, F) %*% t(B)
    loglik[it] <- sum(pnorm(eta[pass], log.p = TRUE)) +
      sum(pnorm(eta[fail], lower.tail = FALSE, log.p = TRUE))

    if (it %in% keep) {
      s <- s + 1L
      P <- pnorm(eta)
      P_sum <- P_sum + P
      # Post-processing of the retained draw only (the chain state is untouched):
      # center the scores, f_i - fbar, and absorb the shift into the intercepts,
      # a_j + lambda_j' fbar, which leaves every eta_ij unchanged. The location of
      # the latent space is identified only weakly by the prior and drifts slowly,
      # so centering keeps that drift out of the score and intercept summaries.
      fbar <- colMeans(F)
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

# Align chains to the same reference (apply the same Q to scores and loadings).
fit_chains <- function(y, d, chains = 2, seed = 20261,
                       n_iter = 3000, burn = 1000, thin = 5, cores = 1L) {
  cells <- representative_cells(y)
  fits <- par_lapply(seq_len(chains), function(c) {
    set.seed(seed + c - 1L)
    message("Gibbs chain ", c, " / ", chains, ", d = ", d)
    fit_mvprobit(y, d, n_iter, burn, thin, cells = cells)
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

# All diagnostic functions expect iterations in rows and independent chains in columns.
scalar_diagnostics <- function(x) {
  sd_x <- sd(as.vector(x))
  mcse <- posterior::mcse_mean(x)
  c(rhat = if (ncol(x) >= 2L) posterior::rhat(x) else NA_real_,
    ess_bulk = posterior::ess_bulk(x), ess_tail = posterior::ess_tail(x),
    mcse_mean = mcse, posterior_sd = sd_x,
    relative_mcse = if (is.finite(sd_x) && sd_x > 0) mcse / sd_x else NA_real_)
}

diagnostic_draws <- function(fit) {
  n <- nrow(fit$F); J <- nrow(fit$B); d <- fit$d
  S <- length(fit$chains[[1]]$keep)
  cell_names <- if (nrow(fit$cells)) paste(
    rownames(fit$F)[fit$cells[, 1]], rownames(fit$B)[fit$cells[, 2]], sep = " | "
  ) else character()
  draws <- lapply(fit$chains, function(x) {
    scores <- matrix(x$F_draws, S, n * d)
    B <- matrix(x$B_draws, S, J * (d + 1L))
    list(scores = scores, loadings = B[, -(seq_len(J)), drop = FALSE],
         intercepts = B[, seq_len(J), drop = FALSE],
         fitted_probabilities = x$P_draws,
         log_likelihood = matrix(x$loglik[x$keep], ncol = 1L))
  })
  labels <- list(scores = as.vector(outer(rownames(fit$F), colnames(fit$F), paste, sep = ":")),
                 loadings = as.vector(outer(rownames(fit$B), colnames(fit$F), paste, sep = ":")),
                 intercepts = rownames(fit$B), fitted_probabilities = cell_names,
                 log_likelihood = "observed-response log likelihood")
  list(draws = draws, labels = labels)
}

diagnose_chains <- function(fit) {
  obj <- diagnostic_draws(fit)
  do.call(rbind, lapply(names(obj$labels), function(g) {
    labels <- obj$labels[[g]]
    if (!length(labels)) return(NULL)
    out <- t(vapply(seq_along(labels), function(k) {
      x <- do.call(cbind, lapply(obj$draws, function(ch) ch[[g]][, k]))
      scalar_diagnostics(x)
    }, numeric(6)))
    colnames(out) <- c("rhat", "ess_bulk", "ess_tail", "mcse_mean",
                       "posterior_sd", "relative_mcse")
    data.frame(group = g, parameter = labels, out, row.names = NULL)
  }))
}

summarize_diagnostics <- function(diag) {
  safe_max <- function(x) if (any(is.finite(x))) max(x[is.finite(x)]) else NA_real_
  safe_min <- function(x) if (any(is.finite(x))) min(x[is.finite(x)]) else NA_real_
  do.call(rbind, lapply(split(diag, diag$group), function(x) {
    data.frame(group = x$group[1], n_parameters = nrow(x),
               max_rhat = safe_max(x$rhat),
               n_rhat_ge_1.01 = sum(x$rhat >= 1.01, na.rm = TRUE),
               n_rhat_unavailable = sum(!is.finite(x$rhat)),
               min_ess_bulk = safe_min(x$ess_bulk),
               min_ess_tail = safe_min(x$ess_tail),
               n_ess_bulk_lt_400 = sum(x$ess_bulk < 400, na.rm = TRUE),
               n_ess_tail_lt_400 = sum(x$ess_tail < 400, na.rm = TRUE),
               n_ess_unavailable = sum(!is.finite(x$ess_bulk) | !is.finite(x$ess_tail)),
               n_mcse_unavailable = sum(!is.finite(x$mcse_mean)),
               max_relative_mcse = safe_max(x$relative_mcse))
  }))
}

# Use the same 10% mask for all d, and optionally repeat the experiment.
# The default single mask reproduces the draft's dimension-selection design.
select_dimension <- function(y, d_grid = 1:4, seed = 2026,
                             n_iter = 1200, burn = 400, thin = 10,
                             tolerance = 0.002, n_masks = 1, cores = 1L) {
  observed <- which(!is.na(y))
  hidden <- lapply(seq_len(n_masks), function(r) {
    set.seed(seed + 10000L * (r - 1L))
    observed[sample.int(length(observed), max(1L, round(0.10 * length(observed))))]
  })
  # Each (mask, d) fit is seeded on its own, so the fits can run in parallel.
  tasks <- expand.grid(d = d_grid, r = seq_len(n_masks))
  res <- par_lapply(seq_len(nrow(tasks)), function(k) {
    r <- tasks$r[k]; d <- tasks$d[k]
    message("Dimension selection: mask ", r, ", d = ", d)
    yfit <- y
    yfit[hidden[[r]]] <- NA_real_
    set.seed(seed + 10000L * (r - 1L) + 100L + d)
    fit <- fit_mvprobit(yfit, d, n_iter, burn, thin, save_draws = FALSE)
    list(score = data.frame(mask = r, d = d, n_heldout = length(hidden[[r]]),
                            heldout_logloss = log_loss(y[hidden[[r]]], fit$P[hidden[[r]]])),
         trace = data.frame(mask = r, d = d, iteration = seq_len(n_iter), loglik = fit$loglik))
  }, cores)
  scores <- lapply(res, "[[", "score")
  traces <- lapply(res, "[[", "trace")
  raw <- do.call(rbind, scores)
  summary <- aggregate(heldout_logloss ~ d, raw, mean)
  chosen <- function(tol) min(summary$d[summary$heldout_logloss <=
                                         min(summary$heldout_logloss) + tol])
  sensitivity <- data.frame(tolerance = c(0, 0.001, 0.002, 0.005))
  sensitivity$d <- vapply(sensitivity$tolerance, chosen, numeric(1))
  list(d = chosen(tolerance), scores = summary, by_mask = raw, sensitivity = sensitivity,
       traces = do.call(rbind, traces))
}

save_plot <- function(p, path, width = 7, height = 4.5) {
  ggplot2::ggsave(path, p, width = width, height = height, dpi = 300)
}

main_task1 <- function(out = file.path("results", "measurement"), chains = 4,
                       n_iter = 5000, burn = 1000, thin = 10,
                       n_masks = 1, d_grid = 1:6,
                       selection_iter = 1200, selection_burn = 400, selection_thin = 10,
                       cores = default_cores(0L)) {
  library(ggplot2)
  dir.create(out, recursive = TRUE, showWarnings = FALSE)
  Y <- read_ifeval()
  md <- read_metadata(colnames(Y))
  ds <- select_dimension(Y, d_grid, n_iter = selection_iter, burn = selection_burn,
                         thin = selection_thin, n_masks = n_masks, cores = cores)
  write.csv(ds$scores, file.path(out, "dimension_selection.csv"), row.names = FALSE)
  write.csv(ds$by_mask, file.path(out, "dimension_selection_by_mask.csv"), row.names = FALSE)
  write.csv(ds$sensitivity, file.path(out, "dimension_tolerance_sensitivity.csv"), row.names = FALSE)
  write.csv(ds$traces, file.path(out, "dimension_selection_traces.csv"), row.names = FALSE)
  p <- ggplot(ds$by_mask, aes(d, heldout_logloss, group = mask)) +
    geom_line(alpha = 0.35) +
    geom_line(data = ds$scores, aes(group = 1), linewidth = 0.8, colour = "steelblue4") +
    geom_point(data = ds$scores, aes(group = 1), colour = "steelblue4", size = 2) +
    geom_vline(xintercept = ds$d, linetype = "dashed") +
    scale_x_continuous(breaks = d_grid) +
    labs(x = "Latent dimensions", y = "Held-out log loss") + theme_bw()
  save_plot(p, file.path(out, "dimension_selection.png"))
  message("Selected d = ", ds$d)

  fit <- fit_chains(Y, ds$d, chains, n_iter = n_iter, burn = burn, thin = thin,
                    cores = cores)
  diag <- diagnose_chains(fit)
  diag_summary <- summarize_diagnostics(diag)
  write.csv(diag, file.path(out, "convergence_diagnostics.csv"), row.names = FALSE)
  write.csv(diag_summary, file.path(out, "convergence_summary.csv"), row.names = FALSE)
  print(diag_summary)
  if (any(diag_summary$n_rhat_ge_1.01 > 0 | diag_summary$n_rhat_unavailable > 0 |
          diag_summary$n_ess_bulk_lt_400 > 0 | diag_summary$n_ess_tail_lt_400 > 0 |
          diag_summary$n_ess_unavailable > 0)) {
    warning("Some convergence diagnostics need attention. Consider more chains and/or draws.")
  }
  trace <- do.call(rbind, lapply(seq_along(fit$chains), function(c) {
    x <- fit$chains[[c]]
    data.frame(chain = factor(c), iteration = seq_along(x$loglik), loglik = x$loglik)
  }))
  p <- ggplot(trace, aes(iteration, loglik, colour = chain)) + geom_line(alpha = 0.7) +
    geom_vline(xintercept = burn, linetype = "dashed") +
    labs(x = "Gibbs iteration", y = "Observed-response log likelihood", colour = "Chain") +
    theme_bw()
  save_plot(p, file.path(out, "probit_trace.png"))

  # Plot the worst-Rhat parameter in each group (including invariant quantities).
  obj <- diagnostic_draws(fit)
  worst <- do.call(rbind, lapply(split(diag, diag$group), function(x) {
    if (all(!is.finite(x$rhat))) return(NULL)
    x[which.max(replace(x$rhat, !is.finite(x$rhat), -Inf)), , drop = FALSE]
  }))
  if (!is.null(worst) && nrow(worst)) {
    dd <- do.call(rbind, lapply(seq_len(nrow(worst)), function(h) {
      g <- worst$group[h]; k <- match(worst$parameter[h], obj$labels[[g]])
      do.call(rbind, lapply(seq_along(fit$chains), function(c)
        data.frame(group = g, chain = factor(c), iteration = fit$chains[[c]]$keep,
                   draw = obj$draws[[c]][[g]][, k])))
    }))
    p <- ggplot(dd, aes(iteration, draw, colour = chain)) + geom_line(alpha = 0.65) +
      facet_wrap(~ group, scales = "free_y", ncol = 2) + theme_bw() +
      labs(x = "Retained iteration", y = "Posterior draw", colour = "Chain")
    save_plot(p, file.path(out, "diagnostic_traces.png"), 9, 7)
    dd$rank <- ave(dd$draw, dd$group, FUN = rank)
    p <- ggplot(dd, aes(rank, fill = chain)) +
      geom_histogram(bins = 20, position = "dodge") +
      facet_wrap(~ group, scales = "free", ncol = 2) + theme_bw() +
      labs(x = "Pooled rank", y = "Frequency", fill = "Chain")
    save_plot(p, file.path(out, "diagnostic_rank_plots.png"), 9, 7)
  }

  write.csv(data.frame(model = rownames(fit$F), fit$F),
            file.path(out, "latent_skills.csv"), row.names = FALSE)
  write.csv(data.frame(item_id = rownames(fit$B), fit$B),
            file.path(out, "prompt_loadings.csv"), row.names = FALSE)

  # Varimax is descriptive only: predictions use unrotated aligned scores.
  L <- fit$B[, -1, drop = FALSE]
  vr <- if (fit$d > 1L) varimax(L) else list(loadings = L, rotmat = diag(1))
  # varimax() returns class "loadings", which as.matrix() keeps and which
  # data.frame()/write.csv() cannot coerce; drop the class to get a plain matrix.
  L_rot <- unclass(vr$loadings)
  colnames(L_rot) <- colnames(L)
  family_means <- function(x) {
    means <- vapply(seq_len(ncol(md$families)), function(t)
      colMeans(x[md$families[, t] == 1, , drop = FALSE]), numeric(fit$d))
    out <- t(matrix(means, nrow = fit$d))
    dimnames(out) <- list(colnames(md$families), colnames(L))
    out
  }
  signed <- family_means(L)
  magnitude <- family_means(abs(L_rot))
  write.csv(data.frame(instruction_family = rownames(signed), signed),
            file.path(out, "family_loadings.csv"), row.names = FALSE)
  write.csv(data.frame(instruction_family = rownames(magnitude), magnitude),
            file.path(out, "family_loadings_varimax.csv"), row.names = FALSE)
  write.csv(data.frame(item_id = rownames(L), L_rot),
            file.path(out, "prompt_loadings_varimax.csv"), row.names = FALSE)
  heat <- as.data.frame(as.table(magnitude))
  names(heat) <- c("family", "dimension", "loading")
  p <- ggplot(heat, aes(dimension, family, fill = loading)) +
    geom_tile(colour = "white") + geom_text(aes(label = sprintf("%.2f", loading)), size = 3) +
    scale_fill_gradient(low = "white", high = "steelblue4") + theme_bw() +
    labs(x = "Rotated dimension", y = NULL, fill = "Mean |loading|")
  save_plot(p, file.path(out, "family_loadings_varimax.png"), 7, 5)

  if (fit$d > 1L) {
    points <- data.frame(fit$F %*% vr$rotmat, success = rowMeans(Y))
    names(points)[1:2] <- c("X1", "X2")
    p <- ggplot(points, aes(x = X1, y = X2, colour = success)) + geom_point(size = 2) +
      scale_colour_viridis_c() + theme_bw() +
      labs(x = "Rotated dimension 1", y = "Rotated dimension 2", colour = "Success rate")
    save_plot(p, file.path(out, "latent_profiles_varimax.png"))
  }
  fit$selection <- ds
  fit$diagnostics <- diag
  fit$varimax_rotation <- vr$rotmat
  saveRDS(fit, file.path(out, "probit_all.rds"))
  invisible(fit)
}

if (sys.nframe() == 0L) main_task1()
