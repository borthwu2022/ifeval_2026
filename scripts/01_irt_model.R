# 01_irt_model.R
#
# Estimation. We fit an explanatory multidimensional probit IRT model to the
# 122 x 534 pass/fail matrix by Gibbs sampling:
#
#   Y_ij = 1{Z_ij > 0},   Z_ij = a_j + lambda_j' f_i + e_ij,   e_ij ~ N(0, 1)
#   f_i      ~ N(0, I_d)
#   a_j      ~ N(gamma_a' w_j, sigma_a^2)      w_j: intercept, 25 type and 2 count indicators
#   lambda_j ~ N(Gamma_l' v_j, sigma_l^2 I_d)  v_j: intercept, plus 9 family indicators in model T
#   entries of gamma_a and Gamma_l ~ N(0, 4);  sigma_a^2, sigma_l^2 ~ IG(1, 1)
#
# Because each prompt's parameters are tied to its instructions, the model
# can predict prompts it has never seen (see predict_new_draw). There are
# three versions:
#   U  one dimension, loadings share one prior mean
#   C  d dimensions, loadings share one prior mean vector
#   T  d dimensions, the prior mean of the loadings depends on the families
#
# The script
#   1. splits the prompts into 427 training and 107 test prompts;
#   2. picks d for models C and T by five-fold cross-validation on the
#      training prompts, keeping the smallest d after which one more
#      dimension lowers the CV log loss by less than two standard errors;
#   3. fits U, C and T to all training prompts with four chains, checks
#      convergence and predicts the test prompts; and
#   4. summarizes the latent dimensions (varimax, loadings by family).
# Test outcomes are never used here; script 02 scores the test predictions.
#
# Run from the project root:
#   Rscript scripts/01_irt_model.R
# Results go to results/measurement/. Scripts 02-05 source this file for its
# helper functions; sourcing it does not start the analysis.
#
# Packages: truncnorm, posterior, ggplot2 (parallel ships with R).
#
# Fits that do not depend on each other (chains, folds, candidate d) run on
# a local cluster. Every fit sets its own seed, so the numbers do not depend
# on the number of workers. options(ifeval.cores = 1) runs everything in one
# process.


# ---- Parallel helpers -------------------------------------------------------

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

# Prompt metadata: indicators for the 25 instruction types and 9 families
# (an indicator is 1 however many instructions of that kind the prompt has),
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

# Predictors of the prompt parameters. Wa (rows w_j) predicts the intercepts
# in every model: an intercept, the 25 type indicators and indicators for two
# and three instructions. Wl (rows v_j) predicts the loadings: an intercept
# and the 9 family indicators in model T, a constant in models U and C.
prompt_designs <- function(meta, model = c("U", "C", "T")) {
  model <- match.arg(model)
  Wa <- cbind(intercept = 1, meta$types,
              two_instructions = as.numeric(meta$count == 2),
              three_instructions = as.numeric(meta$count == 3))
  Wl <- if (model == "T") cbind(intercept = 1, meta$families) else
    matrix(1, nrow(Wa), 1, dimnames = list(NULL, "intercept"))
  storage.mode(Wa) <- storage.mode(Wl) <- "numeric"
  rownames(Wa) <- rownames(Wl) <- names(meta$count)
  list(Wa = Wa, Wl = Wl)
}

# Smoothed overall success rate of each LLM on the given prompts.
historical_rate <- function(y) (rowSums(y) + 0.5) / (ncol(y) + 1)


# ---- Training/test split and folds -----------------------------------------

# Draw 20% of the prompts with each number of instructions for the test set
# (61, 35 and 11 prompts). If some instruction type then lands entirely in
# one set, redraw with the next seed.
split_prompts <- function(meta, test_share = 0.2, seed = 2026, max_tries = 1000) {
  ids <- names(meta$count)
  for (attempt in 0:max_tries) {
    set.seed(seed + attempt)
    test <- unlist(lapply(split(ids, meta$count), function(x)
      x[sample.int(length(x), round(test_share * length(x)))]))
    in_test <- ids %in% test
    covered <- colSums(meta$types[in_test, , drop = FALSE]) > 0 &
      colSums(meta$types[!in_test, , drop = FALSE]) > 0
    if (all(covered)) {
      return(list(train = ids[!in_test], test = ids[in_test], seed = seed + attempt))
    }
  }
  stop("No split with every instruction type in both sets after ", max_tries, " tries")
}

# Five folds of the training prompts, stratified by the number of
# instructions: shuffle within each stratum, line the strata up, and deal the
# prompts out to the folds in turn, so fold sizes differ by at most one.
make_folds <- function(count, k = 5, seed = 2027) {
  set.seed(seed)
  order_ <- unlist(lapply(split(seq_along(count), count), function(idx)
    idx[sample.int(length(idx))]))
  fold <- integer(length(count))
  fold[order_] <- rep_len(seq_len(k), length(count))
  setNames(fold, names(count))
}


# ---- Gibbs sampler ----------------------------------------------------------

# One draw from N(H^-1 C, H^-1) for each column of C, using one Cholesky
# factor of the shared precision matrix H.
draw_gaussian <- function(H, C) {
  C <- as.matrix(C)
  R <- chol(H)
  M <- backsolve(R, forwardsolve(t(R), C))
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

# The LLMs with the lowest, median and highest success rates, and the nine
# training cells where they meet the hardest, median and easiest prompts.
# We keep their draws for the convergence diagnostics.
tracked_llms <- function(y) order(rowMeans(y))[unique(round(seq(1, nrow(y), length.out = 3)))]
representative_cells <- function(y) {
  jj <- order(colMeans(y))[unique(round(seq(1, ncol(y), length.out = 3)))]
  as.matrix(expand.grid(i = tracked_llms(y), j = jj))
}

# Probability that each LLM passes each new prompt in one posterior draw:
# integrate the new prompt's unknown intercept and loadings out of the
# probit, which gives
#   Phi((gamma_a' w + v' Gamma_l f_i) / sqrt(1 + sigma_a^2 + sigma_l^2 |f_i|^2)).
# Joint rotations of f and Gamma_l leave this unchanged, so raw draws will do.
predict_new_draw <- function(F, ga, Gl, s2a, s2l, Wa_new, Wl_new) {
  num <- F %*% t(Wl_new %*% Gl) + rep(drop(Wa_new %*% ga), each = nrow(F))
  pnorm(num / sqrt(1 + s2a + s2l * rowSums(F^2)))
}

# One chain of the Gibbs sampler. y must be complete. `new` (optional) holds
# the designs Wa and Wl of prompts to predict. With save_draws = FALSE only
# the posterior means and the small diagnostic traces are kept.
fit_probit <- function(y, Wa, Wl, d, n_iter = 3000, burn = 1000, thin = 10,
                       new = NULL, save_draws = TRUE, px_scale = TRUE,
                       cells = representative_cells(y), track = tracked_llms(y)) {
  stopifnot(d >= 1, burn < n_iter, thin >= 1, !anyNA(y),
            nrow(Wa) == ncol(y), nrow(Wl) == ncol(y))
  n <- nrow(y); J <- ncol(y); pa <- ncol(Wa); pl <- ncol(Wl)

  # Starting values: small random scores and loadings, intercepts at the
  # probit of each prompt's pass rate, and the coefficients that fit them.
  F <- matrix(rnorm(n * d, sd = 0.5), n, d)
  a <- qnorm(pmin(pmax(colMeans(y), 0.02), 0.98))
  L <- matrix(rnorm(J * d, sd = 0.1), J, d)
  ga <- drop(solve(crossprod(Wa) + diag(1 / 4, pa), crossprod(Wa, a)))
  Gl <- matrix(0, pl, d)
  s2a <- 1; s2l <- 1
  WaWa <- crossprod(Wa); WlWl <- crossprod(Wl)
  n_scaled <- n * J + J * (1 + d) + pa + pl * d

  keep <- seq.int(burn + 1L, n_iter, by = thin)
  S <- length(keep)
  pass <- which(y == 1); fail <- which(y == 0)
  loglik <- rep(NA_real_, n_iter)
  sums <- list(F = matrix(0, n, d), a = numeric(J), L = matrix(0, J, d),
               ga = numeric(pa), Gl = matrix(0, pl, d), P = matrix(0, n, J))
  P_cells <- matrix(NA_real_, S, nrow(cells))
  variances <- matrix(NA_real_, S, 2, dimnames = list(NULL, c("sigma_a^2", "sigma_lambda^2")))
  if (!is.null(new)) {
    J_new <- nrow(new$Wa)
    sums$P_new <- matrix(0, n, J_new)
    P_new_track <- array(NA_real_, c(S, length(track), J_new))
  }
  if (save_draws) {
    draws <- list(F = array(NA_real_, c(S, n, d)), L = array(NA_real_, c(S, J, d)),
                  a = matrix(NA_real_, S, J))
  }

  s <- 0L
  for (it in seq_len(n_iter)) {
    # 1. Utilities, truncated to agree with the observed outcomes.
    eta <- F %*% t(L) + rep(a, each = n)
    Z <- matrix(0, n, J)
    Z[pass] <- truncnorm::rtruncnorm(length(pass), 0, Inf, eta[pass], 1)
    Z[fail] <- truncnorm::rtruncnorm(length(fail), -Inf, 0, eta[fail], 1)

    # 2. Prompt intercepts and loadings: a regression of each prompt's
    # utilities on (1, F), shrunk toward the prior means W_a gamma_a and
    # W_l Gamma_l. All prompts share the posterior precision.
    X <- cbind(1, F)
    prec <- c(1 / s2a, rep(1 / s2l, d))
    mu <- cbind(drop(Wa %*% ga), Wl %*% Gl)
    B <- draw_gaussian(crossprod(X) + diag(prec, d + 1L),
                       crossprod(X, Z) + prec * t(mu))
    a <- B[1, ]
    L <- t(B[-1, , drop = FALSE])

    # 3. Regression coefficients: intercepts on W_a, loadings on W_l.
    ga <- drop(draw_gaussian(WaWa / s2a + diag(1 / 4, pa), crossprod(Wa, a) / s2a))
    Gl <- draw_gaussian(WlWl / s2l + diag(1 / 4, pl), crossprod(Wl, L) / s2l)

    # 4. Residual variances (inverse gamma).
    ra <- a - drop(Wa %*% ga)
    RL <- L - Wl %*% Gl
    s2a <- 1 / rgamma(1, 1 + J / 2, rate = 1 + sum(ra^2) / 2)
    s2l <- 1 / rgamma(1, 1 + J * d / 2, rate = 1 + sum(RL^2) / 2)

    # 5. Rescale the utilities, prompt parameters and coefficients by one
    # common factor g. Every term of the log posterior they enter is a
    # quadratic form, so with the Jacobian g^n and the Haar measure dg / g
    # the factor has g^2 ~ Gamma(n / 2, rate = Q / 2).
    if (px_scale) {
      eta <- F %*% t(L) + rep(a, each = n)
      Q <- sum((Z - eta)^2) + sum(ra^2) / s2a + sum(RL^2) / s2l +
        (sum(ga^2) + sum(Gl^2)) / 4
      g <- sqrt(rgamma(1, n_scaled / 2, rate = Q / 2))
      Z <- Z * g; a <- a * g; L <- L * g; ga <- ga * g; Gl <- Gl * g
    }

    # 6. LLM scores: a regression of each LLM's utilities, net of the
    # intercepts, on the loadings, with a standard normal prior.
    F <- t(draw_gaussian(crossprod(L) + diag(1, d), crossprod(L, t(Z) - a)))

    eta <- F %*% t(L) + rep(a, each = n)

    # The log likelihood is costly (half the run time if done every
    # iteration), so we compute it every `thin` iterations, in step with the
    # retained draws; that is all the diagnostics and the trace plot need.
    on_grid <- (it - keep[1]) %% thin == 0L
    if (on_grid || it == 1L) {
      loglik[it] <- sum(pnorm(eta[pass], log.p = TRUE)) +
        sum(pnorm(eta[fail], lower.tail = FALSE, log.p = TRUE))
    }

    if (it >= keep[1] && on_grid) {
      s <- s + 1L
      P <- pnorm(eta)
      sums$P <- sums$P + P
      P_cells[s, ] <- P[cells]
      variances[s, ] <- c(s2a, s2l)
      if (!is.null(new)) {
        P_new <- predict_new_draw(F, ga, Gl, s2a, s2l, new$Wa, new$Wl)
        sums$P_new <- sums$P_new + P_new
        P_new_track[s, , ] <- P_new[track, , drop = FALSE]
      }

      # Descriptive summaries only; the chain is left alone. The location of
      # the latent space drifts slowly, so we center the scores and fold the
      # shift into the intercepts (eta is unchanged), then rotate onto the
      # first retained draw. The coefficients are only rotated.
      fbar <- colMeans(F)
      Fc <- sweep(F, 2, fbar)
      if (s == 1L) F_ref <- Fc
      Rot <- rotation(Fc, F_ref)
      Fs <- Fc %*% Rot; Ls <- L %*% Rot; a_c <- a + drop(L %*% fbar)
      sums$F <- sums$F + Fs; sums$L <- sums$L + Ls; sums$a <- sums$a + a_c
      sums$ga <- sums$ga + ga; sums$Gl <- sums$Gl + Gl %*% Rot
      if (save_draws) {
        draws$F[s, , ] <- Fs; draws$L[s, , ] <- Ls; draws$a[s, ] <- a_c
      }
    }
  }

  out <- lapply(sums, function(x) x / S)
  out$loglik <- loglik
  out$keep <- keep
  out$cells <- cells
  out$track <- track
  out$P_cells <- P_cells
  out$variances <- variances
  if (!is.null(new)) out$P_new_track <- P_new_track
  if (save_draws) out$draws <- draws
  out
}

# Several chains of one model, rotated onto the first chain. Scores,
# loadings and loading coefficients always get the same rotation, so no
# fitted or predicted probability changes. `new` (optional) holds the
# designs of prompts to predict.
fit_chains <- function(y, Wa, Wl, d, chains = 2, seed = 20261,
                       n_iter = 3000, burn = 1000, thin = 10, new = NULL,
                       save_draws = TRUE, cores = 1L) {
  # Evaluate the arguments here: the worker processes cannot see the
  # caller's variables that unevaluated arguments would point to.
  for (arg in list(y, Wa, Wl, d, seed, n_iter, burn, thin, new, save_draws)) force(arg)
  cells <- representative_cells(y)
  track <- tracked_llms(y)
  fits <- par_lapply(seq_len(chains), function(c) {
    set.seed(seed + c - 1L)
    message("Gibbs chain ", c, " of ", chains, ", d = ", d, ", ", ncol(Wl), " loading predictor(s)")
    fit_probit(y, Wa, Wl, d, n_iter, burn, thin, new = new, save_draws = save_draws,
               cells = cells, track = track)
  }, cores)

  F_ref <- fits[[1]]$F
  for (c in seq_along(fits)) {
    Q <- rotation(fits[[c]]$F, F_ref)
    fits[[c]]$F <- fits[[c]]$F %*% Q
    fits[[c]]$L <- fits[[c]]$L %*% Q
    fits[[c]]$Gl <- fits[[c]]$Gl %*% Q
    if (save_draws) {
      S <- dim(fits[[c]]$draws$F)[1]
      for (s in seq_len(S)) {
        fits[[c]]$draws$F[s, , ] <- matrix(fits[[c]]$draws$F[s, , ], nrow(y), d) %*% Q
        fits[[c]]$draws$L[s, , ] <- matrix(fits[[c]]$draws$L[s, , ], ncol(y), d) %*% Q
      }
    }
  }
  average <- function(name) Reduce("+", lapply(fits, "[[", name)) / chains

  dims <- paste0("f", seq_len(d))
  res <- list(d = d, chains = fits, cells = cells, track = track,
              F = average("F"), a = average("a"), L = average("L"),
              ga = average("ga"), Gl = average("Gl"), P = average("P"),
              success = rowMeans(y))
  dimnames(res$F) <- list(rownames(y), dims)
  dimnames(res$L) <- list(colnames(y), dims)
  names(res$a) <- colnames(y)
  names(res$ga) <- colnames(Wa)
  dimnames(res$Gl) <- list(colnames(Wl), dims)
  dimnames(res$P) <- dimnames(y)

  if (!is.null(new)) {
    res$P_new <- average("P_new")
    dimnames(res$P_new) <- list(rownames(y), rownames(new$Wa))
    # Nine tracked predictions: the tracked LLMs on the new prompts with the
    # lowest, median and highest mean predicted success.
    jn <- order(colMeans(res$P_new))[unique(round(seq(1, ncol(res$P_new), length.out = 3)))]
    res$new_cells <- as.matrix(expand.grid(k = seq_along(track), j = jn))
  }
  res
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

# The retained draws of each chain, by group of quantities. Scores, loadings
# and intercepts are there only if the draws were saved.
diagnostic_draws <- function(fit) {
  y_names <- list(models = rownames(fit$F), items = names(fit$a))
  cell_label <- function(i, j, items) paste(y_names$models[i], items[j], sep = " | ")
  draws <- lapply(fit$chains, function(chain) {
    S <- length(chain$keep)
    x <- list(log_likelihood = matrix(chain$loglik[chain$keep], ncol = 1L),
              residual_variances = chain$variances,
              fitted_probabilities = chain$P_cells)
    if (!is.null(fit$new_cells)) {
      x$predicted_probabilities <- vapply(seq_len(nrow(fit$new_cells)), function(r)
        chain$P_new_track[, fit$new_cells[r, 1], fit$new_cells[r, 2]], numeric(S))
    }
    if (!is.null(chain$draws)) {
      x$scores <- matrix(chain$draws$F, S)
      x$loadings <- matrix(chain$draws$L, S)
      x$intercepts <- chain$draws$a
    }
    x
  })
  labels <- list(
    log_likelihood = "observed-response log likelihood",
    residual_variances = c("sigma_a^2", "sigma_lambda^2"),
    fitted_probabilities = cell_label(fit$cells[, 1], fit$cells[, 2], y_names$items))
  if (!is.null(fit$new_cells)) {
    labels$predicted_probabilities <- cell_label(fit$track[fit$new_cells[, 1]],
                                                 fit$new_cells[, 2], colnames(fit$P_new))
  }
  if (!is.null(fit$chains[[1]]$draws)) {
    labels$scores <- as.vector(outer(rownames(fit$F), colnames(fit$F), paste, sep = ":"))
    labels$loadings <- as.vector(outer(rownames(fit$L), colnames(fit$L), paste, sep = ":"))
    labels$intercepts <- names(fit$a)
  }
  list(draws = draws, labels = labels)
}

diagnose_chains <- function(fit) {
  obj <- diagnostic_draws(fit)
  do.call(rbind, lapply(names(obj$labels), function(group) {
    labels <- obj$labels[[group]]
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
               min_ess_bulk = finite_min(x$ess_bulk),
               median_ess_bulk = median(x$ess_bulk, na.rm = TRUE),
               min_ess_tail = finite_min(x$ess_tail),
               n_ess_bulk_lt_400 = sum(x$ess_bulk < 400, na.rm = TRUE),
               n_ess_tail_lt_400 = sum(x$ess_tail < 400, na.rm = TRUE),
               max_relative_mcse = finite_max(x$relative_mcse))
  }))
}

needs_attention <- function(summary) {
  any(summary$n_rhat_ge_1.01 > 0 | summary$n_ess_bulk_lt_400 > 0 |
        summary$n_ess_tail_lt_400 > 0)
}

# Draws of the worst-mixing quantity (largest R-hat) in each group, for the
# trace and rank plots.
worst_parameter_draws <- function(fit, diag) {
  obj <- diagnostic_draws(fit)
  worst <- do.call(rbind, lapply(split(diag, diag$group), function(x) {
    if (all(!is.finite(x$rhat))) return(NULL)
    x[which.max(replace(x$rhat, !is.finite(x$rhat), -Inf)), , drop = FALSE]
  }))
  if (is.null(worst)) return(NULL)
  do.call(rbind, lapply(seq_len(nrow(worst)), function(h) {
    group <- worst$group[h]
    k <- match(worst$parameter[h], obj$labels[[group]])
    do.call(rbind, lapply(seq_along(fit$chains), function(c)
      data.frame(group = group, parameter = worst$parameter[h], chain = factor(c),
                 iteration = fit$chains[[c]]$keep, draw = obj$draws[[c]][[group]][, k])))
  }))
}


# ---- Choosing the number of dimensions --------------------------------------

# Per-prompt log loss: the average over LLMs for each held-out prompt.
prompt_log_loss <- function(y, p) {
  p <- pmin(pmax(p, 1e-12), 1 - 1e-12)
  -colMeans(y * log(p) + (1 - y) * log1p(-p))
}

# The gap rule. `ell` has one row per training prompt and one column per
# candidate d (in d_grid). Keep the smallest d for which adding one more
# dimension lowers the CV log loss by less than `multiplier` standard errors
# of the paired per-prompt differences; if no gap is that small, keep the
# largest candidate.
gap_rule <- function(ell, d_grid, multiplier = 2) {
  D <- length(d_grid)
  if (D == 1L) return(as.numeric(d_grid))
  diffs <- ell[, -D, drop = FALSE] - ell[, -1, drop = FALSE]
  gain <- colMeans(diffs)
  se <- apply(diffs, 2, sd) / sqrt(nrow(ell))
  small <- which(gain < multiplier * se)
  as.numeric(if (length(small)) d_grid[small[1]] else d_grid[D])
}

# For comparison: the smallest d whose loss exceeds the minimum by less than
# one standard error of the paired difference between the two.
min_loss_rule <- function(ell, d_grid) {
  L <- colMeans(ell)
  best <- which.min(L)
  ok <- vapply(seq_along(d_grid), function(k) {
    if (k == best) return(TRUE)
    diff <- ell[, k] - ell[, best]
    mean(diff) < sd(diff) / sqrt(nrow(ell))
  }, logical(1))
  as.numeric(d_grid[which(ok)[1]])
}

# The table behind the gap rule: CV loss, the gap to the next d, and its
# standard error.
gap_table <- function(ell, d_grid, multiplier = 2) {
  D <- length(d_grid)
  diffs <- cbind(ell[, -D, drop = FALSE] - ell[, -1, drop = FALSE], NA)
  data.frame(d = d_grid, cv_logloss = colMeans(ell),
             gain_from_next_d = colMeans(diffs),
             se_gain = apply(diffs, 2, sd) / sqrt(nrow(ell)),
             threshold = multiplier * apply(diffs, 2, sd) / sqrt(nrow(ell)))
}

# Fit every (model, d, fold) on the other four folds of the training
# prompts and predict the held-out fold. Each fit is cached, since this is
# the slowest step; a cached fit is reused only if its data and settings
# match.
cross_validate <- function(Y, meta, train, fold, models = c("C", "T"), d_grid = 1:6,
                           chains = 2, n_iter = 2000, burn = 500, thin = 10,
                           cache_dir = NULL, cores = 1L) {
  for (arg in list(Y, meta, train, fold, chains, n_iter, burn, thin, cache_dir)) force(arg)
  tasks <- expand.grid(fold = sort(unique(fold)), d = d_grid, model = models,
                       stringsAsFactors = FALSE)
  run_task <- function(k) {
    m <- tasks$model[k]; d <- tasks$d[k]; f <- tasks$fold[k]
    fit_ids <- train[fold != f]; out_ids <- train[fold == f]
    des <- prompt_designs(meta, m)
    settings <- list(model = m, d = d, fold = f, fit_ids = fit_ids, out_ids = out_ids,
                     chains = chains, n_iter = n_iter, burn = burn, thin = thin)
    path <- if (!is.null(cache_dir)) file.path(cache_dir, sprintf("%s_d%d_fold%d.rds", m, d, f))
    if (!is.null(path) && file.exists(path)) {
      cached <- readRDS(path)
      if (identical(cached$settings, settings)) return(cached)
    }
    message("CV: model ", m, ", d = ", d, ", fold ", f)
    fit <- fit_chains(Y[, fit_ids], des$Wa[fit_ids, , drop = FALSE],
                      des$Wl[fit_ids, , drop = FALSE], d, chains = chains,
                      seed = 100000L * match(m, c("U", "C", "T")) + 1000L * d + 10L * f,
                      n_iter = n_iter, burn = burn, thin = thin,
                      new = list(Wa = des$Wa[out_ids, , drop = FALSE],
                                 Wl = des$Wl[out_ids, , drop = FALSE]),
                      save_draws = FALSE, cores = 1L)
    diag <- diagnose_chains(fit)
    res <- list(settings = settings, P = fit$P_new,
                diag = cbind(model = m, d = d, fold = f, diag),
                trace = cbind(model = m, d = d, fold = f, loglik_trace(fit)))
    if (!is.null(path)) {
      dir.create(cache_dir, recursive = TRUE, showWarnings = FALSE)
      saveRDS(res, path)
    }
    res
  }
  res <- par_lapply(seq_len(nrow(tasks)), run_task, cores)

  # Per-prompt held-out losses: one matrix (prompts x d) per model.
  ell <- lapply(setNames(models, models), function(m) {
    out <- matrix(NA_real_, length(train), length(d_grid),
                  dimnames = list(train, paste0("d", d_grid)))
    for (k in which(tasks$model == m)) {
      ids <- colnames(res[[k]]$P)
      out[ids, match(tasks$d[k], d_grid)] <- prompt_log_loss(Y[, ids, drop = FALSE], res[[k]]$P)
    }
    stopifnot(!anyNA(out))
    out
  })
  list(tasks = tasks, ell = ell,
       diag = do.call(rbind, lapply(res, "[[", "diag")),
       traces = do.call(rbind, lapply(res, "[[", "trace")))
}


# ---- Figures ----------------------------------------------------------------

# Every figure is written twice: a PNG for quick viewing and a PDF for the
# paper. `file` is the path without an extension.
save_plot <- function(plot, file, width = 7, height = 4.5) {
  ggplot2::ggsave(paste0(file, ".png"), plot, width = width, height = height, dpi = 300)
  ggplot2::ggsave(paste0(file, ".pdf"), plot, width = width, height = height)
}

# Readable names for the models and selection rules in figures.
rule_labels <- c(
  historical_rate = "Historical rate",
  best_overall = "Best overall LLM",
  historical_type = "Historical rate by type",
  U = "U: unidimensional",
  C = "C: common mean loadings",
  T = "T: family-informed loadings",
  oracle = "Oracle")

pretty_rule <- function(x) {
  x <- as.character(x)
  ifelse(x %in% names(rule_labels), unname(rule_labels[x]), x)
}

# The figure functions below take saved results, so script 05 can redraw
# every figure without refitting anything.

# CV log loss by number of dimensions, and the gaps the rule looks at.
# `gaps` is the saved cv_dimension_selection.csv; `chosen` has one row per
# model with the selected d.
plot_dimension_selection <- function(gaps, chosen, out) {
  p <- ggplot(gaps, aes(d, cv_logloss)) +
    geom_line(colour = "steelblue4") + geom_point(colour = "steelblue4", size = 2) +
    geom_vline(data = chosen, aes(xintercept = d), linetype = "dashed") +
    facet_wrap(~ model, labeller = labeller(model = function(x) pretty_rule(x))) +
    scale_x_continuous(breaks = unique(gaps$d)) + theme_bw() +
    labs(x = "Latent dimensions", y = "Cross-validated log loss")
  save_plot(p, file.path(out, "cv_dimension_selection"), 8, 4)

  g <- gaps[is.finite(gaps$gain_from_next_d), ]
  g$step <- paste(g$d, "to", g$d + 1)
  g$step <- factor(g$step, levels = unique(g$step[order(g$d)]))
  p <- ggplot(g, aes(step, gain_from_next_d)) +
    geom_hline(yintercept = 0, linetype = "dashed") +
    geom_col(aes(y = threshold), fill = "grey85", width = 0.6) +
    geom_pointrange(aes(ymin = gain_from_next_d - 2 * se_gain,
                        ymax = gain_from_next_d + 2 * se_gain), colour = "steelblue4") +
    facet_wrap(~ model, labeller = labeller(model = function(x) pretty_rule(x))) +
    theme_bw() +
    labs(x = "Adding a dimension", y = "Drop in CV log loss (+/- 2 SE; grey: threshold)")
  save_plot(p, file.path(out, "cv_dimension_gaps"), 8, 4)
}

# Observed-response log likelihood over all iterations, one line per chain.
plot_loglik_trace <- function(trace, burn, out) {
  trace$chain <- factor(trace$chain)
  p <- ggplot(trace, aes(iteration, loglik, colour = chain)) +
    geom_line(alpha = 0.7) +
    geom_vline(xintercept = burn, linetype = "dashed") +
    labs(x = "Gibbs iteration", y = "Observed-response log likelihood", colour = "Chain") +
    theme_bw()
  save_plot(p, file.path(out, "probit_trace"))
}

# Trace and rank plots of the worst-mixing quantity in each group.
plot_worst_parameters <- function(draws, out) {
  if (is.null(draws) || !nrow(draws)) return(invisible(NULL))
  p <- ggplot(draws, aes(iteration, draw, colour = chain)) +
    geom_line(alpha = 0.65) +
    facet_wrap(~ group, scales = "free_y", ncol = 2) + theme_bw() +
    labs(x = "Retained iteration", y = "Posterior draw", colour = "Chain")
  save_plot(p, file.path(out, "diagnostic_traces"), 9, 8)

  draws$rank <- ave(draws$draw, draws$group, FUN = rank)
  p <- ggplot(draws, aes(rank, fill = chain)) +
    geom_histogram(bins = 20, position = "dodge") +
    facet_wrap(~ group, scales = "free", ncol = 2) + theme_bw() +
    labs(x = "Pooled rank", y = "Frequency", fill = "Chain")
  save_plot(p, file.path(out, "diagnostic_rank_plots"), 9, 8)
}

# A heat map of a matrix with rows as labels, such as mean absolute rotated
# loadings by family or the rotated loading coefficients.
plot_heatmap <- function(M, file, fill_label, diverging = FALSE, height = 5) {
  M <- as.matrix(M)
  colnames(M) <- seq_len(ncol(M))  # rotated dimensions 1, ..., d
  heat <- as.data.frame(as.table(M))
  names(heat) <- c("row", "dimension", "value")
  p <- ggplot(heat, aes(dimension, row, fill = value)) +
    geom_tile(colour = "white") +
    geom_text(aes(label = sprintf("%.2f", value)), size = 3) + theme_bw() +
    labs(x = "Rotated dimension", y = NULL, fill = fill_label)
  p <- p + if (diverging) scale_fill_gradient2(low = "firebrick", mid = "white", high = "steelblue4")
           else scale_fill_gradient(low = "white", high = "steelblue4")
  save_plot(p, file, 7, height)
}

# LLMs on the first two varimax-rotated dimensions.
plot_latent_profiles <- function(scores, success, out) {
  if (ncol(scores) < 2L) return(invisible(NULL))
  points <- data.frame(X1 = scores[, 1], X2 = scores[, 2], success = success)
  p <- ggplot(points, aes(x = X1, y = X2, colour = success)) +
    geom_point(size = 2) +
    scale_colour_viridis_c(labels = scales::label_percent()) + theme_bw() +
    labs(x = "Rotated dimension 1", y = "Rotated dimension 2", colour = "Success rate")
  save_plot(p, file.path(out, "latent_profiles_varimax"))
}

# All figures of one fitted model, from its saved summary (see summarize_fit).
plot_model <- function(summary, out) {
  plot_loglik_trace(summary$trace, summary$burn, out)
  plot_worst_parameters(summary$worst_draws, out)
  plot_heatmap(summary$family_magnitude, file.path(out, "family_loadings_varimax"),
               "Mean |loading|")
  plot_latent_profiles(summary$scores_varimax, summary$success, out)
  if (nrow(summary$loading_coefficients_varimax) > 1L) {
    plot_heatmap(summary$loading_coefficients_varimax[-1, , drop = FALSE],
                 file.path(out, "loading_coefficients_varimax"),
                 "Coefficient", diverging = TRUE)
  }
}


# ---- Summaries of a fitted model --------------------------------------------

# Everything we keep from a final fit: posterior means, varimax summaries,
# diagnostics, the log-likelihood traces and the draws of the worst-mixing
# quantities. The full draws are not saved.
summarize_fit <- function(fit, model, families, burn) {
  diag <- diagnose_chains(fit)
  L <- fit$L
  vr <- if (fit$d > 1L) varimax(L) else list(loadings = L, rotmat = diag(1))
  rotmat <- vr$rotmat
  L_rot <- unclass(vr$loadings)
  dimnames(L_rot) <- dimnames(L)

  # Average loading over the training prompts that contain each family.
  fam <- families[rownames(L), , drop = FALSE]
  family_means <- function(x) {
    out <- t(vapply(colnames(fam), function(f)
      colMeans(x[fam[, f] == 1, , drop = FALSE]), numeric(fit$d)))
    if (fit$d == 1L) out <- t(out)
    dimnames(out) <- list(colnames(fam), colnames(L))
    out
  }
  variances <- do.call(rbind, lapply(fit$chains, "[[", "variances"))
  list(model = model, d = fit$d, burn = burn, success = fit$success,
       scores = fit$F, intercepts = fit$a, loadings = L, loadings_varimax = L_rot,
       scores_varimax = fit$F %*% rotmat, rotation = rotmat,
       type_coefficients = fit$ga, loading_coefficients = fit$Gl,
       loading_coefficients_varimax = fit$Gl %*% rotmat,
       residual_variances = data.frame(parameter = colnames(variances),
                                       mean = colMeans(variances),
                                       sd = apply(variances, 2, sd)),
       family_signed = family_means(L), family_magnitude = family_means(abs(L_rot)),
       P_new = fit$P_new, diagnostics = diag,
       worst_draws = worst_parameter_draws(fit, diag),
       trace = loglik_trace(fit))
}

# The computed log-likelihood values of every chain, for the trace plot.
loglik_trace <- function(fit) {
  do.call(rbind, lapply(seq_along(fit$chains), function(c) {
    ll <- fit$chains[[c]]$loglik
    it <- which(!is.na(ll))
    data.frame(chain = c, iteration = it, loglik = ll[it])
  }))
}

# Write a model's summary tables and figures into `out`.
write_model_outputs <- function(summary, out) {
  dir.create(out, recursive = TRUE, showWarnings = FALSE)
  diag_summary <- summarize_diagnostics(summary$diagnostics)
  write.csv(summary$diagnostics, file.path(out, "convergence_diagnostics.csv"), row.names = FALSE)
  write.csv(diag_summary, file.path(out, "convergence_summary.csv"), row.names = FALSE)
  write.csv(data.frame(model = rownames(summary$scores), summary$scores),
            file.path(out, "latent_scores.csv"), row.names = FALSE)
  write.csv(data.frame(item_id = names(summary$intercepts), intercept = summary$intercepts,
                       summary$loadings),
            file.path(out, "prompt_parameters.csv"), row.names = FALSE)
  write.csv(data.frame(item_id = rownames(summary$loadings_varimax), summary$loadings_varimax),
            file.path(out, "prompt_loadings_varimax.csv"), row.names = FALSE)
  write.csv(data.frame(predictor = names(summary$type_coefficients),
                       coefficient = summary$type_coefficients),
            file.path(out, "intercept_coefficients.csv"), row.names = FALSE)
  write.csv(data.frame(predictor = rownames(summary$loading_coefficients),
                       summary$loading_coefficients),
            file.path(out, "loading_coefficients.csv"), row.names = FALSE)
  write.csv(data.frame(predictor = rownames(summary$loading_coefficients_varimax),
                       summary$loading_coefficients_varimax),
            file.path(out, "loading_coefficients_varimax.csv"), row.names = FALSE)
  write.csv(summary$residual_variances, file.path(out, "residual_variances.csv"), row.names = FALSE)
  write.csv(data.frame(instruction_family = rownames(summary$family_signed), summary$family_signed),
            file.path(out, "family_loadings.csv"), row.names = FALSE)
  write.csv(data.frame(instruction_family = rownames(summary$family_magnitude),
                       summary$family_magnitude),
            file.path(out, "family_loadings_varimax.csv"), row.names = FALSE)
  saveRDS(summary, file.path(out, "fit_summary.rds"))
  plot_model(summary, out)
  print(diag_summary)
  if (needs_attention(diag_summary)) {
    warning("Model ", summary$model, ": some convergence diagnostics need a closer look.")
  }
}


# ---- Main analysis ----------------------------------------------------------

run_model <- function(out = file.path("results", "measurement"), d_grid = 1:6,
                      multiplier = 2, cv_chains = 2, cv_iter = 2000, cv_burn = 500,
                      cv_thin = 10, chains = 4, n_iter = 20000, burn = 2000, thin = 40,
                      cores = default_cores(0L)) {
  library(ggplot2)
  dir.create(out, recursive = TRUE, showWarnings = FALSE)
  Y <- read_ifeval()
  meta <- read_metadata(colnames(Y))
  stopifnot(identical(names(meta$count), colnames(Y)))

  # 1. Training and test prompts, and the CV folds of the training prompts.
  sp <- split_prompts(meta)
  fold <- make_folds(meta$count[sp$train])
  write.csv(data.frame(item_id = colnames(Y),
                       set = ifelse(colnames(Y) %in% sp$test, "test", "train"),
                       n_instructions = meta$count,
                       cv_fold = unname(fold[colnames(Y)])),
            file.path(out, "prompt_split.csv"), row.names = FALSE)
  message("Split seed ", sp$seed, ": ", length(sp$train), " training and ",
          length(sp$test), " test prompts; fold sizes ",
          paste(table(fold), collapse = ", "))

  # 2. Number of dimensions for C and T by CV on the training prompts. C
  # with d = 1 is model U.
  cv <- cross_validate(Y, meta, sp$train, fold, models = c("C", "T"), d_grid = d_grid,
                       chains = cv_chains, n_iter = cv_iter, burn = cv_burn, thin = cv_thin,
                       cache_dir = file.path(out, "cv_cache"), cores = cores)
  gaps <- do.call(rbind, lapply(names(cv$ell), function(m)
    cbind(model = m, gap_table(cv$ell[[m]], d_grid, multiplier))))
  rules <- do.call(rbind, lapply(names(cv$ell), function(m) data.frame(
    model = m,
    rule = c("gap, 1 SE", "gap, 2 SE", "gap, 3 SE", "within 1 SE of minimum"),
    d = c(gap_rule(cv$ell[[m]], d_grid, 1), gap_rule(cv$ell[[m]], d_grid, 2),
          gap_rule(cv$ell[[m]], d_grid, 3), min_loss_rule(cv$ell[[m]], d_grid)))))
  chosen <- data.frame(model = names(cv$ell), d = vapply(cv$ell, gap_rule, numeric(1),
                                                         d_grid = d_grid, multiplier = multiplier))
  prompt_losses <- do.call(rbind, lapply(names(cv$ell), function(m) data.frame(
    model = m, item_id = rep(rownames(cv$ell[[m]]), length(d_grid)),
    cv_fold = rep(unname(fold[rownames(cv$ell[[m]])]), length(d_grid)),
    d = rep(d_grid, each = nrow(cv$ell[[m]])), logloss = as.vector(cv$ell[[m]]))))
  write.csv(gaps, file.path(out, "cv_dimension_selection.csv"), row.names = FALSE)
  write.csv(rules, file.path(out, "cv_dimension_rules.csv"), row.names = FALSE)
  write.csv(prompt_losses, file.path(out, "cv_prompt_losses.csv"), row.names = FALSE)
  write.csv(cv$diag, file.path(out, "cv_convergence_diagnostics.csv"), row.names = FALSE)
  cv_summary <- do.call(rbind, lapply(split(cv$diag, list(cv$diag$model, cv$diag$d, cv$diag$fold),
                                            drop = TRUE), function(x)
    cbind(model = x$model[1], d = x$d[1], fold = x$fold[1], summarize_diagnostics(x))))
  write.csv(cv_summary, file.path(out, "cv_convergence_summary.csv"), row.names = FALSE)
  plot_dimension_selection(gaps, chosen, out)
  print(gaps)
  print(rules)

  # 3. Final fits of U, C and T on all training prompts, predicting the test
  # prompts. U is C with one dimension, so if CV picks d = 1 for C we reuse
  # the fit of U rather than fit the same model twice (two fits of one model
  # would differ only by Monte Carlo error).
  d_final <- c(U = 1, C = chosen$d[chosen$model == "C"], T = chosen$d[chosen$model == "T"])
  message("Selected dimensions: ", paste(names(d_final), d_final, sep = " = ", collapse = ", "))
  preds <- list()
  for (m in names(d_final)) {
    if (m == "C" && d_final[["C"]] == 1) {
      message("Model C with d = 1 is model U; reusing the fit of U")
      summary <- readRDS(file.path(out, "model_U", "fit_summary.rds"))
      summary$model <- "C"
      write_model_outputs(summary, file.path(out, "model_C"))
      preds$C <- summary$P_new
      next
    }
    des <- prompt_designs(meta, m)
    fit <- fit_chains(Y[, sp$train], des$Wa[sp$train, , drop = FALSE],
                      des$Wl[sp$train, , drop = FALSE], d_final[[m]], chains = chains,
                      seed = 900000L + 1000L * match(m, c("U", "C", "T")),
                      n_iter = n_iter, burn = burn, thin = thin,
                      new = list(Wa = des$Wa[sp$test, , drop = FALSE],
                                 Wl = des$Wl[sp$test, , drop = FALSE]),
                      cores = cores)
    summary <- summarize_fit(fit, m, meta$families, burn)
    rm(fit); gc(verbose = FALSE)
    write_model_outputs(summary, file.path(out, paste0("model_", m)))
    preds[[m]] <- summary$P_new
  }

  # 4. Test-set predictions for script 02 (LLMs vary fastest within prompts).
  test_pred <- data.frame(model = rep(rownames(Y), times = length(sp$test)),
                          prompt = rep(sp$test, each = nrow(Y)))
  for (m in names(preds)) test_pred[[m]] <- as.vector(preds[[m]][, sp$test])
  write.csv(test_pred, file.path(out, "test_predictions.csv"), row.names = FALSE)
  write.csv(data.frame(model = names(d_final), d = unname(d_final)),
            file.path(out, "selected_dimensions.csv"), row.names = FALSE)
  invisible(list(split = sp, fold = fold, cv = cv, d = d_final))
}

if (sys.nframe() == 0L) run_model()
