set.seed(2026)
out_dir <- "mvprobit_prediction/output"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

# ---- 0. Data ----------------------------------------------------------------
raw <- read.csv("data_raw/openeval_ifeval_only_binary_matrix.csv", check.names = FALSE)
Y <- as.matrix(raw[, -1])                 # 122 LLMs x 534 prompts, 1 = pass
rownames(Y) <- raw$model_name
success <- rowMeans(Y)                    # overall success rate of each LLM

# family[j, f] is TRUE if prompt j contains an instruction of family f
meta   <- read.csv("data_raw/openeval_item_instruction_metadata_long.csv")
family <- table(factor(meta$item_id, levels = colnames(Y)), meta$instruction_family) > 0

# ---- 1. Gibbs sampler -------------------------------------------------------

# Draw z ~ N(mu, 1) truncated to z > 0 when y = 1 and z < 0 when y = 0
# (inverse-CDF method). If y is NA (hidden cell), z is not truncated.
draw_latent <- function(mu, y) {
  p0 <- pnorm(-mu)                        # P(z < 0)
  u  <- runif(length(mu))
  p  <- ifelse(is.na(y), u, ifelse(y == 1, p0 + u * (1 - p0), u * p0))
  mu + qnorm(pmin(pmax(p, 1e-12), 1 - 1e-12))
}

# Draw coefficients B in the regression Z = X B + noise, noise ~ N(0, 1),
# prior B ~ N(0, 1 / prior_prec). Each column of Z is a separate regression.
# Posterior: N(V X'Z, V) with V = (X'X + prior_prec * I)^(-1).
draw_coefs <- function(X, Z, prior_prec) {
  R    <- chol(crossprod(X) + diag(prior_prec, ncol(X)))  # R'R = V^(-1)
  mean <- backsolve(R, forwardsolve(t(R), crossprod(X, Z)))
  mean + backsolve(R, matrix(rnorm(length(mean)), nrow(mean)))
}

run_chain <- function(Y, d, n_iter, burn, thin, seed) {
  set.seed(seed)
  n <- nrow(Y); J <- ncol(Y)
  
  # starting values
  F <- matrix(rnorm(n * d, sd = 0.5), n, d)                 # LLM skills
  a <- qnorm(pmin(pmax(colMeans(Y, na.rm = TRUE), 0.02), 0.98))
  B <- cbind(a, matrix(rnorm(J * d, sd = 0.1), J, d))       # prompts: [a_j, lambda_j]
  
  keep    <- seq(burn + 1, n_iter, by = thin)
  S       <- length(keep)
  F_draws <- array(NA, c(S, n, d))
  B_draws <- array(NA, c(S, J, d + 1))
  P_sum   <- 0
  loglik  <- numeric(n_iter)
  s       <- 0
  
  for (it in 1:n_iter) {
    # (a) latent utilities z_ij given everything else
    Z <- matrix(draw_latent(cbind(1, F) %*% t(B), Y), n, J)
    
    # (b) prompt parameters: regress each prompt's column of Z on [1, f_i]
    B <- t(draw_coefs(cbind(1, F), Z, prior_prec = 1 / 4))
    
    # (c) LLM skills: regress each LLM's (z_ij - a_j) on the loadings lambda_j
    F <- t(draw_coefs(B[, -1, drop = FALSE], t(Z) - B[, 1], prior_prec = 1))
    
    P <- pnorm(cbind(1, F) %*% t(B))                         # P(y_ij = 1)
    loglik[it] <- sum(log(pmax(ifelse(Y == 1, P, 1 - P), 1e-12)), na.rm = TRUE)
    
    if (it %in% keep) {
      s <- s + 1
      F_draws[s, , ] <- F
      B_draws[s, , ] <- B
      P_sum <- P_sum + P
    }
  }
  list(F       = F_draws,
       B       = B_draws,       
       P       = P_sum / S,            
       loglik  = loglik,
       keep    = keep)
}

# Rotation
align_draw <- function(F, B, F_ref) {
  sv <- svd(crossprod(F, F_ref))
  Q <- sv$u %*% t(sv$v)
  list(F = F %*% Q,
       B = cbind(B[, 1], B[, -1, drop = FALSE] %*% Q))
}

# R-hat
# x: array [chains, draws, scalar]
rhat_max <- function(x) {
  C <- dim(x)[1]; S <- dim(x)[2]
  if (C < 2) return(NA_real_)
  cm <- apply(x, c(1, 3), mean)   # chain means (zbar_c)
  cv <- apply(x, c(1, 3), var)    # chain vars (s^2_c)
  gm <- colMeans(cm)              # group mean (zbar)
  W <- colMeans(cv)
  B <- S / (C - 1) * colSums(sweep(cm, 2, gm)^2)
  max(sqrt(((S - 1) * W / S + B / S) / W))
}

fit_mvprobit <- function(Y, d, n_iter = 3000, burn = 1000, thin = 5, n_chains = 2, 
                         base_seed = 2026) {
  chains <- lapply(seq_len(n_chains), function(c)
    run_chain(Y, d, n_iter, burn, thin, seed = base_seed + c))
  
  F_ref <- chains[[1]]$F[1, , ]
  S <- dim(chains[[1]]$F)[1]; n <- nrow(Y); J <- ncol(Y)
  
  F_al <- array(NA, c(n_chains, S, n, d))
  B_al <- array(NA, c(n_chains, S, J, d + 1))
  for(c in seq_len(n_chains)) for(s in 1:S) {
    al <- align_draw(matrix(chains[[c]]$F[s, , ], n, d),
                      matrix(chains[[c]]$B[s, , ], J, d + 1), F_ref)
    F_al[c, s, , ] <- al$F
    B_al[c, s, , ] <- al$B
  }
  
  # R-hat
  rhat_skill <- rhat_max(array(F_al, c(n_chains, S, n * d)))
  ll_kept <- t(sapply(chains, function(ch) ch$loglik[ch$keep]))
  rhat_loglik <- rhat_max(array(ll_kept, c(n_chains, S, 1)))
  
  # posterior means over all chains and draws
  F_hat <- apply(F_al, c(3, 4), mean)
  B_hat <- apply(B_al, c(3, 4), mean)
  P_hat <- Reduce(`+`, lapply(chains, `[[`, "P")) / n_chains
  
  list(
    F = F_hat,
    a = B_hat[, 1],
    Lambda = B_hat[, -1, drop = FALSE],
    P = P_hat,
    loglik = sapply(chains, `[[`, "loglik"),
    rhat_skill = rhat_skill,
    rhat_loglik = rhat_loglik,
    F_draws = F_al,
    burn = burn
  )
}

# ---- 2. Choose d: hide 10% of cells and predict them ------------------------
log_loss <- function(y, p) {
  p <- pmin(pmax(p, 1e-6), 1 - 1e-6)
  -mean(y * log(p) + (1 - y) * log(1 - p))
}

choose_d <- function(Y, ds = 1:4, tol = 0.002) {
  hidden <- matrix(runif(length(Y)) < 0.10, nrow(Y))
  Y_train <- Y; Y_train[hidden] <- NA
  loss <- sapply(ds, function(d) {
    fit <- fit_mvprobit(Y_train, d, n_iter = 1000, burn = 400, thin = 10)
    log_loss(Y[hidden], fit$P[hidden])
  })
  tab <- data.frame(d = ds, heldout_logloss = loss)
  list(table = tab, d_star = min(tab$d[tab$heldout_logloss <= min(loss) + tol]))
}

sel = choose_d(Y)
print(sel$table)
cat("Chosen d =", sel$d_star, "\n")
write.csv(sel$table, file.path(out_dir, "d_selection.csv"), row.names = FALSE)

# ---- Final fit on all data --------------------------------------------------
fit <- fit_mvprobit(Y, sel$d_star)
rownames(fit$F) <- rownames(Y); colnames(fit$F) <- paste0("f", 1:sel$d_star)
rownames(fit$Lambda) <- colnames(Y); colnames(fit$Lambda) <- colnames(fit$F)
cat(sprintf("Max skill R-hat = %.3f | log-lik R-hat = %.3f\n",
            fit$rhat_skill, fit$rhat_loglik))

# trace plot with both chains
png(file.path(out_dir, "trace_loglik.png"), 1000, 450, res = 120)
matplot(fit$loglik, type = "l", lty = 1, xlab = "iteration", ylab = "log-likelihood",
        main = "Gibbs trace (one line per chain)")
abline(v = 1000, lty = 2)
invisible(dev.off())

# ---- Varimax interpretation tables ------------------------------------------
vm <- varimax(fit$Lambda)                         # rotate posterior-mean loadings only
Lstar <- unclass(vm$loadings)

# A_th: mean ABSOLUTE rotated loading, per family x axis
A_table <- t(sapply(colnames(family), function(f)
  colMeans(abs(Lstar[family[, f], , drop = FALSE]))))
# signed family means from the UNROTATED loadings
signed_table <- t(sapply(colnames(family), function(f)
  colMeans(fit$Lambda[family[, f], , drop = FALSE])))
colnames(A_table) <- colnames(signed_table) <- colnames(fit$F)

print(round(A_table, 3)); print(round(signed_table, 3))
write.csv(round(A_table, 3),      file.path(out_dir, "family_abs_loadings_varimax.csv"))
write.csv(round(signed_table, 3), file.path(out_dir, "family_signed_loadings.csv"))

# Skill scores for the prediction step stay UNROTATED:
write.csv(round(fit$F, 4), file.path(out_dir, "llm_skills.csv"))

# ---- Prediction -------------------------------------------------------------
# If we know a model's skill profile and what kinds of instructions a new prompt
# has, can we predict whether the model passes it? And can we use this to pick
# the right model for the task?

n <- nrow(Y); J <- ncol(Y)

# x_jt = 1 if prompt j contains an instruction of type t
x_j <- 1 * family

# m_j denotes the amount of instructions in prompt j
m_j <- as.vector(table(factor(meta$item_id, levels = colnames(Y))))
stopifnot(all(m_j %in% 1:3))

# q_j = (1{m_j = 2}, 1{m_j = 3}), with single instructions serving as the reference category
q_j <- cbind(two = as.integer(m_j == 2),
            three = as.integer(m_j == 3))

# long table: one row per LLM-prompt pair
long <- data.frame(
  llm    = rep(seq_len(n), times = J),
  prompt = rep(seq_len(J), each = n),
  y      = as.vector(Y)
)

# ---- CV folds ---------------------------------------------------------------
set.seed(2026)
K <- 5
fold_id <- sample(rep(1:K, length.out = J))

smooth_rate <- function(Y_train) (rowSums(Y_train) + 0.5) / (ncol(Y_train) + 1)

prepare_fold <- function(k, Y, fold_id) {
  set.seed(2026 + k)
  train_idx <- which(fold_id != k)
  test_idx <- which(fold_id == k)
  Y_train <- Y[, train_idx]
  
  # (a) choose d on the training prompts only
  sel <- choose_d(Y_train)
  
  # (b) refit the probit at that d, using only training prompts
  fit <- fit_mvprobit(Y_train, sel$d_star, n_iter = 2000, burn = 700, thin = 10)
  colnames(fit$F) <- paste0("f", seq_len(sel$d_star))
  
  # (c) smoothed historical pass rate, training prompts only
  r_tilde <- smooth_rate(Y_train)
  
  list(k = k, train_idx = train_idx, test_idx = test_idx, 
       d = sel$d_star, d_table = sel$table, F_hat = fit$F,
       r_tilde = r_tilde, rhat_skill = fit$rhat_skill)
}

folds <- lapply(1:K, prepare_fold, Y = Y, fold_id = fold_id)
print(sapply(folds, `[[`, "d"))
print(sapply(folds, `[[`, "rhat_skill"))

# ---- Design matrices --------------------------------------------------------

# Raw predictors for one model, for a set of rows of `long`
raw_design <- function(model, rows, fold) {
  i <- long$llm[rows]; j <- long$prompt[rows]
  
  # drop families that never appear in this fold's training prompts
  fam_ok <- colSums(x_j[fold$train_idx, , drop = FALSE]) > 0
  Xj <- x_j[j, fam_ok, drop = FALSE]
  Qj <- q_j[j, , drop = FALSE]
  
  ability <- if(model == "M1") {
    matrix(qlogis(fold$r_tilde[i]), ncol = 1, dimnames = list(NULL, "logit_rate"))
  } else {
    fold$F_hat[i, , drop = FALSE]
  }
  
  parts <- list(ability, Xj, Qj)
  
  if(model == "M3") {
    inter <- do.call(cbind, lapply(colnames(Xj), function(t) {
      m <- ability * Xj[, t]
      colnames(m) <- paste(colnames(ability), t, sep = ":")
      m
    }))
    parts <- c(parts, list(inter))
  }
  do.call(cbind, parts)
}

# Build standardized train and test matrices for one fold and one model
fold_design <- function(model, fold) {
  train <- which(long$prompt %in% fold$train_idx)
  test <- which(long$prompt %in% fold$test_idx)
  
  Xtrain <- raw_design(model, train, fold)
  Xtest <- raw_design(model, test, fold)
  
  mu <- colMeans(Xtrain)
  sdv <- apply(Xtrain, 2, sd)
  ok <- sdv > 0
  Xtrain <- scale(Xtrain[, ok, drop = FALSE], center = mu[ok], scale = sdv[ok])
  Xtest <- scale(Xtest[, ok, drop = FALSE], center = mu[ok], scale = sdv[ok])
  
  list(model = model, Xtrain = Xtrain, Xtest = Xtest, 
       ytrain = long$y[train], ytest = long$y[test], train = train, test = test)
}

designs <- lapply(folds, function(fold)
  setNames(lapply(c("M1", "M2", "M3"), fold_design, fold = fold), c("M1", "M2", "M3")))

# ---- Choose ridge penalty ----------------------------------------------------
library(glmnet)

choose_lambda <- function(design, fold, n_inner = 4) {
  set.seed(2026 + fold$k)
  
  prompts <- fold$train_idx
  inner <- sample(rep(1:n_inner, length.out = length(prompts)))
  foldid <- inner[match(long$prompt[design$train], prompts)]
  
  cv <- cv.glmnet(x = as.matrix(design$Xtrain), y = design$ytrain,
                  family = "binomial", alpha = 0,
                  standardize = FALSE, foldid = foldid,
                  type.measure = "deviance")
  
  list(lambda = cv$lambda.min, cv = cv)
}

lambdas <- lapply(seq_along(folds), function(k)
  lapply(designs[[k]], choose_lambda, fold = folds[[k]]))

# ---- Fit each model and predict held out prompts ----------------------------
pred <- lapply(c(M1 = "M1", M2 = "M2", M3 = "M3"),
               function(m) matrix(NA_real_, n, J, dimnames = dimnames(Y)))
pred$bench <- matrix(NA_real_, n, J, dimnames = dimnames(Y))   # raw pass-rate benchmark

for (k in seq_along(folds)) {
  fold <- folds[[k]]
  
  for (m in c("M1", "M2", "M3")) {
    des <- designs[[k]][[m]]
    lam <- lambdas[[k]][[m]]
    
    # cv.glmnet's final fit is already trained on the whole outer training set
    p <- predict(lam$cv, newx = as.matrix(des$Xtest),
                 s = lam$lambda, type = "response")
    
    pred[[m]][cbind(long$llm[des$test], long$prompt[des$test])] <- as.numeric(p)
  }
  
  # benchmark: each LLM's smoothed training pass rate, the same for every test prompt
  pred$bench[, fold$test_idx] <- fold$r_tilde
}

# ---- Score predictions ------------------------------------------------------
brier <- function(y, p) mean((y - p)^2)

yv <- as.vector(Y)

scores <- data.frame(
  model   = names(pred),
  logloss = sapply(pred, function(p) log_loss(yv, as.vector(p))),
  brier   = sapply(pred, function(p) brier(yv, as.vector(p))),
  row.names = NULL
)
print(scores)
write.csv(scores, file.path(out_dir, "predictions_scores.csv"), row.names = FALSE)

# Scores by fold
fold_of_cell <- rep(fold_id, each = n)         # fold of each cell, in as.vector(Y) order
by_fold <- do.call(rbind, lapply(1:K, function(k) {
  cells <- fold_of_cell == k
  data.frame(fold = k, model = names(pred),
             logloss = sapply(pred, function(p) log_loss(yv[cells], as.vector(p)[cells])),
             brier   = sapply(pred, function(p) brier(yv[cells], as.vector(p)[cells])),
             row.names = NULL)
}))
print(by_fold)

# ---- Model selection: does using the model's predicted LLM always beat simply 
# using the best overall LLM? -------------------------------------------------
pick_llm <- function(P) {
  sapply(seq_len(J), function(j) {
    r    <- folds[[ fold_id[j] ]]$r_tilde
    p    <- P[, j]
    cand <- which(p >= max(p) - 1e-12)          # all LLMs tied for the top
    cand[which.max(r[cand])]                    # best historical rate among them
  })
}

picks <- lapply(pred[c("M1", "M2", "M3")], pick_llm)

# Benchmark: the single best-overall LLM in each prompt's training fold
best_bench <- sapply(fold_id, function(k) which.max(folds[[k]]$r_tilde))

# Did the chosen LLM actually pass? (one 0/1 per prompt)
hit <- function(idx) Y[cbind(idx, seq_len(J))]
hit_bench <- hit(best_bench)
hits <- lapply(picks, hit)

# Per-prompt difference from the benchmark
D <- lapply(hits, function(h) h - hit_bench)

# Paired bootstrap over prompts
set.seed(2026)
B <- 2000
boot <- replicate(B, {
  b <- sample.int(J, replace = TRUE)            # resample prompts with replacement
  sapply(D, function(d) mean(d[b]))
})
ci <- apply(boot, 1, quantile, probs = c(0.025, 0.975))

selection <- data.frame(
  rule         = c("benchmark", names(hits)),
  success_rate = c(mean(hit_bench), sapply(hits, mean)),
  delta        = c(0, sapply(D, mean)),
  ci_low       = c(NA, ci[1, ]),
  ci_high      = c(NA, ci[2, ]),
  n_distinct   = c(length(unique(best_bench)), sapply(picks, function(p) length(unique(p)))),
  pct_differs  = c(NA, sapply(picks, function(p) mean(p != best_bench))),
  row.names = NULL
)
print(selection)
write.csv(selection, file.path(out_dir, "model_selection.csv"), row.names = FALSE)








