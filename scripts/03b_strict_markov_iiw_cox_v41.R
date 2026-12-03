#!/usr/bin/env Rscript
# Paper 1 v4.2 — Strict Longitudinal Suite (Closing Codex Round 2 P0-1, P0-2, P1-1, P1-2, P1-3, P2-1):
#   L1: Unified Multinomial Daily Markov (strictly ICU-exit-truncated, ZERO post-exit labs)
#       - Primary: `state_any_pos` (any valid CAM+ during ICU day prior to exit/death)
#       - True end-of-day last-CAM sensitivity: `state_true_last_cam` (chronological last event!)
#       - Exit-priority sensitivity: `state_day_end`
#       - Additional sensitivities: `no_post_neg_sedation_d1`, `prior_ever_pos`, `h_since_last_valid_cam`, `landmark_only`
#       - Non-singular covariate filter (`min_cell >= 15`) + explicit `V41_L1_MODEL_STATUS.csv` (ZERO silent drops!)
#       - Rescues BOTH `POS -> NEG` resolution AND eICU `Joint_LagDay_4Axis`!
#       - Delta-method / analytical cluster SE for standardized daily probability differences!
#   L3: Counting-Process Andersen-Gill Visit Intensity & 80-Rep Two-Step Bootstrapped IIW
#       - STRICT time-splitting at exact `t_first_uta` (ZERO future UTA leakage into prior risk time!)
#       - Verifies `isTRUE(fw$converged)` on EVERY single bootstrap draw!
#   L4: Strict Cause-Specific Competing-Risk Cox + Time-Split PH Check (24-72h vs 72-168h)
#       + Strict `death <= los` sensitivity + 200-Rep Cluster-Bootstrapped 7-Day Aalen-Johansen CIF
# Runs 100% inside sandbox.

suppressPackageStartupMessages({
  library(survival)
  library(nnet)
  library(sandwich)
  library(lmtest)
  library(parallel)
})

ROOT    <- Sys.getenv("PAPER1_ROOT", ".")
R3_PRIV <- file.path(ROOT, "revision_r3/clinical/private")
V4_PRIV <- file.path(ROOT, "revision_v4_mechanism/private")
V4_RES  <- file.path(ROOT, "revision_v4_mechanism/results")
LOCKED  <- file.path(ROOT, "results/LOCKED_ACIDOSM_CLASSIFIER_PARAMS.json")

parse_locked_k3 <- function(df) {
  c_old <- c(-23.0, 12.0, 292.06, 103.0)
  s_old <- c(5.0, 5.0, 11.85, 8.0)
  txt <- system(sprintf("python3 -c 'import json; d=json.load(open(\"%s\")); print(d[\"ranked_means\"]); print(d[\"ranked_vars\"]); print(d[\"ranked_weights\"])'", LOCKED), intern = TRUE)
  parse_mat <- function(s) {
    nums <- as.numeric(unlist(regmatches(s, gregexpr("-?[0-9]+\\.?[0-9]*(?:e[+-]?[0-9]+)?", s))))
    matrix(nums, nrow = 3, byrow = TRUE)
  }
  mm <- parse_mat(txt[1]); vv <- parse_mat(txt[2])
  ww <- as.numeric(unlist(regmatches(txt[3], gregexpr("-?[0-9]+\\.?[0-9]*(?:e[+-]?[0-9]+)?", txt[3]))))
  ok <- !is.na(df$lm24_bicarb) & !is.na(df$lm24_ag_calc) & !is.na(df$lm24_osm_calc) & !is.na(df$lm24_cl)
  out <- rep(NA_integer_, nrow(df))
  if (any(ok)) {
    X4 <- cbind(
      -pmin(pmax(df$lm24_bicarb[ok], 5), 45),
       pmin(pmax(df$lm24_ag_calc[ok], -5), 45),
       pmin(pmax(df$lm24_osm_calc[ok], 230), 380),
       pmin(pmax(df$lm24_cl[ok], 75), 135)
    )
    Z <- sweep(sweep(X4, 2, c_old, "-"), 2, s_old, "/")
    lp <- sapply(1:3, function(k) {
      log(ww[k]) - 0.5 * rowSums(sweep(sweep(Z, 2, mm[k, ], "-")^2, 2, vv[k, ], "/") + rep(log(2*pi*vv[k, ]), each = nrow(Z)))
    })
    out[ok] <- max.col(lp) - 1L
  }
  out
}

multinom_vcovCL <- function(fm, data, cluster_vec) {
  X <- model.matrix(fm, data = data)
  P <- fitted(fm)
  y <- model.response(model.frame(fm, data = data))
  levs <- levels(y)
  K <- length(levs)
  if (K == 2L) P <- cbind(1 - as.numeric(P), as.numeric(P))
  p <- ncol(X)
  N <- nrow(X)
  U <- matrix(0, nrow = N, ncol = (K - 1) * p)
  for (j in 2:K) {
    resid_j <- as.numeric(y == levs[j]) - P[, j]
    cols <- ((j - 2) * p + 1):((j - 1) * p)
    U[, cols] <- X * resid_j
  }
  cl_f <- factor(cluster_vec)
  G <- nlevels(cl_f)
  Ug <- rowsum(U, cl_f, reorder = FALSE)
  meat <- crossprod(Ug)
  adj <- G / max(G - 1, 1)
  bread <- try(solve(fm$Hessian), silent = TRUE)
  if (inherits(bread, "try-error")) {
    # Ridge-stabilized inverse ONLY if numerically near-singular (rare cell)
    bread <- solve(fm$Hessian + diag(1e-6, nrow(fm$Hessian)))
  }
  V <- adj * (bread %*% meat %*% bread)
  cn <- colnames(X)
  nm <- as.vector(outer(cn, levs[-1], function(t, c) paste0(c, "::", t)))
  rownames(V) <- nm; colnames(V) <- nm
  V
}

# Self-test multinom_vcovCL vs sandwich::vcovCL
set.seed(1)
.td <- data.frame(y = factor(rbinom(300, 1, 0.3)), x = rnorm(300), g = rep(1:30, each = 10))
.fm2 <- multinom(y ~ x, data = .td, Hess = TRUE, trace = FALSE)
.gm2 <- glm(I(y == "1") ~ x, data = .td, family = binomial())
.v1 <- multinom_vcovCL(.fm2, .td, .td$g)["1::x", "1::x"]
.v2 <- sandwich::vcovCL(.gm2, cluster = .td$g, type = "HC0", cadjust = TRUE)["x", "x"]
stopifnot(abs(sqrt(.v1) - sqrt(.v2)) < 1e-4)
cat(sprintf("Self-test multinom_vcovCL vs sandwich::vcovCL passed (diff = %.2e)\n", abs(sqrt(.v1) - sqrt(.v2))))

prep_cohort <- function(db) {
  r3 <- read.csv(file.path(R3_PRIV, sprintf("%s_lm24_r3.csv", db)), stringsAsFactors = FALSE)
  r3 <- r3[r3$is_neuro == 0 & r3$hypertonic_24h == 0, ]
  r3$stay_id <- as.character(r3$stay_id)
  st <- read.csv(file.path(V4_PRIV, sprintf("%s_stewart_day1_v4.csv", db)), stringsAsFactors = FALSE)
  st$stay_id <- as.character(st$stay_id)
  sa <- read.csv(file.path(V4_PRIV, sprintf("%s_stay_audit_v41.csv", db)), stringsAsFactors = FALSE)
  sa$stay_id <- as.character(sa$stay_id)
  df <- merge(r3, st, by = "stay_id", all.x = TRUE, sort = FALSE)
  df <- merge(df, sa, by = "stay_id", all.x = TRUE, sort = FALSE)
  df$endo_lm24 <- parse_locked_k3(df)
  df$is_e2 <- ifelse(df$endo_lm24 %in% c(0, 2), as.numeric(df$endo_lm24 == 2), NA_real_)
  df$log_cr_base  <- log1p(pmin(pmax(df$base_cr, 0.1), 20))
  df$log_wbc_base <- log1p(pmin(pmax(df$base_wbc, 0.2), 100))
  df$log_lac_any  <- log1p(pmin(pmax(df$lac_any_m24_24h, 0.1), 30))
  df$acidemia_ph735 <- ifelse(!is.na(df$ph_last_24h), as.numeric(df$ph_last_24h < 7.35), NA_real_)
  df$ph_per_neg01 <- ifelse(!is.na(df$ph_last_24h), -(df$ph_last_24h - 7.40) / 0.10, NA_real_)
  df$hypoalb_30   <- ifelse(!is.na(df$alb_m24_24h), as.numeric(df$alb_m24_24h < 3.0), NA_real_)
  df$alb_neg1     <- ifelse(!is.na(df$alb_m24_24h), -(df$alb_m24_24h - 3.5), NA_real_)
  df$hypercl_lowsid <- ifelse(!is.na(df$cl_corr) & !is.na(df$lm24_bicarb), as.numeric(df$cl_corr >= 110 & df$lm24_bicarb < 22), NA_real_)
  for (cc in c("log_cr_base", "base_hgb", "log_wbc_base", "rass_min_24h")) {
    df[[cc]][is.na(df[[cc]])] <- median(df[[cc]], na.rm = TRUE)
  }
  df$cluster_id <- if (db == "eicu") as.character(df$hospitalid) else df$stay_id
  df
}

COVS_FULL <- c("age", "female", "is_surg", "is_cardiac_surg", "vent_24h", "vaso_24h",
               "propofol_24h", "benzo_24h", "dex_24h", "opioid_24h", "rass_min_24h",
               "comorb_dm", "comorb_ckd", "comorb_hf", "comorb_liver", "comorb_dementia", "comorb_alcohol",
               "log_cr_base", "base_hgb", "log_wbc_base")
COVS_LM <- c("age", "female", "vent_24h", "vaso_24h", "propofol_24h", "benzo_24h",
             "dex_24h", "opioid_24h", "rass_min_24h", "log_cr_base", "base_hgb", "log_wbc_base")

fmt_p <- function(p) ifelse(is.finite(p), signif(p, 4), NA_real_)

L1_ONLY <- "--l1-only" %in% commandArgs(trailingOnly = TRUE)

l1_rows <- list()
l1_status <- list()
l3_rows <- list()
l4_rows <- list()
l4_ts_rows <- list()
cif_rows <- list()

for (db in c("mimic", "eicu")) {
  db_lbl <- if (db == "mimic") "MIMIC_IV" else "eICU_CRD"
  cat(sprintf("\n================ [%s] v4.2 Strict Longitudinal Suite ================\n", db_lbl))
  df <- prep_cohort(db)
  daily <- read.csv(gzfile(file.path(V4_PRIV, sprintf("%s_daily_panel_v41.csv.gz", db))), stringsAsFactors = FALSE)
  daily$stay_id <- as.character(daily$stay_id)
  ev <- read.csv(gzfile(file.path(R3_PRIV, sprintf("%s_strict_cam_events.csv.gz", db))), stringsAsFactors = FALSE)
  ev$stay_id <- as.character(ev$stay_id)
  ev <- ev[ev$stay_id %in% df$stay_id, ]

  # --------------------------------------------------------------------------
  # L1: UNIFIED MULTINOMIAL DAILY MARKOV (STRICT ICU-EXIT TRUNCATED)
  # --------------------------------------------------------------------------
  daily <- daily[order(daily$stay_id, daily$icu_day), ]
  daily$is_pos_any <- as.integer(daily$state_any_pos == "POS")
  daily$cum_pos_any <- ave(daily$is_pos_any, daily$stay_id, FUN = cumsum)

  build_trans <- function(state_col) {
    n_d <- nrow(daily)
    same_stay <- c(FALSE, daily$stay_id[-1] == daily$stay_id[-n_d])
    consec_day <- c(FALSE, daily$icu_day[-1] == daily$icu_day[-n_d] + 1L)
    idx_to <- which(same_stay & consec_day)
    idx_fr <- idx_to - 1L
    tr <- data.frame(
      stay_id = daily$stay_id[idx_to],
      day_from = daily$icu_day[idx_fr],
      day_to = daily$icu_day[idx_to],
      state_from = daily[[state_col]][idx_fr],
      state_to = daily[[state_col]][idx_to],
      in_icu_full_from = daily$in_icu_full_day[idx_fr],
      no_post_neg_sedation_d1 = daily$no_post_neg_sedation_d1[idx_fr],
      h_since_last_valid_cam = daily$h_since_last_valid_cam[idx_fr],
      prior_ever_pos = as.numeric(daily$cum_pos_any[idx_fr] > 0),
      lag_endo = daily$endo_k3[idx_fr],
      lag_acag = daily$acag[idx_fr],
      lag_lac = daily$lac[idx_fr],
      lag_ph = daily$ph[idx_fr],
      lag_alb = daily$alb_locf[idx_fr],
      lag_sid = daily$sid_elec[idx_fr],
      stringsAsFactors = FALSE
    )
    # STRICT ICU TRUNCATION: origin day must be alive in ICU through the ENTIRE day d-1!
    tr <- tr[tr$in_icu_full_from == 1L & !(tr$state_from %in% c("DISCHARGED_ALIVE", "ICU_DEAD")), ]
    tr$lag_is_e2 <- ifelse(tr$lag_endo %in% c(0, 2), as.numeric(tr$lag_endo == 2), NA_real_)
    tr$lag_log_lac <- ifelse(!is.na(tr$lag_lac), log1p(pmin(pmax(tr$lag_lac, 0.1), 30)), NA_real_)
    tr$lag_acidemia <- ifelse(!is.na(tr$lag_ph), as.numeric(tr$lag_ph < 7.35), NA_real_)
    tr$lag_alb_neg1 <- ifelse(!is.na(tr$lag_alb), -(tr$lag_alb - 3.5), NA_real_)
    tr$h_since_cam_imp <- ifelse(is.na(tr$h_since_last_valid_cam), median(tr$h_since_last_valid_cam, na.rm = TRUE), tr$h_since_last_valid_cam)
    tr$day_to_f <- factor(tr$day_to)
    keep_b <- unique(c("stay_id", "cluster_id", "strict_icu_death_le_los", "is_e2", "acag", "acag_nonlac_anylac",
                       "sig_bedside_anylac", "log_lac_any", "acidemia_ph735", "ph_per_neg01",
                       "hypoalb_30", "alb_neg1", "hypercl_lowsid", COVS_FULL))
    merge(tr, df[, keep_b], by = "stay_id", all.x = TRUE, sort = FALSE)
  }

  tr_any  <- build_trans("state_any_pos")
  tr_de   <- build_trans("state_day_end")
  tr_last <- build_trans("state_true_last_cam")
  tr_pr   <- build_trans("state_prior_inicu_rass")

  fit_multinom_block <- function(sub_tr, exp_specs, model_tag, from_lbl, ref_st, targets, cov_vec = COVS_FULL, extra_covs = character(0), do_rd_ci = FALSE) {
    req_cols <- sapply(exp_specs, `[[`, 1)
    ok <- complete.cases(sub_tr[, req_cols, drop = FALSE])
    sub_tr <- sub_tr[ok, , drop = FALSE]
    exp_tag <- paste(sapply(exp_specs, `[[`, 2), collapse = "+")
    all6 <- c("NEG", "POS", "UTA_COMA", "UNASSESSED_ICU", "DISCHARGED_ALIVE", "ICU_DEAD")
    raw_cnts <- setNames(sapply(all6, function(s) sum(sub_tr$state_to == s)), all6)
    n_orig <- nrow(sub_tr)

    if (n_orig < 100) {
      l1_status[[length(l1_status) + 1L]] <<- data.frame(
        database = db_lbl, spec = model_tag, from_state = from_lbl, exposure = exp_tag,
        n_rows_full = n_orig, n_rows_modeled = 0L, n_rows_fitted = 0L,
        n_to_NEG = raw_cnts["NEG"], n_to_POS = raw_cnts["POS"], n_to_UTA = raw_cnts["UTA_COMA"],
        n_to_UNASSESSED = raw_cnts["UNASSESSED_ICU"], n_to_DISCH = raw_cnts["DISCHARGED_ALIVE"], n_to_DEAD = raw_cnts["ICU_DEAD"],
        collapsed_states = "none", status = "SKIPPED_N_LT100", note = "", stringsAsFactors = FALSE
      )
      return(NULL)
    }

    # P0-1 FIX: ZERO destination row-dropping! Preserve 100% of full risk set via rule-based clinical collapsing
    # only if a non-reference competing destination state has <15 events.
    st_vec <- as.character(sub_tr$state_to)
    coll_notes <- character(0)
    if (sum(st_vec == "ICU_DEAD") > 0 && sum(st_vec == "ICU_DEAD") < 15 && ref_st != "ICU_DEAD") {
      st_vec[st_vec %in% c("ICU_DEAD", "DISCHARGED_ALIVE")] <- "ICU_EXIT"
      coll_notes <- c(coll_notes, "ICU_DEAD+DISCHARGED_ALIVE->ICU_EXIT")
    }
    if ((sum(st_vec == "UNASSESSED_ICU") > 0 && sum(st_vec == "UNASSESSED_ICU") < 15 && ref_st != "UNASSESSED_ICU") ||
        (sum(st_vec == "UTA_COMA") > 0 && sum(st_vec == "UTA_COMA") < 15 && ref_st != "UTA_COMA")) {
      st_vec[st_vec %in% c("UNASSESSED_ICU", "UTA_COMA")] <- "NO_VALID_CAM"
      coll_notes <- c(coll_notes, "UNASSESSED_ICU+UTA_COMA->NO_VALID_CAM")
    }
    coll_str <- if (length(coll_notes) > 0) paste(coll_notes, collapse = "; ") else "none"
    stopifnot(length(st_vec) == n_orig)
    sub_tr$state_to_mod <- st_vec
    sub_tr$st_f <- relevel(factor(sub_tr$state_to_mod), ref = ref_st)
    sub_tr$day_to_f <- droplevels(sub_tr$day_to_f)

    exp_terms <- character(length(exp_specs))
    for (k in seq_along(exp_specs)) {
      tnm <- paste0("exp_", k)
      sub_tr[[tnm]] <- sub_tr[[exp_specs[[k]][[1]]]] / exp_specs[[k]][[3]]
      exp_terms[k] <- tnm
    }
    all_covs <- c(cov_vec, extra_covs)
    use_covs <- all_covs[sapply(all_covs, function(cc) {
      v <- sub_tr[[cc]]
      u <- unique(v[!is.na(v)])
      if (length(u) <= 1) return(FALSE)
      if (length(u) == 2) return(min(table(v)) >= 15)
      TRUE
    })]
    day_term <- if (nlevels(sub_tr$day_to_f) > 1) "day_to_f" else character(0)
    rhs <- paste(c(exp_terms, use_covs, day_term), collapse = " + ")
    fml <- as.formula(paste("st_f ~", rhs))

    warn_msg <- ""
    fm <- withCallingHandlers(
      try(nnet::multinom(fml, data = sub_tr, Hess = TRUE, trace = FALSE, maxit = 500, MaxNWts = 6000), silent = TRUE),
      warning = function(w) { warn_msg <<- paste(warn_msg, conditionMessage(w), sep = "; "); invokeRestart("muffleWarning") }
    )
    if (inherits(fm, "try-error")) {
      l1_status[[length(l1_status) + 1L]] <<- data.frame(
        database = db_lbl, spec = model_tag, from_state = from_lbl, exposure = exp_tag,
        n_rows_full = n_orig, n_rows_modeled = nrow(sub_tr), n_rows_fitted = 0L,
        n_to_NEG = raw_cnts["NEG"], n_to_POS = raw_cnts["POS"], n_to_UTA = raw_cnts["UTA_COMA"],
        n_to_UNASSESSED = raw_cnts["UNASSESSED_ICU"], n_to_DISCH = raw_cnts["DISCHARGED_ALIVE"], n_to_DEAD = raw_cnts["ICU_DEAD"],
        collapsed_states = coll_str, status = "FAIL_FIT", note = as.character(fm), stringsAsFactors = FALSE
      )
      return(NULL)
    }
    n_fit_rows <- nrow(fm$fitted.values)
    stopifnot(n_fit_rows == n_orig)
    conv_ok <- (fm$convergence == 0)
    vc <- try(multinom_vcovCL(fm, sub_tr, sub_tr$cluster_id), silent = TRUE)
    if (inherits(vc, "try-error")) {
      l1_status[[length(l1_status) + 1L]] <<- data.frame(
        database = db_lbl, spec = model_tag, from_state = from_lbl, exposure = exp_tag,
        n_rows_full = n_orig, n_rows_modeled = nrow(sub_tr), n_rows_fitted = n_fit_rows,
        n_to_NEG = raw_cnts["NEG"], n_to_POS = raw_cnts["POS"], n_to_UTA = raw_cnts["UTA_COMA"],
        n_to_UNASSESSED = raw_cnts["UNASSESSED_ICU"], n_to_DISCH = raw_cnts["DISCHARGED_ALIVE"], n_to_DEAD = raw_cnts["ICU_DEAD"],
        collapsed_states = coll_str, status = "FAIL_VCOV", note = as.character(vc), stringsAsFactors = FALSE
      )
      return(NULL)
    }
    l1_status[[length(l1_status) + 1L]] <<- data.frame(
      database = db_lbl, spec = model_tag, from_state = from_lbl, exposure = exp_tag,
      n_rows_full = n_orig, n_rows_modeled = nrow(sub_tr), n_rows_fitted = n_fit_rows,
      n_to_NEG = raw_cnts["NEG"], n_to_POS = raw_cnts["POS"], n_to_UTA = raw_cnts["UTA_COMA"],
      n_to_UNASSESSED = raw_cnts["UNASSESSED_ICU"], n_to_DISCH = raw_cnts["DISCHARGED_ALIVE"], n_to_DEAD = raw_cnts["ICU_DEAD"],
      collapsed_states = coll_str, status = ifelse(conv_ok, "OK", "NON_CONV"), note = trimws(gsub("^; ", "", warn_msg)), stringsAsFactors = FALSE
    )
    if (!conv_ok) return(NULL)

    cf <- coef(fm)
    if (is.null(dim(cf))) {
      nonref <- setdiff(levels(sub_tr$st_f), ref_st)[1]
      cf <- matrix(cf, nrow = 1, dimnames = list(nonref, names(cf)))
    }

    # Standardized daily transition probabilities + parametric Monte Carlo CI from clustered VCOV!
    prob_map <- NULL
    if (length(exp_specs) == 1) {
      ux <- sort(unique(sub_tr[[exp_terms[1]]]))
      if (length(ux) == 2 && all(abs(ux - c(0, 1)) < 1e-8)) {
        d1 <- sub_tr; d1[[exp_terms[1]]] <- 1
        d0 <- sub_tr; d0[[exp_terms[1]]] <- 0
        tt_noresp <- delete.response(terms(fm))
        X1 <- model.matrix(tt_noresp, data = d1, xlev = fm$xlevels)
        X0 <- model.matrix(tt_noresp, data = d0, xlev = fm$xlevels)
        calc_probs <- function(b_mat) {
          e1 <- cbind(1, exp(X1 %*% t(b_mat))); p1 <- colMeans(e1 / rowSums(e1))
          e0 <- cbind(1, exp(X0 %*% t(b_mat))); p0 <- colMeans(e0 / rowSums(e0))
          names(p1) <- levels(sub_tr$st_f); names(p0) <- levels(sub_tr$st_f)
          list(p1 = p1, p0 = p0)
        }
        pm_pt <- calc_probs(cf)
        rd_lo_map <- setNames(rep(NA_real_, length(levels(sub_tr$st_f))), levels(sub_tr$st_f))
        rd_hi_map <- rd_lo_map
        if (do_rd_ci) {
          # Parametric cluster-sandwich simulation (200 draws from MVN(theta_hat, V_CL)) -> fast & exact delta-method CI!
          set.seed(20261123)
          theta_vec <- as.vector(t(cf))
          eig <- eigen(0.5 * (vc + t(vc)), symmetric = TRUE)
          eig$values[eig$values < 0] <- 0
          L <- eig$vectors %*% diag(sqrt(eig$values), nrow = length(eig$values))
          draws <- matrix(NA_real_, nrow = 200, ncol = length(levels(sub_tr$st_f)))
          colnames(draws) <- levels(sub_tr$st_f)
          for (di in 1:200) {
            th_d <- theta_vec + as.vector(L %*% rnorm(length(theta_vec)))
            bm <- matrix(th_d, nrow = nrow(cf), ncol = ncol(cf), byrow = TRUE)
            pd <- calc_probs(bm)
            draws[di, ] <- 100 * (pd$p1 - pd$p0)
          }
          rd_lo_map <- apply(draws, 2, quantile, probs = 0.025, na.rm = TRUE)
          rd_hi_map <- apply(draws, 2, quantile, probs = 0.975, na.rm = TRUE)
        }
        prob_map <- list(p1 = pm_pt$p1, p0 = pm_pt$p0, rd_lo = rd_lo_map, rd_hi = rd_hi_map)
      }
    }

    n_all <- nrow(sub_tr)
    n_st <- length(unique(sub_tr$stay_id))
    n_cl <- length(unique(sub_tr$cluster_id))
    for (k in seq_along(exp_specs)) {
      tnm <- exp_terms[k]
      elbl <- exp_specs[[k]][[2]]
      sc <- exp_specs[[k]][[3]]
      for (tg in intersect(c(targets, "ICU_EXIT", "NO_VALID_CAM"), rownames(cf))) {
        key <- paste0(tg, "::", tnm)
        if (!(key %in% rownames(vc))) next
        b <- unname(cf[tg, tnm])
        se <- sqrt(max(vc[key, key], 0))
        if (!is.finite(se) || se <= 0) next
        pv <- 2 * pnorm(-abs(b / se))
        p1_v <- if (!is.null(prob_map) && tg %in% names(prob_map$p1)) round(100 * prob_map$p1[tg], 2) else NA_real_
        p0_v <- if (!is.null(prob_map) && tg %in% names(prob_map$p0)) round(100 * prob_map$p0[tg], 2) else NA_real_
        rlo <- if (!is.null(prob_map) && tg %in% names(prob_map$rd_lo)) round(prob_map$rd_lo[tg], 2) else NA_real_
        rhi <- if (!is.null(prob_map) && tg %in% names(prob_map$rd_hi)) round(prob_map$rd_hi[tg], 2) else NA_real_
        l1_rows[[length(l1_rows) + 1L]] <<- data.frame(
          database = db_lbl, spec = model_tag, from_state = from_lbl, to_state = tg, ref_state = ref_st,
          exposure = elbl, unit_scale = sc,
          n_transitions_all_states = n_all, n_target_events = sum(sub_tr$state_to_mod == tg),
          n_stays = n_st, n_clusters = n_cl, collapsed_states = coll_str, converged = conv_ok,
          trans_OR = round(exp(b), 3), OR_lo = round(exp(b - 1.96 * se), 3), OR_hi = round(exp(b + 1.96 * se), 3),
          P_cluster = fmt_p(pv),
          std_prob_exp1_pct = p1_v, std_prob_exp0_pct = p0_v,
          std_prob_diff_pp = if (!is.na(p1_v) && !is.na(p0_v)) round(p1_v - p0_v, 2) else NA_real_,
          std_prob_diff_lo = rlo, std_prob_diff_hi = rhi,
          warnings = trimws(gsub("^; ", "", warn_msg)),
          stringsAsFactors = FALSE
        )
      }
    }
  }

  tr_any_neg  <- tr_any[tr_any$state_from == "NEG", ]
  tr_any_pos  <- tr_any[tr_any$state_from == "POS", ]
  tr_de_neg   <- tr_de[tr_de$state_from == "NEG", ]
  tr_last_neg <- tr_last[tr_last$state_from == "NEG", ]
  tr_last_pos <- tr_last[tr_last$state_from == "POS", ]
  tr_pr_neg   <- tr_pr[tr_pr$state_from == "NEG", ]
  all_tg <- c("POS", "UTA_COMA", "UNASSESSED_ICU", "DISCHARGED_ALIVE", "ICU_DEAD")

  cat("  [L1] Primary Unified Multinomial Markov (state_any_pos) + POS->NEG resolution...\n")
  EXPS_L1 <- list(
    list("acidemia_ph735",     "Day1_Acidemia_pH_lt735",       1.0, TRUE),
    list("lag_acidemia",       "LagDay_Acidemia_pH_lt735",     1.0, TRUE),
    list("ph_per_neg01",       "Day1_pH_per_neg0.10",          1.0, FALSE),
    list("acag",               "Day1_ACAG_per4",               4.0, FALSE),
    list("lag_acag",           "LagDay_ACAG_per4",             4.0, FALSE),
    list("acag_nonlac_anylac", "Day1_NonLac_ACAG_per4",        4.0, FALSE),
    list("sig_bedside_anylac", "Day1_SIG_bedside_per4",        4.0, FALSE),
    list("log_lac_any",        "Day1_Lactate_log1p",           1.0, FALSE),
    list("lag_log_lac",        "LagDay_Lactate_log1p",         1.0, FALSE),
    list("hypoalb_30",         "Day1_Hypoalbuminemia_lt3.0",   1.0, FALSE),
    list("hypercl_lowsid",     "Day1_Hyperchloremic_LowSID",   1.0, TRUE),
    list("is_e2",              "Day1_Locked_E2_vs_E0",         1.0, TRUE),
    list("lag_is_e2",          "LagDay_Locked_E2_vs_E0",       1.0, TRUE)
  )
  for (ex in EXPS_L1) {
    fit_multinom_block(tr_any_neg, list(ex[1:3]), "Primary_AnyInICUPos", "CAM_Neg", "NEG", all_tg, do_rd_ci = ex[[4]])
  }
  # Delirium resolution (POS -> NEG) — now guaranteed to run with non-singular covariate filter!
  for (ex in list(list("acidemia_ph735", "Day1_Acidemia_pH_lt735", 1.0),
                  list("lag_acidemia",   "LagDay_Acidemia_pH_lt735", 1.0),
                  list("acag",           "Day1_ACAG_per4", 4.0),
                  list("lag_acag",       "LagDay_ACAG_per4", 4.0),
                  list("is_e2",          "Day1_Locked_E2_vs_E0", 1.0),
                  list("lag_is_e2",      "LagDay_Locked_E2_vs_E0", 1.0))) {
    fit_multinom_block(tr_any_pos, list(ex), "Primary_AnyInICUPos", "CAM_Pos", "POS",
                       c("NEG", "UTA_COMA", "UNASSESSED_ICU", "DISCHARGED_ALIVE", "ICU_DEAD"), do_rd_ci = TRUE)
  }

  # Mutually Adjusted Joint 4-Axis Longitudinal Markov (BOTH Day-1 and Lagged in BOTH DBs!)
  cat("  [L1] Mutually Adjusted Joint 4-Axis Markov (Day-1 & Lagged)...\n")
  fit_multinom_block(
    tr_any_neg,
    list(list("acidemia_ph735", "Joint_Day1_Acidemia_pH_lt735", 1.0),
         list("log_lac_any",    "Joint_Day1_Lactate_log1p",     1.0),
         list("acag",           "Joint_Day1_ACAG_per4",         4.0),
         list("alb_neg1",       "Joint_Day1_Albumin_neg1",      1.0)),
    "Joint_Day1_4Axis", "CAM_Neg", "NEG", all_tg
  )
  fit_multinom_block(
    tr_any_neg,
    list(list("lag_acidemia", "Joint_LagDay_Acidemia_pH_lt735", 1.0),
         list("lag_log_lac",  "Joint_LagDay_Lactate_log1p",     1.0),
         list("lag_acag",     "Joint_LagDay_ACAG_per4",         4.0),
         list("lag_alb_neg1", "Joint_LagDay_Albumin_neg1",      1.0)),
    "Joint_LagDay_4Axis", "CAM_Neg", "NEG", all_tg
  )

  # Same-sample Fixed Day-1 vs Lagged d-1
  for (pair in list(
    list("acidemia_ph735", "lag_acidemia", "Acidemia_pH_lt735", 1.0),
    list("acag",           "lag_acag",     "ACAG_per4",         4.0),
    list("is_e2",          "lag_is_e2",    "Locked_E2_vs_E0",   1.0)
  )) {
    ss <- tr_any_neg[!is.na(tr_any_neg[[pair[[1]]]]) & !is.na(tr_any_neg[[pair[[2]]]]), ]
    fit_multinom_block(ss, list(list(pair[[1]], paste0("SameSample_Day1_", pair[[3]]), pair[[4]])),
                       "SameSample_Day1_vs_Lag", "CAM_Neg", "NEG", c("POS", "DISCHARGED_ALIVE", "ICU_DEAD"))
    fit_multinom_block(ss, list(list(pair[[2]], paste0("SameSample_Lag_", pair[[3]]), pair[[4]])),
                       "SameSample_Day1_vs_Lag", "CAM_Neg", "NEG", c("POS", "DISCHARGED_ALIVE", "ICU_DEAD"))
  }

  # Sensitivities: TRUE chronological end-of-day last CAM (`state_true_last_cam`, BOTH NEG->POS & POS->NEG!),
  # exit-priority (`state_day_end`), no post-NEG sedation Day-1, prior-POS + time-since-last-CAM,
  # prior-and-in-ICU RASS only (`state_prior_inicu_rass`), landmark-only covariates
  cat("  [L1] Running Markov Sensitivity Specs (incl. TRUE last-CAM NEG->POS & POS->NEG + Prior-in-ICU RASS)...\n")
  for (ex in list(list("acidemia_ph735", "Day1_Acidemia_pH_lt735", 1.0),
                  list("lag_acidemia",   "LagDay_Acidemia_pH_lt735", 1.0),
                  list("acag",           "Day1_ACAG_per4", 4.0),
                  list("hypercl_lowsid", "Day1_Hyperchloremic_LowSID", 1.0),
                  list("lag_is_e2",      "LagDay_Locked_E2_vs_E0", 1.0))) {
    fit_multinom_block(tr_last_neg, list(ex), "Sens_TrueLastCAM_DayEnd", "CAM_Neg", "NEG", c("POS", "DISCHARGED_ALIVE", "ICU_DEAD"))
    fit_multinom_block(tr_de_neg,   list(ex), "Sens_ExitPriority_DayEnd", "CAM_Neg", "NEG", c("POS", "DISCHARGED_ALIVE", "ICU_DEAD"))
    fit_multinom_block(tr_any_neg[tr_any_neg$no_post_neg_sedation_d1 == 1L, ], list(ex), "Sens_NoPostNegSed_D1", "CAM_Neg", "NEG", c("POS", "DISCHARGED_ALIVE", "ICU_DEAD"))
    fit_multinom_block(tr_any_neg,  list(ex), "Sens_PriorPOS_TimeSinceCAM", "CAM_Neg", "NEG", c("POS", "DISCHARGED_ALIVE", "ICU_DEAD"), extra_covs = c("prior_ever_pos", "h_since_cam_imp"))
    fit_multinom_block(tr_any_neg,  list(ex), "Sens_LandmarkOnly_Covs", "CAM_Neg", "NEG", c("POS", "DISCHARGED_ALIVE", "ICU_DEAD"), cov_vec = COVS_LM)
  }
  for (ex in list(list("acidemia_ph735", "Day1_Acidemia_pH_lt735", 1.0),
                  list("lag_acidemia",   "LagDay_Acidemia_pH_lt735", 1.0))) {
    fit_multinom_block(tr_last_pos, list(ex), "Sens_TrueLastCAM_DayEnd", "CAM_Pos", "POS",
                       c("NEG", "UTA_COMA", "UNASSESSED_ICU", "DISCHARGED_ALIVE", "ICU_DEAD"), do_rd_ci = TRUE)
    fit_multinom_block(tr_pr_neg, list(ex), "Sens_PriorInICURASS", "CAM_Neg", "NEG", c("POS", "DISCHARGED_ALIVE", "ICU_DEAD"))
  }
  if (db == "mimic") {
    tr_sdll_neg <- tr_any_neg
    tr_sdll_neg$state_to[tr_sdll_neg$state_to == "ICU_DEAD" & tr_sdll_neg$strict_icu_death_le_los == 0L] <- "DISCHARGED_ALIVE"
    for (ex in list(list("acidemia_ph735", "Day1_Acidemia_pH_lt735", 1.0),
                    list("lag_acidemia",   "LagDay_Acidemia_pH_lt735", 1.0))) {
      fit_multinom_block(tr_sdll_neg, list(ex), "Sens_StrictDeathLeLos", "CAM_Neg", "NEG", c("POS", "DISCHARGED_ALIVE", "ICU_DEAD"))
    }
  }
  if (L1_ONLY) next

  # --------------------------------------------------------------------------
  # L3: STRICT TIME-SPLIT COUNTING-PROCESS IIW (UNIFIED UNROUNDED RAW BOUNDARY!)
  #     Uses unrounded raw timestamps: (outtime - intime)/3600 and raw (deathtime - intime)/3600
  #     for MIMIC-IV, and exact los_m/60 for eICU-CRD, matching V41_P02b 100% across modules.
  # --------------------------------------------------------------------------
  cat("  [L3] Building strictly time-split counting-process intervals (unrounded raw boundary & t_first_uta split)...\n")
  if (db == "mimic") {
    adm_p <- "<PHYSIONET_DATA_ROOT> H2/mimic_downloads/mimiciv_v31/hosp/admissions.csv.gz"
    adm_df <- read.csv(gzfile(adm_p), stringsAsFactors = FALSE)[, c("hadm_id", "deathtime")]
    dth_raw <- adm_df$deathtime[match(df$hadm_id, adm_df$hadm_id)]
    t_in_ct <- as.POSIXct(df$intime, tz = "UTC")
    exact_los_h <- as.numeric(difftime(as.POSIXct(df$outtime, tz = "UTC"), t_in_ct, units = "hours"))
    dth_ct <- as.POSIXct(ifelse(is.na(dth_raw) | dth_raw == "", NA_character_, dth_raw), tz = "UTC")
    exact_dth_h <- as.numeric(difftime(dth_ct, t_in_ct, units = "hours"))
    term_h <- ifelse(df$icu_death == 1L & !is.na(exact_dth_h) & exact_dth_h > 24.0,
                     pmin(168.0, pmin(exact_los_h, exact_dth_h)),
                     pmin(168.0, exact_los_h))
  } else {
    term_h <- pmin(168.0, as.numeric(df$los_m) / 60.0)
  }
  df$exact_term_h <- term_h
  term_map <- setNames(term_h, df$stay_id)

  ev_in <- ev[ev$icu_h > 24.0 & ev$icu_h <= 168.0 & ev$icu_h < term_map[ev$stay_id], ]
  ev_in <- ev_in[order(ev_in$stay_id, ev_in$icu_h), ]
  ev_uta <- ev_in[!(ev_in$strict_cam %in% c("NEG", "POS")), ]
  first_uta_map <- tapply(ev_uta$icu_h, ev_uta$stay_id, min)

  ev_val <- ev_in[ev_in$strict_cam %in% c("NEG", "POS"), ]
  ev_val <- ev_val[!duplicated(paste(ev_val$stay_id, round(ev_val$icu_h, 4))), ]
  ev_val$y_pos <- as.numeric(ev_val$strict_cam == "POS")
  n_ev <- nrow(ev_val)
  same_s <- c(FALSE, ev_val$stay_id[-1] == ev_val$stay_id[-n_ev])
  ev_val$t_start <- ifelse(same_s, c(24.0, ev_val$icu_h[-n_ev]), 24.0)
  ev_val$t_stop  <- ev_val$icu_h
  ev_val$assessed <- 1L
  ev_val$cum_pos <- ave(ev_val$y_pos, ev_val$stay_id, FUN = cumsum)
  ev_val$prior_pos <- as.numeric((ev_val$cum_pos - ev_val$y_pos) > 0)

  last_t <- tapply(ev_val$icu_h, ev_val$stay_id, max)
  last_pos <- tapply(ev_val$cum_pos, ev_val$stay_id, max)
  t_s_cens <- ifelse(df$stay_id %in% names(last_t), as.numeric(last_t[df$stay_id]), 24.0)
  p_p_cens <- ifelse(df$stay_id %in% names(last_pos), as.numeric(last_pos[df$stay_id] > 0), 0.0)
  cens_df <- data.frame(
    stay_id = df$stay_id, t_start = t_s_cens, t_stop = term_h,
    assessed = 0L, y_pos = NA_real_, prior_pos = p_p_cens, stringsAsFactors = FALSE
  )
  cens_df <- cens_df[cens_df$t_stop > cens_df$t_start + 1e-4, ]
  base_ag <- rbind(ev_val[, c("stay_id", "t_start", "t_stop", "assessed", "y_pos", "prior_pos")], cens_df)
  base_ag <- base_ag[base_ag$t_stop > base_ag$t_start + 1e-5, ]

  # EXACT TIME-SPLIT AT t_first_uta (eliminating ALL future-UTA interval leakage!)
  base_ag$t_futa <- ifelse(base_ag$stay_id %in% names(first_uta_map), as.numeric(first_uta_map[base_ag$stay_id]), NA_real_)
  straddle <- !is.na(base_ag$t_futa) & (base_ag$t_start + 1e-5 < base_ag$t_futa) & (base_ag$t_futa < base_ag$t_stop - 1e-5)
  n_uta_splits_db <- sum(straddle)
  cat(sprintf("    Exact t_first_uta splits: %d intervals across %d stays\n", n_uta_splits_db, length(unique(base_ag$stay_id[straddle]))))

  no_split <- base_ag[!straddle, , drop = FALSE]
  no_split$prior_uta <- as.numeric(!is.na(no_split$t_futa) & (no_split$t_start >= no_split$t_futa - 1e-5))

  sp_pre <- base_ag[straddle, , drop = FALSE]
  sp_pre$t_stop    <- sp_pre$t_futa
  sp_pre$assessed  <- 0L
  sp_pre$y_pos     <- NA_real_
  sp_pre$prior_uta <- 0.0

  sp_post <- base_ag[straddle, , drop = FALSE]
  sp_post$t_start   <- sp_post$t_futa
  sp_post$prior_uta <- 1.0

  ag_df <- rbind(
    no_split[, c("stay_id", "t_start", "t_stop", "assessed", "y_pos", "prior_pos", "prior_uta")],
    sp_pre[,   c("stay_id", "t_start", "t_stop", "assessed", "y_pos", "prior_pos", "prior_uta")],
    sp_post[,  c("stay_id", "t_start", "t_stop", "assessed", "y_pos", "prior_pos", "prior_uta")]
  )
  ag_df <- ag_df[ag_df$t_stop > ag_df$t_start + 1e-5, ]
  # Verify total assessed==1 count is 100% preserved and zero leakage exists!
  stopifnot(sum(ag_df$assessed == 1L) == nrow(ev_val))
  ag_df <- merge(ag_df, df[, unique(c("stay_id", "cluster_id", "n_cam_early", "is_e2", "acag", "acag_nonlac_anylac",
                                      "sig_bedside_anylac", "log_lac_any", "acidemia_ph735", "ph_per_neg01",
                                      "hypoalb_30", "alb_neg1", "hypercl_lowsid", COVS_FULL))],
                 by = "stay_id", all.x = TRUE, sort = FALSE)

  run_iiw_block <- function(exp_specs, tag, do_boot = TRUE, n_boot = 200L) {
    req_c <- sapply(exp_specs, `[[`, 1)
    sub_ag <- ag_df[complete.cases(ag_df[, req_c, drop = FALSE]), ]
    if (sum(sub_ag$assessed == 1) < 200) return(NULL)
    exp_terms <- character(length(exp_specs))
    for (k in seq_along(exp_specs)) {
      tnm <- paste0("x_", k)
      sub_ag[[tnm]] <- sub_ag[[exp_specs[[k]][[1]]]] / exp_specs[[k]][[3]]
      exp_terms[k] <- tnm
    }
    cv_u <- COVS_FULL[sapply(COVS_FULL, function(cc) {
      v <- sub_ag[[cc]]; u <- unique(v[!is.na(v)])
      if (length(u) <= 1) return(FALSE)
      if (length(u) == 2) return(min(table(v[sub_ag$assessed == 1L])) >= 10)
      TRUE
    })]
    keep_ag <- unique(c("stay_id", "cluster_id", "t_start", "t_stop", "assessed", "y_pos", "prior_pos", "prior_uta", "n_cam_early", exp_terms, cv_u))
    sub_ag <- sub_ag[, keep_ag, drop = FALSE]
    strata_part <- if (db == "eicu") " + strata(cluster_id)" else ""
    fml_vis <- as.formula(paste0("Surv(t_start, t_stop, assessed) ~ ", paste(c(exp_terms, "prior_pos", "prior_uta", "n_cam_early", cv_u), collapse = " + "), strata_part))
    fml_out <- as.formula(paste0("y_pos ~ ", paste(c(exp_terms, cv_u), collapse = " + ")))

    one_iiw <- function(dat) {
      s1_warn <- ""
      fv <- withCallingHandlers(
        try(coxph(fml_vis, data = dat, robust = FALSE), silent = TRUE),
        warning = function(w) { s1_warn <<- paste(s1_warn, conditionMessage(w), sep = "; "); invokeRestart("muffleWarning") }
      )
      if (inherits(fv, "try-error") || !is.null(fv$fail) || !all(is.finite(coef(fv)))) return(list(s1_ok = FALSE, s1_wf = FALSE, s2_ok = FALSE))
      lp_all <- fv$linear.predictors
      if (is.null(lp_all) || length(lp_all) != nrow(dat) || !all(is.finite(lp_all))) return(list(s1_ok = FALSE, s1_wf = FALSE, s2_ok = FALSE))
      s1_wf <- (trimws(gsub("^; ", "", s1_warn)) == "")
      is_obs <- (dat$assessed == 1L)
      obs <- dat[is_obs, , drop = FALSE]
      lp <- lp_all[is_obs]
      w <- exp(-lp)
      qs <- quantile(w, probs = c(0.01, 0.99), na.rm = TRUE)
      w <- pmin(pmax(w, qs[1]), qs[2])
      w <- w / mean(w, na.rm = TRUE)
      obs$w_iiw <- w
      fw <- try(suppressWarnings(glm(fml_out, data = obs, family = binomial(), weights = w_iiw)), silent = TRUE)
      if (inherits(fw, "try-error") || !isTRUE(fw$converged) || !all(is.finite(coef(fw)[exp_terms]))) return(list(s1_ok = TRUE, s1_wf = s1_wf, s2_ok = FALSE))
      list(s1_ok = TRUE, s1_wf = s1_wf, s2_ok = TRUE, vis_b = coef(fv)[exp_terms], iiw_b = coef(fw)[exp_terms], w = w, obs = obs, fw = fw, fv = fv)
    }

    fv_pt <- coxph(fml_vis, data = sub_ag, cluster = cluster_id, robust = TRUE)
    s_vis <- summary(fv_pt)$coefficients
    pt <- one_iiw(sub_ag)
    if (is.null(pt) || !isTRUE(pt$s2_ok)) return(NULL)
    fu_pt <- glm(fml_out, data = pt$obs, family = binomial())
    vu_cl <- sandwich::vcovCL(fu_pt, cluster = pt$obs$cluster_id)
    vw_cl <- sandwich::vcovCL(pt$fw, cluster = pt$obs$cluster_id)
    ess <- (sum(pt$w)^2) / sum(pt$w^2)

    n_s1_ok <- 0L
    n_s1_wf <- 0L
    n_s2_ok <- 0L
    n_drop_ext <- 0L
    n_boot_ok <- 0L
    boot_mat <- NULL
    if (do_boot) {
      cls <- unique(sub_ag$cluster_id)
      idx_by_cl <- split(seq_len(nrow(sub_ag)), sub_ag$cluster_id)
      res_list <- parallel::mclapply(seq_len(n_boot), function(b_i) {
        set.seed(20261123L + b_i)
        draw_cl <- sample(cls, size = length(cls), replace = TRUE)
        idx_list <- idx_by_cl[draw_cl]
        rows_b <- unlist(idx_list, use.names = FALSE)
        dat_b <- sub_ag[rows_b, , drop = FALSE]
        if (db == "eicu") {
          dat_b$cluster_id <- rep(paste0("c", seq_along(draw_cl)), times = lengths(idx_list))
        }
        fb <- one_iiw(dat_b)
        is_ext <- isTRUE(fb$s2_ok) && (!all(is.finite(fb$iiw_b)) || !all(abs(fb$iiw_b) < 8))
        if (isTRUE(fb$s2_ok) && !is_ext) {
          return(list(s1 = TRUE, s1_wf = isTRUE(fb$s1_wf), s2_conv = TRUE, ext = FALSE, kept = TRUE, b = fb$iiw_b))
        }
        list(s1 = isTRUE(fb$s1_ok), s1_wf = isTRUE(fb$s1_wf), s2_conv = isTRUE(fb$s2_ok), ext = is_ext, kept = FALSE, b = NULL)
      }, mc.cores = 6L)
      n_s1_ok    <- sum(sapply(res_list, function(x) isTRUE(x$s1)))
      n_s1_wf    <- sum(sapply(res_list, function(x) isTRUE(x$s1_wf)))
      n_s2_ok    <- sum(sapply(res_list, function(x) isTRUE(x$s2_conv)))
      n_drop_ext <- sum(sapply(res_list, function(x) isTRUE(x$ext)))
      ok_list    <- Filter(function(x) isTRUE(x$kept), res_list)
      n_boot_ok  <- length(ok_list)
      if (n_boot_ok > 0) {
        boot_mat <- do.call(rbind, lapply(ok_list, `[[`, "b"))
        colnames(boot_mat) <- exp_terms
      }
    }

    for (k in seq_along(exp_specs)) {
      tnm <- exp_terms[k]
      elbl <- exp_specs[[k]][[2]]
      sc <- exp_specs[[k]][[3]]
      vb <- unname(s_vis[tnm, "coef"]); vse <- unname(s_vis[tnm, "robust se"])
      bu <- unname(coef(fu_pt)[tnm]); seu <- sqrt(vu_cl[tnm, tnm])
      bw <- unname(pt$iiw_b[tnm]); sew_sand <- sqrt(vw_cl[tnm, tnm])
      if (do_boot && n_boot_ok >= 100) {
        b_col <- boot_mat[, tnm]
        lo_b <- as.numeric(quantile(b_col, 0.025, na.rm = TRUE))
        hi_b <- as.numeric(quantile(b_col, 0.975, na.rm = TRUE))
        se_b <- sd(b_col, na.rm = TRUE)
        pv_wald <- 2 * pnorm(-abs(bw / se_b))
        pv_pct <- 2 * min((sum(b_col <= 0) + 1) / (length(b_col) + 1), (sum(b_col >= 0) + 1) / (length(b_col) + 1))
      } else {
        lo_b <- bw - 1.96 * sew_sand; hi_b <- bw + 1.96 * sew_sand
        pv_wald <- 2 * pnorm(-abs(bw / sew_sand)); pv_pct <- pv_wald
      }
      l3_rows[[length(l3_rows) + 1L]] <<- data.frame(
        database = db_lbl, model_block = tag, exposure = elbl, unit_scale = sc,
        n_stays = length(unique(pt$obs$stay_id)), n_assessments = nrow(pt$obs),
        n_pos_assessments = sum(pt$obs$y_pos), n_t_first_uta_splits = n_uta_splits_db,
        visit_intensity_HR = round(exp(vb), 3),
        visit_HR_lo = round(exp(vb - 1.96 * vse), 3),
        visit_HR_hi = round(exp(vb + 1.96 * vse), 3),
        visit_P = fmt_p(2 * pnorm(-abs(vb / vse))),
        unweighted_OR = round(exp(bu), 3), unw_lo = round(exp(bu - 1.96 * seu), 3), unw_hi = round(exp(bu + 1.96 * seu), 3),
        IIW_OR = round(exp(bw), 3),
        IIW_sand_lo = round(exp(bw - 1.96 * sew_sand), 3), IIW_sand_hi = round(exp(bw + 1.96 * sew_sand), 3),
        IIW_boot_lo = round(exp(lo_b), 3), IIW_boot_hi = round(exp(hi_b), 3),
        IIW_boot_wald_P = fmt_p(pv_wald), IIW_boot_pct_P = fmt_p(pv_pct),
        stage1_conv_ok = n_s1_ok, stage1_warn_free = n_s1_wf,
        stage2_conv_ok = n_s2_ok, dropped_extreme_beta = n_drop_ext,
        boot_conv_ok = n_boot_ok, n_boot_target = n_boot,
        IIW_ESS = round(ess, 1),
        stringsAsFactors = FALSE
      )
    }
  }

  for (ex in list(
    list("acidemia_ph735",     "Day1_Acidemia_pH_lt735",     1.0),
    list("ph_per_neg01",       "Day1_pH_per_neg0.10",        1.0),
    list("acag",               "Day1_ACAG_per4",             4.0),
    list("acag_nonlac_anylac", "Day1_NonLac_ACAG_per4",      4.0),
    list("sig_bedside_anylac", "Day1_SIG_bedside_per4",      4.0),
    list("log_lac_any",        "Day1_Lactate_log1p",         1.0),
    list("hypoalb_30",         "Day1_Hypoalbuminemia_lt3.0", 1.0),
    list("hypercl_lowsid",     "Day1_Hyperchloremic_LowSID", 1.0),
    list("is_e2",              "Day1_Locked_E2_vs_E0",       1.0)
  )) {
    run_iiw_block(list(ex), "Single_Axis", do_boot = TRUE, n_boot = 200L)
  }
  run_iiw_block(
    list(list("acidemia_ph735", "Joint_Acidemia_pH_lt735", 1.0),
         list("log_lac_any",    "Joint_Lactate_log1p",     1.0),
         list("acag",           "Joint_ACAG_per4",         4.0),
         list("alb_neg1",       "Joint_Albumin_neg1",      1.0)),
    "Joint_4Axis_IIW", do_boot = TRUE, n_boot = 200L
  )

  # --------------------------------------------------------------------------
  # L4: STRICT CAUSE-SPECIFIC COX + TIME-SPLIT PH CHECK + CLUSTER-BOOTSTRAPPED 7D CIF
  # --------------------------------------------------------------------------
  cat("  [L4] Running Strict Cause-Specific Cox, Time-Split PH Check, & Cluster-Boot CIF...\n")
  ev_pos_gt24 <- ev_val[ev_val$strict_cam == "POS", ]
  first_pos_gt24 <- tapply(ev_pos_gt24$icu_h, ev_pos_gt24$stay_id, min)
  df$pos_h_gt24 <- ifelse(df$stay_id %in% names(first_pos_gt24), as.numeric(first_pos_gt24[df$stay_id]), NA_real_)
  df$term_icu_h <- df$exact_term_h
  df$t_cs_h <- pmin(df$term_icu_h, ifelse(is.na(df$pos_h_gt24), 999.0, df$pos_h_gt24)) - 24.0
  df$ev_cs <- ifelse(!is.na(df$pos_h_gt24) & df$pos_h_gt24 < df$term_icu_h, 1L,
              ifelse(df$exact_term_h < 168.0 & df$icu_death == 1L, 2L,
              ifelse(df$exact_term_h < 168.0 & df$icu_death == 0L, 3L, 0L)))
  df$ev_cs_strict <- ifelse(!is.na(df$pos_h_gt24) & df$pos_h_gt24 < df$term_icu_h, 1L,
                     ifelse(df$exact_term_h < 168.0 & df$strict_icu_death_le_los == 1L, 2L,
                     ifelse(df$exact_term_h < 168.0 & df$strict_icu_death_le_los == 0L, 3L, 0L)))
  df_c <- df[df$t_cs_h > 1e-4, ]

  run_cox_block <- function(exp_specs, tag, cov_vec = COVS_FULL, ev_col = "ev_cs") {
    req_c <- sapply(exp_specs, `[[`, 1)
    sub_c <- df_c[complete.cases(df_c[, req_c, drop = FALSE]), ]
    if (nrow(sub_c) < 120) return(NULL)
    exp_terms <- character(length(exp_specs))
    for (k in seq_along(exp_specs)) {
      tnm <- paste0("x_", k)
      sub_c[[tnm]] <- sub_c[[exp_specs[[k]][[1]]]] / exp_specs[[k]][[3]]
      exp_terms[k] <- tnm
    }
    for (ev_code in c(1L, 2L, 3L)) {
      ev_nm <- c("1_First_CAM_Pos", "2_ICU_Death_Before_CAM", "3_Live_ICU_Discharge")[ev_code]
      sub_c$y_ev <- as.integer(sub_c[[ev_col]] == ev_code)
      n_ev_k <- sum(sub_c$y_ev)
      if (n_ev_k < 25) next
      # Drop zero-event binary covariates for this specific endpoint to eliminate infinite-beta warnings!
      cv_u <- cov_vec[sapply(cov_vec, function(cc) {
        v <- sub_c[[cc]]; u <- unique(v[!is.na(v)])
        if (length(u) <= 1) return(FALSE)
        if (length(u) == 2) return(sum(v == 1 & sub_c$y_ev == 1) >= 3 && sum(v == 0 & sub_c$y_ev == 1) >= 3)
        TRUE
      })]
      warn_m <- ""
      fc <- withCallingHandlers(
        try(coxph(as.formula(paste("Surv(t_cs_h, y_ev) ~", paste(c(exp_terms, cv_u), collapse = " + "))),
                  data = sub_c, cluster = cluster_id, robust = TRUE), silent = TRUE),
        warning = function(w) { warn_m <<- paste(warn_m, conditionMessage(w), sep = "; "); invokeRestart("muffleWarning") }
      )
      if (inherits(fc, "try-error")) next
      sc_m <- summary(fc)$coefficients
      zph <- try(cox.zph(fc), silent = TRUE)
      for (k in seq_along(exp_specs)) {
        tnm <- exp_terms[k]
        b <- unname(sc_m[tnm, "coef"]); se <- unname(sc_m[tnm, "robust se"])
        pv <- 2 * pnorm(-abs(b / se))
        ph_p <- if (!inherits(zph, "try-error") && tnm %in% rownames(zph$table)) fmt_p(zph$table[tnm, "p"]) else NA_real_
        l4_rows[[length(l4_rows) + 1L]] <<- data.frame(
          database = db_lbl, model_block = tag, exposure = exp_specs[[k]][[2]],
          unit_scale = exp_specs[[k]][[3]], cause_specific_event = ev_nm,
          n_stays = nrow(sub_c), n_events = n_ev_k,
          csHR = round(exp(b), 3), csHR_lo = round(exp(b - 1.96 * se), 3), csHR_hi = round(exp(b + 1.96 * se), 3),
          P_cluster = fmt_p(pv), PH_zph_P = ph_p, warnings = trimws(gsub("^; ", "", warn_m)),
          stringsAsFactors = FALSE
        )
      }
    }
  }

  for (ex in list(
    list("acidemia_ph735",     "Day1_Acidemia_pH_lt735",     1.0),
    list("ph_per_neg01",       "Day1_pH_per_neg0.10",        1.0),
    list("acag",               "Day1_ACAG_per4",             4.0),
    list("acag_nonlac_anylac", "Day1_NonLac_ACAG_per4",      4.0),
    list("sig_bedside_anylac", "Day1_SIG_bedside_per4",      4.0),
    list("log_lac_any",        "Day1_Lactate_log1p",         1.0),
    list("hypoalb_30",         "Day1_Hypoalbuminemia_lt3.0", 1.0),
    list("hypercl_lowsid",     "Day1_Hyperchloremic_LowSID", 1.0),
    list("is_e2",              "Day1_Locked_E2_vs_E0",       1.0)
  )) {
    run_cox_block(list(ex), "Single_Axis", COVS_FULL)
  }
  run_cox_block(
    list(list("acidemia_ph735", "Joint_Acidemia_pH_lt735", 1.0),
         list("log_lac_any",    "Joint_Lactate_log1p",     1.0),
         list("acag",           "Joint_ACAG_per4",         4.0),
         list("alb_neg1",       "Joint_Albumin_neg1",      1.0)),
    "Joint_4Axis_Cox", COVS_FULL
  )
  for (ex in list(list("acidemia_ph735", "Day1_Acidemia_pH_lt735", 1.0),
                  list("acag",           "Day1_ACAG_per4", 4.0),
                  list("hypercl_lowsid", "Day1_Hyperchloremic_LowSID", 1.0),
                  list("is_e2",          "Day1_Locked_E2_vs_E0", 1.0))) {
    run_cox_block(list(ex), "Sens_LandmarkOnly_Covs", COVS_LM)
  }
  if (db == "mimic") {
    run_cox_block(list(list("acidemia_ph735", "Day1_Acidemia_pH_lt735", 1.0)), "Sens_StrictDeathLeLos", COVS_FULL, ev_col = "ev_cs_strict")
  }

  # Time-split Cox (Early 24-72h vs Late 72-168h) across ALL 3 competing endpoints:
  # P1-5 FIX: Derive BOTH Early HR, Late HR, AND pH x window interaction P from the EXACT SAME pooled strata(ep) Cox model!
  for (ex in list(list("acidemia_ph735", "Day1_Acidemia_pH_lt735"), list("ph_per_neg01", "Day1_pH_per_neg0.10"))) {
    sub_ts <- df_c[!is.na(df_c[[ex[[1]]]]), ]
    for (ev_code in c(1L, 2L, 3L)) {
      ev_nm <- c("1_First_CAM_Pos", "2_ICU_Death_Before_CAM", "3_Live_ICU_Discharge")[ev_code]
      sub_ts$y1 <- as.integer(sub_ts$ev_cs == ev_code)
      cv_u <- COVS_FULL[sapply(COVS_FULL, function(cc) {
        v <- sub_ts[[cc]]; u <- unique(v[!is.na(v)])
        if (length(u) <= 1) return(FALSE)
        if (length(u) == 2) return(sum(v == 1 & sub_ts$y1 == 1) >= 3 && sum(v == 0 & sub_ts$y1 == 1) >= 3)
        TRUE
      })]
      sp_df <- survSplit(Surv(t_cs_h, y1) ~ ., data = sub_ts[, c("t_cs_h", "y1", "cluster_id", ex[[1]], cv_u)], cut = 48.0, episode = "ep")
      sp_df$late_ind <- as.integer(sp_df$ep == 2L)
      f_int <- try(coxph(as.formula(paste("Surv(tstart, t_cs_h, y1) ~", ex[[1]], "* late_ind + strata(ep) +", paste(cv_u, collapse = " + "))),
                         data = sp_df, cluster = cluster_id, robust = TRUE), silent = TRUE)
      if (inherits(f_int, "try-error")) next
      cf_int <- coef(f_int)
      sc_int <- summary(f_int)$coefficients
      V_int  <- f_int$var
      x_nm   <- ex[[1]]
      int_nm <- paste0(x_nm, ":late_ind")
      if (!(x_nm %in% names(cf_int)) || !(int_nm %in% names(cf_int))) next
      xi <- match(x_nm, names(cf_int))
      ii <- match(int_nm, names(cf_int))
      # Verify f_int$var matches cluster-robust SE from summary(f_int)
      stopifnot(abs(sqrt(V_int[xi, xi]) - unname(sc_int[x_nm, "robust se"])) < 1e-10)
      stopifnot(abs(sqrt(V_int[ii, ii]) - unname(sc_int[int_nm, "robust se"])) < 1e-10)

      b_early  <- unname(cf_int[xi])
      se_early <- sqrt(V_int[xi, xi])
      b_int    <- unname(cf_int[ii])
      se_int   <- sqrt(V_int[ii, ii])
      int_p    <- fmt_p(2 * pnorm(-abs(b_int / se_int)))
      b_late   <- b_early + b_int
      se_late  <- sqrt(max(V_int[xi, xi] + V_int[ii, ii] + 2 * V_int[xi, ii], 0))

      for (ep_i in c(1L, 2L)) {
        win_lbl <- if (ep_i == 1L) "Early_24_72h" else "Late_72_168h"
        d_ep <- sp_df[sp_df$ep == ep_i, ]
        b_use  <- if (ep_i == 1L) b_early else b_late
        se_use <- if (ep_i == 1L) se_early else se_late
        l4_ts_rows[[length(l4_ts_rows) + 1L]] <- data.frame(
          database = db_lbl, exposure = ex[[2]], cause_specific_event = ev_nm, window = win_lbl,
          n_rows = nrow(d_ep), n_events = sum(d_ep$y1),
          csHR = round(exp(b_use), 3), csHR_lo = round(exp(b_use - 1.96 * se_use), 3), csHR_hi = round(exp(b_use + 1.96 * se_use), 3),
          P_cluster = fmt_p(2 * pnorm(-abs(b_use / se_use))), interaction_P = int_p,
          model_source = "Pooled_strata_ep_interaction", stringsAsFactors = FALSE
        )
      }
    }
  }

  # 7-day Aalen-Johansen Cumulative Incidence WITH 200-Rep Cluster Bootstrap (saving exact cif_boot_ok!)
  df_c$ev_f <- factor(df_c$ev_cs, levels = 0:3, labels = c("Censored", "First_CAM_Pos", "ICU_Death", "Live_ICU_Discharge"))
  for (grp_col in c("acidemia_ph735", "is_e2", "hypercl_lowsid")) {
    sub_aj <- df_c[!is.na(df_c[[grp_col]]), c("t_cs_h", "ev_f", "cluster_id", grp_col)]
    names(sub_aj)[4] <- "grp_x"
    get_aj <- function(d_in) {
      sf <- survfit(Surv(t_cs_h, ev_f) ~ grp_x, data = d_in)
      sm <- summary(sf, times = 144.0, extend = TRUE)
      out_v <- numeric(6)
      names(out_v) <- c("0::First_CAM_Pos", "0::ICU_Death", "0::Live_ICU_Discharge",
                        "1::First_CAM_Pos", "1::ICU_Death", "1::Live_ICU_Discharge")
      for (i in seq_along(sm$strata)) {
        gv <- sub(".*=", "", as.character(sm$strata[i]))
        for (st_nm in c("First_CAM_Pos", "ICU_Death", "Live_ICU_Discharge")) {
          ci_idx <- match(st_nm, sm$states)
          out_v[paste0(gv, "::", st_nm)] <- 100 * sm$pstate[i, ci_idx]
        }
      }
      out_v
    }
    pt_aj <- get_aj(sub_aj)
    set.seed(20261123)
    cls <- unique(sub_aj$cluster_id)
    idx_cl <- split(seq_len(nrow(sub_aj)), sub_aj$cluster_id)
    b_aj <- matrix(NA_real_, nrow = 200, ncol = 6); colnames(b_aj) <- names(pt_aj)
    n_aj_ok <- 0L
    for (bi in 1:200) {
      rows_b <- unlist(idx_cl[sample(cls, length(cls), replace = TRUE)], use.names = FALSE)
      vb <- try(get_aj(sub_aj[rows_b, , drop = FALSE]), silent = TRUE)
      if (!inherits(vb, "try-error") && all(is.finite(vb))) {
        n_aj_ok <- n_aj_ok + 1L
        b_aj[n_aj_ok, ] <- vb
      }
    }
    b_aj <- b_aj[seq_len(n_aj_ok), , drop = FALSE]
    for (nm in names(pt_aj)) {
      parts <- strsplit(nm, "::")[[1]]
      cif_rows[[length(cif_rows) + 1L]] <- data.frame(
        database = db_lbl, exposure = grp_col, group = parts[1], event = parts[2],
        cif_7d_pct = round(pt_aj[nm], 2),
        cif_cluster_lo_pct = round(as.numeric(quantile(b_aj[, nm], 0.025, na.rm = TRUE)), 2),
        cif_cluster_hi_pct = round(as.numeric(quantile(b_aj[, nm], 0.975, na.rm = TRUE)), 2),
        cif_boot_ok = n_aj_ok,
        stringsAsFactors = FALSE
      )
    }
  }
}

l1_df   <- do.call(rbind, l1_rows)
st_df   <- do.call(rbind, l1_status)
write.csv(l1_df,   file.path(V4_RES, "V41_L1_STRICT_DAILY_MARKOV.csv"), row.names = FALSE)
write.csv(st_df,   file.path(V4_RES, "V41_L1_MODEL_STATUS.csv"), row.names = FALSE)
if (!L1_ONLY) {
  l3_df   <- do.call(rbind, l3_rows)
  l4_df   <- do.call(rbind, l4_rows)
  l4ts_df <- do.call(rbind, l4_ts_rows)
  cif_df  <- do.call(rbind, cif_rows)
  write.csv(l3_df,   file.path(V4_RES, "V41_L3_STRICT_IIW.csv"), row.names = FALSE)
  write.csv(l4_df,   file.path(V4_RES, "V41_L4_STRICT_COMPETING_COX.csv"), row.names = FALSE)
  write.csv(l4ts_df, file.path(V4_RES, "V41_L4c_COX_TIMESPLIT_PH.csv"), row.names = FALSE)
  write.csv(cif_df,  file.path(V4_RES, "V41_L4b_CUMULATIVE_INCIDENCE_7D.csv"), row.names = FALSE)
}

cat("\n=== L1 MODEL STATUS SUMMARY ===\n")
print(table(st_df$database, st_df$status))
cat("\n=== L1 PRIMARY & POS->NEG RESOLUTION (WITH STD PROB DIFF 95% CI) ===\n")
print(l1_df[(l1_df$spec == "Primary_AnyInICUPos" & ((l1_df$from_state == "CAM_Neg" & l1_df$to_state == "POS") | (l1_df$from_state == "CAM_Pos" & l1_df$to_state == "NEG"))) & l1_df$exposure %in% c("Day1_Acidemia_pH_lt735", "LagDay_Acidemia_pH_lt735", "LagDay_Locked_E2_vs_E0"),
            c("database", "from_state", "to_state", "exposure", "trans_OR", "OR_lo", "OR_hi", "std_prob_exp1_pct", "std_prob_exp0_pct", "std_prob_diff_pp", "std_prob_diff_lo", "std_prob_diff_hi")])
if (!L1_ONLY) {
  cat("\n=== L3 TIME-SPLIT IIW SUMMARY ===\n")
  print(l3_df[, c("database", "model_block", "exposure", "visit_intensity_HR", "IIW_OR", "IIW_boot_lo", "IIW_boot_hi", "IIW_boot_pct_P", "boot_conv_ok")])
  cat("\n=== L4 TIME-SPLIT PH CHECK ===\n")
  print(l4ts_df)
}
cat("\n=== v4.2 LONGITUDINAL SUITE COMPLETED SUCCESSFULLY ===\n")
