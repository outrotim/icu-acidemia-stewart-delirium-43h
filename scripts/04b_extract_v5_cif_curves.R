#!/usr/bin/env Rscript
# Paper 1 v5.0 — Read-Only Aalen-Johansen Competing-Risk CIF Curve Extractor (`04b_extract_v5_cif_curves.R`)
# Uses IDENTICAL unrounded raw-timestamp competing-risk dataset as `03b_strict_markov_iiw_cox_v41.R`
# (`outtime`/`deathtime` from admissions.csv.gz in MIMIC-IV; `los_m/60` in eICU-CRD).
# Exports fine 4-h grid CIF curves + 200-rep cluster-bootstrapped 95% ribbons + risk table at 24..168 h.

suppressPackageStartupMessages({
  library(survival)
  library(parallel)
})

ROOT    <- file.path(Sys.getenv("PAPER1_ROOT", "."), ""
R3_PRIV <- file.path(ROOT, "revision_r3/clinical/private")
V4_PRIV <- file.path(ROOT, "revision_v4_mechanism/private")
V4_RES  <- file.path(ROOT, "revision_v4_mechanism/results")
N_CORES <- min(6L, max(1L, detectCores() - 1L))

t_grid <- seq(0, 144, by = 4) # post-landmark hours (0..144 -> ICU hours 24..168)
rt_grid <- seq(0, 144, by = 24) # risk-table hours (24, 48, 72, 96, 120, 144, 168)

curve_rows <- list()
rt_rows    <- list()

for (db in c("mimic", "eicu")) {
  db_lbl <- ifelse(db == "mimic", "MIMIC_IV", "eICU_CRD")
  r3 <- read.csv(file.path(R3_PRIV, sprintf("%s_lm24_r3.csv", db)), stringsAsFactors = FALSE)
  d1 <- read.csv(file.path(V4_PRIV, sprintf("%s_stewart_day1_v4.csv", db)), stringsAsFactors = FALSE)
  ev <- read.csv(gzfile(file.path(R3_PRIV, sprintf("%s_strict_cam_events.csv.gz", db))), stringsAsFactors = FALSE)
  r3$stay_id <- as.character(r3$stay_id)
  d1$stay_id <- as.character(d1$stay_id)
  ev$stay_id <- as.character(ev$stay_id)

  df <- merge(r3, d1[, c("stay_id", "ph_last_24h")], by = "stay_id", all = FALSE)
  df$acidemia_ph735 <- ifelse(is.na(df$ph_last_24h), NA_integer_, as.integer(df$ph_last_24h < 7.35))
  df$cluster_id <- if (db == "mimic") df$stay_id else as.character(df$hospitalid)

  if (db == "mimic") {
    adm_p <- "/Volumes/Extreme SSD/2T H2/mimic_downloads/mimiciv_v31/hosp/admissions.csv.gz"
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

  ev_val <- ev[ev$stay_id %in% df$stay_id & ev$strict_cam %in% c("NEG", "POS") &
               ev$icu_h > 24.0 & ev$icu_h <= 168.0 & ev$icu_h < term_map[ev$stay_id], ]
  ev_pos <- ev_val[ev_val$strict_cam == "POS", ]
  first_pos <- tapply(ev_pos$icu_h, ev_pos$stay_id, min)
  df$pos_h <- ifelse(df$stay_id %in% names(first_pos), as.numeric(first_pos[df$stay_id]), NA_real_)
  df$t_cs_h <- pmin(df$exact_term_h, ifelse(is.na(df$pos_h), 999.0, df$pos_h)) - 24.0
  df$ev_cs <- ifelse(!is.na(df$pos_h) & df$pos_h < df$exact_term_h, 1L,
              ifelse(df$exact_term_h < 168.0 & df$icu_death == 1L, 2L,
              ifelse(df$exact_term_h < 168.0 & df$icu_death == 0L, 3L, 0L)))

  sub <- df[!is.na(df$acidemia_ph735) & df$t_cs_h > 1e-4, ]
  sub$ev_f <- factor(sub$ev_cs, levels = c(0, 1, 2, 3),
                     labels = c("cens", "First_CAM_Pos", "ICU_Death_Before_CAM", "Live_ICU_Discharge"))

  eval_aj_grid <- function(dat) {
    sf <- survfit(Surv(t_cs_h, ev_f) ~ 1, data = dat)
    sm <- summary(sf, times = t_grid, extend = TRUE)
    # pstate columns: (s0), First_CAM_Pos, ICU_Death_Before_CAM, Live_ICU_Discharge
    100.0 * sm$pstate[, c("First_CAM_Pos", "ICU_Death_Before_CAM", "Live_ICU_Discharge"), drop = FALSE]
  }

  for (g in c(0L, 1L)) {
    dg <- sub[sub$acidemia_ph735 == g, ]
    pt_mat <- eval_aj_grid(dg)
    # Risk table at 24..168 h
    for (tt in rt_grid) {
      rt_rows[[length(rt_rows) + 1L]] <- data.frame(
        database = db_lbl, acidemia = g, icu_hour = 24L + as.integer(tt),
        n_at_risk = sum(dg$t_cs_h >= tt),
        stringsAsFactors = FALSE
      )
    }
    # 200-rep cluster bootstrap (stay in MIMIC, hospital in eICU)
    cl_ids <- unique(dg$cluster_id)
    idx_by_cl <- split(seq_len(nrow(dg)), dg$cluster_id)
    set.seed(20261123L + g + ifelse(db == "eicu", 100L, 0L))
    b_res <- mclapply(seq_len(200L), function(b) {
      set.seed(20261123L + b * 31L + g * 7L + ifelse(db == "eicu", 999L, 0L))
      pick <- sample(cl_ids, length(cl_ids), replace = TRUE)
      idx <- unlist(idx_by_cl[pick], use.names = FALSE)
      tryCatch(eval_aj_grid(dg[idx, , drop = FALSE]), error = function(e) NULL)
    }, mc.cores = N_CORES)
    b_ok <- Filter(Negate(is.null), b_res)
    arr <- simplify2array(b_ok) # [n_grid, 3, n_boot]
    ev_names <- c("First_CAM_Pos", "ICU_Death_Before_CAM", "Live_ICU_Discharge")
    for (ei in 1:3) {
      lo_v <- apply(arr[, ei, , drop = FALSE], 1, quantile, probs = 0.025, na.rm = TRUE)
      hi_v <- apply(arr[, ei, , drop = FALSE], 1, quantile, probs = 0.975, na.rm = TRUE)
      for (ti in seq_along(t_grid)) {
        curve_rows[[length(curve_rows) + 1L]] <- data.frame(
          database = db_lbl, acidemia = g, event = ev_names[ei],
          icu_hour = 24 + t_grid[ti],
          cif_pct = round(pt_mat[ti, ei], 3),
          ci_lo_pct = round(lo_v[ti], 3),
          ci_hi_pct = round(hi_v[ti], 3),
          n_group = nrow(dg), boot_ok = length(b_ok),
          stringsAsFactors = FALSE
        )
      }
    }
    cat(sprintf("%s acidemia=%d (n=%d): 7d CAM+ CIF=%.2f%% (%.2f-%.2f%%), Death=%.2f%%, boot=%d\n",
                db_lbl, g, nrow(dg), pt_mat[length(t_grid), 1],
                quantile(arr[length(t_grid), 1, ], 0.025), quantile(arr[length(t_grid), 1, ], 0.975),
                pt_mat[length(t_grid), 2], length(b_ok)))
  }
}

write.csv(do.call(rbind, curve_rows), file.path(V4_RES, "V5_FIG_AJ_CIF_CURVES.csv"), row.names = FALSE)
write.csv(do.call(rbind, rt_rows),    file.path(V4_RES, "V5_FIG_AJ_RISK_TABLE.csv"), row.names = FALSE)
cat("=== 04b v5 AJ CIF curves COMPLETED ===\n")
