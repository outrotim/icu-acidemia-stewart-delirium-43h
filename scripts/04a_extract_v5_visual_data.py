import os
#!/usr/bin/env python3
"""
Paper 1 v5.0 — Auxiliary Read-Only Visual Data Extractor (`04a_extract_v5_visual_data.py`)
Strictly read-only on canonical v4/R3 inputs; writes ONLY visualization helper CSVs:
  1. `results/V5_FIG_DOSE_RESPONSE_SPLINES.csv` (IPOW-adjusted natural cubic spline dose-response
     curves for blood-gas pH & effective tonicity with 120-rep cluster/patient bootstrap 95% CIs
     plus observed density histogram bins)
  2. `results/V5_FIG_HOSPITAL_CALIBRATION_POINTS.csv` (exact 17-hospital eICU external AUROC,
     CITL, and calibration slope points for M0/M1/M2 matching V41_M4f to 3 decimals)
"""
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import dmatrix
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("PAPER1_ROOT", "."))
R3_PRIV = ROOT / "revision_r3/clinical/private"
V4 = ROOT / "revision_v4_mechanism"
V4_PRIV = V4 / "private"
V4_RES = V4 / "results"

OBS_COVS = [
    "age", "female", "is_surg", "is_cardiac_surg", "vent_24h", "vaso_24h",
    "propofol_24h", "benzo_24h", "dex_24h", "opioid_24h", "rass_min_24h", "n_cam_early",
    "comorb_dm", "comorb_ckd", "comorb_hf", "comorb_dementia",
]
OUT_COVS = [
    "age", "female", "is_surg", "is_cardiac_surg", "vent_24h", "vaso_24h",
    "propofol_24h", "benzo_24h", "dex_24h", "opioid_24h", "rass_min_24h",
    "comorb_dm", "comorb_ckd", "comorb_hf", "comorb_liver", "comorb_dementia", "comorb_alcohol",
    "log_cr_base", "base_hgb", "log_wbc_base",
]

def load_merged(db):
    r3 = pd.read_csv(R3_PRIV / f"{db}_lm24_r3.csv", low_memory=False)
    d1 = pd.read_csv(V4_PRIV / f"{db}_stewart_day1_v4.csv", low_memory=False)
    r3["stay_id"] = r3["stay_id"].astype(str)
    d1["stay_id"] = d1["stay_id"].astype(str)
    new_cols = ["stay_id"] + [c for c in d1.columns if c not in r3.columns]
    m = r3.merge(d1[new_cols], on="stay_id", how="inner")
    m["log_cr_base"] = np.log1p(m["base_cr"].clip(0.1, 20.0))
    m["log_wbc_base"] = np.log1p(m["base_wbc"].clip(0.2, 100.0))
    m["log_lac_any"] = np.log1p(m["lac_any_m24_24h"].clip(0.1, 30.0))
    m["log_bun_24h"] = np.log1p(m["lm24_bun"].clip(1.0, 250.0))
    if db == "mimic":
        m["cluster_id"] = m["stay_id"]
    else:
        m["cluster_id"] = m["hospitalid"].astype(str)
    return m

def prep_ipow(df, is_eicu):
    X = df[OBS_COVS].copy()
    for c in X.columns:
        X[c] = X[c].fillna(X[c].median())
    if is_eicu:
        hd = pd.get_dummies(df["hospitalid"].astype(str), prefix="h", drop_first=True, dtype=float)
        X = pd.concat([X, hd], axis=1)
    y = df["post24_valid_cam"].astype(int).values
    X_c = sm.add_constant(X.astype(float), has_constant="add")
    fit = sm.GLM(y, X_c, family=sm.families.Binomial()).fit()
    p = np.clip(fit.predict(X_c).values, 0.05, 0.995)
    p_marg = float(y.mean())
    w = np.where(y == 1, p_marg / p, np.nan)
    return w

def spline_curve_boot(df, var, grid, is_eicu, n_boot=120, seed=20261123):
    sub = df[(df["post24_valid_cam"] == 1) & df[var].notna()].copy().reset_index(drop=True)
    # Trim extreme 0.5%-99.5% knots for stable natural cubic spline boundaries
    lo_k, hi_k = float(np.percentile(sub[var], 2.5)), float(np.percentile(sub[var], 97.5))
    knots = [float(np.percentile(sub[var], q)) for q in (25, 50, 75)]
    form = f"cr(x, knots={knots}, lower_bound={lo_k}, upper_bound={hi_k}) - 1"

    X_cov = sub[OUT_COVS].copy()
    for c in X_cov.columns:
        X_cov[c] = X_cov[c].fillna(X_cov[c].median())
    cov_means = X_cov.mean(axis=0)

    def fit_pred(s_df, xc_df, w_vec):
        B_obs = np.asarray(dmatrix(form, {"x": np.clip(s_df[var].values, lo_k, hi_k)}, return_type="dataframe"))
        X_des = np.column_stack([np.ones(len(s_df)), B_obs, xc_df.values])
        y = s_df["evaluable_delirium"].astype(int).values
        fit = sm.GLM(y, X_des, family=sm.families.Binomial(), freq_weights=w_vec).fit()
        B_grid = np.asarray(dmatrix(form, {"x": np.clip(grid, lo_k, hi_k)}, return_type="dataframe"))
        # Standardized marginal predicted probability across observed covariate distribution (fast exact G-comp)
        lin_cov = X_des[:, 1 + B_obs.shape[1]:] @ fit.params[1 + B_obs.shape[1]:]
        lin_base = fit.params[0] + lin_cov
        probs = np.empty(len(grid))
        for j in range(len(grid)):
            eta = lin_base + float(B_grid[j] @ fit.params[1:1 + B_obs.shape[1]])
            p_i = 1.0 / (1.0 + np.exp(-np.clip(eta, -20, 20)))
            probs[j] = float(np.average(p_i, weights=w_vec))
        return 100.0 * probs

    w_all = sub["ipow_w"].values
    pt = fit_pred(sub, X_cov, w_all)

    rng = np.random.default_rng(seed)
    boot_mat = []
    if is_eicu:
        h_groups = [grp.index.values for _, grp in sub.groupby("hospitalid")]
        nh = len(h_groups)
        for _ in range(n_boot):
            pick = rng.integers(0, nh, size=nh)
            idx = np.concatenate([h_groups[i] for i in pick])
            try:
                boot_mat.append(fit_pred(sub.iloc[idx], X_cov.iloc[idx], w_all[idx]))
            except Exception:
                continue
    else:
        n = len(sub)
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            try:
                boot_mat.append(fit_pred(sub.iloc[idx], X_cov.iloc[idx], w_all[idx]))
            except Exception:
                continue
    bm = np.vstack(boot_mat)
    lo = np.percentile(bm, 2.5, axis=0)
    hi = np.percentile(bm, 97.5, axis=0)

    # Observed density counts at each grid bin
    step = float(grid[1] - grid[0])
    edges = np.concatenate([[grid[0] - step/2], grid + step/2])
    counts, _ = np.histogram(sub[var].values, bins=edges)
    return pt, lo, hi, counts, len(sub), len(boot_mat)

m_df = load_merged("mimic")
e_df = load_merged("eicu")
m_df["ipow_w"] = prep_ipow(m_df, is_eicu=False)
e_df["ipow_w"] = prep_ipow(e_df, is_eicu=True)

spline_rows = []
for db_lbl, df, is_e in [("MIMIC_IV", m_df, False), ("eICU_CRD", e_df, True)]:
    for var, v_lbl, grid in [
        ("ph_last_24h", "BloodGas_pH", np.round(np.linspace(7.16, 7.50, 35), 4)),
        ("lm24_osm_eff", "Effective_Tonicity", np.round(np.linspace(264.0, 304.0, 41), 2)),
    ]:
        pt, lo, hi, cnts, n_obs, n_ok = spline_curve_boot(df, var, grid, is_e, n_boot=120)
        for x, p, l, h, c in zip(grid, pt, lo, hi, cnts):
            spline_rows.append({
                "database": db_lbl, "variable": v_lbl, "x": float(x),
                "prob_pct": round(float(p), 3), "ci_lo_pct": round(float(l), 3), "ci_hi_pct": round(float(h), 3),
                "obs_count": int(c), "n_retested": int(n_obs), "boot_ok": int(n_ok),
            })
        print(f"Spline {db_lbl} {v_lbl}: n={n_obs}, boot_ok={n_ok}, range=[{pt.min():.1f}%, {pt.max():.1f}%]", flush=True)

pd.DataFrame(spline_rows).to_csv(V4_RES / "V5_FIG_DOSE_RESPONSE_SPLINES.csv", index=False)

# ==============================================================================
# [2] EXACT 17-HOSPITAL eICU EXTERNAL CALIBRATION POINTS USING FROZEN V41_M4d COEFFICIENTS!
# ==============================================================================
m_all = m_df[m_df["post24_valid_cam"] == 1].copy().reset_index(drop=True)
e_all = e_df[e_df["post24_valid_cam"] == 1].copy().reset_index(drop=True)

ROUT_VALS    = ["ph_last_24h", "log_lac_any", "log_bun_24h"]
STEWART_VALS = ["ph_last_24h", "log_lac_any", "log_bun_24h", "acag", "alb_m24_24h", "sid_elec", "lm24_osm_eff"]
IMP_ALL      = ["log_cr_base", "base_hgb", "log_wbc_base", "rass_min_24h"] + STEWART_VALS
# Exact frozen MIMIC-IV medians (identical to 02c)
frozen_meds  = {c: float(m_all[c].median()) for c in IMP_ALL}
for dd in (m_all, e_all):
    for c in IMP_ALL:
        dd[c + "_imp"] = dd[c].fillna(frozen_meds[c])

# Load frozen coefficients directly from canonical V41_M4d_FROZEN_MODEL_COEFFS.csv (ZERO refitting!)
m4d = pd.read_csv(V4_RES / "V41_M4d_FROZEN_MODEL_COEFFS.csv")
MODELS_H17 = [
    "M0_Clinical_Landmark",
    "M1_Clin_Plus_Routine_pHLacBUN",
    "M2_Clin_Plus_StewartValues_NoMiss",
]
ye_all = e_all["evaluable_delirium"].astype(int).values

def cal_metrics(y, p):
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1.0 - np.clip(p, 1e-6, 1 - 1e-6)))
    slope = float(sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1])
    citl  = float(sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit().params[0])
    return citl, slope

hosp_rows = []
for mnm in MODELS_H17:
    sub_c = m4d[m4d["model"] == mnm]
    coefs = dict(zip(sub_c["term"], sub_c["frozen_coef"]))
    lp_e = np.full(len(e_all), float(coefs["const"]), dtype=float)
    for term_nm, cv in coefs.items():
        if term_nm == "const":
            continue
        lp_e += float(cv) * e_all[term_nm].astype(float).values
    pe = 1.0 / (1.0 + np.exp(-np.clip(lp_e, -30, 30)))
    for hid, grp in e_all.groupby("hospitalid"):
        idx = grp.index.values
        yh = ye_all[idx]; ph = pe[idx]
        if len(yh) >= 30 and yh.sum() >= 10 and (len(yh) - yh.sum()) >= 10:
            auc = float(roc_auc_score(yh, ph))
            citl, slp = cal_metrics(yh, ph)
            hosp_rows.append({
                "model": mnm, "hospitalid": int(hid), "n_stays": int(len(yh)), "n_events": int(yh.sum()),
                "event_rate_pct": round(100.0 * float(yh.mean()), 2),
                "AUROC": round(auc, 4), "CITL": round(citl, 4), "Slope": round(slp, 4),
            })

hdf = pd.DataFrame(hosp_rows)
hdf.to_csv(V4_RES / "V5_FIG_HOSPITAL_CALIBRATION_POINTS.csv", index=False)
for mnm in MODELS_H17:
    s = hdf[hdf["model"] == mnm]
    print(f"Hosp17 {mnm}: n={len(s)}, AUROC={s.AUROC.median():.3f}, CITL={s.CITL.median():.3f}, Slope={s.Slope.median():.3f}, Slope_range=[{s.Slope.min():.3f}, {s.Slope.max():.3f}], CITL_range=[{s.CITL.min():.3f}, {s.CITL.max():.3f}]", flush=True)
print("=== 04a v5 visual data COMPLETED ===")
