import os
#!/usr/bin/env python3
"""
Paper 1 v5.7 Additive Conservative-Submission Strengthening Analysis
(`scripts/09_recalibration_dca_and_ph_ipw.py`)

READ-ONLY on all canonical v4/v5.3 CSVs, JSONs, and review_packet_v53/.
Writes strictly additive outputs:
  - results/V57_COHORT_FUNNEL_AND_TABLE1_DENOMS.csv
  - results/V57_LOCAL_RECALIBRATION_SUMMARY.csv
  - results/V57_LOCAL_RECALIBRATION_DECILES.csv
  - results/V57_HOSPITAL_RECALIBRATION_17H.csv
  - results/V57_DCA_CURVES.csv
  - results/V57_DCA_BOOTSTRAP_SUMMARY.csv
  - results/V57_IPW_PH_TESTING_SENS.csv
  - results/V57_IPW_PH_BALANCE_SMD.csv

Modules:
  0. Exact canonical verification gate (reproduces V41_M4c AUROC/Brier/Slope/CITL
     and audits exact exclusion funnel + Table 1 per-phenotype denominators).
  1. A2a: Out-of-fold Local Recalibration Demo (5-fold stratified OOF pooled
     intercept-only & logistic updating across all 5,350 eICU stays & 1,799
     measured-pH stays, PLUS 17-hospital within-hospital 5-fold OOF local
     intercept & logistic updating, with 500 hospital-cluster bootstraps).
  2. A2b: Decision Curve Analysis (Vickers & Elkin net benefit across pt 5%-35%
     with 500 hospital-cluster bootstraps for paired dNB(M1-M0), dNB(M2-M1),
     and dNB(Recal-Frozen) on all 5,350 stays & 1,799 measured-pH stays).
  3. B1: Inverse-Probability-of-pH-Testing Selection Sensitivity
     (full-pipeline 200-replicate patient/hospital-cluster bootstrap refitting
     blood-gas testing propensity + reassessment IPOW + outcome GLM; pre/post
     covariate SMD balance & ESS audit; both full-cohort clinical propensity
     and 35-hospital positivity-respecting hospital-adjusted propensity).
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(os.environ.get("PAPER1_ROOT", "."))
R3_PRIV = ROOT / "revision_r3" / "clinical" / "private"
V4_DIR = ROOT / "revision_v4_mechanism"
V4_PRIV = V4_DIR / "private"
V4_RES = V4_DIR / "results"
LOCKED_JSON = ROOT / "results" / "LOCKED_ACIDOSM_CLASSIFIER_PARAMS.json"

OBS_COVS = [
    "age", "female", "is_surg", "is_cardiac_surg",
    "vent_24h", "vaso_24h", "propofol_24h", "benzo_24h", "dex_24h", "opioid_24h",
    "rass_min_24h", "n_cam_early", "comorb_dm", "comorb_ckd", "comorb_hf", "comorb_dementia",
]
OUT_COVS = [
    "age", "female", "is_surg", "is_cardiac_surg",
    "vent_24h", "vaso_24h", "propofol_24h", "benzo_24h", "dex_24h", "opioid_24h",
    "rass_min_24h", "comorb_dm", "comorb_ckd", "comorb_hf", "comorb_liver",
    "comorb_dementia", "comorb_alcohol", "log_cr_base", "base_hgb", "log_wbc_base",
]
PH_TEST_COVS = OUT_COVS + ["n_cam_early"]
EXP_FREE_SEV_OUT = [
    "sofa_nonbg_noncns_24h", "gcs_min", "map_val", "hr_val", "rr_val", "temp_val", "log_plt", "log_bili",
]
SEV_CHEM_FOR_WEIGHTS = EXP_FREE_SEV_OUT + [
    "log_uo_24h", "lm24_bun", "lm24_osm_eff", "lm24_cl",
    "hr_dev", "rr_dev", "map_dev", "temp_dev", "wbc_dev",
]

ROUT_VALS = ["ph_last_24h", "log_lac_any", "log_bun_24h"]
STEWART_VALS = ["ph_last_24h", "log_lac_any", "log_bun_24h", "acag", "alb_m24_24h", "sid_elec", "lm24_osm_eff"]
MISS_COLS = ["ph_miss", "lac_miss", "alb_miss", "panel_miss"]
IMP_ALL = ["log_cr_base", "base_hgb", "log_wbc_base", "rass_min_24h"] + STEWART_VALS
LM_IMP = [
    "age", "female", "vent_24h", "vaso_24h", "propofol_24h", "benzo_24h",
    "dex_24h", "opioid_24h", "rass_min_24h_imp", "log_cr_base_imp", "base_hgb_imp", "log_wbc_base_imp",
]
ROUT_IMP = [c + "_imp" for c in ROUT_VALS]
STEW_IMP = [c + "_imp" for c in STEWART_VALS]

SPECS = [
    ("M0_Clinical_Landmark",              LM_IMP),
    ("M1_Clin_Plus_Routine_pHLacBUN",     LM_IMP + ROUT_IMP),
    ("M2_Clin_Plus_StewartValues_NoMiss", LM_IMP + STEW_IMP),
    ("M3_Clin_Plus_OrderingMissOnly",     LM_IMP + MISS_COLS),
    ("M4_Clin_Plus_Stewart_And_Miss",     LM_IMP + STEW_IMP + MISS_COLS),
]


def load_locked_params():
    with open(LOCKED_JSON) as f:
        return json.load(f)


def score_locked_k3(df, pfx, locked):
    c_old = np.array(locked["scaler_center"])
    s_old = np.array(locked["scaler_scale"])
    m_old = np.array(locked["ranked_means"])
    v_old = np.array(locked["ranked_vars"])
    w_old = np.array(locked["ranked_weights"])
    cols = [f"{pfx}_bicarb", f"{pfx}_ag_calc", f"{pfx}_osm_calc", f"{pfx}_cl"]
    ok = df[cols].notna().all(axis=1)
    out = np.full(len(df), np.nan)
    X4 = np.column_stack([
        -df.loc[ok, f"{pfx}_bicarb"].clip(5, 45).values,
        df.loc[ok, f"{pfx}_ag_calc"].clip(-5, 45).values,
        df.loc[ok, f"{pfx}_osm_calc"].clip(230, 380).values,
        df.loc[ok, f"{pfx}_cl"].clip(75, 135).values,
    ])
    Z = (X4 - c_old) / s_old
    lp = np.column_stack([
        np.log(w_old[k]) - 0.5 * np.sum(np.log(2 * np.pi * v_old[k]) + ((Z - m_old[k]) ** 2) / v_old[k], axis=1)
        for k in range(3)
    ])
    out[ok.values] = lp.argmax(axis=1)
    return out


def load_merged(db, params):
    r3_raw = pd.read_csv(R3_PRIV / f"{db}_lm24_r3.csv")
    n_strict = len(r3_raw)
    n_neuro = int((r3_raw["is_neuro"] == 1).sum())
    n_hyp = int((r3_raw["hypertonic_24h"] == 1).sum())
    n_both = int(((r3_raw["is_neuro"] == 1) & (r3_raw["hypertonic_24h"] == 1)).sum())
    n_excl = int(((r3_raw["is_neuro"] == 1) | (r3_raw["hypertonic_24h"] == 1)).sum())

    r3 = r3_raw[(r3_raw["is_neuro"] == 0) & (r3_raw["hypertonic_24h"] == 0)].copy().reset_index(drop=True)
    r3["stay_id"] = r3["stay_id"].astype(str)
    st = pd.read_csv(V4_PRIV / f"{db}_stewart_day1_v4.csv")
    st["stay_id"] = st["stay_id"].astype(str)
    df = r3.merge(st, on="stay_id", how="left", validate="one_to_one")
    sv_path = V4_PRIV / f"{db}_day1_severity_v61.csv"
    if sv_path.exists():
        sv = pd.read_csv(sv_path, low_memory=False)
        sv["stay_id"] = sv["stay_id"].astype(str)
        sv = sv[[c for c in sv.columns if c == "stay_id" or c not in df.columns]]
        df = df.merge(sv, on="stay_id", how="left", validate="one_to_one")
        df["log_bili"] = np.log1p(df["bili_val"].clip(0.0, 50.0))
        df["log_plt"] = np.log1p(df["plt_val"].clip(1.0, 1500.0))
        # U-shaped physiological deviation-from-normal terms (100% exposure-free, captures nonlinear vital/lab extremes)
        df["hr_dev"] = (df["hr_val"].fillna(df["hr_val"].median()) - 80.0) ** 2
        df["rr_dev"] = (df["rr_val"].fillna(df["rr_val"].median()) - 16.0) ** 2
        df["map_dev"] = (df["map_val"].fillna(df["map_val"].median()) - 85.0) ** 2
        df["temp_dev"] = (df["temp_val"].fillna(df["temp_val"].median()) - 37.0) ** 2
        df["log_uo_24h"] = np.log1p(df["uo_24h"].clip(0.0, 15000.0))
        _lw = np.log1p(df["base_wbc"].clip(0.2, 100.0))
        df["wbc_dev"] = (_lw.fillna(_lw.median()) - np.log1p(8.0)) ** 2
    df["endo_base"] = score_locked_k3(df, "base", params)
    df["endo_lm24"] = score_locked_k3(df, "lm24", params)
    df["endo_lm24_0"] = (df["endo_lm24"] == 0).astype(float)
    df["endo_lm24_na"] = df["endo_lm24"].isna().astype(float)
    df["bicarb_miss"] = df["lm24_bicarb"].isna().astype(float)
    df["log_cr_base"] = np.log1p(df["base_cr"].clip(0.1, 20.0))
    df["log_wbc_base"] = np.log1p(df["base_wbc"].clip(0.2, 100.0))
    df["log_bun_24h"] = np.log1p(df["lm24_bun"].clip(1.0, 250.0))
    df["log_lac_24h"] = np.log1p(df["lac_last_24h"].clip(0.1, 30.0))
    df["log_lac_any"] = np.log1p(df["lac_any_m24_24h"].clip(0.1, 30.0))
    df["acidemia_ph735"] = np.where(df["ph_last_24h"].notna(), (df["ph_last_24h"] < 7.35).astype(float), np.nan)
    funnel = {
        "database": "MIMIC_IV" if db == "mimic" else "eICU_CRD",
        "strict_landmark_n": n_strict,
        "excl_neuro_n": n_neuro,
        "excl_hypertonic_n": n_hyp,
        "excl_both_overlap_n": n_both,
        "excl_neuro_or_hypertonic_total": n_excl,
        "eligible_n": len(df),
        "retested_n": int((df["post24_valid_cam"] == 1).sum()),
        "no_retest_n": int((df["post24_valid_cam"] == 0).sum()),
        "delirium_events_n": int(df.loc[df["post24_valid_cam"] == 1, "evaluable_delirium"].sum()),
        "measured_ph_elig_n": int(df["ph_last_24h"].notna().sum()),
        "unmeasured_ph_elig_n": int(df["ph_last_24h"].isna().sum()),
        "measured_ph_retested_n": int(((df["post24_valid_cam"] == 1) & (df["ph_last_24h"].notna())).sum()),
        "measured_ph_delirium_n": int(df.loc[(df["post24_valid_cam"] == 1) & (df["ph_last_24h"].notna()), "evaluable_delirium"].sum()),
        "k3_complete_elig_n": int(df["endo_lm24"].notna().sum()),
        "k3_incomplete_elig_n": int(df["endo_lm24"].isna().sum()),
    }
    return df, funnel


def safe_logit(p):
    pc = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


def safe_expit(z):
    zc = np.clip(np.asarray(z, dtype=float), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-zc))


def cal_metrics(y, p):
    y = np.asarray(y, dtype=float)
    lp = safe_logit(p)
    slope = float(sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1])
    citl = float(sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit().params[0])
    return citl, slope


def ece_decile(y, p, n_bins=10):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    q = pd.qcut(p, q=n_bins, labels=False, duplicates="drop")
    tot = len(y)
    ece = 0.0
    for b in np.unique(q):
        sel = (q == b)
        ece += (sel.sum() / tot) * abs(float(p[sel].mean()) - float(y[sel].mean()))
    top_sel = (q == np.max(q))
    return float(ece), 100.0 * float(p[top_sel].mean()), 100.0 * float(y[top_sel].mean())


def scaled_brier_pct(y, p):
    y = np.asarray(y, dtype=float)
    p_bar = float(y.mean())
    b_null = p_bar * (1.0 - p_bar)
    if b_null <= 0:
        return np.nan
    b = float(brier_score_loss(y, p))
    return 100.0 * (1.0 - b / b_null)


def net_benefit(y, p, pt):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    pred = (p >= pt)
    n = len(y)
    tp = np.sum(pred & (y == 1))
    fp = np.sum(pred & (y == 0))
    return float(tp / n - (fp / n) * (pt / (1.0 - pt)))


def oof_recalibrate(y, p, n_splits=5, seed=20261123):
    """5-fold stratified out-of-fold recalibration:
    returns p_int_oof (1-param intercept-only) and p_log_oof (2-param intercept+slope),
    plus apparent full-sample intercept & slope parameters.
    """
    y = np.asarray(y, dtype=int)
    lp = safe_logit(p)
    p_int = np.zeros(len(y), dtype=float)
    p_log = np.zeros(len(y), dtype=float)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    k = min(n_splits, n_pos, n_neg)
    skf = StratifiedKFold(n_splits=max(2, k), shuffle=True, random_state=seed)
    for tr, te in skf.split(np.zeros(len(y)), y):
        # 1-param intercept-only (recalibration-in-the-large)
        f_int = sm.GLM(y[tr], np.ones((len(tr), 1)), family=sm.families.Binomial(), offset=lp[tr]).fit()
        a_only = float(f_int.params[0])
        p_int[te] = safe_expit(a_only + lp[te])
        # 2-param logistic recalibration (intercept + slope)
        f_log = sm.GLM(y[tr], sm.add_constant(lp[tr]), family=sm.families.Binomial()).fit()
        a_l, b_l = float(f_log.params[0]), float(f_log.params[1])
        p_log[te] = safe_expit(a_l + b_l * lp[te])
    # Apparent full-sample parameters for reporting transparency
    a_app_only = float(sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit().params[0])
    f_app = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit()
    a_app, b_app = float(f_app.params[0]), float(f_app.params[1])
    return p_int, p_log, a_app_only, a_app, b_app


def fit_obs_weights(df, is_eicu=False, sev_aug=False):
    """Reassessment IPOW (sev_aug uses strictly non-blood-gas Day-1 severity, vitals, UO & routine chemistry)."""
    cov_cols = list(OBS_COVS) + (SEV_CHEM_FOR_WEIGHTS if sev_aug else [])
    cov_cols = [c for c in cov_cols if c in df.columns]
    X = df[cov_cols].copy()
    for c in X.columns:
        X[c] = X[c].fillna(X[c].median())
    if not sev_aug:
        for col in ["endo_base", "endo_lm24"]:
            for k in [1, 2]:
                X[f"{col}_{k}"] = (df[col] == k).astype(float)
    if is_eicu:
        hd = pd.get_dummies(df["hospitalid"].astype(str), prefix="h", drop_first=True, dtype=float)
        X = pd.concat([X.reset_index(drop=True), hd.reset_index(drop=True)], axis=1)
    y = df["post24_valid_cam"].astype(int).values
    Xs = StandardScaler().fit_transform(X.values)
    lr = LogisticRegression(C=1.0, max_iter=1500, solver="lbfgs")
    lr.fit(Xs, y)
    p_floor = 0.03 if sev_aug else 0.05
    p = np.clip(lr.predict_proba(Xs)[:, 1], p_floor, 0.995)
    return float(y.mean()) / p


def fit_ph_testing_weights(df, is_eicu=False, include_hosp_fe=False, sev_aug=False):
    """Stabilized day-1 blood-gas pH measurement propensity weights P(pH measured | covariates)."""
    cov_cols = list(PH_TEST_COVS) + (SEV_CHEM_FOR_WEIGHTS if sev_aug else [])
    cov_cols = [c for c in cov_cols if c in df.columns]
    X = df[cov_cols].copy()
    for c in X.columns:
        X[c] = X[c].fillna(X[c].median())
    if not sev_aug:
        for col in ["endo_base", "endo_lm24"]:
            for k in [1, 2]:
                X[f"{col}_{k}"] = (df[col] == k).astype(float)
    if is_eicu and include_hosp_fe:
        hd = pd.get_dummies(df["hospitalid"].astype(str), prefix="h", drop_first=True, dtype=float)
        X = pd.concat([X.reset_index(drop=True), hd.reset_index(drop=True)], axis=1)
    y = df["ph_last_24h"].notna().astype(int).values
    Xs = StandardScaler().fit_transform(X.values)
    lr = LogisticRegression(C=1.0, max_iter=1500, solver="lbfgs")
    lr.fit(Xs, y)
    p_raw = lr.predict_proba(Xs)[:, 1]
    auc = float(roc_auc_score(y, p_raw))
    p_floor = 0.03 if sev_aug else 0.05
    clipped_pct = 100.0 * float(((p_raw < p_floor) | (p_raw > 0.995)).mean())
    p = np.clip(p_raw, p_floor, 0.995)
    w = float(y.mean()) / p
    return w, p_raw, auc, clipped_pct


def smd_pooled_vs_target(x_target, x_sub, w_sub, is_bin=False):
    """Exact pooled-SD SMD matching pre_lock_data_sanity_gate.py v3.0 compute_smd_from_arms()."""
    xt = pd.to_numeric(x_target, errors="coerce")
    xs = pd.to_numeric(x_sub, errors="coerce")
    ok_t = xt.notna().values
    ok_s = xs.notna().values
    if ok_t.sum() < 10 or ok_s.sum() < 10:
        return np.nan, np.nan, "", "", ""
    vt = xt.values[ok_t]
    vs = xs.values[ok_s]
    ws = np.asarray(w_sub, dtype=float)[ok_s]
    ws = ws / np.sum(ws)
    mt = float(vt.mean())
    ms_unw = float(vs.mean())
    ms_wt = float(np.sum(ws * vs))
    if is_bin:
        dt = float(np.sqrt((mt * (1.0 - mt) + ms_unw * (1.0 - ms_unw)) / 2.0))
        dw = float(np.sqrt((mt * (1.0 - mt) + ms_wt * (1.0 - ms_wt)) / 2.0))
        s_bef = abs(ms_unw - mt) / dt if dt > 1e-12 else 0.0
        s_aft = abs(ms_wt - mt) / dw if dw > 1e-12 else 0.0
        return s_bef, s_aft, f"{100.0*mt:.1f}%", f"{100.0*ms_unw:.1f}%", f"{100.0*ms_wt:.1f}%"
    st = float(vt.std(ddof=1))
    su = float(vs.std(ddof=1))
    sw = float(np.sqrt(np.sum(ws * (vs - ms_wt) ** 2)))
    dt = float(np.sqrt((st * st + su * su) / 2.0))
    dw = float(np.sqrt((st * st + sw * sw) / 2.0))
    s_bef = abs(ms_unw - mt) / dt if dt > 1e-12 else 0.0
    s_aft = abs(ms_wt - mt) / dw if dw > 1e-12 else 0.0
    return s_bef, s_aft, f"{mt:.2f} ± {st:.2f}", f"{ms_unw:.2f} ± {su:.2f}", f"{ms_wt:.2f} ± {sw:.2f}"


def compute_full_derived_smd(df_full, df_sub, weights, db_lbl, spec_lbl):
    """Audit ALL pre-t0 baseline covariates + unmodeled Day-1 severity/chemistry rows (E30)."""
    base_vars = [
        ("age", False, "in_model"), ("female", True, "in_model"),
        ("is_surg", True, "in_model"), ("is_cardiac_surg", True, "in_model"),
        ("vent_24h", True, "in_model"), ("vaso_24h", True, "in_model"),
        ("propofol_24h", True, "in_model"), ("benzo_24h", True, "in_model"),
        ("dex_24h", True, "in_model"), ("opioid_24h", True, "in_model"),
        ("rass_min_24h", False, "in_model"), ("n_cam_early", False, "in_model"),
        ("comorb_dm", True, "in_model"), ("comorb_ckd", True, "in_model"),
        ("comorb_hf", True, "in_model"), ("comorb_liver", True, "in_model"),
        ("comorb_dementia", True, "in_model"), ("comorb_alcohol", True, "in_model"),
        ("log_cr_base", False, "in_model"), ("base_hgb", False, "in_model"),
        ("log_wbc_base", False, "in_model"),
        ("sofa_nonbg_24h", False, "UNMODELED_NONBG_SOFA_TOTAL"),
        ("sofa_nonbg_noncns_24h", False, "DAY1_NONBG_SEVERITY"),
        ("gcs_min", False, "DAY1_NONBG_SEVERITY"), ("map_val", False, "DAY1_NONBG_SEVERITY"),
        ("hr_val", False, "DAY1_NONBG_SEVERITY"), ("rr_val", False, "DAY1_NONBG_SEVERITY"),
        ("temp_val", False, "DAY1_NONBG_SEVERITY"), ("plt_val", False, "DAY1_NONBG_SEVERITY"),
        ("bili_val", False, "DAY1_NONBG_SEVERITY"), ("uo_24h", False, "DAY1_NONBG_SEVERITY"),
        ("lm24_bun", False, "NONBG_CHEMISTRY"), ("lm24_osm_eff", False, "NONBG_CHEMISTRY"),
        ("lm24_cl", False, "NONBG_CHEMISTRY"),
    ]
    if "apache_score" in df_full.columns:
        base_vars.extend([
            ("apache_score", False, "UNMODELED_APACHE"),
            ("aps_score", False, "UNMODELED_APACHE"),
        ])
    rows = []
    for col, is_b, cat in base_vars:
        if col not in df_full.columns:
            continue
        sb, sa, st, su, sw = smd_pooled_vs_target(df_full[col], df_sub[col], weights, is_bin=is_b)
        if pd.isna(sa):
            continue
        rows.append({
            "database": db_lbl, "spec": spec_lbl, "variable": col, "category": cat,
            "Target_AllEligible": st, "Measured_pH_Unweighted": su, "Measured_pH_JointIPW": sw,
            "SMD_Before": round(sb, 4), "SMD_After_JointIPW": round(sa, 4),
        })
    post_rows = []
    for col, is_b in [
        ("sofa_24h", False), ("sofa_noncns_24h", False),
        ("lm24_bicarb", False), ("lm24_ag_calc", False),
        ("endo_lm24_0", True), ("endo_lm24_na", True), ("bicarb_miss", True),
        ("los_h", False), ("icu_death", True),
    ]:
        if col not in df_full.columns:
            continue
        sb, sa, st, su, sw = smd_pooled_vs_target(df_full[col], df_sub[col], weights, is_bin=is_b)
        if pd.isna(sa):
            continue
        post_rows.append({
            "database": db_lbl, "spec": spec_lbl, "post_t0_outcome": col,
            "Target_AllEligible": st, "Measured_pH_Unweighted": su, "Measured_pH_JointIPW": sw,
            "SMD_Before": round(sb, 4), "SMD_After_JointIPW": round(sa, 4),
        })
    return pd.DataFrame(rows), pd.DataFrame(post_rows)


def compute_weighted_smd(df_full, df_meas, weights, cols):
    """Standardized mean difference between measured-pH cohort (unweighted vs IPW_pH weighted)
    and full eligible cohort target population."""
    rows = []
    w = np.asarray(weights, dtype=float)
    w = w / np.sum(w)
    for c in cols:
        if c not in df_full.columns:
            continue
        x_full = df_full[c].astype(float)
        x_full = x_full.fillna(x_full.median()).values
        x_meas = df_meas[c].astype(float)
        x_meas = x_meas.fillna(df_full[c].astype(float).median()).values
        m_full = float(np.mean(x_full))
        sd_full = float(np.std(x_full, ddof=1))
        if sd_full <= 1e-12:
            continue
        m_unw = float(np.mean(x_meas))
        m_wt = float(np.sum(w * x_meas))
        rows.append({
            "covariate": c,
            "full_mean": round(m_full, 4),
            "measured_unweighted_mean": round(m_unw, 4),
            "measured_weighted_mean": round(m_wt, 4),
            "smd_before": round((m_unw - m_full) / sd_full, 4),
            "smd_after": round((m_wt - m_full) / sd_full, 4),
            "abs_smd_before": round(abs(m_unw - m_full) / sd_full, 4),
            "abs_smd_after": round(abs(m_wt - m_full) / sd_full, 4),
        })
    return pd.DataFrame(rows)


def fit_weighted_outcome_glm(sub, exp_col, scale, w, rd_binary=False, sev_aug=False, is_eicu=False, include_hosp_fe=False):
    cov_cols = list(OUT_COVS) + (EXP_FREE_SEV_OUT if sev_aug else [])
    cov_cols = [c for c in cov_cols if c in sub.columns and sub[c].nunique(dropna=True) > 1]
    X_parts = [pd.DataFrame({exp_col: sub[exp_col].astype(float)}, index=sub.index)]
    Xc = sub[cov_cols].copy()
    for c in cov_cols:
        Xc[c] = Xc[c].fillna(Xc[c].median())
    X_parts.append(Xc.astype(float))
    if sev_aug and is_eicu and include_hosp_fe:
        h_ev = sub.groupby("hospitalid")["evaluable_delirium"].sum()
        h_nv = sub.groupby("hospitalid")["evaluable_delirium"].count() - h_ev
        good_h = set(h_ev[(h_ev >= 2) & (h_nv >= 2)].index)
        h_cat = sub["hospitalid"].where(sub["hospitalid"].isin(good_h), -999).astype(str)
        if h_cat.nunique() > 1:
            X_parts.append(pd.get_dummies(h_cat, prefix="hfe", drop_first=True, dtype=float))
    X = sm.add_constant(pd.concat(X_parts, axis=1), has_constant="add")
    y = sub["evaluable_delirium"].astype(int).values
    res = sm.GLM(y, X, family=sm.families.Binomial(), freq_weights=w).fit()
    b = float(res.params[exp_col])
    aor = float(np.exp(b * scale))
    rd_pp = np.nan
    if rd_binary:
        X1 = X.copy(); X1[exp_col] = 1.0
        X0 = X.copy(); X0[exp_col] = 0.0
        p1 = res.predict(X1).values
        p0 = res.predict(X0).values
        rd_pp = 100.0 * float(np.average(p1 - p0, weights=w))
    return aor, b * scale, rd_pp


def make_boot_indices(df, is_eicu, n_boot=200, seed=20261124):
    rng = np.random.default_rng(seed)
    n = len(df)
    if not is_eicu:
        return [rng.integers(0, n, size=n) for _ in range(n_boot)]
    hosps = df["hospitalid"].values
    uh = np.unique(hosps)
    hmap = {h: np.where(hosps == h)[0] for h in uh}
    out = []
    for _ in range(n_boot):
        ch = rng.choice(uh, size=len(uh), replace=True)
        out.append(np.concatenate([hmap[h] for h in ch]))
    return out


def ipw_ebal_calibrate(df, sub_mask, base_w, bal_cols):
    """Minimum-KL entropy calibration (Hainmueller 2012) anchored on propensity weights base_w
    to enforce exact first-moment balance on exposure-free pre-t0 baseline covariates."""
    cols = [c for c in bal_cols if c in df.columns and df[c].nunique(dropna=True) > 1]
    X_all = df[cols].copy()
    for c in cols:
        X_all[c] = X_all[c].fillna(X_all[c].median())
    mu = X_all.mean().values.astype(float)
    sd = X_all.std(ddof=0).replace(0, 1.0).values.astype(float)
    Z_sub = (X_all.loc[sub_mask].values.astype(float) - mu) / sd
    q = np.clip(np.asarray(base_w, dtype=float), 1e-6, None)
    q = q / np.sum(q)
    reg = 1e-5

    def obj_grad(lam):
        eta = np.clip(Z_sub @ lam, -25.0, 25.0)
        m_e = float(np.max(eta))
        eq = q * np.exp(eta - m_e)
        s = float(np.sum(eq))
        w = eq / s
        return float(np.log(s) + m_e + 0.5 * reg * np.dot(lam, lam)), (Z_sub.T @ w + reg * lam)

    res = minimize(obj_grad, np.zeros(Z_sub.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 400, "ftol": 1e-12})
    eta = np.clip(Z_sub @ res.x, -25.0, 25.0)
    w = q * np.exp(eta - float(np.max(eta)))
    return w / float(np.mean(w))


def run_ph_ipw_block(df_elig, db_lbl, spec_lbl, is_eicu, include_hosp_fe, clip_joint, b_idx, sev_aug=False):
    """Full-pipeline 200-rep bootstrap for IPW-of-pH-testing × IPOW (strictly non-BG severity-augmented + entropy-calibrated)."""
    ebal_cols = list(dict.fromkeys(PH_TEST_COVS + SEV_CHEM_FOR_WEIGHTS + ["plt_val", "bili_val", "uo_24h"]))
    # Point estimate
    w_obs = fit_obs_weights(df_elig, is_eicu=is_eicu, sev_aug=sev_aug)
    w_ph, p_ph_raw, ph_auc, ph_clip_pct = fit_ph_testing_weights(
        df_elig, is_eicu=is_eicu, include_hosp_fe=include_hosp_fe, sev_aug=sev_aug
    )
    mask_sub = (df_elig["post24_valid_cam"] == 1) & (df_elig["ph_last_24h"].notna())
    sub = df_elig.loc[mask_sub].copy().reset_index(drop=True)
    w_raw_joint = (w_obs * w_ph)[mask_sub.values]
    if clip_joint:
        lo_q, hi_q = np.percentile(w_raw_joint, [1.0, 99.0])
        w_use = np.clip(w_raw_joint, lo_q, hi_q)
    else:
        w_use = w_raw_joint.copy()
    if sev_aug:
        w_use = ipw_ebal_calibrate(df_elig, mask_sub.values, w_use, ebal_cols)
    else:
        w_use = w_use / np.mean(w_use)

    # Diagnostics
    ess = float((np.sum(w_use) ** 2) / np.sum(w_use ** 2))
    ess_pct = 100.0 * ess / len(w_use)

    # Balance SMD: (a) marginal testing-weight on all measured-pH eligible stays,
    # (b) doubly-observed joint-weight on actual outcome sample, AND
    # (c) E30 full-row baseline + unmodeled Day-1 severity/chemistry balance audit!
    mask_meas_elig = df_elig["ph_last_24h"].notna()
    w_ph_meas = w_ph[mask_meas_elig.values]
    if clip_joint:
        w_ph_meas = np.clip(w_ph_meas, *np.percentile(w_ph_meas, [1.0, 99.0]))
    smd_cols = list(PH_TEST_COVS) + (SEV_CHEM_FOR_WEIGHTS if sev_aug else [])
    smd_df = compute_weighted_smd(df_elig, df_elig.loc[mask_meas_elig], w_ph_meas, smd_cols)
    smd_joint_df = compute_weighted_smd(df_elig, sub, w_use, smd_cols)
    smd_df = smd_df.merge(
        smd_joint_df[["covariate", "smd_after", "abs_smd_after"]].rename(
            columns={"smd_after": "smd_after_joint_doubly_obs", "abs_smd_after": "abs_smd_after_joint_doubly_obs"}
        ),
        on="covariate",
        how="left",
    )
    smd_df.insert(0, "spec", spec_lbl)
    smd_df.insert(0, "database", db_lbl)
    full_smd_df, post_t0_df = compute_full_derived_smd(df_elig, sub, w_use, db_lbl, spec_lbl)

    max_smd_before = float(smd_df["abs_smd_before"].max())
    max_smd_after = float(smd_df["abs_smd_after"].max())
    med_smd_before = float(smd_df["abs_smd_before"].median())
    med_smd_after = float(smd_df["abs_smd_after"].median())
    max_smd_joint = float(smd_df["abs_smd_after_joint_doubly_obs"].max())
    med_smd_joint = float(smd_df["abs_smd_after_joint_doubly_obs"].median())
    max_smd_all_derived = float(full_smd_df["SMD_After_JointIPW"].max()) if len(full_smd_df) else np.nan

    # Fit point estimates for pH < 7.35 and -0.10 pH
    exposures = [
        ("acidemia_ph735", "Acidemia (pH < 7.35)", 1.0, True),
        ("ph_last_24h", "Blood-gas pH (per -0.10)", -0.1, False),
    ]
    pt_res = {}
    for col, lbl, sc, is_bin in exposures:
        pt_res[col] = fit_weighted_outcome_glm(
            sub, col, sc, w_use, rd_binary=is_bin,
            sev_aug=sev_aug, is_eicu=is_eicu, include_hosp_fe=include_hosp_fe
        )

    # Full-pipeline bootstrap
    boot_aor = {col: [] for col, _, _, _ in exposures}
    boot_b = {col: [] for col, _, _, _ in exposures}
    boot_rd = {col: [] for col, _, _, _ in exposures}

    for bi in b_idx:
        db_b = df_elig.iloc[bi].reset_index(drop=True)
        if db_b["ph_last_24h"].notna().sum() < 50:
            continue
        try:
            wb_obs = fit_obs_weights(db_b, is_eicu=is_eicu, sev_aug=sev_aug)
            wb_ph, _, _, _ = fit_ph_testing_weights(
                db_b, is_eicu=is_eicu, include_hosp_fe=include_hosp_fe, sev_aug=sev_aug
            )
            mb = (db_b["post24_valid_cam"] == 1) & (db_b["ph_last_24h"].notna())
            sub_b = db_b.loc[mb].reset_index(drop=True)
            if len(sub_b) < 50 or sub_b["evaluable_delirium"].sum() < 15:
                continue
            wb_j = (wb_obs * wb_ph)[mb.values]
            if clip_joint:
                wb_j = np.clip(wb_j, *np.percentile(wb_j, [1.0, 99.0]))
            if sev_aug:
                wb_j = ipw_ebal_calibrate(db_b, mb.values, wb_j, ebal_cols)
            else:
                wb_j = wb_j / np.mean(wb_j)
            for col, _, sc, is_bin in exposures:
                aor_b, bs_b, rd_b = fit_weighted_outcome_glm(
                    sub_b, col, sc, wb_j, rd_binary=is_bin,
                    sev_aug=sev_aug, is_eicu=is_eicu, include_hosp_fe=include_hosp_fe
                )
                if np.isfinite(aor_b) and 0.05 < aor_b < 50.0:
                    boot_aor[col].append(aor_b)
                    boot_b[col].append(bs_b)
                    if is_bin and np.isfinite(rd_b):
                        boot_rd[col].append(rd_b)
        except Exception:
            continue

    out_rows = []
    for col, lbl, sc, is_bin in exposures:
        aor_pt, _, rd_pt = pt_res[col]
        arr_aor = np.array(boot_aor[col])
        arr_b = np.array(boot_b[col])
        k_neg = int(np.sum(arr_b <= 0.0))
        k_pos = int(np.sum(arr_b >= 0.0))
        p_boot = 2.0 * min((k_neg + 1) / (len(arr_b) + 1), (k_pos + 1) / (len(arr_b) + 1))
        out_rows.append({
            "database": db_lbl,
            "spec": spec_lbl,
            "exposure": col,
            "label": lbl,
            "n_elig_pool": len(df_elig),
            "n_retested_ph": len(sub),
            "delirium_events": int(sub["evaluable_delirium"].sum()),
            "boot_ok": len(arr_aor),
            "ph_propensity_AUROC": round(ph_auc, 4),
            "ph_propensity_clipped_pct": round(ph_clip_pct, 2),
            "joint_w_med": round(float(np.median(w_use)), 3),
            "joint_w_p99": round(float(np.percentile(w_use, 99)), 3),
            "joint_w_max": round(float(np.max(w_use)), 3),
            "joint_ESS": round(ess, 1),
            "joint_ESS_pct": round(ess_pct, 1),
            "max_abs_SMD_before": round(max_smd_before, 3),
            "max_abs_SMD_after": round(max_smd_after, 3),
            "med_abs_SMD_before": round(med_smd_before, 3),
            "med_abs_SMD_after": round(med_smd_after, 3),
            "max_abs_SMD_joint_doubly_obs": round(max_smd_joint, 3),
            "med_abs_SMD_joint_doubly_obs": round(med_smd_joint, 3),
            "max_abs_SMD_all_baseline_derived": round(max_smd_all_derived, 4),
            "aOR": round(aor_pt, 4),
            "aOR_lo": round(float(np.percentile(arr_aor, 2.5)), 4),
            "aOR_hi": round(float(np.percentile(arr_aor, 97.5)), 4),
            "P_boot": round(min(1.0, p_boot), 4),
            "rd_pp": round(rd_pt, 2) if is_bin else np.nan,
            "rd_lo": round(float(np.percentile(boot_rd[col], 2.5)), 2) if is_bin and len(boot_rd[col]) else np.nan,
            "rd_hi": round(float(np.percentile(boot_rd[col], 97.5)), 2) if is_bin and len(boot_rd[col]) else np.nan,
        })
    return out_rows, smd_df, full_smd_df, post_t0_df


def main():
    print("=== [0] Loading canonical cohorts & verifying exact frozen reproduction ===", flush=True)
    params = load_locked_params()
    m_df, m_fun = load_merged("mimic", params)
    e_df, e_fun = load_merged("eicu", params)
    pd.DataFrame([m_fun, e_fun]).to_csv(V4_RES / "V57_COHORT_FUNNEL_AND_TABLE1_DENOMS.csv", index=False)
    print(pd.DataFrame([m_fun, e_fun]).to_string(index=False), flush=True)

    # Exact frozen prediction setup (identical to 02c_v41_mechanism_and_prediction.py)
    m_all = m_df[m_df["post24_valid_cam"] == 1].copy().reset_index(drop=True)
    e_all = e_df[e_df["post24_valid_cam"] == 1].copy().reset_index(drop=True)
    for dd in (m_all, e_all):
        dd["ph_miss"] = dd["ph_last_24h"].isna().astype(float)
        dd["lac_miss"] = dd["lac_any_m24_24h"].isna().astype(float)
        dd["alb_miss"] = dd["alb_m24_24h"].isna().astype(float)
        dd["panel_miss"] = dd["endo_lm24"].isna().astype(float)
        dd["obs_ph"] = dd["ph_last_24h"].notna()
    frozen_meds = {c: float(m_all[c].median()) for c in IMP_ALL}
    for dd in (m_all, e_all):
        for c in IMP_ALL:
            dd[c + "_imp"] = dd[c].fillna(frozen_meds[c])

    ym = m_all["evaluable_delirium"].astype(int).values
    ye = e_all["evaluable_delirium"].astype(int).values
    pe_frozen = {}
    for mnm, cols in SPECS:
        Xm = sm.add_constant(m_all[cols].astype(float))
        Xe = sm.add_constant(e_all[cols].astype(float), has_constant="add")
        fit = sm.Logit(ym, Xm).fit(disp=False)
        pe_frozen[mnm] = fit.predict(Xe).values

    # Canonical verification assertions
    canon = pd.read_csv(V4_RES / "V41_M4c_UNIFIED_EXTERNAL_PREDICTION.csv")
    for mnm in ["M0_Clinical_Landmark", "M1_Clin_Plus_Routine_pHLacBUN", "M2_Clin_Plus_StewartValues_NoMiss"]:
        c_row = canon[(canon["eval_subset"] == "1_All_Retested_eICU") & (canon["model"] == mnm)].iloc[0]
        auc_now = roc_auc_score(ye, pe_frozen[mnm])
        br_now = brier_score_loss(ye, pe_frozen[mnm])
        citl_now, sl_now = cal_metrics(ye, pe_frozen[mnm])
        assert abs(auc_now - c_row["eICU_AUROC"]) < 1e-4, f"AUROC mismatch {mnm}: {auc_now} vs {c_row['eICU_AUROC']}"
        assert abs(br_now - c_row["eICU_Brier"]) < 1e-5, f"Brier mismatch {mnm}: {br_now} vs {c_row['eICU_Brier']}"
        assert abs(sl_now - c_row["eICU_Slope"]) < 1e-3, f"Slope mismatch {mnm}: {sl_now} vs {c_row['eICU_Slope']}"
        assert abs(citl_now - c_row["eICU_CITL"]) < 1e-3, f"CITL mismatch {mnm}: {citl_now} vs {c_row['eICU_CITL']}"
        print(f"  [VERIFIED] {mnm}: AUROC={auc_now:.4f}, Brier={br_now:.5f}, CITL={citl_now:.3f}, Slope={sl_now:.3f}", flush=True)

    # ==========================================================================
    # MODULE 1 (A2a): POOLED OOF & 17-HOSPITAL LOCAL RECALIBRATION DEMO
    # ==========================================================================
    print("\n=== [1] A2a: Out-of-Fold Pooled & 17-Hospital Local Recalibration ===", flush=True)
    CORE_MODS = [
        "M0_Clinical_Landmark",
        "M1_Clin_Plus_Routine_pHLacBUN",
        "M2_Clin_Plus_StewartValues_NoMiss",
    ]
    recal_summary_rows = []
    recal_decile_rows = []
    recal_preds_store = {}  # (subset, model, strategy) -> array

    SUBSETS = [
        ("1_All_Retested_eICU", np.ones(len(e_all), dtype=bool)),
        ("4_Observed_BloodGas_pH_Subset", e_all["obs_ph"].values),
    ]
    for sub_lbl, smask in SUBSETS:
        idx = np.where(smask)[0]
        ys = ye[idx]
        hs = e_all["hospitalid"].values[idx]
        uh = np.unique(hs)
        hmap = {h: np.where(hs == h)[0] for h in uh}

        # Generate OOF recalibrated predictions for each model
        for m in CORE_MODS:
            p0 = pe_frozen[m][idx]
            p_int_oof, p_log_oof, a_only, a_app, b_app = oof_recalibrate(ys, p0, n_splits=5, seed=20261123)
            recal_preds_store[(sub_lbl, m, "Frozen")] = p0
            recal_preds_store[(sub_lbl, m, "Pooled_Intercept_OOF")] = p_int_oof
            recal_preds_store[(sub_lbl, m, "Pooled_Logistic_OOF")] = p_log_oof

            for strat, p_use in [
                ("Frozen", p0),
                ("Pooled_Intercept_OOF", p_int_oof),
                ("Pooled_Logistic_OOF", p_log_oof),
            ]:
                auc = float(roc_auc_score(ys, p_use))
                br = float(brier_score_loss(ys, p_use))
                ipa = scaled_brier_pct(ys, p_use)
                citl, sl = cal_metrics(ys, p_use)
                ece, top_pred, top_obs = ece_decile(ys, p_use, n_bins=10)

                # Paired bootstrap vs Frozen for Brier
                rng = np.random.default_rng(20261123)
                d_br_list = []
                br_list = []
                for _ in range(500):
                    bi = np.concatenate([hmap[h] for h in rng.choice(uh, size=len(uh), replace=True)])
                    if ys[bi].sum() < 15:
                        continue
                    b_cur = float(brier_score_loss(ys[bi], p_use[bi]))
                    b_frz = float(brier_score_loss(ys[bi], p0[bi]))
                    br_list.append(b_cur)
                    d_br_list.append(b_cur - b_frz)

                recal_summary_rows.append({
                    "eval_subset": sub_lbl,
                    "model": m,
                    "strategy": strat,
                    "eicu_n": len(ys),
                    "eicu_events": int(ys.sum()),
                    "eicu_hospitals": len(uh),
                    "AUROC": round(auc, 4),
                    "Brier": round(br, 5),
                    "Brier_lo": round(float(np.percentile(br_list, 2.5)), 5),
                    "Brier_hi": round(float(np.percentile(br_list, 97.5)), 5),
                    "dBrier_vs_Frozen": round(br - float(brier_score_loss(ys, p0)), 5),
                    "dBrier_vs_Frozen_lo": round(float(np.percentile(d_br_list, 2.5)), 5),
                    "dBrier_vs_Frozen_hi": round(float(np.percentile(d_br_list, 97.5)), 5),
                    "Scaled_Brier_IPA_pct": round(ipa, 2),
                    "CITL": round(citl, 3),
                    "Slope": round(sl, 3),
                    "Decile_ECE_pp": round(100.0 * ece, 2),
                    "TopDecile_Pred_pct": round(top_pred, 2),
                    "TopDecile_Obs_pct": round(top_obs, 2),
                    "TopDecile_AbsErr_pp": round(abs(top_pred - top_obs), 2),
                    "Apparent_Alpha_Only": round(a_only, 3) if strat == "Pooled_Intercept_OOF" else np.nan,
                    "Apparent_Alpha_Log": round(a_app, 3) if strat == "Pooled_Logistic_OOF" else np.nan,
                    "Apparent_Beta_Log": round(b_app, 3) if strat == "Pooled_Logistic_OOF" else np.nan,
                })

                if sub_lbl == "1_All_Retested_eICU" and strat in ("Frozen", "Pooled_Logistic_OOF"):
                    q = pd.qcut(p_use, q=10, labels=False, duplicates="drop")
                    for dec in sorted(np.unique(q)):
                        sel = (q == dec)
                        recal_decile_rows.append({
                            "model": m,
                            "strategy": strat,
                            "decile": int(dec) + 1,
                            "n": int(sel.sum()),
                            "pred_mean_pct": round(100.0 * float(p_use[sel].mean()), 2),
                            "obs_mean_pct": round(100.0 * float(ys[sel].mean()), 2),
                        })

    recal_sum_df = pd.DataFrame(recal_summary_rows)
    recal_sum_df.to_csv(V4_RES / "V57_LOCAL_RECALIBRATION_SUMMARY.csv", index=False)
    pd.DataFrame(recal_decile_rows).to_csv(V4_RES / "V57_LOCAL_RECALIBRATION_DECILES.csv", index=False)
    print(recal_sum_df[[
        "eval_subset", "model", "strategy", "Brier", "dBrier_vs_Frozen", "CITL", "Slope",
        "Decile_ECE_pp", "TopDecile_Pred_pct", "TopDecile_Obs_pct"
    ]].to_string(index=False), flush=True)

    # Within-Hospital Local Recalibration Demo (exact canonical eligibility: >=30 stays, >=10 events, >=10 non-events)
    hosps_all = e_all["hospitalid"].values
    elig_17 = []
    for h in sorted(np.unique(hosps_all)):
        ih = np.where(hosps_all == h)[0]
        ev = int(ye[ih].sum())
        if len(ih) >= 30 and ev >= 10 and (len(ih) - ev) >= 10:
            elig_17.append(h)
    n_elig_h = len(elig_17)
    print(f"\n  {n_elig_h}-Hospital Local Recalibration Demo (eligible hospitals, total stays={sum((hosps_all==h).sum() for h in elig_17)}):", flush=True)

    hosp17_rows = []
    hosp17_summary_rows = []
    local17_preds_store = {}  # (model, strategy) -> (y_17_arr, h_17_arr, p_arr)
    for m in CORE_MODS:
        # Collect per-hospital metrics + pooled-across-eligible-hospitals OOF predictions
        p_frz_17, p_int_17, p_log_17, y_17, h_17 = [], [], [], [], []
        per_h = {st: {"citl": [], "abs_citl": [], "slope": [], "brier": []}
                 for st in ["Frozen", "Local_Intercept_OOF", "Local_Logistic_OOF"]}
        for h in elig_17:
            ih = np.where(hosps_all == h)[0]
            yh = ye[ih]
            ph0 = pe_frozen[m][ih]
            ph_int, ph_log, _, _, _ = oof_recalibrate(yh, ph0, n_splits=5, seed=20261123 + int(h))
            p_frz_17.append(ph0); p_int_17.append(ph_int); p_log_17.append(ph_log); y_17.append(yh); h_17.append(np.full(len(yh), h))
            for st, pp in [("Frozen", ph0), ("Local_Intercept_OOF", ph_int), ("Local_Logistic_OOF", ph_log)]:
                ci, sl = cal_metrics(yh, pp)
                br = float(brier_score_loss(yh, pp))
                per_h[st]["citl"].append(ci)
                per_h[st]["abs_citl"].append(abs(ci))
                per_h[st]["slope"].append(sl)
                per_h[st]["brier"].append(br)
                hosp17_rows.append({
                    "model": m, "hospitalid": int(h), "n_stays": len(yh), "n_events": int(yh.sum()),
                    "event_rate_pct": round(100.0 * yh.mean(), 2), "strategy": st,
                    "CITL": round(ci, 3), "abs_CITL": round(abs(ci), 3),
                    "Slope": round(sl, 3), "Brier": round(br, 5),
                })

        y_17_arr = np.concatenate(y_17)
        h_17_arr = np.concatenate(h_17)
        for st, p_arr in [
            ("Frozen", np.concatenate(p_frz_17)),
            ("Local_Intercept_OOF", np.concatenate(p_int_17)),
            ("Local_Logistic_OOF", np.concatenate(p_log_17)),
        ]:
            local17_preds_store[(m, st)] = (y_17_arr, h_17_arr, p_arr)
            ci_p, sl_p = cal_metrics(y_17_arr, p_arr)
            ece_p, tp_p, to_p = ece_decile(y_17_arr, p_arr, n_bins=10)
            hosp17_summary_rows.append({
                "model": m, "strategy": st, "n_hospitals": n_elig_h,
                "total_stays_17h": len(y_17_arr), "total_events_17h": int(y_17_arr.sum()),
                "pooled17_AUROC": round(float(roc_auc_score(y_17_arr, p_arr)), 4),
                "pooled17_Brier": round(float(brier_score_loss(y_17_arr, p_arr)), 5),
                "pooled17_CITL": round(ci_p, 3),
                "pooled17_Slope": round(sl_p, 3),
                "pooled17_ECE_pp": round(100.0 * ece_p, 2),
                "pooled17_TopDec_Pred_pct": round(tp_p, 2),
                "pooled17_TopDec_Obs_pct": round(to_p, 2),
                "hosp_CITL_med_iqr": f"{np.median(per_h[st]['citl']):.3f} ({np.percentile(per_h[st]['citl'],25):.3f} to {np.percentile(per_h[st]['citl'],75):.3f})",
                "hosp_absCITL_med_iqr": f"{np.median(per_h[st]['abs_citl']):.3f} ({np.percentile(per_h[st]['abs_citl'],25):.3f} to {np.percentile(per_h[st]['abs_citl'],75):.3f})",
                "hosp_Slope_med_iqr": f"{np.median(per_h[st]['slope']):.3f} ({np.percentile(per_h[st]['slope'],25):.3f} to {np.percentile(per_h[st]['slope'],75):.3f})",
                "hosp_Brier_med": round(float(np.median(per_h[st]["brier"])), 5),
                "n_hosp_brier_improved_vs_frozen": int(np.sum(np.array(per_h[st]["brier"]) < np.array(per_h["Frozen"]["brier"]))),
            })

    hosp17_df = pd.DataFrame(hosp17_rows)
    hosp17_sum_df = pd.DataFrame(hosp17_summary_rows)
    hosp17_df.to_csv(V4_RES / "V57_HOSPITAL_RECALIBRATION_17H_DETAIL.csv", index=False)
    hosp17_sum_df.to_csv(V4_RES / "V57_HOSPITAL_RECALIBRATION_17H.csv", index=False)
    print(hosp17_sum_df[[
        "model", "strategy", "n_hospitals", "total_stays_17h", "pooled17_Brier", "pooled17_CITL", "pooled17_Slope",
        "pooled17_TopDec_Pred_pct", "pooled17_TopDec_Obs_pct", "hosp_absCITL_med_iqr", "n_hosp_brier_improved_vs_frozen"
    ]].to_string(index=False), flush=True)

    # v6.0 CRITICAL-3 ADDITION: Within-hospital local intercept updating DCA across pt 5%-35%
    local_dca_rows = []
    y_loc, h_loc, _ = local17_preds_store[("M1_Clin_Plus_Routine_pHLacBUN", "Local_Intercept_OOF")]
    prev_loc = float(y_loc.mean())
    uh_loc = np.unique(h_loc)
    hmap_loc = {h: np.where(h_loc == h)[0] for h in uh_loc}
    rng_loc = np.random.default_rng(20261130)
    b_loc_samples = [np.concatenate([hmap_loc[h] for h in rng_loc.choice(uh_loc, size=len(uh_loc), replace=True)]) for _ in range(500)]
    for pt in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35]:
        nb_all_l = prev_loc - (1.0 - prev_loc) * (pt / (1.0 - pt))
        for m in CORE_MODS:
            for st in ["Frozen", "Local_Intercept_OOF", "Local_Logistic_OOF"]:
                p_cur = local17_preds_store[(m, st)][2]
                p_m0 = local17_preds_store[("M0_Clinical_Landmark", st)][2]
                p_frz = local17_preds_store[(m, "Frozen")][2]
                nb_l = net_benefit(y_loc, p_cur, pt)
                dm0_l = nb_l - net_benefit(y_loc, p_m0, pt)
                dfrz_l = nb_l - net_benefit(y_loc, p_frz, pt)
                b_nb_l = [net_benefit(y_loc[bi], p_cur[bi], pt) for bi in b_loc_samples]
                b_dm0_l = [net_benefit(y_loc[bi], p_cur[bi], pt) - net_benefit(y_loc[bi], p_m0[bi], pt) for bi in b_loc_samples]
                local_dca_rows.append({
                    "n_hospitals": n_elig_h, "total_stays": len(y_loc), "total_events": int(y_loc.sum()),
                    "pt_pct": int(round(100 * pt)), "model": m, "strategy": st,
                    "NB_Treat_All": round(nb_all_l, 5), "NB": round(nb_l, 5),
                    "NB_lo": round(float(np.percentile(b_nb_l, 2.5)), 5),
                    "NB_hi": round(float(np.percentile(b_nb_l, 97.5)), 5),
                    "dNB_vs_M0": round(dm0_l, 5),
                    "dNB_vs_M0_lo": round(float(np.percentile(b_dm0_l, 2.5)), 5),
                    "dNB_vs_M0_hi": round(float(np.percentile(b_dm0_l, 97.5)), 5),
                    "dNB_vs_Frozen": round(dfrz_l, 5),
                })
    local_dca_df = pd.DataFrame(local_dca_rows)
    local_dca_df.to_csv(V4_RES / "V60_LOCAL_HOSP_DCA.csv", index=False)
    print("\nWithin-Hospital Local Recalibration DCA (pt = 20%, 25%, 30%, 35%):", flush=True)
    print(local_dca_df[(local_dca_df["pt_pct"].isin([20, 25, 30, 35])) & (local_dca_df["model"] == "M1_Clin_Plus_Routine_pHLacBUN")][[
        "n_hospitals", "pt_pct", "strategy", "NB", "NB_lo", "NB_hi", "dNB_vs_M0", "dNB_vs_Frozen"
    ]].to_string(index=False), flush=True)

    # ==========================================================================
    # MODULE 2 (A2b): DECISION CURVE ANALYSIS (DCA; 500 HOSPITAL-CLUSTER BOOTS)
    # ==========================================================================
    print("\n=== [2] A2b: Decision Curve Analysis (pt 5%-35%, 500 hospital-cluster boots) ===", flush=True)
    pts_grid = np.round(np.arange(0.05, 0.351, 0.01), 2)
    pts_key = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35]
    dca_curve_rows = []
    dca_boot_rows = []

    for sub_lbl, smask in SUBSETS:
        idx = np.where(smask)[0]
        ys = ye[idx]
        hs = e_all["hospitalid"].values[idx]
        uh = np.unique(hs)
        hmap = {h: np.where(hs == h)[0] for h in uh}
        prev = float(ys.mean())

        models_dca = [
            ("M0_Frozen", recal_preds_store[(sub_lbl, "M0_Clinical_Landmark", "Frozen")]),
            ("M1_Frozen", recal_preds_store[(sub_lbl, "M1_Clin_Plus_Routine_pHLacBUN", "Frozen")]),
            ("M2_Frozen", recal_preds_store[(sub_lbl, "M2_Clin_Plus_StewartValues_NoMiss", "Frozen")]),
            ("M0_Recal_OOF", recal_preds_store[(sub_lbl, "M0_Clinical_Landmark", "Pooled_Logistic_OOF")]),
            ("M1_Recal_OOF", recal_preds_store[(sub_lbl, "M1_Clin_Plus_Routine_pHLacBUN", "Pooled_Logistic_OOF")]),
            ("M2_Recal_OOF", recal_preds_store[(sub_lbl, "M2_Clin_Plus_StewartValues_NoMiss", "Pooled_Logistic_OOF")]),
        ]
        # Full grid curves
        for pt in pts_grid:
            row = {
                "eval_subset": sub_lbl, "pt": pt,
                "NB_Treat_None": 0.0,
                "NB_Treat_All": round(prev - (1.0 - prev) * (pt / (1.0 - pt)), 6),
            }
            for nm, p_arr in models_dca:
                row[f"NB_{nm}"] = round(net_benefit(ys, p_arr, pt), 6)
            dca_curve_rows.append(row)

        # 500 hospital-cluster bootstraps at key clinical thresholds
        rng = np.random.default_rng(20261123)
        b_samples = []
        for _ in range(500):
            bi = np.concatenate([hmap[h] for h in rng.choice(uh, size=len(uh), replace=True)])
            if ys[bi].sum() >= 15:
                b_samples.append(bi)

        p_dict = dict(models_dca)
        for pt in pts_key:
            nb_all = prev - (1.0 - prev) * (pt / (1.0 - pt))
            for nm in ["M0_Frozen", "M1_Frozen", "M2_Frozen", "M0_Recal_OOF", "M1_Recal_OOF", "M2_Recal_OOF"]:
                nb_pt = net_benefit(ys, p_dict[nm], pt)
                ref_m0 = "M0_Frozen" if "Frozen" in nm else "M0_Recal_OOF"
                ref_m1 = "M1_Frozen" if "Frozen" in nm else "M1_Recal_OOF"
                ref_frz = nm.replace("_Recal_OOF", "_Frozen") if "Recal" in nm else nm

                d_m0_pt = nb_pt - net_benefit(ys, p_dict[ref_m0], pt)
                d_m1_pt = nb_pt - net_benefit(ys, p_dict[ref_m1], pt)
                d_frz_pt = nb_pt - net_benefit(ys, p_dict[ref_frz], pt)

                b_nb, b_dm0, b_dm1, b_dfrz = [], [], [], []
                for bi in b_samples:
                    yb = ys[bi]
                    v = net_benefit(yb, p_dict[nm][bi], pt)
                    b_nb.append(v)
                    b_dm0.append(v - net_benefit(yb, p_dict[ref_m0][bi], pt))
                    b_dm1.append(v - net_benefit(yb, p_dict[ref_m1][bi], pt))
                    b_dfrz.append(v - net_benefit(yb, p_dict[ref_frz][bi], pt))

                dca_boot_rows.append({
                    "eval_subset": sub_lbl, "pt_pct": int(round(100 * pt)), "model": nm,
                    "NB_Treat_All": round(nb_all, 5),
                    "NB": round(nb_pt, 5),
                    "NB_lo": round(float(np.percentile(b_nb, 2.5)), 5),
                    "NB_hi": round(float(np.percentile(b_nb, 97.5)), 5),
                    "dNB_vs_M0": round(d_m0_pt, 5),
                    "dNB_vs_M0_lo": round(float(np.percentile(b_dm0, 2.5)), 5),
                    "dNB_vs_M0_hi": round(float(np.percentile(b_dm0, 97.5)), 5),
                    "dNB_vs_M1": round(d_m1_pt, 5),
                    "dNB_vs_M1_lo": round(float(np.percentile(b_dm1, 2.5)), 5),
                    "dNB_vs_M1_hi": round(float(np.percentile(b_dm1, 97.5)), 5),
                    "dNB_vs_Frozen": round(d_frz_pt, 5),
                    "dNB_vs_Frozen_lo": round(float(np.percentile(b_dfrz, 2.5)), 5),
                    "dNB_vs_Frozen_hi": round(float(np.percentile(b_dfrz, 97.5)), 5),
                    "Net_TP_per1000_vs_M0": round(1000.0 * d_m0_pt, 2),
                })

    pd.DataFrame(dca_curve_rows).to_csv(V4_RES / "V57_DCA_CURVES.csv", index=False)
    dca_boot_df = pd.DataFrame(dca_boot_rows)
    dca_boot_df.to_csv(V4_RES / "V57_DCA_BOOTSTRAP_SUMMARY.csv", index=False)
    print(dca_boot_df[dca_boot_df["pt_pct"].isin([10, 15, 20, 25])][[
        "eval_subset", "pt_pct", "model", "NB_Treat_All", "NB", "dNB_vs_M0", "dNB_vs_M0_lo", "dNB_vs_M0_hi", "dNB_vs_Frozen"
    ]].to_string(index=False), flush=True)

    # ==========================================================================
    # MODULE 3 (B1): IPW-OF-pH-TESTING SELECTION SENSITIVITY (200 FULL BOOTS)
    # ==========================================================================
    print("\n=== [3] B1: IPW-of-pH-Testing Selection Sensitivity (200 full-pipeline boots) ===", flush=True)
    ph_ipw_rows = []
    smd_frames = []
    full_smd_frames = []
    post_t0_frames = []

    # 3a. MIMIC-IV (1 hospital, n_elig=21,982, n_retested_ph=10,047)
    b_mimic = make_boot_indices(m_df, is_eicu=False, n_boot=200, seed=20261124)
    rows_m_clip, smd_m, fsmd_m, pt0_m = run_ph_ipw_block(
        m_df, "MIMIC_IV", "IPOW_x_IPW_pH_Clipped1_99", is_eicu=False,
        include_hosp_fe=False, clip_joint=True, b_idx=b_mimic, sev_aug=False
    )
    rows_m_unclip, _, _, _ = run_ph_ipw_block(
        m_df, "MIMIC_IV", "IPOW_x_IPW_pH_Unclipped", is_eicu=False,
        include_hosp_fe=False, clip_joint=False, b_idx=b_mimic, sev_aug=False
    )
    rows_m_sev, smd_m_sev, fsmd_m_sev, pt0_m_sev = run_ph_ipw_block(
        m_df, "MIMIC_IV", "IPOW_x_IPW_pH_SevAug_Clip1_99", is_eicu=False,
        include_hosp_fe=False, clip_joint=True, b_idx=b_mimic, sev_aug=True
    )
    ph_ipw_rows.extend(rows_m_clip + rows_m_unclip + rows_m_sev)
    smd_frames.extend([smd_m, smd_m_sev])
    full_smd_frames.extend([fsmd_m, fsmd_m_sev])
    post_t0_frames.extend([pt0_m, pt0_m_sev])

    # 3b. eICU-CRD full 42 hospitals
    b_eicu_all = make_boot_indices(e_df, is_eicu=True, n_boot=200, seed=20261124)
    rows_e_clin_clip, smd_e_all, fsmd_e_all, pt0_e_all = run_ph_ipw_block(
        e_df, "eICU_CRD", "IPOW_x_IPW_pH_ClinicalProp_42H_Clip1_99", is_eicu=True,
        include_hosp_fe=False, clip_joint=True, b_idx=b_eicu_all, sev_aug=False
    )
    rows_e_clin_unclip, _, _, _ = run_ph_ipw_block(
        e_df, "eICU_CRD", "IPOW_x_IPW_pH_ClinicalProp_42H_Unclipped", is_eicu=True,
        include_hosp_fe=False, clip_joint=False, b_idx=b_eicu_all, sev_aug=False
    )
    rows_e_sev_42, smd_e_sev42, fsmd_e_sev42, pt0_e_sev42 = run_ph_ipw_block(
        e_df, "eICU_CRD", "IPOW_x_IPW_pH_SevAug_42H_Clip1_99", is_eicu=True,
        include_hosp_fe=False, clip_joint=True, b_idx=b_eicu_all, sev_aug=True
    )
    ph_ipw_rows.extend(rows_e_clin_clip + rows_e_clin_unclip + rows_e_sev_42)
    smd_frames.extend([smd_e_all, smd_e_sev42])
    full_smd_frames.extend([fsmd_e_all, fsmd_e_sev42])
    post_t0_frames.extend([pt0_e_all, pt0_e_sev42])

    # 3c. eICU-CRD 35 pH-recording hospitals (positivity-respecting hospital-adjusted propensity!)
    ph_hosps_35 = set(e_df.loc[e_df["ph_last_24h"].notna(), "hospitalid"].unique())
    e_35 = e_df[e_df["hospitalid"].isin(ph_hosps_35)].copy().reset_index(drop=True)
    b_eicu_35 = make_boot_indices(e_35, is_eicu=True, n_boot=200, seed=20261124)
    rows_e_35_clip, smd_e_35, fsmd_e_35, pt0_e_35 = run_ph_ipw_block(
        e_35, "eICU_CRD", "IPOW_x_IPW_pH_HospFE_35H_Clip1_99", is_eicu=True,
        include_hosp_fe=True, clip_joint=True, b_idx=b_eicu_35, sev_aug=False
    )
    rows_e_35_sev, smd_e_35_sev, fsmd_e_35_sev, pt0_e_35_sev = run_ph_ipw_block(
        e_35, "eICU_CRD", "IPOW_x_IPW_pH_SevAug_HospFE_35H_Clip1_99", is_eicu=True,
        include_hosp_fe=True, clip_joint=True, b_idx=b_eicu_35, sev_aug=True
    )
    ph_ipw_rows.extend(rows_e_35_clip + rows_e_35_sev)
    smd_frames.extend([smd_e_35, smd_e_35_sev])
    full_smd_frames.extend([fsmd_e_35, fsmd_e_35_sev])
    post_t0_frames.extend([pt0_e_35, pt0_e_35_sev])

    ph_ipw_df = pd.DataFrame(ph_ipw_rows)
    smd_all_df = pd.concat(smd_frames, ignore_index=True)
    full_smd_all = pd.concat(full_smd_frames, ignore_index=True)
    post_t0_all = pd.concat(post_t0_frames, ignore_index=True)
    ph_ipw_df.to_csv(V4_RES / "V57_IPW_PH_TESTING_SENS.csv", index=False)
    smd_all_df.to_csv(V4_RES / "V57_IPW_PH_BALANCE_SMD.csv", index=False)
    full_smd_all.to_csv(V4_RES / "V61_IPW_PH_FULL_DERIVED_SMD.csv", index=False)
    post_t0_all.to_csv(V4_RES / "V61_IPW_PH_POSTT0_OUTCOME_AUDIT.csv", index=False)

    # Save exact pre-t0 full-row baseline balance tables for pre_lock_data_sanity_gate.py v3.0
    fsmd_m_sev[["variable", "Target_AllEligible", "Measured_pH_JointIPW", "SMD_After_JointIPW", "category"]].to_csv(
        V4_RES / "V61_GATE_TABLE1_MIMIC_SEV_IPW_SMD.csv", index=False
    )
    fsmd_e_35_sev[["variable", "Target_AllEligible", "Measured_pH_JointIPW", "SMD_After_JointIPW", "category"]].to_csv(
        V4_RES / "V61_GATE_TABLE1_EICU35_SEV_IPW_SMD.csv", index=False
    )

    print(ph_ipw_df[[
        "database", "spec", "exposure", "n_elig_pool", "n_retested_ph", "ph_propensity_AUROC",
        "joint_ESS", "joint_ESS_pct", "max_abs_SMD_before", "max_abs_SMD_after",
        "max_abs_SMD_all_baseline_derived", "aOR", "aOR_lo", "aOR_hi", "P_boot", "rd_pp"
    ]].to_string(index=False), flush=True)
    print("\nSeverity-Augmented Full-Row Baseline Derived SMD Check (max |SMD| across ALL pre-t0 rows):", flush=True)
    for lbl_s, fdf in [("MIMIC_IV SevAug", fsmd_m_sev), ("eICU_35H SevAug", fsmd_e_35_sev)]:
        top_r = fdf.sort_values("SMD_After_JointIPW", ascending=False).head(5)
        print(f"  [{lbl_s}] rows={len(fdf)} | max_abs_SMD={fdf['SMD_After_JointIPW'].max():.4f}")
        print(top_r[["variable", "category", "Target_AllEligible", "Measured_pH_JointIPW", "SMD_Before", "SMD_After_JointIPW"]].to_string(index=False))
    print("\n=== v6.1 STRENGTHENING ANALYSIS COMPLETED SUCCESSFULLY ===", flush=True)


if __name__ == "__main__":
    main()
