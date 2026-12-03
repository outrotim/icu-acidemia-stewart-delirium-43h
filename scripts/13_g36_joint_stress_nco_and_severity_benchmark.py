#!/usr/bin/env python3
"""
Paper 1 v6.1 Canonical G3.6-Adv Simultaneous Joint Bias Stress Test,
Pre-Registered Negative Control Outcome (NCO) Audit, & True ICU Severity /
39-Hospital APACHE-IV LOHO Prediction Benchmark
(`scripts/13_g36_joint_stress_nco_and_severity_benchmark.py`)

Reads ONLY canonical private cohort/severity tables:
  - revision_r3/clinical/private/{mimic,eicu}_lm24_r3.csv
  - revision_v4_mechanism/private/{mimic,eicu}_stewart_day1_v4.csv
  - revision_v4_mechanism/private/{mimic,eicu}_stay_audit_v41.csv
  - revision_v4_mechanism/private/{mimic,eicu}_day1_severity_v61.csv

Writes canonical locked CSVs to revision_v4_mechanism/results/:
  - V61_G36_JOINT_BIAS_STRESS_TEST.csv (150 full-pipeline bootstraps)
  - V61_G36_PREREGISTERED_NCO_AUDIT.csv
  - V61_G36_PREDICTION_SEVERITY_BENCHMARK.csv (500 hospital-cluster bootstraps)
  - V61_G36_EICU_LOHO_APACHE_BENCHMARK.csv (500 hospital-cluster bootstraps)
"""
import json
import math
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("PAPER1_ROOT", "."))
R3_PRIV = ROOT / "revision_r3/clinical/private"
V4_PRIV = ROOT / "revision_v4_mechanism/private"
V4_RES = ROOT / "revision_v4_mechanism/results"
LOCKED_JSON = ROOT / "results/LOCKED_ACIDOSM_CLASSIFIER_PARAMS.json"

locked = json.loads(LOCKED_JSON.read_text())
c_old = np.array(locked["scaler_center"])
s_old = np.array(locked["scaler_scale"])
m_old = np.array(locked["ranked_means"])
v_old = np.array(locked["ranked_vars"])
w_old = np.array(locked["ranked_weights"])


def score_locked_k3(df, pfx):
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
PRE_T0_STRICT_COVS = [
    "age", "female", "vent_24h", "vaso_24h", "propofol_24h", "benzo_24h", "dex_24h", "opioid_24h",
    "rass_min_24h", "n_cam_early", "log_cr_base", "base_hgb", "log_wbc_base",
]
EXP_FREE_SEVERITY_COVS = [
    "sofa_noncns_24h", "gcs_min", "map_val", "hr_val", "rr_val", "temp_val", "log_plt", "log_bili",
]
SEV_CHEM_FOR_WEIGHTS = [
    "sofa_nonbg_noncns_24h", "gcs_min", "map_val", "hr_val", "rr_val", "temp_val",
    "log_plt", "log_bili", "lm24_bun", "lm24_osm_eff", "lm24_cl",
]


def load_canonical():
    m_r3 = pd.read_csv(R3_PRIV / "mimic_lm24_r3.csv", low_memory=False)
    e_r3 = pd.read_csv(R3_PRIV / "eicu_lm24_r3.csv", low_memory=False)
    m = m_r3[(m_r3["is_neuro"] == 0) & (m_r3["hypertonic_24h"] == 0)].copy().reset_index(drop=True)
    e = e_r3[(e_r3["is_neuro"] == 0) & (e_r3["hypertonic_24h"] == 0)].copy().reset_index(drop=True)
    m["stay_id"] = m["stay_id"].astype(str)
    e["stay_id"] = e["stay_id"].astype(str)

    m_st = pd.read_csv(V4_PRIV / "mimic_stewart_day1_v4.csv", low_memory=False); m_st["stay_id"] = m_st["stay_id"].astype(str)
    e_st = pd.read_csv(V4_PRIV / "eicu_stewart_day1_v4.csv", low_memory=False); e_st["stay_id"] = e_st["stay_id"].astype(str)
    m_sa = pd.read_csv(V4_PRIV / "mimic_stay_audit_v41.csv", low_memory=False); m_sa["stay_id"] = m_sa["stay_id"].astype(str)
    e_sa = pd.read_csv(V4_PRIV / "eicu_stay_audit_v41.csv", low_memory=False); e_sa["stay_id"] = e_sa["stay_id"].astype(str)
    m_sv = pd.read_csv(V4_PRIV / "mimic_day1_severity_v61.csv", low_memory=False); m_sv["stay_id"] = m_sv["stay_id"].astype(str)
    e_sv = pd.read_csv(V4_PRIV / "eicu_day1_severity_v61.csv", low_memory=False); e_sv["stay_id"] = e_sv["stay_id"].astype(str)

    m_sv = m_sv[[c for c in m_sv.columns if c == "stay_id" or c not in m.columns]]
    e_sv = e_sv[[c for c in e_sv.columns if c == "stay_id" or c not in e.columns]]
    m = m.merge(m_st, on="stay_id", how="left", validate="one_to_one")
    m = m.merge(m_sa, on="stay_id", how="left", validate="one_to_one")
    m = m.merge(m_sv, on="stay_id", how="left", validate="one_to_one")

    e = e.merge(e_st, on="stay_id", how="left", validate="one_to_one")
    e = e.merge(e_sa, on="stay_id", how="left", validate="one_to_one")
    e = e.merge(e_sv, on="stay_id", how="left", validate="one_to_one")

    for d in (m, e):
        d["endo_base"] = score_locked_k3(d, "base")
        d["endo_lm24"] = score_locked_k3(d, "lm24")
        d["is_e2"] = np.where(d["endo_lm24"].isin([0, 2]), (d["endo_lm24"] == 2).astype(float), np.nan)
        d["log_cr_base"] = np.log1p(d["base_cr"].clip(0.1, 20.0))
        d["log_wbc_base"] = np.log1p(d["base_wbc"].clip(0.2, 100.0))
        d["log_bun_24h"] = np.log1p(d["lm24_bun"].clip(1.0, 250.0))
        d["log_lac_any"] = np.log1p(d["lac_any_m24_24h"].clip(0.1, 30.0))
        d["log_bili"] = np.log1p(d["bili_val"].clip(0.0, 50.0))
        d["log_plt"] = np.log1p(d["plt_val"].clip(1.0, 1500.0))
        d["acidemia_ph735"] = np.where(d["ph_last_24h"].notna(), (d["ph_last_24h"] < 7.35).astype(float), np.nan)
        d["acidemia_avail24"] = np.where(d["ph_last_24h_avail24"].notna(), (d["ph_last_24h_avail24"] < 7.35).astype(float), np.nan)
        d["ton_high"] = np.where(d["lm24_osm_eff"].notna(), (d["lm24_osm_eff"] > 290.0).astype(float), np.nan)
        d["ton_high_vs_ref"] = np.where(
            d["lm24_osm_eff"].notna() & ((d["lm24_osm_eff"] > 290.0) | ((d["lm24_osm_eff"] >= 275.0) & (d["lm24_osm_eff"] <= 290.0))),
            (d["lm24_osm_eff"] > 290.0).astype(float),
            np.nan,
        )
        d["hypercl_lowsid"] = np.where(
            d["cl_corr"].notna() & d["lm24_bicarb"].notna(),
            ((d["cl_corr"] >= 110.0) & (d["lm24_bicarb"] < 22.0)).astype(float),
            np.nan,
        )
        d["hypoalb_30"] = np.where(d["alb_m24_24h"].notna(), (d["alb_m24_24h"] < 3.0).astype(float), np.nan)
    return m, e


def fit_obs_weights(df, is_eicu=False, sev_aug=False, strict_pre_t0=False):
    if strict_pre_t0 and (not is_eicu):
        base_covs = list(PRE_T0_STRICT_COVS)
    elif strict_pre_t0 and is_eicu:
        base_covs = list(PRE_T0_STRICT_COVS) + ["comorb_dm", "comorb_ckd", "comorb_hf", "comorb_liver", "comorb_dementia", "comorb_alcohol"]
    else:
        base_covs = list(OBS_COVS)
    cov_list = list(dict.fromkeys(base_covs + (SEV_CHEM_FOR_WEIGHTS if sev_aug else [])))
    cov_list = [c for c in cov_list if c in df.columns]
    Xo = df[cov_list].copy()
    for c in Xo.columns:
        Xo[c] = Xo[c].fillna(Xo[c].median())
    Xo = (Xo.astype(float) - Xo.mean()) / Xo.std().replace(0, 1.0)
    if not strict_pre_t0:
        ph_d = pd.DataFrame(index=df.index)
        for pc in ("endo_base", "endo_lm24"):
            for kv in (1, 2):
                ph_d[f"{pc}_{kv}"] = (df[pc] == kv).astype(float)
            ph_d[f"{pc}_na"] = df[pc].isna().astype(float)
        Xo = pd.concat([Xo, ph_d], axis=1)
    if is_eicu:
        hd = pd.get_dummies(df["hospitalid"].astype(str), prefix="h", drop_first=True, dtype=float)
        Xo = pd.concat([Xo.reset_index(drop=True), hd.reset_index(drop=True)], axis=1)
    yo = df["post24_valid_cam"].astype(int).values
    po = np.clip(LogisticRegression(C=1.0, max_iter=1500).fit(Xo.values, yo).predict_proba(Xo.values)[:, 1], 0.05, 0.995)
    return np.where(yo == 1, float(yo.mean()) / po, 0.0)


def fit_ph_weights(df, is_eicu=False, include_hosp_fe=False, sev_aug=True, strict_pre_t0=False):
    if strict_pre_t0 and (not is_eicu):
        base_covs = list(PRE_T0_STRICT_COVS)
    elif strict_pre_t0 and is_eicu:
        base_covs = list(PRE_T0_STRICT_COVS) + ["comorb_dm", "comorb_ckd", "comorb_hf", "comorb_liver", "comorb_dementia", "comorb_alcohol"]
    else:
        base_covs = list(OUT_COVS) + ["n_cam_early"]
    cov_list = list(dict.fromkeys(base_covs + (SEV_CHEM_FOR_WEIGHTS if sev_aug else [])))
    cov_list = [c for c in cov_list if c in df.columns]
    X = df[cov_list].copy()
    for c in X.columns:
        X[c] = X[c].fillna(X[c].median())
    if not strict_pre_t0:
        for col in ("endo_base", "endo_lm24"):
            for k in (1, 2):
                X[f"{col}_{k}"] = (df[col] == k).astype(float)
    if is_eicu and include_hosp_fe:
        hd = pd.get_dummies(df["hospitalid"].astype(str), prefix="h", drop_first=True, dtype=float)
        X = pd.concat([X.reset_index(drop=True), hd.reset_index(drop=True)], axis=1)
    y = df["ph_last_24h"].notna().astype(int).values
    Xs = StandardScaler().fit_transform(X.values)
    p = np.clip(LogisticRegression(C=1.0, max_iter=1500).fit(Xs, y).predict_proba(Xs)[:, 1], 0.05, 0.995)
    return float(y.mean()) / p


def fit_stress_glm(df, exp_col, scale, cov_cols, is_eicu, use_hosp_fe=False, use_unit_fe=False,
                   weight_mode="ipow", mask_extra=None, outcome_col="evaluable_delirium", do_boot=True, n_boot=150, strict_pre_t0=False):
    def _one(d_in):
        if weight_mode == "ipow":
            w = fit_obs_weights(d_in, is_eicu=is_eicu, sev_aug=False, strict_pre_t0=strict_pre_t0)
        elif weight_mode == "ipow_sev":
            w = fit_obs_weights(d_in, is_eicu=is_eicu, sev_aug=True, strict_pre_t0=strict_pre_t0)
        elif weight_mode == "joint_ipow_ph_sev":
            w1 = fit_obs_weights(d_in, is_eicu=is_eicu, sev_aug=True, strict_pre_t0=strict_pre_t0)
            w2 = fit_ph_weights(d_in, is_eicu=is_eicu, include_hosp_fe=(is_eicu and use_hosp_fe), sev_aug=True, strict_pre_t0=strict_pre_t0)
            w = w1 * w2
        elif weight_mode == "unweighted":
            w = np.ones(len(d_in))
        d = d_in.copy()
        d["_w"] = w
        msk = (d["post24_valid_cam"] == 1) & d[outcome_col].notna() & d[exp_col].notna()
        if mask_extra is not None:
            msk = msk & mask_extra(d)
        sub = d.loc[msk].copy()
        if len(sub) < 60 or sub[outcome_col].sum() < 15:
            return None
        wt = sub["_w"].values.astype(float)
        if "joint" in weight_mode:
            wt = np.clip(wt, *np.percentile(wt, [1.0, 99.0]))
        wt = wt / wt.mean()
        cv = []
        for c in cov_cols:
            if c in sub.columns and c != exp_col:
                if sub[c].isna().any():
                    sub[c] = sub[c].fillna(sub[c].median())
                if sub[c].nunique() > 1:
                    cv.append(c)
        X_parts = [pd.DataFrame({"_x": sub[exp_col].astype(float) / scale}, index=sub.index), sub[cv].astype(float)]
        if is_eicu and use_hosp_fe:
            h_ev = sub.groupby("hospitalid")[outcome_col].sum()
            h_nv = sub.groupby("hospitalid")[outcome_col].count() - h_ev
            good_h = set(h_ev[(h_ev >= 2) & (h_nv >= 2)].index)
            h_cat = sub["hospitalid"].where(sub["hospitalid"].isin(good_h), -999).astype(str)
            if h_cat.nunique() > 1:
                X_parts.append(pd.get_dummies(h_cat, prefix="hfe", drop_first=True, dtype=float))
        if (not is_eicu) and use_unit_fe:
            ucol = "first_careunit" if "first_careunit" in sub.columns else ("careunit" if "careunit" in sub.columns else None)
            if ucol is not None:
                uc = sub[ucol].fillna("UNK").astype(str)
                if uc.nunique() > 1:
                    X_parts.append(pd.get_dummies(uc, prefix="ufe", drop_first=True, dtype=float))
        X = sm.add_constant(pd.concat(X_parts, axis=1), has_constant="add")
        y = sub[outcome_col].astype(float).values
        try:
            fit = sm.GLM(y, X, family=sm.families.Binomial(), var_weights=wt).fit()
            b = float(fit.params["_x"])
            if not np.isfinite(b) or abs(b) > 8.0:
                return None
            return b, len(sub), int(y.sum()), float(fit.bse["_x"])
        except Exception:
            return None

    pt = _one(df)
    if pt is None:
        return None
    b_pt, n_pt, ev_pt, se_asym = pt
    if not do_boot:
        return {
            "n": n_pt, "events": ev_pt,
            "aOR": round(math.exp(b_pt), 6),
            "lo": round(math.exp(b_pt - 1.96 * se_asym), 6),
            "hi": round(math.exp(b_pt + 1.96 * se_asym), 6),
            "P": float(f"{2 * (1 - stats.norm.cdf(abs(b_pt / se_asym))):.4g}"),
            "boot_ok": 0,
        }
    rng = np.random.default_rng(20261202)
    bs = []
    if is_eicu:
        uh = df["hospitalid"].unique()
        hmap = {h: np.where(df["hospitalid"].values == h)[0] for h in uh}
    for _ in range(n_boot):
        idx = np.concatenate([hmap[h] for h in rng.choice(uh, size=len(uh), replace=True)]) if is_eicu else rng.integers(0, len(df), size=len(df))
        r = _one(df.iloc[idx].reset_index(drop=True))
        if r is not None:
            bs.append(r[0])
    arr = np.array(bs)
    se_b = float(np.std(arr, ddof=1)) if len(arr) > 5 else se_asym
    lo, hi = (float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))) if len(arr) > 5 else (b_pt - 1.96 * se_asym, b_pt + 1.96 * se_asym)
    pv = float(2 * (1 - stats.norm.cdf(abs(b_pt / se_b)))) if se_b > 0 else np.nan
    return {
        "n": n_pt, "events": ev_pt,
        "aOR": round(math.exp(b_pt), 6),
        "lo": round(math.exp(lo), 6),
        "hi": round(math.exp(hi), 6),
        "P": float(f"{pv:.4g}"),
        "boot_ok": len(arr),
    }


def net_benefit(y, p, pt):
    pred = (p >= pt)
    return float(np.sum(pred & (y == 1)) / len(y) - (np.sum(pred & (y == 0)) / len(y)) * (pt / (1.0 - pt)))


def cal_metrics(y, p):
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1.0 - np.clip(p, 1e-6, 1 - 1e-6)))
    slope = float(sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1])
    citl = float(sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit().params[0])
    return citl, slope


def harrell_c_index(time_arr, event_arr, risk_arr):
    t = np.asarray(time_arr, dtype=float)
    ev = np.asarray(event_arr, dtype=int)
    r = np.asarray(risk_arr, dtype=float)
    ev_idx = np.where(ev == 1)[0]
    conc = 0.0
    comp = 0.0
    for i in ev_idx:
        m_comp = (t > t[i]) | ((t == t[i]) & (ev == 0))
        comp += np.sum(m_comp)
        conc += np.sum(m_comp & (r[i] > r)) + 0.5 * np.sum(m_comp & (r[i] == r))
    return float(conc / comp) if comp > 0 else np.nan


def main():
    print("=== [13] Loading canonical v6.1 cohorts & Day-1 severity tables ===", flush=True)
    m_df, e_df = load_canonical()
    print(f"MIMIC-IV n={len(m_df):,} (comorb_liver={int(m_df['comorb_liver'].sum())}, comorb_alcohol={int(m_df['comorb_alcohol'].sum())})", flush=True)
    print(f"eICU-CRD n={len(e_df):,} (comorb_liver={int(e_df['comorb_liver'].sum())}, comorb_alcohol={int(e_df['comorb_alcohol'].sum())})", flush=True)
    assert int(e_df["comorb_alcohol"].sum()) > 50, "eICU comorb_alcohol still degenerate!"

    # ==========================================================================
    # PART 1: SIMULTANEOUS JOINT BIAS STRESS TEST (150 FULL-PIPELINE BOOTS)
    # ==========================================================================
    print("\n=== [13.1] Simultaneous Joint Bias Stress Test (150 full-pipeline bootstraps) ===", flush=True)
    stress_rows = []
    for db_lbl, df, is_e in [("MIMIC_IV", m_df, False), ("eICU_CRD", e_df, True)]:
        e_pre_comorbs = ["comorb_dm", "comorb_ckd", "comorb_hf", "comorb_liver", "comorb_dementia", "comorb_alcohol"] if is_e else []
        s3_covs = PRE_T0_STRICT_COVS + EXP_FREE_SEVERITY_COVS + e_pre_comorbs
        s4_covs = s3_covs + (["apache_score", "aps_score"] if is_e else ["sofa_24h"])

        specs_to_run = [
            ("S0_Primary_IPOW_CleanComorbs",   "acidemia_ph735", 1.0, OUT_COVS, False, False, "ipow", None),
            ("S1_Add_HospOrUnit_FE",           "acidemia_ph735", 1.0, OUT_COVS, is_e, not is_e, "ipow", None),
            ("S2_StrictPreT0_Plus_FE",         "acidemia_ph735", 1.0, PRE_T0_STRICT_COVS + e_pre_comorbs, is_e, not is_e, "ipow", None),
            ("S3_JOINT_FullBias_IPOW",         "acidemia_ph735", 1.0, s3_covs, is_e, not is_e, "ipow_sev", None),
            ("S3b_JOINT_FullBias_SevJointIPW", "acidemia_ph735", 1.0, s3_covs, is_e, not is_e, "joint_ipow_ph_sev", None),
            ("S3c_JOINT_RealTime24h_IPOW",     "acidemia_avail24", 1.0, s3_covs, is_e, not is_e, "ipow_sev", None),
            ("S4_ULTRA_OverAdj_APACHE_SOFA",   "acidemia_ph735", 1.0, s4_covs, is_e, not is_e, "ipow_sev", None),
            # Continuous pH (-0.10)
            ("S0_Primary_IPOW_CleanComorbs",   "ph_last_24h", -0.10, OUT_COVS, False, False, "ipow", None),
            ("S3_JOINT_FullBias_IPOW",         "ph_last_24h", -0.10, s3_covs, is_e, not is_e, "ipow_sev", None),
            ("S3b_JOINT_FullBias_SevJointIPW", "ph_last_24h", -0.10, s3_covs, is_e, not is_e, "joint_ipow_ph_sev", None),
            ("S4_ULTRA_OverAdj_APACHE_SOFA",   "ph_last_24h", -0.10, s4_covs, is_e, not is_e, "ipow_sev", None),
            # Effective Hypertonicity >290 vs 275-290 mOsm/L (pruned weak branch)
            ("S0_Primary_IPOW_CleanComorbs",   "ton_high_vs_ref", 1.0, OUT_COVS, False, False, "ipow", None),
            ("S1_Add_HospOrUnit_FE",           "ton_high_vs_ref", 1.0, OUT_COVS, is_e, not is_e, "ipow", None),
            ("S3_JOINT_FullBias_IPOW",         "ton_high_vs_ref", 1.0, s3_covs, is_e, not is_e, "ipow_sev", None),
            ("S4_ULTRA_OverAdj_APACHE_SOFA",   "ton_high_vs_ref", 1.0, s4_covs, is_e, not is_e, "ipow_sev", None),
            # ACAG (+4 mmol/L)
            ("S0_Primary_IPOW_CleanComorbs",   "acag", 4.0, OUT_COVS, False, False, "ipow", None),
            ("S3_JOINT_FullBias_IPOW",         "acag", 4.0, s3_covs, is_e, not is_e, "ipow_sev", None),
            # Hyperchloremic low-SID proxy (confirmed null)
            ("S0_Primary_IPOW_CleanComorbs",   "hypercl_lowsid", 1.0, OUT_COVS, False, False, "ipow", None),
            ("S3_JOINT_FullBias_IPOW",         "hypercl_lowsid", 1.0, s3_covs, is_e, not is_e, "ipow_sev", None),
            # Composite E2 vs E0
            ("S0_Primary_IPOW_CleanComorbs",   "is_e2", 1.0, OUT_COVS, False, False, "ipow", None),
            ("S3_JOINT_FullBias_IPOW",         "is_e2", 1.0, s3_covs, is_e, not is_e, "ipow_sev", None),
        ]
        for snm, ecol, sc, cv, hfe, ufe, wm, mex in specs_to_run:
            strict_w = snm.startswith(("S2_", "S3", "S4_"))
            res = fit_stress_glm(df, ecol, sc, cv, is_e, use_hosp_fe=hfe, use_unit_fe=ufe,
                                 weight_mode=wm, mask_extra=mex, do_boot=True, n_boot=150, strict_pre_t0=strict_w)
            if res is not None:
                stress_rows.append({"database": db_lbl, "exposure": ecol, "stress_spec": snm, **res})
                print(f"  {db_lbl:8s} | {ecol:16s} | {snm:31s} | n={res['n']:5d} ev={res['events']:4d} | aOR={res['aOR']:.3f} ({res['lo']:.3f}-{res['hi']:.3f}) P={res['P']} [{res['boot_ok']}]", flush=True)

    # eICU 35-hospital positivity-preserving + Hospital FE + Severity-Augmented Joint IPW!
    ph35 = set(e_df.loc[e_df["ph_last_24h"].notna(), "hospitalid"].unique())
    e35 = e_df[e_df["hospitalid"].isin(ph35)].copy().reset_index(drop=True)
    e_s3_covs = PRE_T0_STRICT_COVS + EXP_FREE_SEVERITY_COVS + ["comorb_dm", "comorb_ckd", "comorb_hf", "comorb_liver", "comorb_dementia", "comorb_alcohol"]
    for ecol, sc in [("acidemia_ph735", 1.0), ("ph_last_24h", -0.10)]:
        r35 = fit_stress_glm(e35, ecol, sc, e_s3_covs, True, use_hosp_fe=True, weight_mode="joint_ipow_ph_sev", do_boot=True, n_boot=150, strict_pre_t0=True)
        if r35:
            stress_rows.append({"database": "eICU_35H", "exposure": ecol, "stress_spec": "S3b_JOINT_35H_HospFE_SevJointIPW", **r35})
            print(f"  {'eICU_35H':8s} | {ecol:16s} | {'S3b_JOINT_35H_HospFE_SevJointIPW':31s} | n={r35['n']:5d} ev={r35['events']:4d} | aOR={r35['aOR']:.3f} ({r35['lo']:.3f}-{r35['hi']:.3f}) P={r35['P']} [{r35['boot_ok']}]", flush=True)

    # eICU PaO2 >= 60 mmHg arterial proxy under S3_JOINT
    r_art = fit_stress_glm(e_df, "acidemia_ph735", 1.0, e_s3_covs, True, use_hosp_fe=True, weight_mode="ipow_sev",
                           mask_extra=lambda d: d["pao2_val"] >= 60, do_boot=True, n_boot=150, strict_pre_t0=True)
    if r_art:
        stress_rows.append({"database": "eICU_CRD", "exposure": "acidemia_ph735", "stress_spec": "S3_JOINT_LikelyArterial_PaO2ge60", **r_art})
        print(f"  {'eICU_CRD':8s} | {'acidemia_ph735':16s} | {'S3_JOINT_LikelyArterial_PaO2ge60':31s} | n={r_art['n']:5d} ev={r_art['events']:4d} | aOR={r_art['aOR']:.3f} ({r_art['lo']:.3f}-{r_art['hi']:.3f}) P={r_art['P']} [{r_art['boot_ok']}]", flush=True)

    pd.DataFrame(stress_rows).to_csv(V4_RES / "V61_G36_JOINT_BIAS_STRESS_TEST.csv", index=False)

    # ==========================================================================
    # PART 2: ALL EVALUABLE CHRONIC NEGATIVE CONTROL OUTCOMES (SAP + EXTRACTED)
    # ==========================================================================
    print("\n=== [13.2] Chronic Negative Control Outcomes (All 9 Evaluable SAP + Extracted NCOs) ===", flush=True)
    nco_rows = []
    for db_lbl, df, is_e, ncos in [
        ("MIMIC_IV", m_df, False, ["nc_hypothyroid", "nc_gerd", "nc_bph", "nc_oa", "nc_eye", "nc_hear", "nc_gout", "nc_rhin"]),
        ("eICU_CRD", e_df, True, ["nc_hypothyroid", "nc_gerd"]),
    ]:
        e_pre = ["comorb_dm", "comorb_ckd", "comorb_hf", "comorb_liver", "comorb_dementia", "comorb_alcohol"] if is_e else []
        s3_cv = PRE_T0_STRICT_COVS + EXP_FREE_SEVERITY_COVS + e_pre
        for nco in ncos:
            if nco not in df.columns:
                continue
            for ecol in ["acidemia_ph735", "ton_high_vs_ref", "is_e2"]:
                r_nco = fit_stress_glm(df, ecol, 1.0, s3_cv, is_e, use_hosp_fe=is_e, use_unit_fe=(not is_e),
                                       weight_mode="unweighted", outcome_col=nco, do_boot=False)
                if r_nco:
                    nco_rows.append({"database": db_lbl, "nco": nco, "exposure": ecol, "adj_spec": "S3_JOINT_Covs", **r_nco})
                    print(f"  NCO | {db_lbl:8s} | {nco:15s} | {ecol:15s} | n={r_nco['n']:5d} ev={r_nco['events']:4d} | aOR={r_nco['aOR']:.3f} ({r_nco['lo']:.3f}-{r_nco['hi']:.3f}) P={r_nco['P']}", flush=True)
    pd.DataFrame(nco_rows).to_csv(V4_RES / "V61_G36_PREREGISTERED_NCO_AUDIT.csv", index=False)

    # ==========================================================================
    # PART 3: FROZEN MIMIC -> eICU TRUE ICU SEVERITY BENCHMARK (500 BOOTS)
    # ==========================================================================
    print("\n=== [13.3] Frozen MIMIC -> eICU Benchmark vs True ICU Severity (500 hospital boots) ===", flush=True)
    m_all = m_df[m_df["post24_valid_cam"] == 1].copy().reset_index(drop=True)
    e_all = e_df[e_df["post24_valid_cam"] == 1].copy().reset_index(drop=True)

    ROUT_VALS = ["ph_last_24h", "log_lac_any", "log_bun_24h"]
    STEW_VALS = ["ph_last_24h", "log_lac_any", "log_bun_24h", "acag", "alb_m24_24h", "sid_elec", "lm24_osm_eff"]
    LM_BASE = ["age", "female", "vent_24h", "vaso_24h", "propofol_24h", "benzo_24h", "dex_24h", "opioid_24h",
               "rass_min_24h", "log_cr_base", "base_hgb", "log_wbc_base"]
    SEV_BASE = ["sofa_noncns_24h", "gcs_min", "map_val", "hr_val", "rr_val", "temp_val", "log_plt", "log_bili"]
    ALL_IMP = list(dict.fromkeys(LM_BASE + SEV_BASE + STEW_VALS))

    meds_m = {c: float(m_all[c].median()) for c in ALL_IMP}
    for dd in (m_all, e_all):
        for c in ALL_IMP:
            dd[c + "_imp"] = dd[c].fillna(meds_m[c])

    LM_I = [c + "_imp" for c in LM_BASE]
    SEV_I = [c + "_imp" for c in SEV_BASE]
    ROUT_I = [c + "_imp" for c in ROUT_VALS]
    STEW_I = [c + "_imp" for c in STEW_VALS]

    BENCH_SPECS = [
        ("B0_Paper_M0_12Cov",             LM_I),
        ("B1_Paper_M1_Routine3",          LM_I + ROUT_I),
        ("B2_Paper_M2_7Analyte",          LM_I + STEW_I),
        ("S0_TrueSeverity_SOFA_Vitals",   LM_I + SEV_I),
        ("S1_TrueSeverity_Plus_Routine3", LM_I + SEV_I + ROUT_I),
        ("S2_TrueSeverity_Plus_7Analyte", LM_I + SEV_I + STEW_I),
        ("Simple_Age_SOFA_RASS_Vent",     ["age_imp", "sofa_noncns_24h_imp", "gcs_min_imp", "rass_min_24h_imp", "vent_24h_imp", "vaso_24h_imp"]),
        ("Simple_Plus_Routine3",          ["age_imp", "sofa_noncns_24h_imp", "gcs_min_imp", "rass_min_24h_imp", "vent_24h_imp", "vaso_24h_imp"] + ROUT_I),
    ]

    ym = m_all["evaluable_delirium"].astype(int).values
    ye = e_all["evaluable_delirium"].astype(int).values
    hosps_e = e_all["hospitalid"].values
    uh_e = np.unique(hosps_e)

    pe_bench, pm_bench = {}, {}
    for mnm, cols in BENCH_SPECS:
        Xm = sm.add_constant(m_all[cols].astype(float))
        Xe = sm.add_constant(e_all[cols].astype(float), has_constant="add")
        fit = sm.Logit(ym, Xm).fit(disp=False)
        pm_bench[mnm] = fit.predict(Xm).values
        pe_bench[mnm] = fit.predict(Xe).values

    e_t_cs = np.minimum(np.minimum(168.0, e_all["los_m"].astype(float) / 60.0), e_all["first_pos_icu_h"].fillna(999.0).values) - 24.0
    e_ev1 = ((e_all["first_pos_icu_h"].notna()) & (e_all["first_pos_icu_h"] < np.minimum(168.0, e_all["los_m"].astype(float) / 60.0))).astype(int).values

    bench_rows = []
    for sub_lbl, mask_e in [("All_Retested_eICU_5350", np.ones(len(e_all), dtype=bool)), ("Measured_pH_eICU_1799", e_all["ph_last_24h"].notna().values)]:
        idx = np.where(mask_e)[0]
        ys, ts, evs = ye[idx], e_t_cs[idx], e_ev1[idx]
        hs = hosps_e[idx]
        uhs = np.unique(hs)
        hm = {h: np.where(hs == h)[0] for h in uhs}
        rng = np.random.default_rng(20261202)
        b_idx_list = [np.concatenate([hm[h] for h in rng.choice(uhs, size=len(uhs), replace=True)]) for _ in range(500)]

        auc_b0 = roc_auc_score(ys, pe_bench["B0_Paper_M0_12Cov"][idx])
        auc_s0 = roc_auc_score(ys, pe_bench["S0_TrueSeverity_SOFA_Vitals"][idx])
        c_s0 = harrell_c_index(ts, evs, pe_bench["S0_TrueSeverity_SOFA_Vitals"][idx])
        for mnm, _ in BENCH_SPECS:
            ps = pe_bench[mnm][idx]
            au = roc_auc_score(ys, ps)
            br = brier_score_loss(ys, ps)
            ci, sl = cal_metrics(ys, ps)
            cidx = harrell_c_index(ts, evs, ps)
            nb15 = net_benefit(ys, ps, 0.15)
            nb20 = net_benefit(ys, ps, 0.20)
            d_s0_b = [roc_auc_score(ys[bi], ps[bi]) - roc_auc_score(ys[bi], pe_bench["S0_TrueSeverity_SOFA_Vitals"][idx][bi]) for bi in b_idx_list if ys[bi].sum() >= 10]
            bench_rows.append({
                "eval_subset": sub_lbl, "model": mnm, "n": len(ys), "events": int(ys.sum()),
                "MIMIC_AUROC": round(roc_auc_score(ym, pm_bench[mnm]), 4),
                "eICU_AUROC": round(au, 4),
                "dAUC_vs_PaperM0": round(au - auc_b0, 4),
                "dAUC_vs_TrueSevS0": round(au - auc_s0, 4),
                "dAUC_vs_TrueSevS0_lo": round(float(np.percentile(d_s0_b, 2.5)), 4),
                "dAUC_vs_TrueSevS0_hi": round(float(np.percentile(d_s0_b, 97.5)), 4),
                "eICU_Cindex": round(cidx, 4),
                "dCindex_vs_TrueSevS0": round(cidx - c_s0, 4),
                "eICU_Brier": round(br, 5), "eICU_CITL": round(ci, 3), "eICU_Slope": round(sl, 3),
                "NB_15pct_Frozen": round(nb15, 5), "NB_20pct_Frozen": round(nb20, 5),
            })
    bench_df = pd.DataFrame(bench_rows)
    bench_df.to_csv(V4_RES / "V61_G36_PREDICTION_SEVERITY_BENCHMARK.csv", index=False)
    print(bench_df[["eval_subset", "model", "eICU_AUROC", "dAUC_vs_TrueSevS0", "dAUC_vs_TrueSevS0_lo", "dAUC_vs_TrueSevS0_hi", "eICU_Cindex", "eICU_Brier", "eICU_Slope"]].to_string(index=False), flush=True)

    # ==========================================================================
    # PART 4: 39-HOSPITAL LEAVE-ONE-HOSPITAL-OUT (LOHO) CV WITH APACHE-IV / APS
    # Strictly inside-fold training-hospital median imputation (ZERO fold leakage)
    # ==========================================================================
    print("\n=== [13.4] 39-Hospital LOHO Benchmark with APACHE-IV / APS (strict train-fold imputation, 500 hospital boots) ===", flush=True)
    e_loho = e_all.copy()
    LOHO_RAW_SPECS = [
        ("L0_Age_APACHE_RASS_Vent",       ["age", "apache_score", "aps_score", "rass_min_24h", "vent_24h", "vaso_24h"]),
        ("L1_Paper_M0_12Cov",             LM_BASE),
        ("L2_Paper_M1_Routine3",          LM_BASE + ROUT_VALS),
        ("L3_Paper_M2_7Analyte",          LM_BASE + STEW_VALS),
        ("L4_APACHE_FullClin_Base",       LM_BASE + SEV_BASE + ["apache_score", "aps_score"]),
        ("L5_APACHE_FullClin_Plus_Rout3", LM_BASE + SEV_BASE + ["apache_score", "aps_score"] + ROUT_VALS),
        ("L6_APACHE_FullClin_Plus_7Chem", LM_BASE + SEV_BASE + ["apache_score", "aps_score"] + STEW_VALS),
    ]
    loho_all_raw = list(dict.fromkeys(LM_BASE + SEV_BASE + STEW_VALS + ["apache_score", "aps_score"]))
    loho_preds = {mnm: np.zeros(len(e_loho)) for mnm, _ in LOHO_RAW_SPECS}
    for h in uh_e:
        te = (hosps_e == h)
        tr = ~te
        tr_meds = {c: float(e_loho.loc[tr, c].median()) for c in loho_all_raw}
        df_tr = pd.DataFrame({c: e_loho.loc[tr, c].fillna(tr_meds[c]).astype(float) for c in loho_all_raw}, index=e_loho.index[tr])
        df_te = pd.DataFrame({c: e_loho.loc[te, c].fillna(tr_meds[c]).astype(float) for c in loho_all_raw}, index=e_loho.index[te])
        for mnm, cols in LOHO_RAW_SPECS:
            Xtr = sm.add_constant(df_tr[cols], has_constant="add")
            Xte = sm.add_constant(df_te[cols], has_constant="add")
            fit = sm.Logit(ye[tr], Xtr).fit(disp=False)
            loho_preds[mnm][te] = fit.predict(Xte).values

    LOHO_SPECS = LOHO_RAW_SPECS

    loho_rows = []
    for sub_lbl, mask_e in [("All_39H_eICU_5350", np.ones(len(e_loho), dtype=bool)), ("Measured_pH_35H_1799", e_loho["ph_last_24h"].notna().values)]:
        idx = np.where(mask_e)[0]
        ys, ts, evs = ye[idx], e_t_cs[idx], e_ev1[idx]
        hs = hosps_e[idx]
        uhs = np.unique(hs)
        hm = {h: np.where(hs == h)[0] for h in uhs}
        rng = np.random.default_rng(20261202)
        b_idx_list = [np.concatenate([hm[h] for h in rng.choice(uhs, size=len(uhs), replace=True)]) for _ in range(500)]

        auc_l4 = roc_auc_score(ys, loho_preds["L4_APACHE_FullClin_Base"][idx])
        auc_l5 = roc_auc_score(ys, loho_preds["L5_APACHE_FullClin_Plus_Rout3"][idx])
        nb15_l4 = net_benefit(ys, loho_preds["L4_APACHE_FullClin_Base"][idx], 0.15)
        nb20_l4 = net_benefit(ys, loho_preds["L4_APACHE_FullClin_Base"][idx], 0.20)
        for mnm, _ in LOHO_SPECS:
            ps = loho_preds[mnm][idx]
            au = roc_auc_score(ys, ps)
            br = brier_score_loss(ys, ps)
            ci, sl = cal_metrics(ys, ps)
            cidx = harrell_c_index(ts, evs, ps)
            nb15 = net_benefit(ys, ps, 0.15)
            nb20 = net_benefit(ys, ps, 0.20)
            d_l4_b = [roc_auc_score(ys[bi], ps[bi]) - roc_auc_score(ys[bi], loho_preds["L4_APACHE_FullClin_Base"][idx][bi]) for bi in b_idx_list if ys[bi].sum() >= 10]
            d_l5_b = [roc_auc_score(ys[bi], ps[bi]) - roc_auc_score(ys[bi], loho_preds["L5_APACHE_FullClin_Plus_Rout3"][idx][bi]) for bi in b_idx_list if ys[bi].sum() >= 10]
            dnb15_b = [net_benefit(ys[bi], ps[bi], 0.15) - net_benefit(ys[bi], loho_preds["L4_APACHE_FullClin_Base"][idx][bi], 0.15) for bi in b_idx_list if ys[bi].sum() >= 10]
            h_aucs = [roc_auc_score(ys[hm[h]], ps[hm[h]]) for h in uhs if len(hm[h]) >= 30 and ys[hm[h]].sum() >= 10 and (len(hm[h]) - ys[hm[h]].sum()) >= 10]
            loho_rows.append({
                "eval_subset": sub_lbl, "model": mnm, "n": len(ys), "events": int(ys.sum()),
                "LOHO_Pooled_AUROC": round(au, 6),
                "LOHO_MedHosp_AUROC": round(float(np.median(h_aucs)), 6) if h_aucs else np.nan,
                "dAUC_vs_APACHE_Base": round(au - auc_l4, 6),
                "dAUC_vs_APACHE_lo": round(float(np.percentile(d_l4_b, 2.5)), 6),
                "dAUC_vs_APACHE_hi": round(float(np.percentile(d_l4_b, 97.5)), 6),
                "dAUC_vs_Rout3_L5": round(au - auc_l5, 6),
                "dAUC_vs_Rout3_lo": round(float(np.percentile(d_l5_b, 2.5)), 6),
                "dAUC_vs_Rout3_hi": round(float(np.percentile(d_l5_b, 97.5)), 6),
                "LOHO_Cindex": round(cidx, 4),
                "LOHO_Brier": round(br, 5), "LOHO_CITL": round(ci, 3), "LOHO_Slope": round(sl, 3),
                "dNB15_vs_APACHE": round(nb15 - nb15_l4, 5),
                "dNB15_lo": round(float(np.percentile(dnb15_b, 2.5)), 5),
                "dNB15_hi": round(float(np.percentile(dnb15_b, 97.5)), 5),
                "dNB20_vs_APACHE": round(nb20 - nb20_l4, 5),
            })
    loho_df = pd.DataFrame(loho_rows)
    loho_df.to_csv(V4_RES / "V61_G36_EICU_LOHO_APACHE_BENCHMARK.csv", index=False)
    print(loho_df[["eval_subset", "model", "LOHO_Pooled_AUROC", "LOHO_MedHosp_AUROC", "dAUC_vs_APACHE_Base", "dAUC_vs_APACHE_lo", "dAUC_vs_APACHE_hi", "LOHO_Brier", "dNB15_vs_APACHE", "dNB15_lo", "dNB15_hi"]].to_string(index=False), flush=True)
    print("\n=== [13] G3.6-ADV CANONICAL SUITE COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
