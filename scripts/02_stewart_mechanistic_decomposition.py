import os
#!/usr/bin/env python3
"""
Paper 1 v4 — Module M1–M4: Stewart Physicochemical Acid–Base Decomposition,
Mutually Adjusted 5-Axis Disentanglement, Attenuation Audit, Normolactatemic/Compensated
Purity Strata, & External Prediction Benchmark (`02_stewart_mechanistic_decomposition.py`)

Runs 100% inside sandbox on R3 private cohorts + v4 Stewart caches.
Full-pipeline bootstrap (imputation + IPOW observation model + outcome model refitted inside every draw!):
  - MIMIC-IV: patient-level bootstrap
  - eICU-CRD: hospital-cluster bootstrap
"""
import json, math, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
import statsmodels.api as sm

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("PAPER1_ROOT", "."))
R3_PRIV = ROOT / "revision_r3/clinical/private"
LOCKED_JSON = ROOT / "results/LOCKED_ACIDOSM_CLASSIFIER_PARAMS.json"
V4 = ROOT / "revision_v4_mechanism"
V4_PRIV = V4 / "private"
V4_RES = V4 / "results"

locked = json.loads(LOCKED_JSON.read_text())
c_old = np.array(locked["scaler_center"]); s_old = np.array(locked["scaler_scale"])
m_old = np.array(locked["ranked_means"]);  v_old = np.array(locked["ranked_vars"]); w_old = np.array(locked["ranked_weights"])

def score_locked_k3(df, pfx):
    cols = [f"{pfx}_bicarb", f"{pfx}_ag_calc", f"{pfx}_osm_calc", f"{pfx}_cl"]
    ok = df[cols].notna().all(axis=1)
    out = np.full(len(df), np.nan)
    if ok.any():
        X4 = np.column_stack([
            -df.loc[ok, f"{pfx}_bicarb"].clip(5, 45).values,
             df.loc[ok, f"{pfx}_ag_calc"].clip(-5, 45).values,
             df.loc[ok, f"{pfx}_osm_calc"].clip(230, 380).values,
             df.loc[ok, f"{pfx}_cl"].clip(75, 135).values,
        ])
        Z = (X4 - c_old) / s_old
        lp = np.column_stack([
            np.log(w_old[k]) - 0.5 * np.sum(np.log(2*np.pi*v_old[k]) + ((Z - m_old[k])**2)/v_old[k], axis=1)
            for k in range(3)
        ])
        out[ok.values] = lp.argmax(axis=1)
    return out

OBS_COVS = [
    "age", "female", "is_surg", "is_cardiac_surg", "vent_24h", "vaso_24h",
    "propofol_24h", "benzo_24h", "dex_24h", "opioid_24h", "rass_min_24h", "n_cam_early",
    "comorb_dm", "comorb_ckd", "comorb_hf", "comorb_dementia"
]
OUT_COVS = [
    "age", "female", "is_surg", "is_cardiac_surg", "vent_24h", "vaso_24h",
    "propofol_24h", "benzo_24h", "dex_24h", "opioid_24h", "rass_min_24h",
    "comorb_dm", "comorb_ckd", "comorb_hf", "comorb_liver", "comorb_dementia", "comorb_alcohol",
    "log_cr_base", "base_hgb", "log_wbc_base"
]
LANDMARK_ONLY_COVS = [
    "age", "female", "vent_24h", "vaso_24h", "propofol_24h", "benzo_24h",
    "dex_24h", "opioid_24h", "rass_min_24h", "log_cr_base", "base_hgb", "log_wbc_base"
]

def load_merged(db):
    r3 = pd.read_csv(R3_PRIV / f"{db}_lm24_r3.csv")
    r3 = r3[(r3["is_neuro"] == 0) & (r3["hypertonic_24h"] == 0)].copy().reset_index(drop=True)
    r3["stay_id"] = r3["stay_id"].astype(str)
    st = pd.read_csv(V4_PRIV / f"{db}_stewart_day1_v4.csv")
    st["stay_id"] = st["stay_id"].astype(str)
    df = r3.merge(st, on="stay_id", how="left")
    df["endo_base"] = score_locked_k3(df, "base")
    df["endo_lm24"] = score_locked_k3(df, "lm24")
    df["log_cr_base"]  = np.log1p(df["base_cr"].clip(0.1, 20.0))
    df["log_wbc_base"] = np.log1p(df["base_wbc"].clip(0.2, 100.0))
    df["log_bun_24h"]  = np.log1p(df["lm24_bun"].clip(1.0, 250.0))
    df["log_lac_24h"]  = np.log1p(df["lac_last_24h"].clip(0.1, 30.0))
    df["log_lac_any"]  = np.log1p(df["lac_any_m24_24h"].clip(0.1, 30.0))
    # Binary clinical thresholds
    df["high_acag_16"]     = np.where(df["acag"].notna(), (df["acag"] >= 16.0).astype(float), np.nan)
    df["high_acag_nonlac"] = np.where(df["acag_nonlac_anylac"].notna(), (df["acag_nonlac_anylac"] >= 14.0).astype(float), np.nan)
    df["high_sig_full"]    = np.where(df["sig_full_anylac"].notna(), (df["sig_full_anylac"] >= 4.0).astype(float), np.nan)
    df["high_sig_bed"]     = np.where(df["sig_bedside_anylac"].notna(), (df["sig_bedside_anylac"] >= 4.0).astype(float), np.nan)
    df["hyperlac_2"]       = np.where(df["lac_any_m24_24h"].notna(), (df["lac_any_m24_24h"] >= 2.0).astype(float), np.nan)
    df["hyperlac_4"]       = np.where(df["lac_any_m24_24h"].notna(), (df["lac_any_m24_24h"] >= 4.0).astype(float), np.nan)
    df["acidemia_ph735"]   = np.where(df["ph_last_24h"].notna(), (df["ph_last_24h"] < 7.35).astype(float), np.nan)
    df["comp_lowbic_phok"] = np.where(df["ph_last_24h"].notna() & df["lm24_bicarb"].notna(),
                                      ((df["lm24_bicarb"] < 22.0) & (df["ph_last_24h"] >= 7.35)).astype(float), np.nan)
    df["hypercl_lowsid"]   = np.where(df["cl_corr"].notna() & df["lm24_bicarb"].notna(),
                                      ((df["cl_corr"] >= 110.0) & (df["lm24_bicarb"] < 22.0)).astype(float), np.nan)
    df["hypoalb_30"]       = np.where(df["alb_m24_24h"].notna(), (df["alb_m24_24h"] < 3.0).astype(float), np.nan)
    df["high_osmgap_10"]   = np.where(df["osm_gap"].notna(), (df["osm_gap"] > 10.0).astype(float), np.nan)
    return df

def fit_obs_weights(df_elig, is_eicu):
    Xo = df_elig[OBS_COVS].fillna(0.0).astype(float)
    Xo = (Xo - Xo.mean()) / Xo.std().replace(0, 1.0)
    ph_d = pd.DataFrame(index=df_elig.index)
    for pc in ("endo_base", "endo_lm24"):
        for kv in (1, 2):
            ph_d[f"{pc}_{kv}"] = (df_elig[pc] == kv).astype(float)
        ph_d[f"{pc}_na"] = df_elig[pc].isna().astype(float)
    Xo = pd.concat([Xo, ph_d], axis=1)
    if is_eicu:
        hd = pd.get_dummies(df_elig["hospitalid"].astype(str), prefix="h", drop_first=True).astype(float)
        Xo = pd.concat([Xo, hd], axis=1)
    yo = df_elig["post24_valid_cam"].astype(int).values
    po = np.clip(LogisticRegression(C=1.0, max_iter=1500).fit(Xo.values, yo).predict_proba(Xo.values)[:, 1], 0.05, 0.995)
    return np.where(yo == 1, float(yo.mean()) / po, 0.0)

def fit_glm_with_full_boot(df_elig, mask_sub, exp_cols, is_eicu, n_boot=150, scale_per_sd=None, binary_rd_col=None):
    """
    Full-pipeline bootstrap: resamples patients (MIMIC) or hospitals (eICU) from the FULL eligible cohort,
    refits observation weights, median imputation, and weighted outcome GLM inside every draw.
    """
    scale_per_sd = scale_per_sd or {}
    def _one_fit(d_full, compute_rd=False):
        w = fit_obs_weights(d_full, is_eicu)
        d = d_full.copy()
        d["w_ipow"] = w
        sub = d.loc[mask_sub(d)].copy()
        sub = sub[sub["post24_valid_cam"] == 1].dropna(subset=["evaluable_delirium"] + exp_cols).copy()
        if len(sub) < 60 or sub["evaluable_delirium"].sum() < 15:
            return None
        for c in ["log_cr_base", "base_hgb", "log_wbc_base"]:
            sub[c] = sub[c].fillna(sub[c].median())
        cv = [c for c in OUT_COVS if c in sub.columns and sub[c].nunique() > 1 and c not in exp_cols]
        # Scale continuous exposures by fixed full-sample SD/unit for comparable ORs
        X_exp = pd.DataFrame(index=sub.index)
        for ec in exp_cols:
            sc = scale_per_sd.get(ec, 1.0)
            X_exp[ec] = sub[ec].astype(float) / sc
        X = sm.add_constant(pd.concat([X_exp, sub[cv].astype(float)], axis=1))
        y = sub["evaluable_delirium"].astype(float).values
        wt = sub["w_ipow"].values
        f = sm.GLM(y, X, family=sm.families.Binomial(), var_weights=wt).fit()
        betas = {ec: float(f.params[ec]) for ec in exp_cols}
        rd_val = np.nan; r1 = np.nan; r0 = np.nan
        if compute_rd and binary_rd_col is not None:
            X1 = X.copy(); X1[binary_rd_col] = 1.0
            X0 = X.copy(); X0[binary_rd_col] = 0.0
            r1 = 100.0 * float(np.average(f.predict(X1).values, weights=wt))
            r0 = 100.0 * float(np.average(f.predict(X0).values, weights=wt))
            rd_val = r1 - r0
        return {"betas": betas, "rd": rd_val, "r1": r1, "r0": r0, "n": len(sub), "events": int(y.sum()),
                "n_exp1": int((sub[binary_rd_col] == 1).sum()) if binary_rd_col else len(sub)}

    pt = _one_fit(df_elig, compute_rd=(binary_rd_col is not None))
    if pt is None:
        return None
    rng = np.random.default_rng(20261122)
    if is_eicu:
        hosps = df_elig["hospitalid"].unique()
        hmap = {h: np.where(df_elig["hospitalid"].values == h)[0] for h in hosps}
    boot_b = {ec: [] for ec in exp_cols}
    boot_rd = []
    for _ in range(n_boot):
        idx = np.concatenate([hmap[h] for h in rng.choice(hosps, size=len(hosps), replace=True)]) if is_eicu else rng.integers(0, len(df_elig), size=len(df_elig))
        db = df_elig.iloc[idx].reset_index(drop=True)
        try:
            rb = _one_fit(db, compute_rd=(binary_rd_col is not None))
            if rb is None: continue
            if any(not np.isfinite(rb["betas"][ec]) or abs(rb["betas"][ec]) > 8.0 for ec in exp_cols): continue
            for ec in exp_cols: boot_b[ec].append(rb["betas"][ec])
            if binary_rd_col is not None and np.isfinite(rb["rd"]): boot_rd.append(rb["rd"])
        except Exception:
            continue
    out = {"n": pt["n"], "n_exp1": pt["n_exp1"], "events": pt["events"], "boot_ok": len(boot_b[exp_cols[0]]), "boot_req": n_boot, "results": {}}
    for ec in exp_cols:
        arr = np.array(boot_b[ec])
        b = pt["betas"][ec]
        se = float(np.std(arr, ddof=1)) if len(arr) > 5 else np.nan
        pv = float(2.0 * stats.norm.sf(abs(b / se))) if (se and se > 0) else np.nan
        lo, hi = (float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))) if len(arr) > 5 else (np.nan, np.nan)
        out["results"][ec] = {
            "logOR": round(b, 4), "OR": round(math.exp(b), 3),
            "OR_lo": round(math.exp(lo), 3) if np.isfinite(lo) else np.nan,
            "OR_hi": round(math.exp(hi), 3) if np.isfinite(hi) else np.nan,
            "P_boot": float(f"{pv:.4g}") if np.isfinite(pv) else np.nan,
        }
    if binary_rd_col is not None:
        arr_r = np.array(boot_rd)
        out["r1_pct"] = round(pt["r1"], 2); out["r0_pct"] = round(pt["r0"], 2); out["rd_pp"] = round(pt["rd"], 2)
        out["rd_lo"] = round(float(np.percentile(arr_r, 2.5)), 2) if len(arr_r) > 5 else np.nan
        out["rd_hi"] = round(float(np.percentile(arr_r, 97.5)), 2) if len(arr_r) > 5 else np.nan
    return out

print("=== Loading merged R3 + v4 Stewart cohorts ===", flush=True)
m_df = load_merged("mimic")
e_df = load_merged("eicu")
print(f"  MIMIC-IV n={len(m_df):,}, eICU-CRD n={len(e_df):,}", flush=True)

# ==============================================================================
# M1. STEWART PHYSICOCHEMICAL PROFILE BY LOCKED PHENOTYPE (E0 / E1 / E2)
# ==============================================================================
print("\n=== [M1] Physicochemical Profile of Locked E0/E1/E2 ===", flush=True)
m1_rows = []
prof_vars = ["lm24_bicarb", "lm24_ag_calc", "acag", "acag_nonlac_anylac", "sig_full_anylac", "sig_bedside_anylac",
             "sida_full", "sid_elec", "cl_corr", "lac_any_m24_24h", "ph_last_24h", "pco2_last_24h", "be_last_24h",
             "alb_m24_24h", "po4_m24_24h", "lm24_bun", "lm24_osm_calc", "lm24_osm_eff", "osm_meas_m24_24h", "osm_gap"]
for db_nm, d in [("MIMIC_IV", m_df), ("eICU_CRD", e_df)]:
    sub = d[d["endo_lm24"].notna()]
    for kv, kn in [(0, "E0"), (1, "E1"), (2, "E2")]:
        g = sub[sub["endo_lm24"] == kv]
        row = {"database": db_nm, "phenotype": kn, "n": len(g)}
        for v in prof_vars:
            s = g[v].dropna()
            row[f"{v}_n"] = len(s)
            row[f"{v}_med_iqr"] = f"{s.median():.2f} ({s.quantile(0.25):.2f}-{s.quantile(0.75):.2f})" if len(s) >= 10 else ""
        # Key proportions inside E0/E1/E2
        for bc in ["hyperlac_2", "acidemia_ph735", "comp_lowbic_phok", "hypercl_lowsid", "hypoalb_30", "high_acag_16", "high_sig_bed"]:
            s = g[bc].dropna()
            row[f"{bc}_pct"] = round(100.0 * s.mean(), 1) if len(s) >= 10 else np.nan
        m1_rows.append(row)
m1_df = pd.DataFrame(m1_rows)
m1_df.to_csv(V4_RES / "V4_M1_STEWART_PROFILE_BY_PHENOTYPE.csv", index=False)
print(m1_df[["database", "phenotype", "n", "acag_med_iqr", "sig_bedside_anylac_med_iqr", "sig_full_anylac_med_iqr", "lac_any_m24_24h_med_iqr", "ph_last_24h_med_iqr", "alb_m24_24h_med_iqr"]].to_string(index=False), flush=True)

# ==============================================================================
# M2. SINGLE-AXIS & MUTUALLY ADJUSTED 5-AXIS STEWART DECOMPOSITION
# ==============================================================================
print("\n=== [M2] Single-Axis & Mutually Adjusted 5-Axis Stewart Decomposition ===", flush=True)
m2_rows = []
SINGLE_SPECS = [
    ("Raw Anion Gap (per +4 mmol/L)",                "lm24_ag_calc",       4.0,  False),
    ("Albumin-Corrected AG [ACAG] (per +4 mmol/L)",  "acag",               4.0,  False),
    ("Non-Lactate ACAG [ACAG-Lac] (per +4 mmol/L)",  "acag_nonlac_anylac", 4.0,  False),
    ("Stewart SIG_full (per +4 mEq/L)",              "sig_full_anylac",    4.0,  False),
    ("Stewart SIG_bedside (per +4 mEq/L)",           "sig_bedside_anylac", 4.0,  False),
    ("Lactate [log1p] (per +1 log-unit)",            "log_lac_any",        1.0,  False),
    ("Arterial/Blood-Gas pH (per -0.10 unit)",       "ph_last_24h",       -0.10, False),
    ("Base Excess (per -5 mmol/L)",                  "be_last_24h",       -5.0,  False),
    ("Electrolyte SID [Na+K-Cl] (per -5 mEq/L)",     "sid_elec",          -5.0,  False),
    ("Sodium-Corrected Cl- (per +5 mmol/L)",         "cl_corr",            5.0,  False),
    ("Serum Albumin (per -1.0 g/dL)",                "alb_m24_24h",       -1.0,  False),
    ("Effective Tonicity [2Na+Glu/18] (per +10)",    "lm24_osm_eff",      10.0,  False),
    ("Measured Osmolar Gap (per +10 mOsm/kg)",       "osm_gap",           10.0,  False),
    ("ACAG >= 16 mmol/L (Binary)",                   "high_acag_16",       1.0,  True),
    ("Non-Lactate ACAG >= 14 mmol/L (Binary)",       "high_acag_nonlac",   1.0,  True),
    ("Stewart SIG_full >= 4 mEq/L (Binary)",         "high_sig_full",      1.0,  True),
    ("Stewart SIG_bedside >= 4 mEq/L (Binary)",      "high_sig_bed",       1.0,  True),
    ("Hyperlactatemia Lac >= 2.0 mmol/L (Binary)",   "hyperlac_2",         1.0,  True),
    ("Decompensated Acidemia pH < 7.35 (Binary)",    "acidemia_ph735",     1.0,  True),
    ("Compensated Low HCO3 [<22 & pH>=7.35]",        "comp_lowbic_phok",   1.0,  True),
    ("Hyperchloremic Acidosis [Cl_corr>=110&HCO3<22]","hypercl_lowsid",    1.0,  True),
    ("Hypoalbuminemia Alb < 3.0 g/dL (Binary)",      "hypoalb_30",         1.0,  True),
]

for db_nm, d, is_e in [("MIMIC_IV", m_df, False), ("eICU_CRD", e_df, True)]:
    print(f"  Running single-axis & joint models for {db_nm}...", flush=True)
    for lbl, col, sc, is_bin in SINGLE_SPECS:
        res = fit_glm_with_full_boot(d, lambda x: pd.Series(True, index=x.index), [col], is_e,
                                     n_boot=150, scale_per_sd={col: sc}, binary_rd_col=(col if is_bin else None))
        if res is None: continue
        r0 = res["results"][col]
        m2_rows.append({
            "database": db_nm, "model_block": "Single_Axis", "axis_label": lbl, "variable": col, "unit_scale": sc,
            "n": res["n"], "n_exposed": res["n_exp1"], "events": res["events"], "boot_ok": res["boot_ok"],
            "aOR": r0["OR"], "aOR_lo": r0["OR_lo"], "aOR_hi": r0["OR_hi"], "P_boot": r0["P_boot"],
            "rd_pp": res.get("rd_pp", np.nan), "rd_lo": res.get("rd_lo", np.nan), "rd_hi": res.get("rd_hi", np.nan),
        })

    # Mutually Adjusted Joint Model A (High-Coverage Bedside Stewart: Non-Lac ACAG + Lactate + SID_elec + EffTonicity + BUN + Albumin)
    jointA_cols = ["acag_nonlac_anylac", "log_lac_any", "sid_elec", "lm24_osm_eff", "log_bun_24h", "alb_m24_24h"]
    jointA_sc = {"acag_nonlac_anylac": 4.0, "log_lac_any": 1.0, "sid_elec": -5.0, "lm24_osm_eff": 10.0, "log_bun_24h": 1.0, "alb_m24_24h": -1.0}
    resA = fit_glm_with_full_boot(d, lambda x: pd.Series(True, index=x.index), jointA_cols, is_e, n_boot=200, scale_per_sd=jointA_sc)
    if resA is not None:
        for ec in jointA_cols:
            r0 = resA["results"][ec]
            m2_rows.append({
                "database": db_nm, "model_block": "Joint_5Axis_Bedside", "axis_label": f"JointA: {ec}", "variable": ec, "unit_scale": jointA_sc[ec],
                "n": resA["n"], "n_exposed": resA["n"], "events": resA["events"], "boot_ok": resA["boot_ok"],
                "aOR": r0["OR"], "aOR_lo": r0["OR_lo"], "aOR_hi": r0["OR_hi"], "P_boot": r0["P_boot"],
                "rd_pp": np.nan, "rd_lo": np.nan, "rd_hi": np.nan,
            })

    # Mutually Adjusted Joint Model B (Full ABG Stewart: SIG_full + Lactate + pH + SIDa_full + EffTonicity + BUN)
    jointB_cols = ["sig_full_anylac", "log_lac_any", "ph_last_24h", "sida_full", "lm24_osm_eff", "log_bun_24h"]
    jointB_sc = {"sig_full_anylac": 4.0, "log_lac_any": 1.0, "ph_last_24h": -0.10, "sida_full": -5.0, "lm24_osm_eff": 10.0, "log_bun_24h": 1.0}
    resB = fit_glm_with_full_boot(d, lambda x: pd.Series(True, index=x.index), jointB_cols, is_e, n_boot=200, scale_per_sd=jointB_sc)
    if resB is not None:
        for ec in jointB_cols:
            r0 = resB["results"][ec]
            m2_rows.append({
                "database": db_nm, "model_block": "Joint_FullABG_Stewart", "axis_label": f"JointB: {ec}", "variable": ec, "unit_scale": jointB_sc[ec],
                "n": resB["n"], "n_exposed": resB["n"], "events": resB["events"], "boot_ok": resB["boot_ok"],
                "aOR": r0["OR"], "aOR_lo": r0["OR_lo"], "aOR_hi": r0["OR_hi"], "P_boot": r0["P_boot"],
                "rd_pp": np.nan, "rd_lo": np.nan, "rd_hi": np.nan,
            })

m2_df = pd.DataFrame(m2_rows)
m2_df.to_csv(V4_RES / "V4_M2_STEWART_FIVE_AXIS_DECOMPOSITION.csv", index=False)
print("\n--- Joint 5-Axis Results ---")
print(m2_df[m2_df["model_block"].str.startswith("Joint")][["database", "model_block", "variable", "n", "events", "aOR", "aOR_lo", "aOR_hi", "P_boot"]].to_string(index=False), flush=True)

# ==============================================================================
# M3. MECHANISTIC PURITY STRATA & SAME-SAMPLE E2 ATTENUATION AUDIT
# ==============================================================================
print("\n=== [M3] Mechanistic Purity Strata & Same-Sample E2 Attenuation ===", flush=True)
m3_rows = []
for db_nm, d, is_e in [("MIMIC_IV", m_df, False), ("eICU_CRD", e_df, True)]:
    d_e = d.copy()
    d_e["is_e2"] = np.where(d_e["endo_lm24"].isin([0, 2]), (d_e["endo_lm24"] == 2).astype(float), np.nan)
    PURITY_STRATA = [
        ("Normolactatemic (Lac < 2.0): E2 vs E0",
         lambda x: (x["endo_lm24"].isin([0, 2])) & (x["lac_any_m24_24h"] < 2.0), "is_e2", 1.0, True),
        ("Normolactatemic (Lac < 2.0): Non-Lac ACAG (+4)",
         lambda x: x["lac_any_m24_24h"] < 2.0, "acag_nonlac_anylac", 4.0, False),
        ("Normolactatemic (Lac < 2.0): SIG_bedside (+4)",
         lambda x: x["lac_any_m24_24h"] < 2.0, "sig_bedside_anylac", 4.0, False),
        ("Hyperlactatemic (Lac >= 2.0): E2 vs E0",
         lambda x: (x["endo_lm24"].isin([0, 2])) & (x["lac_any_m24_24h"] >= 2.0), "is_e2", 1.0, True),
        ("Compensated pH >= 7.35: E2 vs E0",
         lambda x: (x["endo_lm24"].isin([0, 2])) & (x["ph_last_24h"] >= 7.35), "is_e2", 1.0, True),
        ("Compensated pH >= 7.35: ACAG (+4)",
         lambda x: x["ph_last_24h"] >= 7.35, "acag", 4.0, False),
        ("Decompensated Acidemia pH < 7.35: E2 vs E0",
         lambda x: (x["endo_lm24"].isin([0, 2])) & (x["ph_last_24h"] < 7.35), "is_e2", 1.0, True),
        ("Double-Pure (Lac < 2.0 & pH >= 7.35): E2 vs E0",
         lambda x: (x["endo_lm24"].isin([0, 2])) & (x["lac_any_m24_24h"] < 2.0) & (x["ph_last_24h"] >= 7.35), "is_e2", 1.0, True),
        ("Double-Pure (Lac < 2.0 & pH >= 7.35): Non-Lac ACAG (+4)",
         lambda x: (x["lac_any_m24_24h"] < 2.0) & (x["ph_last_24h"] >= 7.35), "acag_nonlac_anylac", 4.0, False),
        ("Triple-Pure (Lac < 2.0 & BUN < 25): Non-Lac ACAG (+4)",
         lambda x: (x["lac_any_m24_24h"] < 2.0) & (x["lm24_bun"] < 25.0), "acag_nonlac_anylac", 4.0, False),
        ("Normal Albumin (Alb >= 3.5): Raw AG (+4)",
         lambda x: x["alb_m24_24h"] >= 3.5, "lm24_ag_calc", 4.0, False),
        ("Hypoalbuminemia (Alb < 3.0): ACAG (+4)",
         lambda x: x["alb_m24_24h"] < 3.0, "acag", 4.0, False),
        ("Hypoalbuminemia (Alb < 3.0): Raw AG (+4)",
         lambda x: x["alb_m24_24h"] < 3.0, "lm24_ag_calc", 4.0, False),
    ]
    for lbl, fn_m, col, sc, is_b in PURITY_STRATA:
        res = fit_glm_with_full_boot(d_e, fn_m, [col], is_e, n_boot=150, scale_per_sd={col: sc}, binary_rd_col=(col if is_b else None))
        if res is None: continue
        r0 = res["results"][col]
        m3_rows.append({
            "database": db_nm, "stratum_contrast": lbl, "n": res["n"], "n_exposed": res["n_exp1"], "events": res["events"],
            "boot_ok": res["boot_ok"], "aOR": r0["OR"], "aOR_lo": r0["OR_lo"], "aOR_hi": r0["OR_hi"], "P_boot": r0["P_boot"],
            "rd_pp": res.get("rd_pp", np.nan), "rd_lo": res.get("rd_lo", np.nan), "rd_hi": res.get("rd_hi", np.nan),
        })

m3_df = pd.DataFrame(m3_rows)
m3_df.to_csv(V4_RES / "V4_M3_MECHANISTIC_PURITY_STRATA.csv", index=False)
print(m3_df[["database", "stratum_contrast", "n", "events", "aOR", "aOR_lo", "aOR_hi", "P_boot"]].to_string(index=False), flush=True)

# Same-sample E2 attenuation audit (zero shifting denominators!)
att_rows = []
for db_nm, d, is_e in [("MIMIC_IV", m_df, False), ("eICU_CRD", e_df, True)]:
    d_e = d.copy()
    d_e["is_e2"] = np.where(d_e["endo_lm24"].isin([0, 2]), (d_e["endo_lm24"] == 2).astype(float), np.nan)
    # Shared complete subset for E2/E0 + Alb + Lac + SID_elec + BUN + EffTonicity
    req_shared = ["is_e2", "acag_nonlac_anylac", "log_lac_any", "sid_elec", "lm24_osm_eff", "log_bun_24h", "alb_m24_24h"]
    shared_fn = lambda x: x[req_shared].notna().all(axis=1)
    steps = [
        ("0_Base_Clinical_Only",         ["is_e2"]),
        ("1_Plus_BUN_Azotemia",          ["is_e2", "log_bun_24h"]),
        ("2_Plus_Effective_Tonicity",    ["is_e2", "lm24_osm_eff"]),
        ("3_Plus_Lactate",               ["is_e2", "log_lac_any"]),
        ("4_Plus_Hyperchloremic_SID",    ["is_e2", "sid_elec"]),
        ("5_Plus_NonLac_ACAG_Alb",       ["is_e2", "acag_nonlac_anylac", "alb_m24_24h"]),
        ("6_Plus_ALL_5_Stewart_Axes",    ["is_e2", "acag_nonlac_anylac", "log_lac_any", "sid_elec", "lm24_osm_eff", "log_bun_24h", "alb_m24_24h"]),
    ]
    b0 = None
    for st_nm, cols in steps:
        res = fit_glm_with_full_boot(d_e, shared_fn, cols, is_e, n_boot=150, binary_rd_col="is_e2")
        if res is None: continue
        r0 = res["results"]["is_e2"]
        if b0 is None: b0 = r0["logOR"]
        att_pct = round(100.0 * (1.0 - r0["logOR"] / b0), 1) if (b0 and abs(b0) > 1e-6) else np.nan
        att_rows.append({
            "database": db_nm, "step": st_nm, "n_shared": res["n"], "n_e2": res["n_exp1"], "events": res["events"],
            "E2_logOR": r0["logOR"], "E2_aOR": r0["OR"], "E2_aOR_lo": r0["OR_lo"], "E2_aOR_hi": r0["OR_hi"],
            "E2_RD_pp": res["rd_pp"], "E2_RD_lo": res["rd_lo"], "E2_RD_hi": res["rd_hi"],
            "logOR_attenuation_pct": att_pct,
        })
att_df = pd.DataFrame(att_rows)
att_df.to_csv(V4_RES / "V4_M3b_SAME_SAMPLE_E2_ATTENUATION.csv", index=False)
print("\n--- Same-Sample E2 Attenuation Audit ---")
print(att_df[["database", "step", "n_shared", "E2_aOR", "E2_aOR_lo", "E2_aOR_hi", "E2_RD_pp", "logOR_attenuation_pct"]].to_string(index=False), flush=True)

# ==============================================================================
# M4. EXTERNAL PREDICTION BENCHMARK: FROZEN MIMIC -> eICU (STEWART VS PHENOTYPE)
# ==============================================================================
print("\n=== [M4] External Transport Benchmark (Frozen MIMIC -> eICU, 500 hosp boots) ===", flush=True)
m_pr = m_df[(m_df["post24_valid_cam"] == 1) & (m_df["endo_lm24"].notna())].copy()
e_pr = e_df[(e_df["post24_valid_cam"] == 1) & (e_df["endo_lm24"].notna())].copy()
for dd in (m_pr, e_pr):
    dd["e1_d"] = (dd["endo_lm24"] == 1).astype(float)
    dd["e2_d"] = (dd["endo_lm24"] == 2).astype(float)
    dd["alb_miss"] = dd["alb_m24_24h"].isna().astype(float)
    dd["lac_miss"] = dd["lac_any_m24_24h"].isna().astype(float)
    dd["ph_miss"]  = dd["ph_last_24h"].isna().astype(float)
    dd["acag_imp"] = dd["acag"]
    dd["sid_imp"]  = dd["sid_elec"]

# Strictly freeze MIMIC training medians!
IMP_COLS = ["log_cr_base", "base_hgb", "log_wbc_base", "acag_imp", "sid_imp", "log_lac_any", "alb_m24_24h", "ph_last_24h", "lm24_osm_eff", "log_bun_24h"]
mimic_meds = {c: float(m_pr[c].median()) for c in IMP_COLS}
for dd in (m_pr, e_pr):
    for c in IMP_COLS:
        dd[c] = dd[c].fillna(mimic_meds[c])

MODS = [
    ("1_Clinical_Landmark", LANDMARK_ONLY_COVS),
    ("2_Clinical_Plus_LockedK3", LANDMARK_ONLY_COVS + ["e1_d", "e2_d"]),
    ("3_Clinical_Plus_StewartAxes", LANDMARK_ONLY_COVS + ["acag_imp", "log_lac_any", "sid_imp", "alb_m24_24h", "ph_last_24h", "lm24_osm_eff", "log_bun_24h", "alb_miss", "lac_miss", "ph_miss"]),
    ("4_Clinical_Plus_Stewart_Plus_K3", LANDMARK_ONLY_COVS + ["acag_imp", "log_lac_any", "sid_imp", "alb_m24_24h", "ph_last_24h", "lm24_osm_eff", "log_bun_24h", "alb_miss", "lac_miss", "ph_miss", "e1_d", "e2_d"]),
]
preds_e = {}
preds_m = {}
for mnm, cols in MODS:
    Xm = sm.add_constant(m_pr[cols].astype(float))
    Xe = sm.add_constant(e_pr[cols].astype(float), has_constant="add")
    fit = sm.Logit(m_pr["evaluable_delirium"].astype(float), Xm).fit(disp=False)
    preds_m[mnm] = fit.predict(Xm).values
    preds_e[mnm] = fit.predict(Xe).values

ye = e_pr["evaluable_delirium"].astype(int).values
ym = m_pr["evaluable_delirium"].astype(int).values
hosps = e_pr["hospitalid"].unique()
hmap = {h: np.where(e_pr["hospitalid"].values == h)[0] for h in hosps}
rng = np.random.default_rng(20261122)

def cal_metrics(y, p):
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1.0 - np.clip(p, 1e-6, 1 - 1e-6)))
    slope = float(sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1])
    citl  = float(sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit().params[0])
    return citl, slope

b_aucs = {mnm: [] for mnm, _ in MODS}
b_d1 = {mnm: [] for mnm, _ in MODS}
b_d2 = {mnm: [] for mnm, _ in MODS}
for _ in range(500):
    bi = np.concatenate([hmap[h] for h in rng.choice(hosps, size=len(hosps), replace=True)])
    yb = ye[bi]
    if yb.sum() < 20: continue
    a_ref1 = roc_auc_score(yb, preds_e["1_Clinical_Landmark"][bi])
    a_ref2 = roc_auc_score(yb, preds_e["2_Clinical_Plus_LockedK3"][bi])
    for mnm, _ in MODS:
        ai = roc_auc_score(yb, preds_e[mnm][bi])
        b_aucs[mnm].append(ai); b_d1[mnm].append(ai - a_ref1); b_d2[mnm].append(ai - a_ref2)

m4_rows = []
for mnm, _ in MODS:
    ae = roc_auc_score(ye, preds_e[mnm])
    am = roc_auc_score(ym, preds_m[mnm])
    citl, slope = cal_metrics(ye, preds_e[mnm])
    m4_rows.append({
        "model": mnm, "train_n": len(m_pr), "ext_n": len(e_pr), "ext_events": int(ye.sum()), "ext_hospitals": len(hosps),
        "MIMIC_AUROC": round(am, 4), "eICU_AUROC": round(ae, 4),
        "eICU_AUROC_lo": round(float(np.percentile(b_aucs[mnm], 2.5)), 4),
        "eICU_AUROC_hi": round(float(np.percentile(b_aucs[mnm], 97.5)), 4),
        "eICU_Brier": round(float(brier_score_loss(ye, preds_e[mnm])), 5),
        "eICU_CITL": round(citl, 3), "eICU_Slope": round(slope, 3),
        "delta_vs_Clin": round(ae - roc_auc_score(ye, preds_e["1_Clinical_Landmark"]), 4),
        "delta_vs_Clin_lo": round(float(np.percentile(b_d1[mnm], 2.5)), 4),
        "delta_vs_Clin_hi": round(float(np.percentile(b_d1[mnm], 97.5)), 4),
        "delta_vs_K3": round(ae - roc_auc_score(ye, preds_e["2_Clinical_Plus_LockedK3"]), 4),
        "delta_vs_K3_lo": round(float(np.percentile(b_d2[mnm], 2.5)), 4),
        "delta_vs_K3_hi": round(float(np.percentile(b_d2[mnm], 97.5)), 4),
    })
m4_df = pd.DataFrame(m4_rows)
m4_df.to_csv(V4_RES / "V4_M4_STEWART_EXTERNAL_BENCHMARK.csv", index=False)
print(m4_df[["model", "MIMIC_AUROC", "eICU_AUROC", "delta_vs_Clin", "delta_vs_Clin_lo", "delta_vs_Clin_hi", "eICU_Brier", "eICU_Slope"]].to_string(index=False), flush=True)
print("\n=== MODULE M1-M4 COMPLETED SUCCESSFULLY ===", flush=True)
