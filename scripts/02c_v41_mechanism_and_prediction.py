import os
#!/usr/bin/env python3
"""
Paper 1 v4.1 — Pillar C (Closing Codex P0-1, P0-3, P0-4, P1-2, P1-4, P1-6, P1-7):
  1. Nested same-sample E2 comparison WITH blood-gas pH (zero circular "100% attribution")
  2. Same-sample Raw AG vs ACAG paired bootstrap comparison (all observed-Alb + Alb < 3.0)
  3. U-shaped / nonlinear spline & clinical-band check for Effective Tonicity & Calculated Osmolality
  4. Strict [0, 24h)-only lab sensitivity (no pre-ICU fallback) + Landmark-only covariate IPOW sensitivity
  5. SIG_full vs SIG_bedside Bland-Altman / threshold agreement & IPOW weight diagnostics
  6. Frozen MIMIC-to-eICU External Prediction on ALL eICU retested stays (39 hospitals),
     comparing Clinical vs Routine (pH+Lac+BUN) vs Stewart Values (no miss) vs Ordering Miss vs Locked K3,
     with 500 hospital-cluster bootstraps, per-column imputation audit, frozen coefficients, & calibration deciles.

Runs 100% inside sandbox.
"""
import json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, cohen_kappa_score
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
    df = r3.merge(st, on="stay_id", how="left", validate="one_to_one")
    df["endo_base"] = score_locked_k3(df, "base")
    df["endo_lm24"] = score_locked_k3(df, "lm24")
    df["is_e2"] = np.where(df["endo_lm24"].isin([0, 2]), (df["endo_lm24"] == 2).astype(float), np.nan)
    df["log_cr_base"]  = np.log1p(df["base_cr"].clip(0.1, 20.0))
    df["log_wbc_base"] = np.log1p(df["base_wbc"].clip(0.2, 100.0))
    df["log_bun_24h"]  = np.log1p(df["lm24_bun"].clip(1.0, 250.0))
    df["log_lac_24h"]  = np.log1p(df["lac_last_24h"].clip(0.1, 30.0))
    df["log_lac_any"]  = np.log1p(df["lac_any_m24_24h"].clip(0.1, 30.0))
    df["acidemia_ph735"] = np.where(df["ph_last_24h"].notna(), (df["ph_last_24h"] < 7.35).astype(float), np.nan)
    df["hypoalb_30"] = np.where(df["alb_m24_24h"].notna(), (df["alb_m24_24h"] < 3.0).astype(float), np.nan)
    df["hypoalb_24only"] = np.where(df["alb_24h_only"].notna(), (df["alb_24h_only"] < 3.0).astype(float), np.nan)
    df["acag_24only"] = np.where(df["lm24_ag_calc"].notna() & df["alb_24h_only"].notna(),
                                 df["lm24_ag_calc"] + 2.5 * (4.0 - df["alb_24h_only"]), np.nan)
    df["acag_nonlac_24only"] = np.where(df["acag_24only"].notna() & df["lac_last_24h"].notna(),
                                        df["acag_24only"] - df["lac_last_24h"], np.nan)
    df["hypercl_lowsid"] = np.where(df["cl_corr"].notna() & df["lm24_bicarb"].notna(),
                                    ((df["cl_corr"] >= 110.0) & (df["lm24_bicarb"] < 22.0)).astype(float), np.nan)
    return df

def fit_obs_weights(df_elig, is_eicu, use_lm_only=False):
    cov_list = [c for c in (LANDMARK_ONLY_COVS + ["n_cam_early"] if use_lm_only else OBS_COVS) if c in df_elig.columns]
    Xo = df_elig[cov_list].fillna(0.0).astype(float)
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
    raw_p = LogisticRegression(C=1.0, max_iter=1500).fit(Xo.values, yo).predict_proba(Xo.values)[:, 1]
    po = np.clip(raw_p, 0.05, 0.995)
    w = np.where(yo == 1, float(yo.mean()) / po, 0.0)
    return w, raw_p

def make_boot_indices(df_elig, is_eicu, n_boot, seed=20261123):
    rng = np.random.default_rng(seed)
    n = len(df_elig)
    if is_eicu:
        hosps = df_elig["hospitalid"].unique()
        hmap = {h: np.where(df_elig["hospitalid"].values == h)[0] for h in hosps}
        return [np.concatenate([hmap[h] for h in rng.choice(hosps, size=len(hosps), replace=True)]) for _ in range(n_boot)]
    return [rng.integers(0, n, size=n) for _ in range(n_boot)]

def run_ipow_glm(df_elig, mask_fn, exp_cols, scales, covs, is_eicu, boot_idx_list, rd_col=None, use_lm_only_obs=False):
    def _one(d_full, do_rd=False):
        w, _ = fit_obs_weights(d_full, is_eicu, use_lm_only=use_lm_only_obs)
        d = d_full.copy(); d["w_ipow"] = w
        sub = d.loc[mask_fn(d)].copy()
        sub = sub[sub["post24_valid_cam"] == 1].dropna(subset=["evaluable_delirium"] + exp_cols).copy()
        if len(sub) < 60 or sub["evaluable_delirium"].sum() < 15:
            return None
        for c in ["log_cr_base", "base_hgb", "log_wbc_base", "rass_min_24h"]:
            if c in sub.columns:
                sub[c] = sub[c].fillna(sub[c].median())
        cv = [c for c in covs if c in sub.columns and sub[c].nunique() > 1 and c not in exp_cols]
        Xe = pd.DataFrame({ec: sub[ec].astype(float) / scales.get(ec, 1.0) for ec in exp_cols}, index=sub.index)
        X = sm.add_constant(pd.concat([Xe, sub[cv].astype(float)], axis=1))
        y = sub["evaluable_delirium"].astype(float).values
        wt = sub["w_ipow"].values
        try:
            f = sm.GLM(y, X, family=sm.families.Binomial(), var_weights=wt).fit()
        except Exception:
            return None
        betas = {ec: float(f.params[ec]) for ec in exp_cols}
        if any(not np.isfinite(v) or abs(v) > 8.0 for v in betas.values()):
            return None
        rd = np.nan
        if do_rd and rd_col is not None and rd_col in exp_cols:
            X1 = X.copy(); X1[rd_col] = 1.0
            X0 = X.copy(); X0[rd_col] = 0.0
            rd = float(np.average(f.predict(X1) - f.predict(X0), weights=wt) * 100.0)
        return {"betas": betas, "rd": rd, "n": len(sub), "ev": int(y.sum()), "llf": float(f.llf), "auc": float(roc_auc_score(y, f.predict(X)))}

    pt = _one(df_elig, do_rd=(rd_col is not None))
    if pt is None:
        return None
    b_vals = {ec: [] for ec in exp_cols}
    rds = []
    for idx in boot_idx_list:
        r = _one(df_elig.iloc[idx].reset_index(drop=True), do_rd=(rd_col is not None))
        if r is not None:
            for ec in exp_cols:
                b_vals[ec].append(r["betas"][ec])
            if rd_col is not None:
                rds.append(r["rd"])
    res = {"n": pt["n"], "ev": pt["ev"], "llf": pt["llf"], "auc": pt["auc"], "boot_ok": len(b_vals[exp_cols[0]]), "terms": {}}
    for ec in exp_cols:
        arr = np.array(b_vals[ec])
        se = float(np.std(arr, ddof=1)) if len(arr) > 5 else np.nan
        p = float(2 * (1 - stats.norm.cdf(abs(pt["betas"][ec] / se)))) if (np.isfinite(se) and se > 0) else np.nan
        res["terms"][ec] = {
            "beta": pt["betas"][ec],
            "aOR": round(float(np.exp(pt["betas"][ec])), 3),
            "lo": round(float(np.exp(np.percentile(arr, 2.5))), 3),
            "hi": round(float(np.exp(np.percentile(arr, 97.5))), 3),
            "P_boot": float(f"{p:.4g}") if np.isfinite(p) else np.nan,
            "rd": round(pt["rd"], 2) if (rd_col == ec and np.isfinite(pt["rd"])) else np.nan,
            "rd_lo": round(float(np.percentile(rds, 2.5)), 2) if (rd_col == ec and len(rds) > 5) else np.nan,
            "rd_hi": round(float(np.percentile(rds, 97.5)), 2) if (rd_col == ec and len(rds) > 5) else np.nan,
        }
    return res

print("Loading cohorts...", flush=True)
m_df = load_merged("mimic")
e_df = load_merged("eicu")

# ==============================================================================
# 1. SIG_full vs SIG_bedside AGREEMENT & IPOW WEIGHT DIAGNOSTICS (P1-2 & P1-4)
# ==============================================================================
print("\n=== [1] SIG Agreement & IPOW Weight Diagnostics ===", flush=True)
diag_rows = []
for db_lbl, df, is_e in [("MIMIC_IV", m_df, False), ("eICU_CRD", e_df, True)]:
    w, raw_p = fit_obs_weights(df, is_e, use_lm_only=False)
    w_ret = w[df["post24_valid_cam"] == 1]
    ess = float((w_ret.sum() ** 2) / (w_ret ** 2).sum())
    pct_clip = float(100.0 * ((raw_p < 0.05) | (raw_p > 0.995)).mean())
    sub_sf = df[df["sig_full_anylac"].notna() & df["sig_bedside_anylac"].notna()]
    diff_sig = sub_sf["sig_bedside_anylac"] - sub_sf["sig_full_anylac"]
    r_any = float(sub_sf["sig_full_anylac"].corr(sub_sf["sig_bedside_anylac"]))
    kap = float(cohen_kappa_score((sub_sf["sig_full_anylac"] >= 4).astype(int), (sub_sf["sig_bedside_anylac"] >= 4).astype(int)))
    agr = float(100.0 * ((sub_sf["sig_full_anylac"] >= 4) == (sub_sf["sig_bedside_anylac"] >= 4)).mean())
    ca_sub_pct = float(100.0 * sub_sf["ca_ion_m24_24h"].isna().mean())
    diag_rows.append({
        "database": db_lbl, "n_eligible": len(df), "n_retested": int((df["post24_valid_cam"] == 1).sum()),
        "ipow_min": round(float(w_ret.min()), 3), "ipow_med": round(float(np.median(w_ret)), 3),
        "ipow_p99": round(float(np.percentile(w_ret, 99)), 3), "ipow_max": round(float(w_ret.max()), 3),
        "ipow_pct_clipped": round(pct_clip, 2), "ipow_ESS": round(ess, 1),
        "sig_both_n": len(sub_sf), "sig_r_anylac": round(r_any, 4),
        "sig_bed_minus_full_mean": round(float(diff_sig.mean()), 3),
        "sig_bed_minus_full_sd": round(float(diff_sig.std()), 3),
        "sig_ge4_agree_pct": round(agr, 2), "sig_ge4_kappa": round(kap, 3),
        "sig_full_total_ca_fallback_pct": round(ca_sub_pct, 2),
    })
pd.DataFrame(diag_rows).to_csv(V4_RES / "V41_M1b_SIG_AGREEMENT_AND_WEIGHTS.csv", index=False)
print(pd.DataFrame(diag_rows).to_string(index=False), flush=True)

# ==============================================================================
# 2. P0-1 FIX: CLEAN NESTED SAME-SAMPLE E2 MODELS WITH pH (NO CIRCULAR 100% ATTRIBUTION)
# ==============================================================================
print("\n=== [2] P0-1 Nested Same-Sample E2 Comparison WITH Blood-Gas pH ===", flush=True)
m3c_rows = []
for db_lbl, df, is_e in [("MIMIC_IV", m_df, False), ("eICU_CRD", e_df, True)]:
    b_idx = make_boot_indices(df, is_e, 150, seed=20261123)
    req = ["is_e2", "ph_last_24h", "log_lac_any", "acag_nonlac_anylac", "alb_m24_24h", "sid_elec", "lm24_osm_eff", "log_bun_24h"]
    m_fn = lambda d: d[req].notna().all(axis=1)
    steps = [
        ("0_Clinical_Plus_E2",                     ["is_e2"], {}),
        ("1_Clinical_Plus_pH_Plus_E2",             ["is_e2", "ph_last_24h"], {"ph_last_24h": -0.1}),
        ("2_Clinical_Plus_Routine_pHLacBUN_Plus_E2", ["is_e2", "ph_last_24h", "log_lac_any", "log_bun_24h"], {"ph_last_24h": -0.1}),
        ("3_Clinical_Plus_AllConstituents_With_pH_Plus_E2", ["is_e2", "ph_last_24h", "log_lac_any", "acag_nonlac_anylac", "alb_m24_24h", "sid_elec", "lm24_osm_eff", "log_bun_24h"],
         {"ph_last_24h": -0.1, "acag_nonlac_anylac": 4.0, "alb_m24_24h": -1.0, "sid_elec": -5.0, "lm24_osm_eff": 10.0}),
        ("4_Clinical_Plus_AllConstituents_With_pH_NoE2", ["ph_last_24h", "log_lac_any", "acag_nonlac_anylac", "alb_m24_24h", "sid_elec", "lm24_osm_eff", "log_bun_24h"],
         {"ph_last_24h": -0.1, "acag_nonlac_anylac": 4.0, "alb_m24_24h": -1.0, "sid_elec": -5.0, "lm24_osm_eff": 10.0}),
    ]
    llf_no_e2 = None
    llf_with_e2 = None
    for st_nm, ecs, scs in steps:
        res = run_ipow_glm(df, m_fn, ecs, scs, OUT_COVS, is_e, b_idx, rd_col=("is_e2" if "is_e2" in ecs else None))
        if st_nm == "3_Clinical_Plus_AllConstituents_With_pH_Plus_E2":
            llf_with_e2 = res["llf"]
        if st_nm == "4_Clinical_Plus_AllConstituents_With_pH_NoE2":
            llf_no_e2 = res["llf"]
        t = res["terms"].get("is_e2", {})
        m3c_rows.append({
            "database": db_lbl, "model_step": st_nm, "n_shared": res["n"], "events": res["ev"], "boot_ok": res["boot_ok"],
            "E2_aOR": t.get("aOR", np.nan), "E2_lo": t.get("lo", np.nan), "E2_hi": t.get("hi", np.nan),
            "E2_P_boot": t.get("P_boot", np.nan), "E2_RD_pp": t.get("rd", np.nan),
            "E2_RD_lo": t.get("rd_lo", np.nan), "E2_RD_hi": t.get("rd_hi", np.nan),
            "model_AUROC": round(res["auc"], 4), "model_logLik": round(res["llf"], 4),
            "two_dLL_vs_NoE2": np.nan,
        })
    for row_m3 in m3c_rows:
        if row_m3["database"] == db_lbl and row_m3["model_step"] == "3_Clinical_Plus_AllConstituents_With_pH_Plus_E2":
            row_m3["two_dLL_vs_NoE2"] = round(2.0 * (llf_with_e2 - llf_no_e2), 4)
    print(f"  {db_lbl} Weighted GLM 2*dLL adding E2 on top of continuous Stewart+pH: 2*dLL = {2*(llf_with_e2 - llf_no_e2):.4f}", flush=True)
pd.DataFrame(m3c_rows).to_csv(V4_RES / "V41_M3c_NESTED_E2_WITH_PH.csv", index=False)
print(pd.DataFrame(m3c_rows).to_string(index=False), flush=True)

# ==============================================================================
# 3. P0-3, P1-2, P1-4, P1-7: SAME-SAMPLE RAW AG vs ACAG, NONLINEAR TONICITY/OSM,
#    STRICT 0-24h SENSITIVITY, & LANDMARK-ONLY COVARIATE SENSITIVITY
# ==============================================================================
print("\n=== [3] Same-Sample AG vs ACAG, Nonlinear Tonicity/Osm, Strict 0-24h, Landmark-Only ===", flush=True)
m2b_rows = []
for db_lbl, df, is_e in [("MIMIC_IV", m_df, False), ("eICU_CRD", e_df, True)]:
    b_idx = make_boot_indices(df, is_e, 150, seed=20261123)

    # 3a. Exact same-sample Raw AG vs ACAG (All observed albumin & Alb < 3.0)
    for sub_nm, m_fn in [
        ("SameSample_ObservedAlbumin", lambda d: d["acag"].notna() & d["lm24_ag_calc"].notna()),
        ("SameSample_Hypoalbuminemia_lt3.0", lambda d: d["acag"].notna() & d["lm24_ag_calc"].notna() & (d["alb_m24_24h"] < 3.0)),
    ]:
        r_raw = run_ipow_glm(df, m_fn, ["lm24_ag_calc"], {"lm24_ag_calc": 4.0}, OUT_COVS, is_e, b_idx)
        r_ac  = run_ipow_glm(df, m_fn, ["acag"], {"acag": 4.0}, OUT_COVS, is_e, b_idx)
        for nm_v, rr, col_v in [("Raw_AG_per4", r_raw, "lm24_ag_calc"), ("ACAG_per4", r_ac, "acag")]:
            t = rr["terms"][col_v]
            m2b_rows.append({"database": db_lbl, "analysis_block": sub_nm, "contrast": nm_v, "n": rr["n"], "events": rr["ev"],
                             "boot_ok": rr["boot_ok"], "aOR": t["aOR"], "aOR_lo": t["lo"], "aOR_hi": t["hi"], "P_boot": t["P_boot"],
                             "rd_pp": np.nan, "rd_lo": np.nan, "rd_hi": np.nan, "extra_note": f"model_AUC={rr['auc']:.4f}"})

    # 3b. U-shaped / Nonlinearity check for Effective Tonicity & Calculated Osmolality (vs Fang & Ni 2026)
    d_nl = df.copy()
    d_nl["ton_low"]  = np.where(d_nl["lm24_osm_eff"].notna(), (d_nl["lm24_osm_eff"] < 275.0).astype(float), np.nan)
    d_nl["ton_high"] = np.where(d_nl["lm24_osm_eff"].notna(), (d_nl["lm24_osm_eff"] > 290.0).astype(float), np.nan)
    d_nl["osm_low"]  = np.where(d_nl["lm24_osm_calc"].notna(), (d_nl["lm24_osm_calc"] < 285.0).astype(float), np.nan)
    d_nl["osm_high"] = np.where(d_nl["lm24_osm_calc"].notna(), (d_nl["lm24_osm_calc"] > 300.0).astype(float), np.nan)
    r_ton = run_ipow_glm(d_nl, lambda d: d["lm24_osm_eff"].notna(), ["ton_low", "ton_high"], {}, OUT_COVS, is_e, b_idx)
    for col_v, lbl_v in [("ton_low", "Eff_Tonicity <275 vs 275-290"), ("ton_high", "Eff_Tonicity >290 vs 275-290")]:
        t = r_ton["terms"][col_v]
        m2b_rows.append({"database": db_lbl, "analysis_block": "Nonlinear_Tonicity_Bands", "contrast": lbl_v,
                         "n": r_ton["n"], "events": r_ton["ev"], "boot_ok": r_ton["boot_ok"],
                         "aOR": t["aOR"], "aOR_lo": t["lo"], "aOR_hi": t["hi"], "P_boot": t["P_boot"],
                         "rd_pp": np.nan, "rd_lo": np.nan, "rd_hi": np.nan, "extra_note": "Ref=275-290 mOsm/L"})
    r_osm = run_ipow_glm(d_nl, lambda d: d["lm24_osm_calc"].notna(), ["osm_low", "osm_high"], {}, OUT_COVS, is_e, b_idx)
    for col_v, lbl_v in [("osm_low", "Calc_Osm <285 vs 285-300"), ("osm_high", "Calc_Osm >300 vs 285-300")]:
        t = r_osm["terms"][col_v]
        m2b_rows.append({"database": db_lbl, "analysis_block": "Nonlinear_CalcOsm_Bands", "contrast": lbl_v,
                         "n": r_osm["n"], "events": r_osm["ev"], "boot_ok": r_osm["boot_ok"],
                         "aOR": t["aOR"], "aOR_lo": t["lo"], "aOR_hi": t["hi"], "P_boot": t["P_boot"],
                         "rd_pp": np.nan, "rd_lo": np.nan, "rd_hi": np.nan, "extra_note": "Ref=285-300 mOsm/kg"})

    # 3c. Strict [0, 24h)-only lab sensitivity (NO pre-ICU [-24, 0) fallback!)
    for col_v, lbl_v, sc, rdc in [
        ("acag_24only",        "ACAG_strict_0_24h (per +4)",          4.0, None),
        ("acag_nonlac_24only", "NonLac_ACAG_strict_0_24h (per +4)",   4.0, None),
        ("log_lac_24h",        "Lactate_strict_0_24h (log1p)",        1.0, None),
        ("hypoalb_24only",     "Hypoalbuminemia_strict_0_24h (<3.0)", 1.0, "hypoalb_24only"),
    ]:
        rr = run_ipow_glm(df, lambda d, c=col_v: d[c].notna(), [col_v], {col_v: sc}, OUT_COVS, is_e, b_idx, rd_col=rdc)
        t = rr["terms"][col_v]
        m2b_rows.append({"database": db_lbl, "analysis_block": "Strict_0_24h_Window_Only", "contrast": lbl_v,
                         "n": rr["n"], "events": rr["ev"], "boot_ok": rr["boot_ok"],
                         "aOR": t["aOR"], "aOR_lo": t["lo"], "aOR_hi": t["hi"], "P_boot": t["P_boot"],
                         "rd_pp": t["rd"], "rd_lo": t["rd_lo"], "rd_hi": t["rd_hi"], "extra_note": "Excludes [-24,0) fallback"})

    # 3d. Landmark-only covariates IPOW sensitivity (excluding retrospective ICD & surgery flags)
    for col_v, lbl_v, sc, rdc in [
        ("acidemia_ph735", "Acidemia pH<7.35 (Landmark-only covs)",  1.0, "acidemia_ph735"),
        ("ph_last_24h",    "Blood-gas pH -0.10 (Landmark-only covs)", -0.1, None),
        ("acag",           "ACAG +4 (Landmark-only covs)",            4.0, None),
        ("log_lac_any",    "Lactate log1p (Landmark-only covs)",      1.0, None),
        ("hypoalb_30",     "Albumin <3.0 (Landmark-only covs)",       1.0, "hypoalb_30"),
        ("hypercl_lowsid", "HyperCl low-SID (Landmark-only covs)",    1.0, "hypercl_lowsid"),
        ("is_e2",          "Locked E2 vs E0 (Landmark-only covs)",    1.0, "is_e2"),
    ]:
        rr = run_ipow_glm(df, lambda d, c=col_v: d[c].notna(), [col_v], {col_v: sc}, LANDMARK_ONLY_COVS, is_e, b_idx, rd_col=rdc, use_lm_only_obs=True)
        t = rr["terms"][col_v]
        m2b_rows.append({"database": db_lbl, "analysis_block": "LandmarkOnly_Covs_IPOW", "contrast": lbl_v,
                         "n": rr["n"], "events": rr["ev"], "boot_ok": rr["boot_ok"],
                         "aOR": t["aOR"], "aOR_lo": t["lo"], "aOR_hi": t["hi"], "P_boot": t["P_boot"],
                         "rd_pp": t["rd"], "rd_lo": t["rd_lo"], "rd_hi": t["rd_hi"], "extra_note": "Zero retrospective ICD/surgery"})

pd.DataFrame(m2b_rows).to_csv(V4_RES / "V41_M2b_SAMESAMPLE_AG_NONLINEAR_STRICT24H.csv", index=False)
print(pd.DataFrame(m2b_rows)[["database", "analysis_block", "contrast", "n", "aOR", "aOR_lo", "aOR_hi", "P_boot"]].to_string(index=False), flush=True)

# ==============================================================================
# 4. P0-4 & P1-6 & P1-7: FROZEN MIMIC-TO-eICU EXTERNAL PREDICTION
#    ON ALL eICU RETESTED STAYS + DIRECT PAIRWISE COMPARISONS
# ==============================================================================
m_all = m_df[m_df["post24_valid_cam"] == 1].copy().reset_index(drop=True)
e_all = e_df[e_df["post24_valid_cam"] == 1].copy().reset_index(drop=True)
print(f"\n=== [4] P0-4 Frozen MIMIC-to-eICU External Prediction (ALL {len(e_all):,} eICU Retested) ===", flush=True)

ROUT_VALS    = ["ph_last_24h", "log_lac_any", "log_bun_24h"]
STEWART_VALS = ["ph_last_24h", "log_lac_any", "log_bun_24h", "acag", "alb_m24_24h", "sid_elec", "lm24_osm_eff"]
MISS_COLS    = ["ph_miss", "lac_miss", "alb_miss", "panel_miss"]
IMP_ALL      = ["log_cr_base", "base_hgb", "log_wbc_base", "rass_min_24h"] + STEWART_VALS

for dd in (m_all, e_all):
    dd["ph_miss"]    = dd["ph_last_24h"].isna().astype(float)
    dd["lac_miss"]   = dd["lac_any_m24_24h"].isna().astype(float)
    dd["alb_miss"]   = dd["alb_m24_24h"].isna().astype(float)
    dd["panel_miss"] = dd["endo_lm24"].isna().astype(float)
    dd["e1_d"]       = (dd["endo_lm24"] == 1).astype(float)
    dd["e2_d"]       = (dd["endo_lm24"] == 2).astype(float)
    # Track raw availability flags before frozen median imputation
    dd["obs_k3"]     = dd["endo_lm24"].notna()
    dd["obs_alb"]    = dd["alb_m24_24h"].notna() & dd["acag"].notna()
    dd["obs_ph"]     = dd["ph_last_24h"].notna()
    dd["obs_7chem"]  = dd[STEWART_VALS].notna().all(axis=1)
    dd["obs_allpred"]= dd[IMP_ALL].notna().all(axis=1)

# Audit per-column imputation rate in eICU (ALL retested stays)
imp_audit = {c: round(100.0 * e_all[c].isna().mean(), 2) for c in IMP_ALL}
print(f"eICU (n={len(e_all):,}) per-column imputation %:", imp_audit, flush=True)

# SINGLE FROZEN MIMIC-IV MEDIANS (computed ONCE on ALL MIMIC retested stays!)
frozen_meds = {c: float(m_all[c].median()) for c in IMP_ALL}
for dd in (m_all, e_all):
    for c in IMP_ALL:
        dd[c + "_imp"] = dd[c].fillna(frozen_meds[c])

LM_IMP   = ["age", "female", "vent_24h", "vaso_24h", "propofol_24h", "benzo_24h",
            "dex_24h", "opioid_24h", "rass_min_24h_imp", "log_cr_base_imp", "base_hgb_imp", "log_wbc_base_imp"]
ROUT_IMP = [c + "_imp" for c in ROUT_VALS]
STEW_IMP = [c + "_imp" for c in STEWART_VALS]

SPECS = [
    ("M0_Clinical_Landmark",             LM_IMP),
    ("M1_Clin_Plus_Routine_pHLacBUN",    LM_IMP + ROUT_IMP),
    ("M2_Clin_Plus_StewartValues_NoMiss",LM_IMP + STEW_IMP),
    ("M3_Clin_Plus_OrderingMissOnly",    LM_IMP + MISS_COLS),
    ("M4_Clin_Plus_Stewart_And_Miss",    LM_IMP + STEW_IMP + MISS_COLS),
]

ym_all = m_all["evaluable_delirium"].astype(int).values
ye_all = e_all["evaluable_delirium"].astype(int).values

# Fit SINGLE FROZEN MIMIC-IV models once!
frozen_fits = {}
pm_all = {}
pe_all = {}
coeff_rows = []
for mnm, cols in SPECS:
    Xm = sm.add_constant(m_all[cols].astype(float))
    Xe = sm.add_constant(e_all[cols].astype(float), has_constant="add")
    fit = sm.Logit(ym_all, Xm).fit(disp=False)
    frozen_fits[mnm] = fit
    pm_all[mnm] = fit.predict(Xm).values
    pe_all[mnm] = fit.predict(Xe).values
    for term_nm, coef_v in fit.params.items():
        base_col = term_nm.replace("_imp", "")
        coeff_rows.append({
            "model": mnm, "term": term_nm, "frozen_coef": round(float(coef_v), 6),
            "frozen_mimic_median": round(frozen_meds[base_col], 4) if base_col in frozen_meds else np.nan,
            f"eicu_all{len(e_all)}_imputed_pct": imp_audit.get(base_col, 0.0),
        })

# Also fit Locked K3 model on K3-evaluable MIMIC subset (dynamic train_n=len(m_k3)) for exact head-to-head comparison!
m_k3 = m_all[m_all["obs_k3"]].copy()
fit_k3 = sm.Logit(m_k3["evaluable_delirium"].astype(int).values,
                  sm.add_constant(m_k3[LM_IMP + ["e1_d", "e2_d"]].astype(float))).fit(disp=False)
pe_k3_all = fit_k3.predict(sm.add_constant(e_all[LM_IMP + ["e1_d", "e2_d"]].astype(float), has_constant="add")).values
pm_k3_sub = fit_k3.predict(sm.add_constant(m_k3[LM_IMP + ["e1_d", "e2_d"]].astype(float))).values
for term_nm, coef_v in fit_k3.params.items():
    base_col = term_nm.replace("_imp", "")
    coeff_rows.append({
        "model": f"M_K3_Locked (train_n={len(m_k3)})", "term": term_nm, "frozen_coef": round(float(coef_v), 6),
        "frozen_mimic_median": round(frozen_meds[base_col], 4) if base_col in frozen_meds else np.nan,
        f"eicu_all{len(e_all)}_imputed_pct": imp_audit.get(base_col, 0.0),
    })

pd.DataFrame(coeff_rows).to_csv(V4_RES / "V41_M4d_FROZEN_MODEL_COEFFS.csv", index=False)

def cal_metrics(y, p):
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1.0 - np.clip(p, 1e-6, 1 - 1e-6)))
    slope = float(sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1])
    citl  = float(sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit().params[0])
    return citl, slope

EVAL_SUBSETS = [
    ("1_All_Retested_eICU",             np.ones(len(e_all), dtype=bool), np.ones(len(m_all), dtype=bool), False),
    ("2_Complete_K3_Panel_Subset",      e_all["obs_k3"].values,          m_all["obs_k3"].values,          True),
    ("3_Observed_Albumin_ACAG_Subset",  e_all["obs_alb"].values,         m_all["obs_alb"].values,         False),
    ("4_Observed_BloodGas_pH_Subset",   e_all["obs_ph"].values,          m_all["obs_ph"].values,          False),
    ("5_Complete_7Chem_ZeroChemImp",    e_all["obs_7chem"].values,       m_all["obs_7chem"].values,       False),
    ("6_Complete_AllPreds_ZeroAnyImp",  e_all["obs_allpred"].values,     m_all["obs_allpred"].values,     False),
]

pred_rows = []
cal_dec_rows = []
hosp_cal_rows = []

for sub_lbl, e_mask, m_mask, include_k3 in EVAL_SUBSETS:
    idx_e = np.where(e_mask)[0]
    idx_m = np.where(m_mask)[0]
    ye_s = ye_all[idx_e]
    ym_s = ym_all[idx_m]
    hosp_s = e_all["hospitalid"].values[idx_e]
    hosps = np.unique(hosp_s)
    hmap = {h: np.where(hosp_s == h)[0] for h in hosps}

    mod_names = [mnm for mnm, _ in SPECS] + (["M_K3_Locked"] if include_k3 else [])
    pe_s = {mnm: pe_all[mnm][idx_e] for mnm, _ in SPECS}
    pm_s = {mnm: pm_all[mnm][idx_m] for mnm, _ in SPECS}
    if include_k3:
        pe_s["M_K3_Locked"] = pe_k3_all[idx_e]
        pm_s["M_K3_Locked"] = pm_k3_sub

    rng = np.random.default_rng(20261123)
    b_auc   = {m: [] for m in mod_names}
    b_d_m0  = {m: [] for m in mod_names}
    b_d_m1  = {m: [] for m in mod_names}
    b_d_m3  = {m: [] for m in mod_names}
    b_d_k3  = {m: [] for m in mod_names}
    b_brier   = {m: [] for m in mod_names}
    b_dbrier0 = {m: [] for m in mod_names}
    b_dbrier1 = {m: [] for m in mod_names}
    b_citl    = {m: [] for m in mod_names}
    b_slope   = {m: [] for m in mod_names}
    b_dslope0 = {m: [] for m in mod_names}
    b_dslope1 = {m: [] for m in mod_names}

    for _ in range(500):
        bi = np.concatenate([hmap[h] for h in rng.choice(hosps, size=len(hosps), replace=True)])
        yb = ye_s[bi]
        if yb.sum() < 15:
            continue
        a_m0 = roc_auc_score(yb, pe_s["M0_Clinical_Landmark"][bi])
        a_m1 = roc_auc_score(yb, pe_s["M1_Clin_Plus_Routine_pHLacBUN"][bi])
        a_m3 = roc_auc_score(yb, pe_s["M3_Clin_Plus_OrderingMissOnly"][bi])
        a_k3 = roc_auc_score(yb, pe_s["M_K3_Locked"][bi]) if include_k3 else np.nan
        br_m0 = float(brier_score_loss(yb, pe_s["M0_Clinical_Landmark"][bi]))
        br_m1 = float(brier_score_loss(yb, pe_s["M1_Clin_Plus_Routine_pHLacBUN"][bi]))
        try:
            _, sl_m0 = cal_metrics(yb, pe_s["M0_Clinical_Landmark"][bi])
        except Exception:
            sl_m0 = np.nan
        try:
            _, sl_m1 = cal_metrics(yb, pe_s["M1_Clin_Plus_Routine_pHLacBUN"][bi])
        except Exception:
            sl_m1 = np.nan
        for m in mod_names:
            ai = roc_auc_score(yb, pe_s[m][bi])
            bri = float(brier_score_loss(yb, pe_s[m][bi]))
            b_auc[m].append(ai)
            b_d_m0[m].append(ai - a_m0)
            b_d_m1[m].append(ai - a_m1)
            b_d_m3[m].append(ai - a_m3)
            b_brier[m].append(bri)
            b_dbrier0[m].append(bri - br_m0)
            b_dbrier1[m].append(bri - br_m1)
            if include_k3:
                b_d_k3[m].append(ai - a_k3)
            try:
                ci_b, sl_b = cal_metrics(yb, pe_s[m][bi])
                b_citl[m].append(ci_b); b_slope[m].append(sl_b)
                if np.isfinite(sl_m0):
                    b_dslope0[m].append(sl_b - sl_m0)
                if np.isfinite(sl_m1):
                    b_dslope1[m].append(sl_b - sl_m1)
            except Exception:
                pass

    a0_pt = roc_auc_score(ye_s, pe_s["M0_Clinical_Landmark"])
    a1_pt = roc_auc_score(ye_s, pe_s["M1_Clin_Plus_Routine_pHLacBUN"])
    a3_pt = roc_auc_score(ye_s, pe_s["M3_Clin_Plus_OrderingMissOnly"])
    ak3_pt = roc_auc_score(ye_s, pe_s["M_K3_Locked"]) if include_k3 else np.nan
    br0_pt = float(brier_score_loss(ye_s, pe_s["M0_Clinical_Landmark"]))
    br1_pt = float(brier_score_loss(ye_s, pe_s["M1_Clin_Plus_Routine_pHLacBUN"]))
    _, sl0_pt = cal_metrics(ye_s, pe_s["M0_Clinical_Landmark"])
    _, sl1_pt = cal_metrics(ye_s, pe_s["M1_Clin_Plus_Routine_pHLacBUN"])

    for m in mod_names:
        ae = roc_auc_score(ye_s, pe_s[m])
        am = roc_auc_score(ym_s, pm_s[m])
        bri_pt = float(brier_score_loss(ye_s, pe_s[m]))
        citl, slope = cal_metrics(ye_s, pe_s[m])
        pred_rows.append({
            "eval_subset": sub_lbl, "model": m,
            "train_n_frozen": len(m_k3) if m == "M_K3_Locked" else len(m_all),
            "eicu_n": len(ye_s), "eicu_events": int(ye_s.sum()), "eicu_prev_pct": round(100.0 * ye_s.mean(), 2),
            "eicu_hospitals": len(hosps),
            "MIMIC_AUROC": round(am, 4), "eICU_AUROC": round(ae, 4),
            "eICU_AUROC_lo": round(float(np.percentile(b_auc[m], 2.5)), 4),
            "eICU_AUROC_hi": round(float(np.percentile(b_auc[m], 97.5)), 4),
            "dAUC_vs_Clin": round(ae - a0_pt, 4),
            "dAUC_vs_Clin_lo": round(float(np.percentile(b_d_m0[m], 2.5)), 4),
            "dAUC_vs_Clin_hi": round(float(np.percentile(b_d_m0[m], 97.5)), 4),
            "dAUC_vs_Routine": round(ae - a1_pt, 4),
            "dAUC_vs_Routine_lo": round(float(np.percentile(b_d_m1[m], 2.5)), 4),
            "dAUC_vs_Routine_hi": round(float(np.percentile(b_d_m1[m], 97.5)), 4),
            "dAUC_vs_MissOnly": round(ae - a3_pt, 4),
            "dAUC_vs_MissOnly_lo": round(float(np.percentile(b_d_m3[m], 2.5)), 4),
            "dAUC_vs_MissOnly_hi": round(float(np.percentile(b_d_m3[m], 97.5)), 4),
            "dAUC_vs_K3": round(ae - ak3_pt, 4) if include_k3 else np.nan,
            "dAUC_vs_K3_lo": round(float(np.percentile(b_d_k3[m], 2.5)), 4) if include_k3 else np.nan,
            "dAUC_vs_K3_hi": round(float(np.percentile(b_d_k3[m], 97.5)), 4) if include_k3 else np.nan,
            "eICU_Brier": round(bri_pt, 5),
            "Brier_lo": round(float(np.percentile(b_brier[m], 2.5)), 5),
            "Brier_hi": round(float(np.percentile(b_brier[m], 97.5)), 5),
            "dBrier_vs_Clin": round(bri_pt - br0_pt, 5),
            "dBrier_vs_Clin_lo": round(float(np.percentile(b_dbrier0[m], 2.5)), 5),
            "dBrier_vs_Clin_hi": round(float(np.percentile(b_dbrier0[m], 97.5)), 5),
            "dBrier_vs_Routine": round(bri_pt - br1_pt, 5),
            "dBrier_vs_Routine_lo": round(float(np.percentile(b_dbrier1[m], 2.5)), 5),
            "dBrier_vs_Routine_hi": round(float(np.percentile(b_dbrier1[m], 97.5)), 5),
            "eICU_CITL": round(citl, 3),
            "CITL_lo": round(float(np.percentile(b_citl[m], 2.5)), 3),
            "CITL_hi": round(float(np.percentile(b_citl[m], 97.5)), 3),
            "eICU_Slope": round(slope, 3),
            "Slope_lo": round(float(np.percentile(b_slope[m], 2.5)), 3),
            "Slope_hi": round(float(np.percentile(b_slope[m], 97.5)), 3),
            "dSlope_vs_Clin": round(slope - sl0_pt, 3),
            "dSlope_vs_Clin_lo": round(float(np.percentile(b_dslope0[m], 2.5)), 3),
            "dSlope_vs_Clin_hi": round(float(np.percentile(b_dslope0[m], 97.5)), 3),
            "dSlope_vs_Routine": round(slope - sl1_pt, 3),
            "dSlope_vs_Routine_lo": round(float(np.percentile(b_dslope1[m], 2.5)), 3),
            "dSlope_vs_Routine_hi": round(float(np.percentile(b_dslope1[m], 97.5)), 3),
        })

    # Calibration deciles & hospital-level calibration on All_Retested_eICU for M0, M1, M2
    if sub_lbl == "1_All_Retested_eICU":
        for m in ["M0_Clinical_Landmark", "M1_Clin_Plus_Routine_pHLacBUN", "M2_Clin_Plus_StewartValues_NoMiss"]:
            q = pd.qcut(pe_s[m], q=10, labels=False, duplicates="drop")
            for dec in sorted(np.unique(q)):
                sel = (q == dec)
                cal_dec_rows.append({
                    "model": m, "decile": int(dec) + 1, "n": int(sel.sum()),
                    "pred_mean_pct": round(100.0 * float(pe_s[m][sel].mean()), 2),
                    "obs_mean_pct": round(100.0 * float(ye_s[sel].mean()), 2),
                })
            # Hospital-level calibration across hospitals with >= 10 events & >= 30 stays
            h_citls, h_slopes, h_aucs = [], [], []
            for h in hosps:
                ih = hmap[h]
                if len(ih) >= 30 and ye_s[ih].sum() >= 10 and (len(ih) - ye_s[ih].sum()) >= 10:
                    try:
                        ci_h, sl_h = cal_metrics(ye_s[ih], pe_s[m][ih])
                        if np.isfinite(ci_h) and np.isfinite(sl_h):
                            h_citls.append(ci_h); h_slopes.append(sl_h)
                            h_aucs.append(float(roc_auc_score(ye_s[ih], pe_s[m][ih])))
                    except Exception:
                        pass
            hosp_cal_rows.append({
                "model": m, "n_hosp_ge10ev": len(h_citls),
                "hosp_AUROC_med_iqr": f"{np.median(h_aucs):.3f} ({np.percentile(h_aucs,25):.3f}-{np.percentile(h_aucs,75):.3f})",
                "hosp_CITL_med_iqr": f"{np.median(h_citls):.3f} ({np.percentile(h_citls,25):.3f}-{np.percentile(h_citls,75):.3f})",
                "hosp_Slope_med_iqr": f"{np.median(h_slopes):.3f} ({np.percentile(h_slopes,25):.3f}-{np.percentile(h_slopes,75):.3f})",
            })

pred_df = pd.DataFrame(pred_rows)
pred_df.to_csv(V4_RES / "V41_M4c_UNIFIED_EXTERNAL_PREDICTION.csv", index=False)
pd.DataFrame(cal_dec_rows).to_csv(V4_RES / "V41_M4e_CALIBRATION_DECILES.csv", index=False)
pd.DataFrame(hosp_cal_rows).to_csv(V4_RES / "V41_M4f_HOSPITAL_CALIBRATION.csv", index=False)
print("\nHospital-level calibration (hospitals with >=30 stays & >=10 events):")
print(pd.DataFrame(hosp_cal_rows).to_string(index=False), flush=True)

# ==============================================================================
# 5. v6.0 CRITICAL-2 ADDITION: MEASURED-SIG_full COMPLETE-CASE PREDICTION CHECK
#    Directly tests adding true Stewart inputs (SIG_full, pCO2, PO4, Mg, Ca)
#    on stays where SIG_full_anylac is actually measured!
# ==============================================================================
print("\n=== [5] v6.0 Measured-SIG_full Complete-Case External Prediction Sensitivity ===", flush=True)
sig_extra = ["sig_full_anylac", "pco2_last_24h", "po4_m24_24h", "mg_m24_24h"]
m_sig = m_all[m_all[sig_extra].notna().all(axis=1)].copy().reset_index(drop=True)
e_sig = e_all[e_all[sig_extra].notna().all(axis=1)].copy().reset_index(drop=True)
ym_sig = m_sig["evaluable_delirium"].astype(int).values
ye_sig = e_sig["evaluable_delirium"].astype(int).values
sig_specs = [
    ("M0_Clinical_Landmark", LM_IMP),
    ("M1_Clin_Plus_Routine_pHLacBUN", LM_IMP + ROUT_IMP),
    ("M2_Clin_Plus_7AnalytePanel", LM_IMP + STEW_IMP),
    ("M2_Plus_TrueStewart_SIGfull_PCO2_PO4_Mg", LM_IMP + STEW_IMP + sig_extra),
]
pe_sig = {}
pm_sig = {}
for mnm, cols in sig_specs:
    Xm_s = sm.add_constant(m_sig[cols].astype(float))
    Xe_s = sm.add_constant(e_sig[cols].astype(float), has_constant="add")
    f_s = sm.Logit(ym_sig, Xm_s).fit(disp=False)
    pm_sig[mnm] = f_s.predict(Xm_s).values
    pe_sig[mnm] = f_s.predict(Xe_s).values

uh_sig = np.unique(e_sig["hospitalid"].values)
hmap_sig = {h: np.where(e_sig["hospitalid"].values == h)[0] for h in uh_sig}
rng_s = np.random.default_rng(20261130)
b_sig_d1 = {mnm: [] for mnm, _ in sig_specs}
b_sig_d2 = {mnm: [] for mnm, _ in sig_specs}
for _ in range(500):
    bi = np.concatenate([hmap_sig[h] for h in rng_s.choice(uh_sig, size=len(uh_sig), replace=True)])
    if ye_sig[bi].sum() < 10 or (len(bi) - ye_sig[bi].sum()) < 10:
        continue
    a1_b = roc_auc_score(ye_sig[bi], pe_sig["M1_Clin_Plus_Routine_pHLacBUN"][bi])
    a2_b = roc_auc_score(ye_sig[bi], pe_sig["M2_Clin_Plus_7AnalytePanel"][bi])
    for mnm, _ in sig_specs:
        ab = roc_auc_score(ye_sig[bi], pe_sig[mnm][bi])
        b_sig_d1[mnm].append(ab - a1_b)
        b_sig_d2[mnm].append(ab - a2_b)

a1_sig = roc_auc_score(ye_sig, pe_sig["M1_Clin_Plus_Routine_pHLacBUN"])
a2_sig = roc_auc_score(ye_sig, pe_sig["M2_Clin_Plus_7AnalytePanel"])
sig_rows = []
for mnm, _ in sig_specs:
    ae_s = roc_auc_score(ye_sig, pe_sig[mnm])
    am_s = roc_auc_score(ym_sig, pm_sig[mnm])
    br_s = float(brier_score_loss(ye_sig, pe_sig[mnm]))
    ci_s, sl_s = cal_metrics(ye_sig, pe_sig[mnm])
    sig_rows.append({
        "model": mnm, "mimic_n": len(m_sig), "eicu_n": len(e_sig),
        "eicu_events": int(ye_sig.sum()), "eicu_hospitals": len(uh_sig),
        "MIMIC_AUROC": round(am_s, 4), "eICU_AUROC": round(ae_s, 4),
        "dAUC_vs_M1": round(ae_s - a1_sig, 4),
        "dAUC_vs_M1_lo": round(float(np.percentile(b_sig_d1[mnm], 2.5)), 4),
        "dAUC_vs_M1_hi": round(float(np.percentile(b_sig_d1[mnm], 97.5)), 4),
        "dAUC_vs_M2_7Analyte": round(ae_s - a2_sig, 4),
        "dAUC_vs_M2_lo": round(float(np.percentile(b_sig_d2[mnm], 2.5)), 4),
        "dAUC_vs_M2_hi": round(float(np.percentile(b_sig_d2[mnm], 97.5)), 4),
        "eICU_Brier": round(br_s, 5), "eICU_CITL": round(ci_s, 3), "eICU_Slope": round(sl_s, 3),
    })
sig_df = pd.DataFrame(sig_rows)
sig_df.to_csv(V4_RES / "V60_MEASURED_SIG_FULL_PREDICTION.csv", index=False)
print(sig_df.to_string(index=False), flush=True)

print(pred_df[["eval_subset", "model", "eicu_n", "eICU_AUROC", "dAUC_vs_Clin", "dAUC_vs_Clin_lo", "dAUC_vs_Clin_hi", "dAUC_vs_Routine", "eICU_Slope", "eICU_Brier"]].to_string(index=False), flush=True)
print("\n=== v6.0 PILLAR C COMPLETED SUCCESSFULLY ===", flush=True)
