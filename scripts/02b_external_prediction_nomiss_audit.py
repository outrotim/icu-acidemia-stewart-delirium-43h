import os
#!/usr/bin/env python3
"""
Paper 1 v4 — Module M4b: Zero-Refit External Prediction Clinician-Ordering Bias Audit
(`02b_external_prediction_nomiss_audit.py`)

Explicitly separates test-ordering missingness indicators (`alb_miss`, `lac_miss`, `ph_miss`)
from pure quantitative Stewart laboratory values across three external validation cohorts:
  1. All_Retested_FrozenImputed (n=4,323; 39 hospitals)
  2. Observed_Albumin_ACAG_Subset (n=3,224; 39 hospitals)
  3. Complete_Stewart_AlbLacpH_NoImpute (n=664; 33 hospitals; zero lab imputation)
500 hospital-cluster bootstrap replicates in eICU-CRD; frozen MIMIC-IV medians & coefficients.
"""
import json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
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

def load_merged(db):
    r3 = pd.read_csv(R3_PRIV / f"{db}_lm24_r3.csv")
    r3 = r3[(r3["is_neuro"] == 0) & (r3["hypertonic_24h"] == 0)].copy().reset_index(drop=True)
    r3["stay_id"] = r3["stay_id"].astype(str)
    st = pd.read_csv(V4_PRIV / f"{db}_stewart_day1_v4.csv")
    st["stay_id"] = st["stay_id"].astype(str)
    df = r3.merge(st, on="stay_id", how="left")
    df["endo_lm24"]    = score_locked_k3(df, "lm24")
    df["log_cr_base"]  = np.log1p(df["base_cr"].clip(0.1, 20.0))
    df["log_wbc_base"] = np.log1p(df["base_wbc"].clip(0.2, 100.0))
    df["log_bun_24h"]  = np.log1p(df["lm24_bun"].clip(1.0, 250.0))
    df["log_lac_any"]  = np.log1p(df["lac_any_m24_24h"].clip(0.1, 30.0))
    return df

LANDMARK_ONLY_COVS = [
    "age", "female", "vent_24h", "vaso_24h", "propofol_24h", "benzo_24h",
    "dex_24h", "opioid_24h", "rass_min_24h", "log_cr_base", "base_hgb", "log_wbc_base"
]
STEWART_VALS = ["acag_imp", "log_lac_any", "sid_imp", "alb_m24_24h", "ph_last_24h", "lm24_osm_eff", "log_bun_24h"]
MISS_INDS    = ["alb_miss", "lac_miss", "ph_miss"]
IMP_COLS     = ["log_cr_base", "base_hgb", "log_wbc_base"] + STEWART_VALS

def cal_metrics(y, p):
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1.0 - np.clip(p, 1e-6, 1 - 1e-6)))
    slope = float(sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1])
    citl  = float(sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit().params[0])
    return citl, slope

def run_subset(m_raw, e_raw, subset_name, seed=20261122):
    m_sub = m_raw.copy(); e_sub = e_raw.copy()
    for dd in (m_sub, e_sub):
        dd["alb_miss"] = dd["alb_m24_24h"].isna().astype(float)
        dd["lac_miss"] = dd["lac_any_m24_24h"].isna().astype(float)
        dd["ph_miss"]  = dd["ph_last_24h"].isna().astype(float)
        dd["acag_imp"] = dd["acag"]
        dd["sid_imp"]  = dd["sid_elec"]
    # Freeze MIMIC training medians strictly inside training subset
    meds = {c: float(m_sub[c].median()) for c in IMP_COLS}
    for dd in (m_sub, e_sub):
        for c in IMP_COLS:
            dd[c] = dd[c].fillna(meds[c])

    active_miss = [c for c in MISS_INDS if m_sub[c].nunique() > 1]
    specs = [
        ("1_Clinical_Only",                          LANDMARK_ONLY_COVS),
        ("2_Clinical_Plus_OrderingMissOnly",         LANDMARK_ONLY_COVS + active_miss),
        ("3_Clinical_Plus_StewartValuesOnly_NoMiss", LANDMARK_ONLY_COVS + STEWART_VALS),
        ("4_Clinical_Plus_Stewart_And_Miss",         LANDMARK_ONLY_COVS + STEWART_VALS + active_miss),
    ]
    pm, pe = {}, {}
    ym = m_sub["evaluable_delirium"].astype(int).values
    ye = e_sub["evaluable_delirium"].astype(int).values
    for nm, cols in specs:
        Xm = sm.add_constant(m_sub[cols].astype(float))
        Xe = sm.add_constant(e_sub[cols].astype(float), has_constant="add")
        fit = sm.Logit(ym, Xm).fit(disp=False)
        pm[nm] = fit.predict(Xm).values
        pe[nm] = fit.predict(Xe).values

    hosps = e_sub["hospitalid"].unique()
    hmap = {h: np.where(e_sub["hospitalid"].values == h)[0] for h in hosps}
    rng = np.random.default_rng(seed)
    b_auc = {nm: [] for nm, _ in specs}
    b_del = {nm: [] for nm, _ in specs}
    for _ in range(500):
        bi = np.concatenate([hmap[h] for h in rng.choice(hosps, size=len(hosps), replace=True)])
        yb = ye[bi]
        if yb.sum() < 15: continue
        aref = roc_auc_score(yb, pe["1_Clinical_Only"][bi])
        for nm, _ in specs:
            ai = roc_auc_score(yb, pe[nm][bi])
            b_auc[nm].append(ai); b_del[nm].append(ai - aref)

    ref_e = roc_auc_score(ye, pe["1_Clinical_Only"])
    rows = []
    for nm, _ in specs:
        ae = roc_auc_score(ye, pe[nm])
        am = roc_auc_score(ym, pm[nm])
        citl, slope = cal_metrics(ye, pe[nm])
        rows.append({
            "cohort_subset": subset_name, "model": nm,
            "train_n": len(m_sub), "ext_n": len(e_sub), "ext_events": int(ye.sum()), "ext_hosp": len(hosps),
            "MIMIC_AUROC": round(am, 4), "eICU_AUROC": round(ae, 4),
            "eICU_AUROC_lo": round(float(np.percentile(b_auc[nm], 2.5)), 4),
            "eICU_AUROC_hi": round(float(np.percentile(b_auc[nm], 97.5)), 4),
            "delta_vs_Clin": round(ae - ref_e, 4),
            "delta_lo": round(float(np.percentile(b_del[nm], 2.5)), 4),
            "delta_hi": round(float(np.percentile(b_del[nm], 97.5)), 4),
            "eICU_Brier": round(float(brier_score_loss(ye, pe[nm])), 5),
            "eICU_CITL": round(citl, 3), "eICU_Slope": round(slope, 3),
        })
    return rows

if __name__ == "__main__":
    m_df = load_merged("mimic")
    e_df = load_merged("eicu")
    m_pr = m_df[(m_df["post24_valid_cam"] == 1) & (m_df["endo_lm24"].notna())].copy()
    e_pr = e_df[(e_df["post24_valid_cam"] == 1) & (e_df["endo_lm24"].notna())].copy()

    out = []
    out += run_subset(m_pr, e_pr, "All_Retested_FrozenImputed", seed=20261122)
    out += run_subset(
        m_pr[m_pr["alb_m24_24h"].notna() & m_pr["acag"].notna()],
        e_pr[e_pr["alb_m24_24h"].notna() & e_pr["acag"].notna()],
        "Observed_Albumin_ACAG_Subset", seed=20261122
    )
    out += run_subset(
        m_pr[m_pr["alb_m24_24h"].notna() & m_pr["lac_any_m24_24h"].notna() & m_pr["ph_last_24h"].notna()],
        e_pr[e_pr["alb_m24_24h"].notna() & e_pr["lac_any_m24_24h"].notna() & e_pr["ph_last_24h"].notna()],
        "Complete_Stewart_AlbLacpH_NoImpute", seed=20261122
    )
    res_df = pd.DataFrame(out)
    res_df.to_csv(V4_RES / "V4_M4b_STEWART_NO_MISS_BENCHMARK.csv", index=False)
    print(res_df[["cohort_subset", "model", "eICU_AUROC", "delta_vs_Clin", "delta_lo", "delta_hi", "eICU_Slope"]].to_string(index=False))
