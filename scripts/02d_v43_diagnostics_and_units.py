import os
#!/usr/bin/env python3
"""
Paper 1 v4.5 — Unified IPOW Audit, Exact-Timestamp Stay-Level Outcome Reconciliation,
Full-Pipeline Bootstrapped Sensitivities, & Unit-Harmonized Lab/Specimen Audit
(`02d_v43_diagnostics_and_units.py`)

Closes Codex Round 5 P1-1, P1-2, P1-3:
  1. `V41_M1c_PH_SELECTION_AND_BASELINES.csv`:
     - Exact synced IPOW ESS (identical `compute_ipow()` as `02`/`02c`) + SHA-256 input/output hashes.
  2. `V41_P02b_OUTCOME_RECONCILIATION.csv`:
     - Exact raw-timestamp stay-by-stay 3x3 state-transition reconciliation between R3 `[24, 168)`
       and strict `(24, min(168, exact_icu_terminal))` (recovering the 1 MIMIC stay with last NEG
       1 second before outtime -> `15,714 / 2,350` MIMIC, `5,103 / 563` eICU).
     - Full-pipeline bootstrapped IPOW acidemia aOR under R3 vs strict outcomes.
     - Both (a) primary frozen MIMIC model (`15,718`, identical `02c` clipping & medians) evaluated
       unchanged on strict eICU (`5,103`), and (b) strict-retrained MIMIC (`15,714 -> 5,103`).
  3. `V41_M1d_LAB_UNITS_AND_BG_TYPE_AUDIT.csv`:
     - Pre-harmonization AND post-harmonization eICU lab units (reflecting deterministic
       hospital-verified `ca_ion` mg/dL -> mmol/L conversion before bounds `[0.4, 2.5]` mmol/L)
     - MIMIC-IV exact `specimen_id`-linked last day-1 pH specimen breakdown (`ART.` vs `VEN.` etc.).
  4. `V41_M1e_PH_WITHIN_SUBSET_AND_ARTERIAL_SENS.csv`:
     - ALL IPOW sensitivities computed with TRUE 150-replicate full-pipeline bootstrapping
       (resampling eligible cohort + refitting IPOW weights + weighted outcome GLM inside every draw):
       * Within-measured-pH reassessment IPOW including pH itself
       * Clean within-non-acidemic (`pH >= 7.35` only) low bicarbonate (`HCO3- < 22 vs >= 22`)
       * MIMIC arterial-only (`ART.`) exact last day-1 pH sensitivity
       * eICU unit-harmonized `SIG_full` excluding unconverted-mmol/L Hospital 394
       * Verified exact count of MIMIC nested-E2 stays without paired PCO2 (`356`)
"""
import csv, gzip, hashlib, json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import statsmodels.api as sm
import warnings

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("PAPER1_ROOT", "."))
R3_PRIV = ROOT / "revision_r3/clinical/private"
LOCKED_JSON = ROOT / "results/LOCKED_ACIDOSM_CLASSIFIER_PARAMS.json"
V4 = ROOT / "revision_v4_mechanism"
V4_PRIV = V4 / "private"
V4_RES = V4 / "results"

MIMIC_DIR = Path("<PHYSIONET_DATA_ROOT> H2/mimic_downloads/mimiciv_v31")
EICU_DIR = Path("<PHYSIONET_DATA_ROOT> H2/mimic_downloads/eicu_crd/physionet.org/files/eicu-crd/2.0")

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

locked = json.loads(LOCKED_JSON.read_text())
c_old = np.array(locked["scaler_center"]); s_old = np.array(locked["scaler_scale"])
m_old = np.array(locked["ranked_means"]);  v_old = np.array(locked["ranked_vars"]); w_old = np.array(locked["ranked_weights"])


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def score_k3_pfx(df, pfx):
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


def compute_ipow(df, is_eicu, ret_col="post24_valid_cam", include_ph=False):
    cov_list = [c for c in OBS_COVS if c in df.columns]
    Xo = df[cov_list].fillna(0.0).astype(float)
    Xo = (Xo - Xo.mean()) / Xo.std().replace(0, 1.0)
    ph_d = pd.DataFrame(index=df.index)
    for pc in ("endo_base", "endo_lm24"):
        for kv in (1, 2):
            ph_d[f"{pc}_{kv}"] = (df[pc] == kv).astype(float)
        ph_d[f"{pc}_na"] = df[pc].isna().astype(float)
    Xo = pd.concat([Xo, ph_d], axis=1)
    if include_ph and "ph_last_24h" in df.columns:
        v = df["ph_last_24h"].fillna(df["ph_last_24h"].median())
        Xo["ph_z"] = (v - v.mean()) / max(v.std(), 1e-6)
    if is_eicu:
        hd = pd.get_dummies(df["hospitalid"].astype(str), prefix="h", drop_first=True).astype(float)
        Xo = pd.concat([Xo, hd], axis=1)
    yo = df[ret_col].astype(int).values
    raw_p = LogisticRegression(C=1.0, max_iter=1500).fit(Xo.values, yo).predict_proba(Xo.values)[:, 1]
    po = np.clip(raw_p, 0.05, 0.995)
    return np.where(yo == 1, float(yo.mean()) / po, np.nan), raw_p


def fit_full_pipeline_ipow(
    df_elig, mask_fn, exp_col, scale, is_eicu,
    ret_col="post24_valid_cam", y_col="evaluable_delirium",
    include_ph_in_w=False, n_boot=150, seed=20261122,
):
    """
    TRUE full-pipeline bootstrap matching primary `02_stewart_mechanistic_decomposition.py`:
    Inside EVERY resample of patients (MIMIC) or hospitals (eICU) from `df_elig`:
      1. Refits stabilised IPOW reassessment propensity model (`compute_ipow`)
      2. Subsets to `mask_fn` & `ret_col == 1` & non-missing outcome/exposure
      3. Re-imputes covariate medians inside the draw
      4. Fits weighted outcome GLM (`var_weights=w_ipow`) and computes aOR & standardized RD.
    """
    def _one(d_full):
        w, _ = compute_ipow(d_full, is_eicu=is_eicu, ret_col=ret_col, include_ph=include_ph_in_w)
        d = d_full.copy()
        d["_w"] = w
        sub = d.loc[mask_fn(d)].copy()
        sub = sub[sub[ret_col] == 1].dropna(subset=[y_col, exp_col, "_w"]).copy()
        if len(sub) < 60 or sub[y_col].sum() < 15:
            return None
        covs = [c for c in OUT_COVS if c in sub.columns and sub[c].nunique(dropna=True) > 1 and c != exp_col]
        for c in covs:
            if sub[c].isna().any():
                sub[c] = sub[c].fillna(sub[c].median())
        sub["_x"] = sub[exp_col].astype(float) / scale
        X = sm.add_constant(sub[["_x"] + covs].astype(float), has_constant="add")
        y = sub[y_col].astype(float).values
        wt = sub["_w"].astype(float).values
        fit = sm.GLM(y, X, family=sm.families.Binomial(), var_weights=wt).fit()
        b = float(fit.params["_x"])
        rd = np.nan
        if set(sub["_x"].unique()).issubset({0.0, 1.0}):
            X1 = X.copy(); X1["_x"] = 1.0
            X0 = X.copy(); X0["_x"] = 0.0
            rd = 100.0 * float(np.average(fit.predict(X1) - fit.predict(X0), weights=wt))
        return {"b": b, "rd": rd, "n": len(sub), "events": int(y.sum())}

    pt = _one(df_elig)
    if pt is None:
        return {"n": 0, "events": 0, "boot_ok": 0, "aOR": np.nan, "aOR_lo": np.nan, "aOR_hi": np.nan, "RD_pp": np.nan, "RD_lo": np.nan, "RD_hi": np.nan}
    rng = np.random.default_rng(seed)
    if is_eicu:
        hosps = df_elig["hospitalid"].unique()
        hmap = {h: np.where(df_elig["hospitalid"].values == h)[0] for h in hosps}
    bs, rds = [], []
    for _ in range(n_boot):
        idx = np.concatenate([hmap[h] for h in rng.choice(hosps, size=len(hosps), replace=True)]) if is_eicu else rng.integers(0, len(df_elig), size=len(df_elig))
        try:
            rb = _one(df_elig.iloc[idx].reset_index(drop=True))
            if rb is not None and np.isfinite(rb["b"]) and abs(rb["b"]) < 8.0:
                bs.append(rb["b"])
                if np.isfinite(rb["rd"]):
                    rds.append(rb["rd"])
        except Exception:
            pass
    lo, hi = np.percentile(bs, [2.5, 97.5])
    rlo, rhi = (np.percentile(rds, [2.5, 97.5]) if len(rds) > 5 else (np.nan, np.nan))
    return {
        "n": pt["n"], "events": pt["events"], "boot_ok": len(bs),
        "aOR": round(float(np.exp(pt["b"])), 3),
        "aOR_lo": round(float(np.exp(lo)), 3),
        "aOR_hi": round(float(np.exp(hi)), 3),
        "RD_pp": round(float(pt["rd"]), 2) if np.isfinite(pt["rd"]) else np.nan,
        "RD_lo": round(float(rlo), 2) if np.isfinite(rlo) else np.nan,
        "RD_hi": round(float(rhi), 2) if np.isfinite(rhi) else np.nan,
    }


def summarize_group(db_lbl, grp_type, grp_lbl, sub, w_series):
    ret = sub[sub["post24_valid_cam"] == 1]
    w_r = w_series.loc[ret.index].dropna().values
    ess = float((w_r.sum() ** 2) / np.sum(w_r ** 2)) if len(w_r) > 0 else np.nan
    n_hosp_all = int(sub["hospitalid"].nunique()) if "hospitalid" in sub.columns else 1
    n_hosp_ret = int(ret["hospitalid"].nunique()) if "hospitalid" in ret.columns else 1
    q25, q50, q75 = np.nanpercentile(sub["age"], [25, 50, 75])
    r25, r50, r75 = np.nanpercentile(sub["rass_min_24h"], [25, 50, 75])
    return {
        "database": db_lbl, "stratification": grp_type, "group": grp_lbl,
        "n_eligible": len(sub), "n_hospitals_eligible": n_hosp_all,
        "n_retested": len(ret), "n_hospitals_retested": n_hosp_ret,
        "retested_pct": round(100.0 * len(ret) / max(len(sub), 1), 1),
        "delirium_events": int(ret["evaluable_delirium"].sum()),
        "delirium_among_retested_pct": round(100.0 * ret["evaluable_delirium"].mean(), 1) if len(ret) else np.nan,
        "age_med_iqr": f"{q50:.0f} ({q25:.0f}-{q75:.0f})",
        "female_pct": round(100.0 * sub["female"].mean(), 1),
        "surg_pct": round(100.0 * sub["is_surg"].mean(), 1),
        "cardiac_surg_pct": round(100.0 * sub["is_cardiac_surg"].mean(), 1),
        "vent_24h_pct": round(100.0 * sub["vent_24h"].mean(), 1),
        "vaso_24h_pct": round(100.0 * sub["vaso_24h"].mean(), 1),
        "propofol_24h_pct": round(100.0 * sub["propofol_24h"].mean(), 1),
        "benzo_24h_pct": round(100.0 * sub["benzo_24h"].mean(), 1),
        "rass_min_med_iqr": f"{r50:.0f} ({r25:.0f}-{r75:.0f})",
        "ckd_pct": round(100.0 * sub["comorb_ckd"].mean(), 1),
        "dementia_pct": round(100.0 * sub["comorb_dementia"].mean(), 1),
        "ipow_w_med": round(float(np.median(w_r)), 3) if len(w_r) else np.nan,
        "ipow_w_p99": round(float(np.percentile(w_r, 99)), 3) if len(w_r) else np.nan,
        "ipow_w_max": round(float(np.max(w_r)), 3) if len(w_r) else np.nan,
        "ipow_ESS": round(ess, 1) if np.isfinite(ess) else np.nan,
        "ipow_ESS_ratio_pct": round(100.0 * ess / len(w_r), 1) if len(w_r) else np.nan,
    }


print("=== [1] Synced pH Selection, Phenotype Baselines & IPOW ESS (Same Weights as Main Models) ===", flush=True)
cohorts = {}
rows_m1c = []
for db_k, db_lbl in [("mimic", "MIMIC_IV"), ("eicu", "eICU_CRD")]:
    p_r3 = R3_PRIV / f"{db_k}_lm24_r3.csv"
    p_d1 = V4_PRIV / f"{db_k}_stewart_day1_v4.csv"
    p_sa = V4_PRIV / f"{db_k}_stay_audit_v41.csv"
    print(f"  Input SHA-256 ({db_lbl}): r3={sha256_file(p_r3)}, d1={sha256_file(p_d1)}, sa={sha256_file(p_sa)}", flush=True)
    r3 = pd.read_csv(p_r3)
    r3 = r3[(r3["is_neuro"] == 0) & (r3["hypertonic_24h"] == 0)].copy().reset_index(drop=True)
    r3["stay_id"] = r3["stay_id"].astype(str)
    # IDENTICAL clipping bounds as 02_stewart_mechanistic_decomposition.py & 02c_v41_mechanism_and_prediction.py!
    r3["log_cr_base"]  = np.log1p(r3["base_cr"].clip(0.1, 20.0))
    r3["log_wbc_base"] = np.log1p(r3["base_wbc"].clip(0.2, 100.0))
    r3["log_bun_24h"]  = np.log1p(r3["lm24_bun"].clip(1.0, 250.0))
    r3["endo_base"] = score_k3_pfx(r3, "base")
    r3["endo_lm24"] = score_k3_pfx(r3, "lm24")

    d1 = pd.read_csv(p_d1); d1["stay_id"] = d1["stay_id"].astype(str)
    sa = pd.read_csv(p_sa); sa["stay_id"] = sa["stay_id"].astype(str)
    m = r3.merge(d1, on="stay_id", how="left").merge(sa[["stay_id", "icu_terminal_h"]], on="stay_id", how="left")
    m["acidemia_ph735"] = np.where(m["ph_last_24h"].notna(), (m["ph_last_24h"] < 7.35).astype(float), np.nan)
    m["log_lac_any"] = np.log1p(m["lac_any_m24_24h"].clip(0.1, 30.0))
    m["is_e2"] = np.where(m["endo_lm24"].isin([0, 2]), (m["endo_lm24"] == 2).astype(float), np.nan)
    w, _ = compute_ipow(m, is_eicu=(db_k == "eicu"))
    m["w_ipow"] = w
    w_s = pd.Series(w, index=m.index)
    cohorts[db_k] = m

    rows_m1c.append(summarize_group(db_lbl, "BloodGas_pH_Status", "All_Eligible", m, w_s))
    rows_m1c.append(summarize_group(db_lbl, "BloodGas_pH_Status", "Measured_Day1_pH", m[m["ph_last_24h"].notna()], w_s))
    rows_m1c.append(summarize_group(db_lbl, "BloodGas_pH_Status", "Unmeasured_Day1_pH", m[m["ph_last_24h"].isna()], w_s))
    for k_i, k_lbl in [(0, "E0"), (1, "E1"), (2, "E2")]:
        rows_m1c.append(summarize_group(db_lbl, "Locked_Phenotype", k_lbl, m[m["endo_lm24"] == k_i], w_s))

m1c_df = pd.DataFrame(rows_m1c)
m1c_df.to_csv(V4_RES / "V41_M1c_PH_SELECTION_AND_BASELINES.csv", index=False)
print(m1c_df[["database", "group", "n_eligible", "n_retested", "n_hospitals_retested", "vent_24h_pct", "vaso_24h_pct", "delirium_among_retested_pct", "ipow_ESS", "ipow_ESS_ratio_pct"]].to_string(index=False), flush=True)

# ==============================================================================
# [2] P1-2 FIX: EXACT RAW-TIMESTAMP 3x3 OUTCOME RECONCILIATION & FULL-PIPELINE SENSITIVITY
# ==============================================================================
print("\n=== [2] Exact Raw-Timestamp 3x3 Reconciliation (R3 [24,168) vs Strict (24, min(168, exact_exit))) ===", flush=True)
rec_rows = []
for db_k, db_lbl in [("mimic", "MIMIC_IV"), ("eicu", "eICU_CRD")]:
    m = cohorts[db_k]
    if db_k == "mimic":
        adm_d = pd.read_csv(MIMIC_DIR / "hosp/admissions.csv.gz", usecols=["hadm_id", "deathtime"])
        dth_map = dict(zip(adm_d["hadm_id"], adm_d["deathtime"]))
        exact_los_h = (pd.to_datetime(m["outtime"]) - pd.to_datetime(m["intime"])).dt.total_seconds() / 3600.0
        raw_dth_s = pd.to_datetime(m["hadm_id"].map(dth_map), errors="coerce")
        exact_dth_h = (raw_dth_s - pd.to_datetime(m["intime"])).dt.total_seconds() / 3600.0
        exact_term_h = np.where(
            (m["icu_death"] == 1) & exact_dth_h.notna() & (exact_dth_h > 24.0),
            np.minimum(168.0, np.minimum(exact_los_h, exact_dth_h)),
            np.minimum(168.0, exact_los_h),
        )
    else:
        exact_term_h = np.minimum(168.0, m["los_m"].astype(float) / 60.0)
    tmap = dict(zip(m["stay_id"], exact_term_h))

    ev = pd.read_csv(R3_PRIV / f"{db_k}_strict_cam_events.csv.gz")
    ev["stay_id"] = ev["stay_id"].astype(str)
    ev = ev[ev["stay_id"].isin(set(m["stay_id"])) & ev["strict_cam"].isin(["NEG", "POS"])].copy()
    # Exact raw boundary: strictly after 24.0 h and strictly before min(168.0 h, exact ICU exit/death)!
    ev_s = ev[(ev["icu_h"] > 24.0) & (ev["icu_h"] < ev["stay_id"].map(tmap))].copy()
    s_ret = set(ev_s["stay_id"])
    s_pos = set(ev_s.loc[ev_s["strict_cam"] == "POS", "stay_id"])
    m["strict_ret"] = m["stay_id"].isin(s_ret).astype(int)
    m["strict_pos"] = np.where(m["strict_ret"] == 1, m["stay_id"].isin(s_pos).astype(float), np.nan)

    # Full explicit 9-cell 3x3 state-transition crosstab (Unassessed / NEG / POS)
    r3_cat = np.where(m["post24_valid_cam"] == 0, "Unassessed", np.where(m["evaluable_delirium"] == 1, "POS", "NEG"))
    st_cat = np.where(m["strict_ret"] == 0, "Unassessed", np.where(m["strict_pos"] == 1, "POS", "NEG"))
    n_unass_unass = int(((r3_cat == "Unassessed") & (st_cat == "Unassessed")).sum())
    n_unass_neg   = int(((r3_cat == "Unassessed") & (st_cat == "NEG")).sum())
    n_unass_pos   = int(((r3_cat == "Unassessed") & (st_cat == "POS")).sum())
    n_neg_unass   = int(((r3_cat == "NEG") & (st_cat == "Unassessed")).sum())
    n_neg_neg     = int(((r3_cat == "NEG") & (st_cat == "NEG")).sum())
    n_neg_pos     = int(((r3_cat == "NEG") & (st_cat == "POS")).sum())
    n_pos_unass   = int(((r3_cat == "POS") & (st_cat == "Unassessed")).sum())
    n_pos_neg     = int(((r3_cat == "POS") & (st_cat == "NEG")).sum())
    n_pos_pos     = int(((r3_cat == "POS") & (st_cat == "POS")).sum())
    n_changed     = int((r3_cat != st_cat).sum())
    assert n_unass_unass + n_unass_neg + n_unass_pos + n_neg_unass + n_neg_neg + n_neg_pos + n_pos_unass + n_pos_neg + n_pos_pos == len(m)
    assert n_changed == n_unass_neg + n_unass_pos + n_neg_unass + n_neg_pos + n_pos_unass + n_pos_neg

    mp = m[m["ph_last_24h"].notna()]
    # TRUE full-pipeline bootstrapped IPOW acidemia aOR under R3 vs strict outcomes
    res_orig = fit_full_pipeline_ipow(m, lambda d: d["ph_last_24h"].notna(), "acidemia_ph735", 1.0,
                                      is_eicu=(db_k == "eicu"), ret_col="post24_valid_cam", y_col="evaluable_delirium", n_boot=150)
    res_str  = fit_full_pipeline_ipow(m, lambda d: d["ph_last_24h"].notna(), "acidemia_ph735", 1.0,
                                      is_eicu=(db_k == "eicu"), ret_col="strict_ret", y_col="strict_pos", n_boot=150)

    rec_rows.append({
        "database": db_lbl, "n_eligible": len(m),
        "r3_retested_all": int(m["post24_valid_cam"].sum()), "strict_retested_all": int(m["strict_ret"].sum()),
        "r3_pos_all": int(m["evaluable_delirium"].fillna(0).sum()), "strict_pos_all": int(m["strict_pos"].fillna(0).sum()),
        "xtab_Unass_to_Unass": n_unass_unass, "xtab_Unass_to_NEG": n_unass_neg, "xtab_Unass_to_POS": n_unass_pos,
        "xtab_NEG_to_Unass": n_neg_unass, "xtab_NEG_to_NEG": n_neg_neg, "xtab_NEG_to_POS": n_neg_pos,
        "xtab_POS_to_Unass": n_pos_unass, "xtab_POS_to_NEG": n_pos_neg, "xtab_POS_to_POS": n_pos_pos,
        "total_stays_changed": n_changed,
        "r3_retested_ph": int(mp["post24_valid_cam"].sum()), "strict_retested_ph": int(mp["strict_ret"].sum()),
        "r3_pos_ph": int(mp["evaluable_delirium"].fillna(0).sum()), "strict_pos_ph": int(mp["strict_pos"].fillna(0).sum()),
        "acidemia_IPOW_aOR_R3_FullBoot": f"{res_orig['aOR']} ({res_orig['aOR_lo']}-{res_orig['aOR_hi']})",
        "acidemia_IPOW_aOR_Strict_FullBoot": f"{res_str['aOR']} ({res_str['aOR_lo']}-{res_str['aOR_hi']})",
    })

# External prediction sensitivity with IDENTICAL 02c clipping & frozen medians:
# (a) Primary frozen MIMIC (15,718) evaluated unchanged on strict eICU (5,103) — isolates ONLY the 3 boundary stays!
# (b) Strict-retrained MIMIC (15,714) evaluated on strict eICU (5,103).
STEWART_VALS = ["ph_last_24h", "log_lac_any", "log_bun_24h", "acag", "alb_m24_24h", "sid_elec", "lm24_osm_eff"]
IMP_ALL = ["log_cr_base", "base_hgb", "log_wbc_base", "rass_min_24h"] + STEWART_VALS
LM_IMP = ["age", "female", "vent_24h", "vaso_24h", "propofol_24h", "benzo_24h", "dex_24h", "opioid_24h",
          "rass_min_24h_imp", "log_cr_base_imp", "base_hgb_imp", "log_wbc_base_imp"]
SPECS_P = [("M0", LM_IMP),
           ("M1", LM_IMP + [c + "_imp" for c in ["ph_last_24h", "log_lac_any", "log_bun_24h"]]),
           ("M2", LM_IMP + [c + "_imp" for c in STEWART_VALS])]

m_r3_ret = cohorts["mimic"][cohorts["mimic"]["post24_valid_cam"] == 1].copy()
m_st_ret = cohorts["mimic"][cohorts["mimic"]["strict_ret"] == 1].copy()
e_st_ret = cohorts["eicu"][cohorts["eicu"]["strict_ret"] == 1].copy()

# (a) Primary frozen model (15,718) -> strict eICU (5,103)
meds_p = {c: float(m_r3_ret[c].median()) for c in IMP_ALL}
m_p_imp = m_r3_ret.copy(); e_p_imp = e_st_ret.copy()
for c in IMP_ALL:
    m_p_imp[c + "_imp"] = m_p_imp[c].fillna(meds_p[c])
    e_p_imp[c + "_imp"] = e_p_imp[c].fillna(meds_p[c])
auc_frozen_on_strict = {}
for mnm, cols in SPECS_P:
    fit = sm.Logit(m_p_imp["evaluable_delirium"].astype(int).values, sm.add_constant(m_p_imp[cols].astype(float))).fit(disp=False)
    pe = fit.predict(sm.add_constant(e_p_imp[cols].astype(float), has_constant="add")).values
    auc_frozen_on_strict[mnm] = round(float(roc_auc_score(e_p_imp["strict_pos"].astype(int).values, pe)), 4)

# (b) Strict-retrained model (15,714) -> strict eICU (5,103)
meds_s = {c: float(m_st_ret[c].median()) for c in IMP_ALL}
m_s_imp = m_st_ret.copy(); e_s_imp = e_st_ret.copy()
for c in IMP_ALL:
    m_s_imp[c + "_imp"] = m_s_imp[c].fillna(meds_s[c])
    e_s_imp[c + "_imp"] = e_s_imp[c].fillna(meds_s[c])
auc_strict_retrained = {}
for mnm, cols in SPECS_P:
    fit = sm.Logit(m_s_imp["strict_pos"].astype(int).values, sm.add_constant(m_s_imp[cols].astype(float))).fit(disp=False)
    pe = fit.predict(sm.add_constant(e_s_imp[cols].astype(float), has_constant="add")).values
    auc_strict_retrained[mnm] = round(float(roc_auc_score(e_s_imp["strict_pos"].astype(int).values, pe)), 4)

print(f"  Primary frozen (15,718) -> Strict eICU (5,103): M0={auc_frozen_on_strict['M0']}, M1={auc_frozen_on_strict['M1']}, M2={auc_frozen_on_strict['M2']}", flush=True)
print(f"  Strict retrained (15,714) -> Strict eICU (5,103): M0={auc_strict_retrained['M0']}, M1={auc_strict_retrained['M1']}, M2={auc_strict_retrained['M2']}", flush=True)
rec_rows[1]["primary_frozen_on_strict_eICU_M0_M1_M2"] = f"{auc_frozen_on_strict['M0']} / {auc_frozen_on_strict['M1']} / {auc_frozen_on_strict['M2']}"
rec_rows[1]["strict_retrained_M0_M1_M2"] = f"{auc_strict_retrained['M0']} / {auc_strict_retrained['M1']} / {auc_strict_retrained['M2']}"
rec_df = pd.DataFrame(rec_rows)
rec_df.to_csv(V4_RES / "V41_P02b_OUTCOME_RECONCILIATION.csv", index=False)
print(rec_df.to_string(index=False), flush=True)

# ==============================================================================
# [3] P1-1: UNIT-HARMONIZED eICU LAB AUDIT + MIMIC EXACT SPECIMEN_ID LINKAGE
# ==============================================================================
print("\n=== [3] Pre-Filter & Post-Harmonization eICU Lab Unit Audit + MIMIC Exact Last-pH Specimen Link ===", flush=True)
eicu_m = cohorts["eicu"]
eicu_stays = set(eicu_m["stay_id"])
eicu_hosp_map = dict(zip(eicu_m["stay_id"], eicu_m["hospitalid"].astype(str)))

EICU_TARGET = {
    "calcium": "ca_tot", "ionized calcium": "ca_ion", "magnesium": "mg",
    "phosphate": "po4", "albumin": "alb", "lactate": "lac",
    "ph": "ph", "bicarbonate": "bicarb", "hco3": "bicarb", "total co2": "bicarb",
}
BOUNDS_CHK = {
    "ca_tot": (3.0, 20.0), "ca_ion": (0.4, 2.5), "mg": (0.4, 8.0),
    "po4": (0.5, 20.0), "alb": (0.5, 7.0), "lac": (0.1, 35.0),
    "ph": (6.50, 7.90), "bicarb": (3.0, 55.0),
}
pre_units = defaultdict(Counter)
post_units = defaultdict(Counter)
post_hosps = defaultdict(lambda: defaultdict(set))
raw_ca_day1 = []  # (hosp, val, u_sys, u_int) across [-24, 24) h (and also [-24, 168] for hospital mode matching 01!)
raw_ca_all = defaultdict(list)
eicu_ph_strict_order_rows = defaultdict(list)  # (off_h, val) requiring labresultoffset <= labresultrevisedoffset <= 1440 min
eicu_ph_rev_before_samp_rows = 0
eicu_ph_rev_before_samp_stays = set()

with gzip.open(EICU_DIR / "lab.csv.gz", "rt", encoding="utf-8", errors="replace") as f:
    for row in csv.DictReader(f):
        sid = row["patientunitstayid"]
        if sid not in eicu_stays:
            continue
        try:
            off_raw = float(row["labresultoffset"])
            off_h = off_raw / 60.0
            val = float(row["labresult"])
        except Exception:
            continue
        if not (-24.0 <= off_h <= 168.0):
            continue
        lname = row["labname"].strip().lower()
        if lname not in EICU_TARGET:
            continue
        vkey = EICU_TARGET[lname]
        u_sys = (row.get("labmeasurenamesystem") or "").strip() or "(blank)"
        u_int = (row.get("labmeasurenameinterface") or "").strip() or "(blank)"
        h_id = eicu_hosp_map[sid]
        if vkey == "ca_ion":
            raw_ca_all[(h_id, u_sys, u_int)].append(val)
        if not (-24.0 <= off_h < 24.0):
            continue
        ukey = f"sys={u_sys} | int={u_int}"
        pre_units[vkey][ukey] += 1
        if vkey == "ca_ion":
            raw_ca_day1.append((h_id, val, u_sys, u_int))
        else:
            lo, hi = BOUNDS_CHK[vkey]
            if lo <= val <= hi:
                post_units[vkey][u_sys] += 1
                post_hosps[vkey][u_sys].add(h_id)
                if vkey == "ph" and 0.0 <= off_h < 24.0:
                    try:
                        rev_raw = float(row.get("labresultrevisedoffset"))
                    except Exception:
                        rev_raw = None
                    if rev_raw is not None and rev_raw <= 1440.0:
                        if rev_raw < off_raw:
                            eicu_ph_rev_before_samp_rows += 1
                            eicu_ph_rev_before_samp_stays.add(sid)
                        else:
                            eicu_ph_strict_order_rows[sid].append((off_h, val))

eicu_ph_strict_order_map = {}
for sid, arr in eicu_ph_strict_order_rows.items():
    arr.sort(key=lambda x: x[0])
    eicu_ph_strict_order_map[sid] = arr[-1][1]
print(f"  eICU day-1 pH strict sampling<=revision<=24h audit: {eicu_ph_rev_before_samp_rows} rows ({len(eicu_ph_rev_before_samp_stays)} stays) had revised<sampling; retained {len(eicu_ph_strict_order_map)} eligible stays.", flush=True)

# Apply EXACT same hospital-verified ca_ion harmonization rule as 01_extract_stewart_and_longitudinal.py!
hosp_ca_mode = {}
unconv_mmol_hosps = set()
for key_h, arr in raw_ca_all.items():
    h_id, u_sys, u_int = key_h
    med_v = float(np.median(arr))
    if med_v >= 2.5 and u_sys.lower() == "mg/dl":
        hosp_ca_mode[key_h] = "mg/dL -> mmol/L (/4.008)"
    elif 0.4 <= med_v < 2.5 and u_int.lower() == "mmol/l":
        hosp_ca_mode[key_h] = "unconverted mmol/L (kept)"
        unconv_mmol_hosps.add(h_id)
    else:
        hosp_ca_mode[key_h] = "excluded_conflict"

for h_id, val, u_sys, u_int in raw_ca_day1:
    mode = hosp_ca_mode[(h_id, u_sys, u_int)]
    if mode == "mg/dL -> mmol/L (/4.008)":
        v_mmol = val / 4.008
    elif mode == "unconverted mmol/L (kept)":
        v_mmol = val
    else:
        continue
    if 0.4 <= v_mmol <= 2.5:
        post_units["ca_ion"][mode] += 1
        post_hosps["ca_ion"][mode].add(h_id)

# MIMIC-IV exact specimen_id-linked last day-1 pH specimen audit
mimic_m = cohorts["mimic"]
hadm_to_stay = {str(int(r.hadm_id)): (str(r.stay_id), datetime.fromisoformat(str(r.intime))) for r in mimic_m.itertuples(index=False)}
last_ph_per_stay = {}
spec_by_specid = {}
spec_by_hadm_ct = {}
with gzip.open(MIMIC_DIR / "hosp/labevents.csv.gz", "rt", encoding="utf-8", errors="replace") as f:
    for row in csv.DictReader(f):
        iid = row["itemid"]
        if iid not in ("50820", "52033"):
            continue
        hid = row["hadm_id"]
        if hid not in hadm_to_stay:
            continue
        sid, itime = hadm_to_stay[hid]
        ct = row["charttime"]
        try:
            dt_h = (datetime.fromisoformat(ct) - itime).total_seconds() / 3600.0
        except Exception:
            continue
        if not (0.0 <= dt_h < 24.0):
            continue
        sp_id = (row.get("specimen_id") or "").strip()
        if iid == "52033":
            val_s = (row["value"] or "").strip() or "(blank)"
            if sp_id:
                spec_by_specid[sp_id] = val_s
            spec_by_hadm_ct[(sid, ct)] = val_s
        elif iid == "50820":
            try:
                v = float(row["valuenum"])
                if 6.50 <= v <= 7.90:
                    prev = last_ph_per_stay.get(sid)
                    if prev is None or dt_h >= prev[0]:
                        last_ph_per_stay[sid] = (dt_h, sp_id, ct)
            except Exception:
                pass

mimic_last_spec = {}
mimic_last_spec_counts = Counter()
for sid, (dt_h, sp_id, ct) in last_ph_per_stay.items():
    sp_lbl = spec_by_specid.get(sp_id) or spec_by_hadm_ct.get((sid, ct)) or "UNSPECIFIED"
    mimic_last_spec[sid] = sp_lbl
    mimic_last_spec_counts[sp_lbl] += 1

audit_rows = []
for vkey in ["ca_tot", "ca_ion", "mg", "po4", "alb", "lac", "bicarb", "ph"]:
    tot_pre = sum(pre_units[vkey].values())
    for u, cnt in pre_units[vkey].most_common(5):
        audit_rows.append({"database": "eICU_CRD", "audit_domain": "PreFilter_SysAndInterface_Units", "analyte": vkey,
                           "category": u, "n_rows": cnt, "pct_of_analyte": round(100.0 * cnt / max(tot_pre, 1), 2), "n_hospitals": np.nan})
    tot_post = sum(post_units[vkey].values())
    for u, cnt in post_units[vkey].most_common():
        audit_rows.append({"database": "eICU_CRD", "audit_domain": "PostHarmonization_Units", "analyte": vkey,
                           "category": u, "n_rows": cnt, "pct_of_analyte": round(100.0 * cnt / max(tot_post, 1), 2), "n_hospitals": len(post_hosps[vkey][u])})
tot_ml = sum(mimic_last_spec_counts.values())
for sp, cnt in mimic_last_spec_counts.most_common():
    audit_rows.append({"database": "MIMIC_IV", "audit_domain": "LastDay1_pH_Specimen_BySpecimenID", "analyte": "ph_last_24h",
                       "category": sp, "n_rows": cnt, "pct_of_analyte": round(100.0 * cnt / max(tot_ml, 1), 2), "n_hospitals": 1})

m1d_df = pd.DataFrame(audit_rows)
m1d_df.to_csv(V4_RES / "V41_M1d_LAB_UNITS_AND_BG_TYPE_AUDIT.csv", index=False)
print(m1d_df[m1d_df["audit_domain"] != "PreFilter_SysAndInterface_Units"].to_string(index=False), flush=True)

# ==============================================================================
# [4] P1-3 FIX: TRUE FULL-PIPELINE BOOTSTRAPPED TARGETED SENSITIVITIES (M1e)
# ==============================================================================
print("\n=== [4] Targeted Reviewer Sensitivities (150-rep TRUE Full-Pipeline Bootstrap) ===", flush=True)
sens_rows = []
for db_k, db_lbl in [("mimic", "MIMIC_IV"), ("eicu", "eICU_CRD")]:
    m = cohorts[db_k]
    # 4a. Within measured-pH stays, refit IPOW reassessment weights including pH itself inside EVERY bootstrap draw!
    mp = m[m["ph_last_24h"].notna()].copy().reset_index(drop=True)
    w_inph, _ = compute_ipow(mp, is_eicu=(db_k == "eicu"), include_ph=True)
    w_v = w_inph[mp["post24_valid_cam"].values == 1]
    ess_inph = round(float((w_v.sum() ** 2) / np.sum(w_v ** 2)), 1)
    r_inph = fit_full_pipeline_ipow(mp, lambda d: d["ph_last_24h"].notna(), "acidemia_ph735", 1.0,
                                    is_eicu=(db_k == "eicu"), include_ph_in_w=True, n_boot=150)
    sens_rows.append({"database": db_lbl, "sensitivity": "Within_Measured_pH_IPOW_Incl_pH", "exposure": "pH < 7.35",
                      **r_inph, "note": f"Full-pipeline boot; Within-pH IPOW ESS={ess_inph}"})

    # 4b. Within pH >= 7.35 ONLY: HCO3- < 22 vs >= 22 (clean ref excludes pH < 7.35; same-stay day-1 labs)
    m_lb = m.copy()
    m_lb["low_bic_only"] = np.where((m_lb["ph_last_24h"] >= 7.35) & m_lb["lm24_bicarb"].notna(),
                                    (m_lb["lm24_bicarb"] < 22.0).astype(float), np.nan)
    r_lb = fit_full_pipeline_ipow(m_lb, lambda d: d["low_bic_only"].notna(), "low_bic_only", 1.0,
                                  is_eicu=(db_k == "eicu"), n_boot=150)
    sens_rows.append({"database": db_lbl, "sensitivity": "Within_NonAcidemic_pH_ge735_Only", "exposure": "HCO3 < 22 vs >= 22",
                      **r_lb, "note": "Full-pipeline boot; clean ref excludes pH < 7.35 (same-stay day-1 labs)"})

# 4c. MIMIC Arterial-only exact last-day-1-pH specimen sensitivity (full-pipeline boot!)
mm = cohorts["mimic"].copy()
mm["last_ph_spec"] = mm["stay_id"].map(mimic_last_spec).fillna("UNSPECIFIED")
r_art = fit_full_pipeline_ipow(mm, lambda d: d["last_ph_spec"] == "ART.", "acidemia_ph735", 1.0,
                               is_eicu=False, n_boot=150)
sens_rows.append({"database": "MIMIC_IV", "sensitivity": "Arterial_Only_LastDay1_pH_Specimen", "exposure": "pH < 7.35 (ART. only)",
                  **r_art, "note": f"Full-pipeline boot; n_eligible_ART={int((mm['last_ph_spec']=='ART.').sum())}"})

# 4d. eICU unit-harmonized SIG_full excluding the single unconverted-mmol/L hospital (Hosp 394) (full-pipeline boot!)
ee = cohorts["eicu"].copy()
r_sigc = fit_full_pipeline_ipow(ee, lambda d: (~d["hospitalid"].astype(str).isin(unconv_mmol_hosps)) & d["sig_full_anylac"].notna(),
                                "sig_full_anylac", 4.0, is_eicu=True, n_boot=150)
sens_rows.append({"database": "eICU_CRD", "sensitivity": "SIG_full_Excl_Unconverted_mmol_Hosp", "exposure": "SIG_full (+4 mEq/L)",
                  **r_sigc, "note": f"Full-pipeline boot; excluded unconverted-mmol/L hosp={sorted(unconv_mmol_hosps)}"})

# Audit exact count of MIMIC nested-E2 stays lacking paired PCO2
req_e2 = ["is_e2", "ph_last_24h", "log_lac_any", "acag_nonlac_anylac", "alb_m24_24h", "sid_elec", "lm24_osm_eff", "log_bun_24h"]
m_e2_sub = cohorts["mimic"][(cohorts["mimic"]["post24_valid_cam"] == 1) & cohorts["mimic"][req_e2].notna().all(axis=1)]
n_no_pco2 = int(m_e2_sub["pco2_last_24h"].isna().sum())
print(f"  Verified MIMIC nested-E2 subset n={len(m_e2_sub)}, missing paired PCO2={n_no_pco2}", flush=True)
sens_rows.append({"database": "MIMIC_IV", "sensitivity": "Nested_E2_Missing_PCO2_Audit", "exposure": "pco2_last_24h_isna",
                  "n": len(m_e2_sub), "events": n_no_pco2, "boot_ok": 0, "aOR": np.nan, "aOR_lo": np.nan, "aOR_hi": np.nan,
                  "RD_pp": np.nan, "RD_lo": np.nan, "RD_hi": np.nan, "note": f"Exact count of MIMIC nested-E2 stays without paired PCO2 = {n_no_pco2}"})

# 4e. v6.0 CRITICAL-4: Real-time 24h availability sensitivity (MIMIC storetime <= 24h; eICU labresultrevisedoffset <= 24h)
rt_rows = []
for db_k, db_lbl, ts_lbl in [
    ("mimic", "MIMIC_IV", "storetime_le_24h"),
    ("eicu", "eICU_CRD", "labresultrevisedoffset_le_24h"),
]:
    d_rt = cohorts[db_k].copy()
    has_chart = d_rt["ph_last_24h"].notna()
    has_avail = d_rt["ph_last_24h_avail24"].notna()
    n_chart_elig = int(has_chart.sum())
    n_avail_elig = int(has_avail.sum())
    n_lost_ph_elig = int((has_chart & ~has_avail).sum())
    # Stays whose selected last day-1 pH changed value when restricted to avail24 (i.e., original last pH stored/revised post-24h)
    diff_val_elig = has_chart & (~has_avail | (np.abs(d_rt["ph_last_24h"] - d_rt["ph_last_24h_avail24"]) > 1e-6))
    n_diff_elig = int(diff_val_elig.sum())
    n_diff_ret = int((diff_val_elig & (d_rt["post24_valid_cam"] == 1)).sum())
    # Stays crossing 7.35 threshold among those retaining a pH value
    both_ph = has_chart & has_avail
    n_cross_elig = int((both_ph & ((d_rt["ph_last_24h"] < 7.35) != (d_rt["ph_last_24h_avail24"] < 7.35))).sum())
    n_cross_ret = int((both_ph & (d_rt["post24_valid_cam"] == 1) & ((d_rt["ph_last_24h"] < 7.35) != (d_rt["ph_last_24h_avail24"] < 7.35))).sum())
    d_rt["acidemia_avail24"] = np.where(d_rt["ph_last_24h_avail24"].notna(), (d_rt["ph_last_24h_avail24"] < 7.35).astype(float), np.nan)
    r_rt = fit_full_pipeline_ipow(d_rt, lambda d: d["acidemia_avail24"].notna(), "acidemia_avail24", 1.0,
                                  is_eicu=(db_k == "eicu"), n_boot=150)
    rt_rows.append({
        "database": db_lbl, "availability_rule": ts_lbl,
        "n_chart_ph_elig": n_chart_elig, "n_avail24_ph_elig": n_avail_elig,
        "n_lost_ph_elig": n_lost_ph_elig, "n_changed_or_lost_elig": n_diff_elig,
        "n_changed_or_lost_ret": n_diff_ret, "n_crossed_735_elig": n_cross_elig,
        "n_crossed_735_ret": n_cross_ret, **r_rt,
    })
    sens_rows.append({
        "database": db_lbl, "sensitivity": f"Realtime_Avail24_{ts_lbl}", "exposure": "pH < 7.35 (avail <=24h)",
        **r_rt, "note": f"Lost pH elig={n_lost_ph_elig}, crossed 7.35 elig={n_cross_elig}, ret={n_cross_ret}",
    })

# 4f. Strict chronological eICU real-time rule: labresultoffset <= labresultrevisedoffset <= 24h
d_rt_strict = cohorts["eicu"].copy()
d_rt_strict["ph_last_24h_strict_order"] = d_rt_strict["stay_id"].map(eicu_ph_strict_order_map)
has_chart_s = d_rt_strict["ph_last_24h"].notna()
has_avail_s = d_rt_strict["ph_last_24h_strict_order"].notna()
n_chart_s = int(has_chart_s.sum())
n_avail_s = int(has_avail_s.sum())
n_lost_s = int((has_chart_s & ~has_avail_s).sum())
diff_s = has_chart_s & (~has_avail_s | (np.abs(d_rt_strict["ph_last_24h"] - d_rt_strict["ph_last_24h_strict_order"]) > 1e-6))
n_diff_s_elig = int(diff_s.sum())
n_diff_s_ret = int((diff_s & (d_rt_strict["post24_valid_cam"] == 1)).sum())
both_s = has_chart_s & has_avail_s
n_cross_s_elig = int((both_s & ((d_rt_strict["ph_last_24h"] < 7.35) != (d_rt_strict["ph_last_24h_strict_order"] < 7.35))).sum())
n_cross_s_ret = int((both_s & (d_rt_strict["post24_valid_cam"] == 1) & ((d_rt_strict["ph_last_24h"] < 7.35) != (d_rt_strict["ph_last_24h_strict_order"] < 7.35))).sum())
d_rt_strict["acidemia_strict_order"] = np.where(d_rt_strict["ph_last_24h_strict_order"].notna(), (d_rt_strict["ph_last_24h_strict_order"] < 7.35).astype(float), np.nan)
r_rt_strict = fit_full_pipeline_ipow(d_rt_strict, lambda d: d["acidemia_strict_order"].notna(), "acidemia_strict_order", 1.0,
                                     is_eicu=True, n_boot=150)
rt_rows.append({
    "database": "eICU_CRD", "availability_rule": "labresultoffset_le_revisedoffset_le_24h",
    "n_chart_ph_elig": n_chart_s, "n_avail24_ph_elig": n_avail_s,
    "n_lost_ph_elig": n_lost_s, "n_changed_or_lost_elig": n_diff_s_elig,
    "n_changed_or_lost_ret": n_diff_s_ret, "n_crossed_735_elig": n_cross_s_elig,
    "n_crossed_735_ret": n_cross_s_ret, **r_rt_strict,
})
sens_rows.append({
    "database": "eICU_CRD", "sensitivity": "Realtime_Avail24_labresultoffset_le_revisedoffset_le_24h",
    "exposure": "pH < 7.35 (sampling <= revised <= 24h)",
    **r_rt_strict,
    "note": f"Excl {eicu_ph_rev_before_samp_rows} rows ({len(eicu_ph_rev_before_samp_stays)} stays) revised<sampling; lost elig={n_lost_s}, crossed 7.35 elig={n_cross_s_elig}",
})

rt_df = pd.DataFrame(rt_rows)
rt_df.to_csv(V4_RES / "V60_STORETIME_REALTIME_SENS.csv", index=False)
print("\n=== [4e] v6.0 Real-Time 24h Availability Sensitivity (storetime / revisedoffset <= 24h) ===", flush=True)
print(rt_df.to_string(index=False), flush=True)

m1e_df = pd.DataFrame(sens_rows)
m1e_df.to_csv(V4_RES / "V41_M1e_PH_WITHIN_SUBSET_AND_ARTERIAL_SENS.csv", index=False)
print(m1e_df[["database", "sensitivity", "exposure", "n", "events", "boot_ok", "aOR", "aOR_lo", "aOR_hi", "RD_pp", "note"]].to_string(index=False), flush=True)
print(f"\nOutput SHA-256: M1c={sha256_file(V4_RES / 'V41_M1c_PH_SELECTION_AND_BASELINES.csv')}, "
      f"M1d={sha256_file(V4_RES / 'V41_M1d_LAB_UNITS_AND_BG_TYPE_AUDIT.csv')}, "
      f"M1e={sha256_file(V4_RES / 'V41_M1e_PH_WITHIN_SUBSET_AND_ARTERIAL_SENS.csv')}, "
      f"P02b={sha256_file(V4_RES / 'V41_P02b_OUTCOME_RECONCILIATION.csv')}", flush=True)
print("=== 02d v4.5 COMPLETED SUCCESSFULLY ===", flush=True)
