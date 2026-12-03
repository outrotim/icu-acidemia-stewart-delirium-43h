import os
#!/usr/bin/env python3
"""
Paper 1 v4 — Mechanistic Stewart Decomposition & Longitudinal Multi-State Panel Extractor
(`01_extract_stewart_and_longitudinal.py`)

Reads ONLY:
  1. Frozen R3 strictly-verified cohorts (`revision_r3/clinical/private/{mimic,eicu}_lm24_r3.csv`)
  2. Authoritative raw laboratory files via Unified Storage Routing Policy (`<PHYSIONET_DATA_ROOT>
  3. Locked K=3 classifier parameters (`results/LOCKED_ACIDOSM_CLASSIFIER_PARAMS.json`)

Writes into isolated `revision_v4_mechanism/` (NEVER touches `revision_r3/`):
  - `private/mimic_stewart_day1_v4.csv` & `private/eicu_stewart_day1_v4.csv`
  - `private/mimic_daily_panel_v4.csv.gz` & `private/eicu_daily_panel_v4.csv.gz`
  - `results/V4_G0_STEWART_COVERAGE_AUDIT.csv`
  - `results/V4_G0_EXTRACTION_RECEIPT.json`
"""
import csv, gzip, json, math, subprocess, collections, hashlib
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("PAPER1_ROOT", "."))
R3_PRIV = ROOT / "revision_r3/clinical/private"
LOCKED_JSON = ROOT / "results/LOCKED_ACIDOSM_CLASSIFIER_PARAMS.json"
V4 = ROOT / "revision_v4_mechanism"
V4_PRIV = V4 / "private"
V4_RES = V4 / "results"
V4_PRIV.mkdir(parents=True, exist_ok=True)
V4_RES.mkdir(parents=True, exist_ok=True)

# Authoritative paths per storage-route resolve (Unified Storage Routing Policy 2026-11-22)
MIMIC_DIR = Path("<PHYSIONET_DATA_ROOT> H2/mimic_downloads/mimiciv_v31")
EICU_DIR = Path("<PHYSIONET_DATA_ROOT> H2/mimic_downloads/eicu_crd/physionet.org/files/eicu-crd/2.0")

# Strict physiological plausibility bounds (allowing negative Base Excess!)
BOUNDS = {
    "bicarb":   (3.0, 55.0),
    "na":       (100.0, 190.0),
    "cl":       (60.0, 150.0),
    "k":        (1.5, 10.0),
    "glu":      (15.0, 2000.0),
    "bun":      (1.0, 300.0),
    "cr":       (0.1, 30.0),
    "lac":      (0.1, 35.0),
    "alb":      (0.5, 7.0),      # g/dL
    "ph":       (6.50, 7.90),
    "pco2":     (10.0, 150.0),   # mmHg
    "be":       (-40.0, 40.0),   # mmol/L (CAN BE NEGATIVE!)
    "ca_tot":   (3.0, 20.0),     # mg/dL
    "ca_ion":   (0.4, 2.5),      # mmol/L
    "mg":       (0.4, 8.0),      # mg/dL
    "po4":      (0.5, 20.0),     # mg/dL
    "osm_meas": (200.0, 450.0),  # mOsm/kg
    "bhb":      (0.0, 30.0),     # mmol/L
}

MIMIC_ITEM_MAP = {
    "50882": "bicarb", "50803": "bicarb",
    "50983": "na", "50824": "na", "52455": "na", "52623": "na",
    "50902": "cl", "50806": "cl", "52434": "cl", "52535": "cl",
    "50971": "k", "50822": "k", "52452": "k", "52610": "k",
    "50931": "glu", "50809": "glu",
    "51006": "bun", "52647": "bun",
    "50912": "cr",
    "50813": "lac", "52442": "lac", "53154": "lac",
    "50862": "alb", "52022": "alb", "53085": "alb", "53138": "alb",
    "50820": "ph",
    "50818": "pco2",
    "50802": "be",
    "50893": "ca_tot", "52034": "ca_tot", "52035": "ca_tot",
    "50808": "ca_ion", "51624": "ca_ion",
    "50960": "mg",
    "50970": "po4",
    "50964": "osm_meas", "52031": "osm_meas",
    "51567": "bhb",
}

EICU_LAB_MAP = {
    "bicarbonate": "bicarb", "hco3": "bicarb", "total co2": "bicarb",
    "sodium": "na", "chloride": "cl", "potassium": "k",
    "glucose": "glu", "bedside glucose": "glu",
    "bun": "bun", "creatinine": "cr",
    "lactate": "lac", "albumin": "alb",
    "ph": "ph", "paco2": "pco2", "base excess": "be",
    "calcium": "ca_tot", "ionized calcium": "ca_ion",
    "magnesium": "mg", "phosphate": "po4",
    "serum osmolality": "osm_meas",
}

def safe_float(x):
    if x is None or x == "": return None
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None

def in_bounds(k, v):
    if v is None: return False
    lo, hi = BOUNDS[k]
    return lo <= v <= hi

def stream_rg(gz_path, pattern):
    p1 = subprocess.Popen(["igzip", "-dc", str(gz_path)], stdout=subprocess.PIPE)
    p2 = subprocess.Popen(["rg", pattern], stdin=p1.stdout, stdout=subprocess.PIPE, text=True, errors="replace")
    p1.stdout.close()
    for line in p2.stdout:
        yield line
    p2.wait()
    p1.wait()

locked = json.loads(LOCKED_JSON.read_text())
c_old = np.array(locked["scaler_center"]); s_old = np.array(locked["scaler_scale"])
m_old = np.array(locked["ranked_means"]);  v_old = np.array(locked["ranked_vars"]); w_old = np.array(locked["ranked_weights"])

def score_locked_scalar(bicarb, ag, osm, cl):
    if any(x is None or not np.isfinite(x) for x in (bicarb, ag, osm, cl)):
        return np.nan
    x = np.array([
        -float(np.clip(bicarb, 5.0, 45.0)),
         float(np.clip(ag, -5.0, 45.0)),
         float(np.clip(osm, 230.0, 380.0)),
         float(np.clip(cl, 75.0, 135.0)),
    ])
    z = (x - c_old) / s_old
    lp = [math.log(w_old[k]) - 0.5 * float(np.sum(np.log(2*np.pi*v_old[k]) + ((z - m_old[k])**2)/v_old[k])) for k in range(3)]
    return int(np.argmax(lp))

def latest_in_win(arr, lo, hi):
    cand = [x for x in arr if lo <= x[0] < hi]
    if not cand: return None, None
    cand.sort(key=lambda x: x[0])
    return cand[-1][1], cand[-1][0]

def nearest_in_win(arr, t_ref, max_d, lo, hi):
    cand = [(abs(t - t_ref), t, v) for t, v in arr if lo <= t < hi and abs(t - t_ref) <= max_d]
    if not cand: return None
    cand.sort(key=lambda x: (x[0], -x[1]))
    return cand[0][2]

def compute_stewart_features(na, cl, k, bicarb, ag_calc, glu, bun, lac, alb, ph, pco2, be, ca_tot, ca_ion, mg, po4, osm_meas, osm_calc):
    out = {}
    # 1. Albumin-corrected anion gap (Figge 1998: AG + 2.5 * (4.0 - Alb_g/dL))
    out["acag"] = round(ag_calc + 2.5 * (4.0 - alb), 3) if (ag_calc is not None and alb is not None) else np.nan
    # 2. Sodium-corrected chloride & Cl/Na ratio (isolating hyperchloremia independent of free water)
    out["cl_corr"] = round(cl * (140.0 / na), 3) if (cl is not None and na is not None) else np.nan
    out["cl_na_ratio"] = round(cl / na, 4) if (cl is not None and na is not None) else np.nan
    # 3. Apparent Strong Ion Difference (SIDa)
    # 3a. Simple lactate-aware SIDa = Na + K - Cl - Lactate (when Lac observed)
    out["sida_simple_lac"] = round(na + k - cl - lac, 3) if all(x is not None for x in (na, k, cl, lac)) else np.nan
    # 3b. Electrolyte-only SID (Na + K - Cl, high coverage, equals SIDa + Lactate)
    out["sid_elec"] = round(na + k - cl, 3) if all(x is not None for x in (na, k, cl)) else np.nan
    # 3c. Full SIDa = Na + K + 2*Ca_ion_mmol + 2*Mg_mmol - Cl - Lactate
    # Unit conversions: Ca_tot (mg/dL) -> total mmol/L = /4.0 -> ionized ~ 0.5*total -> 2*Ca_ion = Ca_tot/4.0
    # Mg (mg/dL) -> mmol/L = /2.43 -> 2*Mg_mmol = 2*Mg/2.43
    ca_meq = (2.0 * ca_ion) if ca_ion is not None else ((ca_tot / 4.0) if ca_tot is not None else None)
    mg_meq = (2.0 * mg / 2.43) if mg is not None else None
    if all(x is not None for x in (na, k, cl, lac, ca_meq, mg_meq)):
        sida_full = na + k + ca_meq + mg_meq - cl - lac
        out["sida_full"] = round(sida_full, 3)
    else:
        sida_full = None
        out["sida_full"] = np.nan

    # 4. Figge-Fencl Weak Acid Charge (ATOT) & Effective SID (SIDe) & Strong Ion Gap (SIG)
    ph_use = ph if ph is not None else 7.40
    if alb is not None:
        alb_g_L = 10.0 * alb
        atot_alb = alb_g_L * (0.123 * ph_use - 0.631)
        atot_po4 = (po4 / 3.097) * (0.309 * ph_use - 0.469) if po4 is not None else 0.0
        atot = atot_alb + atot_po4
        out["atot"] = round(atot, 3)
        # Bicarbonate from arterial blood gas Henderson-Hasselbalch if pH & pCO2 present, else serum HCO3
        if ph is not None and pco2 is not None:
            hco3_use = 2.46e-8 * pco2 / (10.0 ** (-ph))
            side_full = hco3_use + atot
            out["side_full"] = round(side_full, 3)
            out["sig_full"] = round(sida_full - side_full, 3) if (sida_full is not None and po4 is not None) else np.nan
        else:
            out["side_full"] = np.nan
            out["sig_full"] = np.nan
        # High-coverage Bedside Stewart SIG (uses serum HCO3 + ATOT_alb + Na+K-Cl-Lac when Lac present, no ABG required)
        if all(x is not None for x in (na, k, cl, lac, bicarb)):
            # Use measured Ca/Mg/PO4 if available, else physiological constants (Ca_meq=2.3, Mg_meq=1.6, PO4_meq=1.8 -> net +2.1 mEq/L)
            ca_m = ca_meq if ca_meq is not None else 2.30
            mg_m = mg_meq if mg_meq is not None else 1.60
            po4_m = atot_po4 if po4 is not None else 1.80
            out["sig_bedside"] = round((na + k + ca_m + mg_m - cl - lac) - (bicarb + atot_alb + po4_m), 3)
        else:
            out["sig_bedside"] = np.nan
    else:
        out["atot"] = np.nan; out["side_full"] = np.nan; out["sig_full"] = np.nan; out["sig_bedside"] = np.nan

    # 5. Lactate-subtracted ACAG (non-lactate unmeasured anions; high coverage wherever Alb + Lac exist!)
    out["acag_nonlac"] = round(out["acag"] - lac, 3) if (pd.notna(out["acag"]) and lac is not None) else np.nan
    # 6. Measured Osmolar Gap (Osm_measured - Osm_calculated)
    out["osm_gap"] = round(osm_meas - osm_calc, 3) if (osm_meas is not None and osm_calc is not None) else np.nan
    return out

def process_database(db_name, df_r3, lab_dict):
    """Build Day-1 Stewart mechanism table + Day 1..7 longitudinal daily panel."""
    day1_rows = []
    daily_rows = []
    for r in df_r3.itertuples(index=False):
        sid = str(r.stay_id)
        ld = lab_dict.get(sid, {})
        t_anc = float(r.lm24_t_panel) if pd.notna(r.lm24_t_panel) else None

        # Core R3 lm24 values (defensively verified against physiological bounds)
        na = float(r.lm24_na) if (pd.notna(r.lm24_na) and in_bounds("na", float(r.lm24_na))) else None
        cl = float(r.lm24_cl) if (pd.notna(r.lm24_cl) and in_bounds("cl", float(r.lm24_cl))) else None
        bicarb = float(r.lm24_bicarb) if (pd.notna(r.lm24_bicarb) and in_bounds("bicarb", float(r.lm24_bicarb))) else None
        ag_calc = float(r.lm24_ag_calc) if pd.notna(r.lm24_ag_calc) else None
        glu = float(r.lm24_glu) if (pd.notna(r.lm24_glu) and in_bounds("glu", float(r.lm24_glu))) else None
        bun = float(r.lm24_bun) if (pd.notna(r.lm24_bun) and in_bounds("bun", float(r.lm24_bun))) else None
        osm_calc = float(r.lm24_osm_calc) if pd.notna(r.lm24_osm_calc) else None

        # Extract Stewart analytes anchored to Day 1 [0, 24h) (Alb/Ca/Mg/PO4 allow [-24, 24h) given slow kinetics; track strict 0-24h too)
        k_val = nearest_in_win(ld.get("k", []), t_anc, 2.0, 0.0, 24.0) if t_anc is not None else None
        if k_val is None: k_val, _ = latest_in_win(ld.get("k", []), 0.0, 24.0)

        lac_last, lac_t = latest_in_win(ld.get("lac", []), 0.0, 24.0)
        lac_all24 = [v for t, v in ld.get("lac", []) if 0.0 <= t < 24.0]
        lac_peak = max(lac_all24) if lac_all24 else None
        lac_24_or_pre, _ = latest_in_win(ld.get("lac", []), -24.0, 24.0)

        alb_24, _ = latest_in_win(ld.get("alb", []), 0.0, 24.0)
        alb_any, _ = latest_in_win(ld.get("alb", []), -24.0, 24.0)

        ph_last, ph_t = latest_in_win(ld.get("ph", []), 0.0, 24.0)
        ph_last_avail24, _ = latest_in_win(ld.get("ph_avail24", []), 0.0, 24.0)
        ph_all24 = [v for t, v in ld.get("ph", []) if 0.0 <= t < 24.0]
        ph_min = min(ph_all24) if ph_all24 else None
        pco2_last = nearest_in_win(ld.get("pco2", []), ph_t, 0.5, 0.0, 24.0) if ph_t is not None else None
        be_last = nearest_in_win(ld.get("be", []), ph_t, 0.5, 0.0, 24.0) if ph_t is not None else None
        if be_last is None: be_last, _ = latest_in_win(ld.get("be", []), 0.0, 24.0)

        ca_ion, _ = latest_in_win(ld.get("ca_ion", []), -24.0, 24.0)
        ca_tot, _ = latest_in_win(ld.get("ca_tot", []), -24.0, 24.0)
        mg_val, _ = latest_in_win(ld.get("mg", []), -24.0, 24.0)
        po4_val, _ = latest_in_win(ld.get("po4", []), -24.0, 24.0)
        osm_meas = nearest_in_win(ld.get("osm_meas", []), t_anc, 4.0, 0.0, 24.0) if t_anc is not None else None
        if osm_meas is None: osm_meas, _ = latest_in_win(ld.get("osm_meas", []), -24.0, 24.0)
        bhb_val, _ = latest_in_win(ld.get("bhb", []), -24.0, 24.0)

        # Prefer strict [0, 24h) lactate for SIG; fallback to [-24, 24h) in separate column
        stew = compute_stewart_features(na, cl, k_val, bicarb, ag_calc, glu, bun, lac_last, alb_any, ph_last, pco2_last, be_last, ca_tot, ca_ion, mg_val, po4_val, osm_meas, osm_calc)
        stew_anylac = compute_stewart_features(na, cl, k_val, bicarb, ag_calc, glu, bun, lac_24_or_pre, alb_any, ph_last, pco2_last, be_last, ca_tot, ca_ion, mg_val, po4_val, osm_meas, osm_calc)

        row1 = {
            "stay_id": sid,
            "k_24h": k_val, "lac_last_24h": lac_last, "lac_peak_24h": lac_peak, "lac_any_m24_24h": lac_24_or_pre,
            "alb_24h_only": alb_24, "alb_m24_24h": alb_any,
            "ph_last_24h": ph_last, "ph_last_24h_avail24": ph_last_avail24, "ph_min_24h": ph_min, "pco2_last_24h": pco2_last, "be_last_24h": be_last,
            "ca_ion_m24_24h": ca_ion, "ca_tot_m24_24h": ca_tot, "mg_m24_24h": mg_val, "po4_m24_24h": po4_val,
            "osm_meas_m24_24h": osm_meas, "bhb_m24_24h": bhb_val,
            **stew,
            "sig_full_anylac": stew_anylac["sig_full"],
            "sig_bedside_anylac": stew_anylac["sig_bedside"],
            "acag_nonlac_anylac": stew_anylac["acag_nonlac"],
        }
        day1_rows.append(row1)

        # Build Day 1..Day 7 longitudinal chemistry panel (for daily multi-state Markov transition!)
        los_h = float(r.los_h)
        max_day = min(7, int(math.ceil(los_h / 24.0)) + 1)
        last_alb = alb_any
        for d in range(1, max_day + 1):
            w_lo, w_hi = (d - 1) * 24.0, d * 24.0
            d_bic, t_b = latest_in_win(ld.get("bicarb", []), w_lo, w_hi)
            if t_b is not None:
                d_na = nearest_in_win(ld.get("na", []), t_b, 2.0, w_lo, w_hi)
                d_cl = nearest_in_win(ld.get("cl", []), t_b, 2.0, w_lo, w_hi)
                d_k  = nearest_in_win(ld.get("k", []), t_b, 2.0, w_lo, w_hi)
                d_glu = nearest_in_win(ld.get("glu", []), t_b, 4.0, w_lo, w_hi)
                d_bun = nearest_in_win(ld.get("bun", []), t_b, 4.0, w_lo, w_hi)
            else:
                d_na, _ = latest_in_win(ld.get("na", []), w_lo, w_hi)
                d_cl, _ = latest_in_win(ld.get("cl", []), w_lo, w_hi)
                d_k, _  = latest_in_win(ld.get("k", []), w_lo, w_hi)
                d_glu, _ = latest_in_win(ld.get("glu", []), w_lo, w_hi)
                d_bun, _ = latest_in_win(ld.get("bun", []), w_lo, w_hi)

            d_ag = (d_na - d_cl - d_bic) if all(x is not None for x in (d_na, d_cl, d_bic)) else None
            d_osm = (2.0 * d_na + d_glu / 18.0 + d_bun / 2.8) if all(x is not None for x in (d_na, d_glu, d_bun)) else None
            d_osm_eff = (2.0 * d_na + d_glu / 18.0) if all(x is not None for x in (d_na, d_glu)) else None
            d_lac, _ = latest_in_win(ld.get("lac", []), w_lo, w_hi)
            d_ph, _ = latest_in_win(ld.get("ph", []), w_lo, w_hi)
            d_alb, _ = latest_in_win(ld.get("alb", []), w_lo, w_hi)
            if d_alb is not None: last_alb = d_alb
            d_acag = (d_ag + 2.5 * (4.0 - last_alb)) if (d_ag is not None and last_alb is not None) else np.nan
            d_sid_elec = (d_na + d_k - d_cl) if all(x is not None for x in (d_na, d_k, d_cl)) else np.nan
            d_endo = score_locked_scalar(d_bic, d_ag, d_osm, d_cl) if t_b is not None else np.nan

            st_col = f"day{d}_state" if d >= 2 else None
            d_state = "NEG" if d == 1 else getattr(r, st_col, "UNKNOWN")
            daily_rows.append({
                "stay_id": sid, "icu_day": d, "state": d_state,
                "bicarb": d_bic, "na": d_na, "cl": d_cl, "k": d_k,
                "ag_calc": d_ag, "osm_calc": d_osm, "osm_eff": d_osm_eff,
                "bun": d_bun, "lac": d_lac, "ph": d_ph, "alb_locf": last_alb,
                "acag": round(d_acag, 3) if pd.notna(d_acag) else np.nan,
                "sid_elec": round(d_sid_elec, 3) if pd.notna(d_sid_elec) else np.nan,
                "endo_k3": d_endo,
            })

    d1_df = pd.DataFrame(day1_rows)
    dl_df = pd.DataFrame(daily_rows)
    return d1_df, dl_df

# ==============================================================================
# 1. MIMIC-IV v3.1 STREAMING EXTRACTION (-24h to +168h for R3 non-neuro cohort)
# ==============================================================================
print("=== [v4 G0/Extract 1/2] Loading R3 MIMIC-IV cohort & streaming Stewart + Day 1-7 labs ===", flush=True)
m_r3 = pd.read_csv(R3_PRIV / "mimic_lm24_r3.csv")
m_r3 = m_r3[(m_r3["is_neuro"] == 0) & (m_r3["hypertonic_24h"] == 0)].copy().reset_index(drop=True)
hadm_to_sid = {str(int(r.hadm_id)): str(int(r.stay_id)) for r in m_r3.itertuples(index=False)}
sid_intime = {str(int(r.stay_id)): datetime.fromisoformat(str(r.intime)[:19]) for r in m_r3.itertuples(index=False)}

m_pat = ",(" + "|".join(sorted(MIMIC_ITEM_MAP.keys())) + "),"
m_labs = collections.defaultdict(lambda: collections.defaultdict(list))
n_m_rows = 0
for row in csv.reader(stream_rg(MIMIC_DIR / "hosp/labevents.csv.gz", m_pat)):
    if len(row) < 10: continue
    sid = hadm_to_sid.get(row[2])
    if sid is None: continue
    k = MIMIC_ITEM_MAP.get(row[4])
    if k is None: continue
    v = safe_float(row[9])
    if not in_bounds(k, v): continue
    try: t = datetime.fromisoformat(row[6][:19])
    except Exception: continue
    dt_h = (t - sid_intime[sid]).total_seconds() / 3600.0
    if -24.0 <= dt_h <= 168.0:
        m_labs[sid][k].append((dt_h, v))
        if k == "ph" and 0.0 <= dt_h < 24.0:
            st_ok = False
            if row[7]:
                try:
                    t_st = datetime.fromisoformat(row[7][:19])
                    st_h = (t_st - sid_intime[sid]).total_seconds() / 3600.0
                    st_ok = (st_h <= 24.0)
                except Exception:
                    st_ok = False
            if st_ok:
                m_labs[sid]["ph_avail24"].append((dt_h, v))
        n_m_rows += 1

print(f"  MIMIC-IV extracted {n_m_rows:,} lab measurements across {len(m_labs):,} / {len(m_r3):,} stays.", flush=True)
m_d1, m_daily = process_database("MIMIC_IV", m_r3, m_labs)
m_d1.to_csv(V4_PRIV / "mimic_stewart_day1_v4.csv", index=False)
m_daily.to_csv(V4_PRIV / "mimic_daily_panel_v4.csv.gz", index=False, compression="gzip")
m_labs.clear()

# ==============================================================================
# 2. eICU-CRD v2.0 STREAMING EXTRACTION (-24h to +168h for R3 non-neuro cohort)
# ==============================================================================
print("=== [v4 G0/Extract 2/2] Loading R3 eICU-CRD cohort & streaming Stewart + Day 1-7 labs ===", flush=True)
e_r3 = pd.read_csv(R3_PRIV / "eicu_lm24_r3.csv")
e_r3 = e_r3[(e_r3["is_neuro"] == 0) & (e_r3["hypertonic_24h"] == 0)].copy().reset_index(drop=True)
e_sids = set(e_r3["stay_id"].astype(str))

e_labs = collections.defaultdict(lambda: collections.defaultdict(list))
e_hosp_map = dict(zip(e_r3["stay_id"].astype(str), e_r3["hospitalid"].astype(str)))
raw_ca_ion = []  # (sid, hosp, dt_h, val, sys_u, int_u)
n_e_rows = 0
with gzip.open(EICU_DIR / "lab.csv.gz", "rt", errors="replace") as f:
    for r in csv.DictReader(f):
        sid = r["patientunitstayid"]
        if sid not in e_sids: continue
        k = EICU_LAB_MAP.get((r["labname"] or "").strip().lower())
        if k is None: continue
        off = safe_float(r["labresultoffset"]); v = safe_float(r["labresult"])
        if off is None or v is None: continue
        dt_h = off / 60.0
        if not (-24.0 <= dt_h <= 168.0): continue
        if k == "ca_ion":
            raw_ca_ion.append((sid, e_hosp_map[sid], dt_h, v, (r["labmeasurenamesystem"] or "").strip(), (r["labmeasurenameinterface"] or "").strip()))
            continue
        if not in_bounds(k, v): continue
        e_labs[sid][k].append((dt_h, v))
        if k == "ph" and 0.0 <= dt_h < 24.0:
            rev_off = safe_float(r.get("labresultrevisedoffset"))
            if rev_off is not None and rev_off <= 1440.0:
                e_labs[sid]["ph_avail24"].append((dt_h, v))
        n_e_rows += 1

# Deterministic hospital-verified unit harmonization for eICU ionized calcium (ca_ion) BEFORE bounds [0.4, 2.5] mmol/L:
# eICU labmeasurenamesystem is 'mg/dL' across all hospitals (normal ~4.0-5.3 mg/dL = 1.00-1.32 mmol/L via / 4.008),
# except rare hospitals where interface='mmol/L' was NOT converted to mg/dL (hospital median in [0.4, 2.5] mmol/L)
# or corrupt double-divided hospitals (hospital median < 0.4, excluded).
by_h_int = collections.defaultdict(list)
for sid, h, dt_h, v, sys_u, int_u in raw_ca_ion:
    by_h_int[(h, sys_u, int_u)].append(v)
hosp_ca_mode = {}
for key_h, arr in by_h_int.items():
    med_v = float(np.median(arr))
    h, sys_u, int_u = key_h
    if med_v >= 2.5 and sys_u.lower() == "mg/dl":
        hosp_ca_mode[key_h] = "mgdl_to_mmol"
    elif 0.4 <= med_v < 2.5 and int_u.lower() == "mmol/l":
        hosp_ca_mode[key_h] = "already_mmol"
    else:
        hosp_ca_mode[key_h] = "exclude_conflict"

ca_stats = collections.Counter()
for sid, h, dt_h, v, sys_u, int_u in raw_ca_ion:
    mode = hosp_ca_mode[(h, sys_u, int_u)]
    if mode == "mgdl_to_mmol":
        v_mmol = v / 4.008
    elif mode == "already_mmol":
        v_mmol = v
    else:
        ca_stats["excluded_conflict"] += 1
        continue
    if in_bounds("ca_ion", v_mmol):
        e_labs[sid]["ca_ion"].append((dt_h, v_mmol))
        n_e_rows += 1
        ca_stats[f"kept_{mode}"] += 1
    else:
        ca_stats[f"oob_{mode}"] += 1
print(f"  eICU ca_ion unit harmonization summary: {dict(ca_stats)}", flush=True)

print(f"  eICU-CRD extracted {n_e_rows:,} lab measurements across {len(e_labs):,} / {len(e_r3):,} stays.", flush=True)
e_d1, e_daily = process_database("eICU_CRD", e_r3, e_labs)
e_d1.to_csv(V4_PRIV / "eicu_stewart_day1_v4.csv", index=False)
e_daily.to_csv(V4_PRIV / "eicu_daily_panel_v4.csv.gz", index=False, compression="gzip")
e_labs.clear()

# ==============================================================================
# 3. G0 COVERAGE & CORRELATION AUDIT
# ==============================================================================
audit_rows = []
cols_chk = [
    "k_24h", "alb_m24_24h", "alb_24h_only", "lac_last_24h", "lac_any_m24_24h",
    "ph_last_24h", "pco2_last_24h", "be_last_24h", "ca_ion_m24_24h", "ca_tot_m24_24h",
    "mg_m24_24h", "po4_m24_24h", "osm_meas_m24_24h", "osm_gap", "bhb_m24_24h",
    "acag", "acag_nonlac", "acag_nonlac_anylac", "sid_elec", "sida_simple_lac",
    "sida_full", "sig_full", "sig_full_anylac", "sig_bedside", "sig_bedside_anylac",
]
for db_nm, d1, r3 in [("MIMIC_IV", m_d1, m_r3), ("eICU_CRD", e_d1, e_r3)]:
    mrg = r3[["stay_id", "post24_valid_cam", "evaluable_delirium"]].assign(stay_id=lambda x: x["stay_id"].astype(str)).merge(d1, on="stay_id")
    for c in cols_chk:
        nn = int(mrg[c].notna().sum())
        nn_ret = int((mrg[c].notna() & (mrg["post24_valid_cam"] == 1)).sum())
        ev_ret = int(mrg.loc[mrg[c].notna() & (mrg["post24_valid_cam"] == 1), "evaluable_delirium"].sum())
        med = round(float(mrg[c].median()), 2) if nn > 0 else np.nan
        q25 = round(float(mrg[c].quantile(0.25)), 2) if nn > 0 else np.nan
        q75 = round(float(mrg[c].quantile(0.75)), 2) if nn > 0 else np.nan
        audit_rows.append({
            "database": db_nm, "variable": c, "n_total": len(mrg),
            "n_nonmissing": nn, "pct_nonmissing": round(100.0 * nn / len(mrg), 1),
            "n_retested": nn_ret, "events_retested": ev_ret,
            "median_IQR": f"{med} ({q25} to {q75})" if nn > 0 else "",
        })

audit_df = pd.DataFrame(audit_rows)
audit_df.to_csv(V4_RES / "V4_G0_STEWART_COVERAGE_AUDIT.csv", index=False)
print("\n=== V4 G0 STEWART COVERAGE AUDIT ===")
print(audit_df[["database", "variable", "n_nonmissing", "pct_nonmissing", "n_retested", "events_retested", "median_IQR"]].to_string(index=False))

# Check correlation between SIG_full and SIG_bedside where both exist
receipt = {"european_db_g0": {"SICdb_v108_CAM_ICU_3145_rows": 0, "SICdb_RASS_3123_cases": 27244, "HiRID_v111_CAM_ICU_fields": 0}}
for db_nm, d1 in [("MIMIC_IV", m_d1), ("eICU_CRD", e_d1)]:
    sub = d1[["sig_full", "sig_bedside", "acag", "acag_nonlac"]].dropna()
    receipt[f"{db_nm}_n_sig_full_and_bedside"] = int(len(sub))
    if len(sub) > 30:
        receipt[f"{db_nm}_corr_sig_full_vs_bedside"] = round(float(sub["sig_full"].corr(sub["sig_bedside"])), 4)
        receipt[f"{db_nm}_corr_sig_full_vs_acag_nonlac"] = round(float(sub["sig_full"].corr(sub["acag_nonlac"])), 4)
(V4_RES / "V4_G0_EXTRACTION_RECEIPT.json").write_text(json.dumps(receipt, indent=2))
print("\nReceipt:", json.dumps(receipt, indent=2), flush=True)
