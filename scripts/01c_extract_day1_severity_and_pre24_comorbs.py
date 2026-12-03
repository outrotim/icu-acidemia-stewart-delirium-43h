#!/usr/bin/env python3
"""
Paper 1 v6.1 Canonical Exposure-Free Day-1 Organ Severity & Careunit Extractor
(`scripts/01c_extract_day1_severity_and_pre24_comorbs.py`)

Extracts pre-landmark ([0, 24) h / Day-1) exposure-free illness severity components
directly from authoritative PhysioNet MIMIC-IV v3.1 and eICU-CRD v2.0 tables:
  - MIMIC-IV: GCS, MAP, HR, RR, SpO2, Temp, FiO2, PaO2, P/F, Bilirubin, Platelets,
              Urine Output, 6-organ Day-1 SOFA & non-CNS SOFA, plus first_careunit.
  - eICU-CRD: APACHE-IV, APS, predicted hospital mortality, GCS, MAP, HR, RR, Temp,
              Bilirubin, FiO2, PaO2, Urine Output, Platelets, Day-1 SOFA & non-CNS SOFA,
              plus uniquepid, hospitaldischargeyear, unitvisitnumber, unittype.

Writes strictly to:
  - revision_v4_mechanism/private/mimic_day1_severity_v61.csv
  - revision_v4_mechanism/private/eicu_day1_severity_v61.csv
"""
import csv
import gzip
import math
import os
import subprocess
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

os.umask(0o077)

ROOT = Path(os.environ.get("PAPER1_ROOT", "."))
R3_PRIV = ROOT / "revision_r3/clinical/private"
V4_PRIV = ROOT / "revision_v4_mechanism/private"
MIMIC_DIR = Path(os.environ.get("MIMIC_DIR", "<PHYSIONET_DATA_ROOT> H2/mimic_downloads/mimiciv_v31"))
EICU_DIR = Path(os.environ.get("EICU_DIR", "<PHYSIONET_DATA_ROOT> H2/mimic_downloads/eicu_crd/physionet.org/files/eicu-crd/2.0"))
REF = Path(os.environ.get("OMICS_REF_DIR", "<PHYSIONET_DATA_ROOT>"))


def safe_float(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def compute_sofa_components(pf, vent, spo2, plt_v, bili_v, vaso, map_v, gcs_v, cr_v, uo_v):
    s_resp_nonbg = 2 if vent == 1 else (1 if (pd.notna(spo2) and spo2 < 92) else 0)
    if pd.notna(pf):
        s_resp = 4 if (pf < 100 and vent == 1) else (3 if (pf < 200 and vent == 1) else (2 if pf < 300 else (1 if pf < 400 else 0)))
    else:
        s_resp = s_resp_nonbg
    s_coag = 0 if pd.isna(plt_v) else (4 if plt_v < 20 else (3 if plt_v < 50 else (2 if plt_v < 100 else (1 if plt_v < 150 else 0))))
    s_liver = 0 if pd.isna(bili_v) else (4 if bili_v >= 12 else (3 if bili_v >= 6 else (2 if bili_v >= 2 else (1 if bili_v >= 1.2 else 0))))
    s_cv = 3 if vaso == 1 else (1 if (pd.notna(map_v) and map_v < 70) else 0)
    s_cns = 0 if pd.isna(gcs_v) else (4 if gcs_v < 6 else (3 if gcs_v <= 9 else (2 if gcs_v <= 12 else (1 if gcs_v <= 14 else 0))))
    s_ren_cr = 0 if pd.isna(cr_v) else (4 if cr_v >= 5.0 else (3 if cr_v >= 3.5 else (2 if cr_v >= 2.0 else (1 if cr_v >= 1.2 else 0))))
    s_ren_uo = 0 if pd.isna(uo_v) else (4 if uo_v < 200 else (3 if uo_v < 500 else 0))
    s_ren = max(s_ren_cr, s_ren_uo)
    stot = s_resp + s_coag + s_liver + s_cv + s_cns + s_ren
    snoncns = s_resp + s_coag + s_liver + s_cv + s_ren
    stot_nonbg = s_resp_nonbg + s_coag + s_liver + s_cv + s_cns + s_ren
    snoncns_nonbg = s_resp_nonbg + s_coag + s_liver + s_cv + s_ren
    return s_resp, s_resp_nonbg, s_coag, s_liver, s_cv, s_cns, s_ren, stot, snoncns, stot_nonbg, snoncns_nonbg


def extract_mimic():
    print("=== [01c] Extracting MIMIC-IV v3.1 Day-1 Severity & Careunit ===", flush=True)
    m_r3 = pd.read_csv(R3_PRIV / "mimic_lm24_r3.csv", low_memory=False)
    m = m_r3[(m_r3["is_neuro"] == 0) & (m_r3["hypertonic_24h"] == 0)].copy().reset_index(drop=True)
    m["stay_id"] = m["stay_id"].astype(str)
    m["hadm_id"] = m["hadm_id"].astype(str)
    sid_set = set(m["stay_id"])
    hadm_to_sid = dict(zip(m["hadm_id"], m["stay_id"]))
    sid_intime = {r.stay_id: datetime.fromisoformat(str(r.intime)[:19]) for r in m.itertuples(index=False)}

    # Careunit from icustays.csv.gz
    careunit_map = {}
    with gzip.open(MIMIC_DIR / "icu/icustays.csv.gz", "rt", errors="replace") as f:
        for r in csv.DictReader(f):
            if r["stay_id"] in sid_set:
                careunit_map[r["stay_id"]] = (r.get("first_careunit") or "UNKNOWN").strip()

    # Bilirubin (50885) & PaO2 (50821) from labevents.csv.gz strictly in [-24, 24) h / [0, 24) h
    bili_max = defaultdict(list)
    pao2_min = defaultdict(list)
    p1 = subprocess.Popen(["igzip", "-dc", str(MIMIC_DIR / "hosp/labevents.csv.gz")], stdout=subprocess.PIPE)
    p2 = subprocess.Popen(["rg", ",(50885|50821),"], stdin=p1.stdout, stdout=subprocess.PIPE, text=True, errors="replace")
    p1.stdout.close()
    for row in csv.reader(p2.stdout):
        if len(row) < 10:
            continue
        sid = hadm_to_sid.get(row[2])
        if sid is None:
            continue
        iid = row[4]
        if iid not in ("50885", "50821"):
            continue
        v = safe_float(row[9])
        if v is None or v <= 0:
            continue
        try:
            t = datetime.fromisoformat(row[6][:19])
        except Exception:
            continue
        dh = (t - sid_intime[sid]).total_seconds() / 3600.0
        if -24.0 <= dh < 24.0:
            if iid == "50885" and v <= 80.0:
                bili_max[sid].append(v)
            elif iid == "50821" and 0.0 <= dh < 24.0 and 20.0 <= v <= 700.0:
                pao2_min[sid].append(v)
    p2.wait()
    p1.wait()

    # GCS & Vitals & FiO2 from chartevents.csv.gz in [0, 24) h
    ce_ids = {
        "220739": "gcs_e", "223900": "gcs_v", "223901": "gcs_m",
        "220045": "hr", "220052": "map", "220181": "map", "225312": "map",
        "220210": "rr", "220277": "spo2", "223835": "fio2",
        "223762": "temp_c", "223761": "temp_f",
    }
    ce_pat = ",(" + "|".join(sorted(ce_ids.keys())) + "),"
    vals_by_sid = defaultdict(lambda: defaultdict(list))
    gcs_ts = defaultdict(lambda: defaultdict(dict))
    p1 = subprocess.Popen(["igzip", "-dc", str(MIMIC_DIR / "icu/chartevents.csv.gz")], stdout=subprocess.PIPE)
    p2 = subprocess.Popen(["rg", ce_pat], stdin=p1.stdout, stdout=subprocess.PIPE, text=True, errors="replace")
    p1.stdout.close()
    for row in csv.reader(p2.stdout):
        if len(row) < 9:
            continue
        sid = row[2]
        if sid not in sid_set:
            continue
        k = ce_ids.get(row[6])
        if k is None:
            continue
        v = safe_float(row[8])
        if v is None:
            continue
        try:
            t = datetime.fromisoformat(row[4][:19])
        except Exception:
            continue
        dh = (t - sid_intime[sid]).total_seconds() / 3600.0
        if not (0.0 <= dh < 24.0):
            continue
        if k in ("gcs_e", "gcs_v", "gcs_m"):
            gcs_ts[sid][row[4][:19]][k] = v
        elif k == "hr" and 20 <= v <= 260:
            vals_by_sid[sid]["hr"].append(v)
        elif k == "map" and 20 <= v <= 200:
            vals_by_sid[sid]["map"].append(v)
        elif k == "rr" and 4 <= v <= 70:
            vals_by_sid[sid]["rr"].append(v)
        elif k == "spo2" and 40 <= v <= 100:
            vals_by_sid[sid]["spo2"].append(v)
        elif k == "fio2":
            fv = v / 100.0 if v > 1.0 else v
            if 0.21 <= fv <= 1.0:
                vals_by_sid[sid]["fio2"].append(fv)
        elif k == "temp_c" and 30.0 <= v <= 43.0:
            vals_by_sid[sid]["temp_c"].append(v)
        elif k == "temp_f" and 86.0 <= v <= 110.0:
            vals_by_sid[sid]["temp_c"].append((v - 32.0) * 5.0 / 9.0)
    p2.wait()
    p1.wait()

    # Urine output in [0, 24) h directly from authoritative MIMIC-IV icu/outputevents.csv.gz
    # Exact 12 official MIT-LCP mimic-code/mimic-iv/concepts/measurement/urine_output.sql itemids
    # (11 positive ICU outputs excluding OR/PACU 226627/226631, minus GU Irrigant Volume In 227488):
    # Foley(226559), Void(226560), Condom(226561), Ileoconduit(226584), Suprapubic(226563),
    # R/L Nephrostomy(226564/226565), Straight Cath(226567), R/L Ureteral Stent(226557/226558),
    # GU Irrigant/Urine Out(227489); subtract GU Irrigant Volume In(227488).
    UO_POS_ITEMS = {
        "226559", "226560", "226561", "226584", "226563", "226564", "226565",
        "226567", "226557", "226558", "227489",
    }
    UO_IRR_IN = "227488"
    uo_24 = defaultdict(float)
    uo_seen = set()
    oe_path = MIMIC_DIR / "icu/outputevents.csv.gz"
    assert oe_path.exists(), f"Missing authoritative MIMIC-IV outputevents.csv.gz at {oe_path}"
    with gzip.open(oe_path, "rt", errors="replace") as f:
        rdr = csv.reader(f)
        hdr = next(rdr)
        idx_sid = hdr.index("stay_id")
        idx_ct = hdr.index("charttime")
        idx_item = hdr.index("itemid")
        idx_val = hdr.index("value")
        for row in rdr:
            if len(row) <= max(idx_sid, idx_ct, idx_item, idx_val):
                continue
            sid = row[idx_sid]
            if sid not in sid_set:
                continue
            iid = row[idx_item]
            if iid not in UO_POS_ITEMS and iid != UO_IRR_IN:
                continue
            val = safe_float(row[idx_val])
            if val is None or abs(val) > 10000:
                continue
            try:
                dh = (datetime.fromisoformat(row[idx_ct][:19]) - sid_intime[sid]).total_seconds() / 3600.0
            except Exception:
                continue
            if not (0.0 <= dh < 24.0):
                continue
            if iid == UO_IRR_IN:
                uo_24[sid] -= abs(val)
            else:
                if val >= 0:
                    uo_24[sid] += val
                    uo_seen.add(sid)
    assert len(uo_seen) > 20000, f"Unexpectedly low MIMIC day-1 urine output coverage: {len(uo_seen)}/{len(sid_set)}"
    print(f"  MIMIC-IV outputevents day-1 urine output extracted: {len(uo_seen):,}/{len(sid_set):,} stays ({100.0*len(uo_seen)/len(sid_set):.1f}%)", flush=True)

    rows = []
    for r in m.itertuples(index=False):
        sid = r.stay_id
        vs = vals_by_sid[sid]
        gcs_totals = [gd["gcs_e"] + gd["gcs_v"] + gd["gcs_m"] for gd in gcs_ts[sid].values() if {"gcs_e", "gcs_v", "gcs_m"} <= set(gd)]
        gcs_min = float(min(gcs_totals)) if gcs_totals else np.nan
        map_min = float(min(vs["map"])) if vs["map"] else np.nan
        hr_max = float(max(vs["hr"])) if vs["hr"] else np.nan
        rr_max = float(max(vs["rr"])) if vs["rr"] else np.nan
        spo2_min = float(min(vs["spo2"])) if vs["spo2"] else np.nan
        temp_max = float(max(vs["temp_c"])) if vs["temp_c"] else np.nan
        fio2_max = float(max(vs["fio2"])) if vs["fio2"] else np.nan
        pao2_v = float(min(pao2_min[sid])) if pao2_min[sid] else np.nan
        bili_v = float(max(bili_max[sid])) if bili_max[sid] else np.nan
        plt_v = float(r.lm24_plt) if pd.notna(r.lm24_plt) else (float(r.base_plt) if pd.notna(r.base_plt) else np.nan)
        cr_v = float(r.lm24_cr) if pd.notna(r.lm24_cr) else (float(r.base_cr) if pd.notna(r.base_cr) else np.nan)
        uo_v = max(0.0, float(uo_24[sid])) if sid in uo_seen else np.nan
        pf = (pao2_v / fio2_max) if (pd.notna(pao2_v) and pd.notna(fio2_max) and fio2_max > 0) else ((pao2_v / 0.21) if pd.notna(pao2_v) else np.nan)
        sr, sr_nbg, sc, sl, scv, scns, sren, stot, snoncns, stot_nbg, snoncns_nbg = compute_sofa_components(
            pf, int(r.vent_24h), spo2_min, plt_v, bili_v, int(r.vaso_24h), map_min, gcs_min, cr_v, uo_v
        )
        rows.append({
            "stay_id": sid,
            "first_careunit": careunit_map.get(sid, "UNKNOWN"),
            "gcs_min": gcs_min,
            "map_val": map_min,
            "hr_val": hr_max,
            "rr_val": rr_max,
            "spo2_min": spo2_min,
            "temp_val": temp_max,
            "fio2_max": fio2_max,
            "pao2_val": pao2_v,
            "pf_ratio": pf,
            "bili_val": bili_v,
            "plt_val": plt_v,
            "uo_24h": uo_v,
            "sofa_resp": sr,
            "sofa_resp_nonbg": sr_nbg,
            "sofa_coag": sc,
            "sofa_liver": sl,
            "sofa_cv": scv,
            "sofa_cns": scns,
            "sofa_ren": sren,
            "sofa_24h": stot,
            "sofa_noncns_24h": snoncns,
            "sofa_nonbg_24h": stot_nbg,
            "sofa_nonbg_noncns_24h": snoncns_nbg,
        })
    out = pd.DataFrame(rows)
    out.to_csv(V4_PRIV / "mimic_day1_severity_v61.csv", index=False)
    print(f"  Saved mimic_day1_severity_v61.csv: n={len(out):,}, SOFA median={out['sofa_24h'].median():.1f}, careunits={out['first_careunit'].nunique()}", flush=True)


def extract_eicu():
    print("=== [01c] Extracting eICU-CRD v2.0 Day-1 Severity & Meta ===", flush=True)
    e_r3 = pd.read_csv(R3_PRIV / "eicu_lm24_r3.csv", low_memory=False)
    e = e_r3[(e_r3["is_neuro"] == 0) & (e_r3["hypertonic_24h"] == 0)].copy().reset_index(drop=True)
    e["stay_id"] = e["stay_id"].astype(str)
    sid_set = set(e["stay_id"])

    meta = {}
    with gzip.open(EICU_DIR / "patient.csv.gz", "rt", errors="replace") as f:
        for r in csv.DictReader(f):
            sid = r["patientunitstayid"]
            if sid in sid_set:
                meta[sid] = {
                    "uniquepid": r.get("uniquepid", ""),
                    "hospitaldischargeyear": safe_float(r.get("hospitaldischargeyear")),
                    "unitvisitnumber": safe_float(r.get("unitvisitnumber")),
                    "unittype": (r.get("unittype") or "UNKNOWN").strip(),
                }

    e_apache = {}
    with gzip.open(EICU_DIR / "apachePatientResult.csv.gz", "rt", errors="replace") as f:
        for r in csv.DictReader(f):
            sid = r["patientunitstayid"]
            if sid not in sid_set:
                continue
            ver = (r.get("apacheversion") or "").strip()
            ap_sc = safe_float(r.get("apachescore"))
            aps_sc = safe_float(r.get("acutephysiologyscore"))
            pred_m = safe_float(r.get("predictedhospitalmortality"))
            if sid not in e_apache or ver == "IVa":
                e_apache[sid] = {
                    "apache_score": ap_sc if (ap_sc is not None and ap_sc >= 0) else np.nan,
                    "aps_score": aps_sc if (aps_sc is not None and aps_sc >= 0) else np.nan,
                    "apache_pred_mort": pred_m if (pred_m is not None and pred_m >= 0) else np.nan,
                }

    e_apsvar = {}
    with gzip.open(EICU_DIR / "apacheApsVar.csv.gz", "rt", errors="replace") as f:
        for r in csv.DictReader(f):
            sid = r["patientunitstayid"]
            if sid not in sid_set:
                continue
            def clean_neg(k):
                v = safe_float(r.get(k))
                return v if (v is not None and v >= 0) else np.nan
            eyes, motor, verbal = clean_neg("eyes"), clean_neg("motor"), clean_neg("verbal")
            gcs = (eyes + motor + verbal) if (pd.notna(eyes) and pd.notna(motor) and pd.notna(verbal)) else np.nan
            fio2 = clean_neg("fio2")
            if pd.notna(fio2) and fio2 > 1.0:
                fio2 = fio2 / 100.0
            e_apsvar[sid] = {
                "gcs_min": gcs,
                "e_intubated": clean_neg("intubated"),
                "e_dialysis": clean_neg("dialysis"),
                "map_val": clean_neg("meanbp"),
                "hr_val": clean_neg("heartrate"),
                "rr_val": clean_neg("respiratoryrate"),
                "temp_val": clean_neg("temperature"),
                "bili_val": clean_neg("bilirubin"),
                "fio2_max": fio2 if (pd.notna(fio2) and 0.21 <= fio2 <= 1.0) else np.nan,
                "pao2_val": clean_neg("pao2"),
                "uo_24h": clean_neg("urine"),
            }

    rows = []
    for r in e.itertuples(index=False):
        sid = r.stay_id
        ap = e_apache.get(sid, {})
        av = e_apsvar.get(sid, {})
        mt = meta.get(sid, {})
        plt_v = float(r.lm24_plt) if pd.notna(r.lm24_plt) else (float(r.base_plt) if pd.notna(r.base_plt) else np.nan)
        cr_v = float(r.lm24_cr) if pd.notna(r.lm24_cr) else (float(r.base_cr) if pd.notna(r.base_cr) else np.nan)
        pao2_v = av.get("pao2_val", np.nan)
        fio2_v = av.get("fio2_max", np.nan)
        pf = (pao2_v / fio2_v) if (pd.notna(pao2_v) and pd.notna(fio2_v) and fio2_v > 0) else ((pao2_v / 0.21) if pd.notna(pao2_v) else np.nan)
        sr, sr_nbg, sc, sl, scv, scns, sren, stot, snoncns, stot_nbg, snoncns_nbg = compute_sofa_components(
            pf, int(r.vent_24h), np.nan, plt_v, av.get("bili_val", np.nan), int(r.vaso_24h),
            av.get("map_val", np.nan), av.get("gcs_min", np.nan), cr_v, av.get("uo_24h", np.nan)
        )
        rows.append({
            "stay_id": sid,
            "uniquepid": mt.get("uniquepid", ""),
            "hospitaldischargeyear": mt.get("hospitaldischargeyear", np.nan),
            "unitvisitnumber": mt.get("unitvisitnumber", np.nan),
            "unittype": mt.get("unittype", "UNKNOWN"),
            "apache_score": ap.get("apache_score", np.nan),
            "aps_score": ap.get("aps_score", np.nan),
            "apache_pred_mort": ap.get("apache_pred_mort", np.nan),
            "gcs_min": av.get("gcs_min", np.nan),
            "e_intubated": av.get("e_intubated", np.nan),
            "e_dialysis": av.get("e_dialysis", np.nan),
            "map_val": av.get("map_val", np.nan),
            "hr_val": av.get("hr_val", np.nan),
            "rr_val": av.get("rr_val", np.nan),
            "temp_val": av.get("temp_val", np.nan),
            "fio2_max": fio2_v,
            "pao2_val": pao2_v,
            "pf_ratio": pf,
            "bili_val": av.get("bili_val", np.nan),
            "plt_val": plt_v,
            "uo_24h": av.get("uo_24h", np.nan),
            "sofa_resp": sr,
            "sofa_resp_nonbg": sr_nbg,
            "sofa_coag": sc,
            "sofa_liver": sl,
            "sofa_cv": scv,
            "sofa_cns": scns,
            "sofa_ren": sren,
            "sofa_24h": stot,
            "sofa_noncns_24h": snoncns,
            "sofa_nonbg_24h": stot_nbg,
            "sofa_nonbg_noncns_24h": snoncns_nbg,
        })
    out = pd.DataFrame(rows)
    out.to_csv(V4_PRIV / "eicu_day1_severity_v61.csv", index=False)
    print(f"  Saved eicu_day1_severity_v61.csv: n={len(out):,}, APACHE non-null={out['apache_score'].notna().sum():,} ({100*out['apache_score'].notna().mean():.1f}%), SOFA median={out['sofa_24h'].median():.1f}", flush=True)


if __name__ == "__main__":
    extract_mimic()
    extract_eicu()
    print("=== [01c] DAY-1 SEVERITY EXTRACTION COMPLETE ===", flush=True)
