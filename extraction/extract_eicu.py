# Produced from frozen v21_01_extract_forensic_cohorts.py SHA256 04f00fc883637950b17919e45fbc75d366b5527c5f3c03de0b4bad3b510ab8ed
import csv,gzip,json,math,re,subprocess,collections,os
from pathlib import Path
from datetime import datetime,timedelta
from strict_events import run,ROOT,PRIV,AUDIT
os.umask(0o077)
D21=PRIV
M   = Path("<PHYSIONET_DATA_ROOT> H2/mimic_downloads/mimiciv_v31")
E   = Path("<PHYSIONET_DATA_ROOT> H2/mimic_downloads/eicu_crd/physionet.org/files/eicu-crd/2.0")
REF = Path("<PHYSIONET_DATA_ROOT>")


CORE_LAB_BOUNDS = {
    "bicarb": (3.0, 55.0),
    "na":     (100.0, 190.0),
    "cl":     (60.0, 150.0),
    "k":      (1.5, 10.0),
    "ag":     (-10.0, 60.0),
    "bun":    (1.0, 300.0),
    "cr":     (0.1, 30.0),
    "glu":    (15.0, 2000.0),
    "lac":    (0.1, 35.0),
    "wbc":    (0.1, 500.0),
    "hgb":    (2.0, 25.0),
    "plt":    (1.0, 2000.0),
}
def core_in_bounds(k, v):
    if v is None:
        return False
    b = CORE_LAB_BOUNDS.get(k)
    return (b[0] <= v <= b[1]) if b is not None else (0 < v <= 5000)
def stream_rg(gz_path,pattern,ignore_case=False):
    first=subprocess.Popen(['igzip','-dc',str(gz_path)],stdout=subprocess.PIPE)
    second=subprocess.Popen(['rg']+(['-i'] if ignore_case else [])+[pattern],stdin=first.stdout,stdout=subprocess.PIPE,text=True,errors='replace')
    first.stdout.close()
    yield from second.stdout
    if second.wait() not in (0,1) or first.wait()!=0: raise RuntimeError(f'failed to scan {gz_path}')
def safe_float(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None

def extract_cotimed_panel(ld, win_lo, win_hi, pick="last"):
    """
    Extract a co-timed electrolyte/acid-base panel inside [win_lo, win_hi]:
      - Anchor on `bicarb` timestamp (first for admission baseline, last for pre-fluid / LM24).
      - Require `na` and `cl` within +-2.0h of `t_anchor`, and `glu` / `bun` within +-4.0h.
      - Aux labs (`cr`, `lac`, `wbc`, `hgb`, `plt`, `k`) taken within [win_lo, win_hi] closest to `t_anchor`.
    """
    bic_arr = [(t, v) for t, v in ld.get("bicarb", []) if win_lo <= t < win_hi]
    if not bic_arr:
        return {k: None for k in ["t_panel", "bicarb", "na", "cl", "glu", "bun", "ag_calc", "osm_calc", "osm_eff", "cr", "lac", "wbc", "hgb", "plt", "min_na", "max_na"]}
    bic_arr.sort()
    t_anc, bic_v = bic_arr[0] if pick == "first" else bic_arr[-1]

    def closest_in(key, tol):
        cand = [(abs(t - t_anc), v) for t, v in ld.get(key, []) if win_lo <= t < win_hi and abs(t - t_anc) <= tol]
        if not cand:
            return None
        cand.sort()
        return cand[0][1]

    na_v  = closest_in("na", 2.0)
    cl_v  = closest_in("cl", 2.0)
    glu_v = closest_in("glu", 4.0)
    bun_v = closest_in("bun", 4.0)
    cr_v  = closest_in("cr", 12.0)
    lac_v = closest_in("lac", 6.0)
    wbc_v = closest_in("wbc", 12.0)
    hgb_v = closest_in("hgb", 12.0)
    plt_v = closest_in("plt", 12.0)

    na_win = [v for t, v in ld.get("na", []) if win_lo <= t < win_hi]
    ag_c   = round(na_v - cl_v - bic_v, 2) if (na_v is not None and cl_v is not None and bic_v is not None) else None
    osm_c  = round(2.0 * na_v + glu_v / 18.0 + bun_v / 2.8, 2) if (na_v is not None and glu_v is not None and bun_v is not None) else None
    osm_ef = round(2.0 * na_v + glu_v / 18.0, 2) if (na_v is not None and glu_v is not None) else None
    return {
        "t_panel": round(t_anc, 3),
        "bicarb": bic_v, "na": na_v, "cl": cl_v, "glu": glu_v, "bun": bun_v,
        "ag_calc": ag_c, "osm_calc": osm_c, "osm_eff": osm_ef,
        "cr": cr_v, "lac": lac_v, "wbc": wbc_v, "hgb": hgb_v, "plt": plt_v,
        "min_na": min(na_win) if na_win else None,
        "max_na": max(na_win) if na_win else None,
    }

# ==============================================================================

e_raw = []
with gzip.open(E / "patient.csv.gz", "rt") as f:
    for r in csv.DictReader(f):
        ag_s = (r["age"] or "").strip()
        age = 90 if ag_s.startswith(">") else safe_float(ag_s)
        if age is None or age < 18: continue
        los_m = safe_float(r["unitdischargeoffset"])
        h_off = safe_float(r["hospitaldischargeoffset"])
        uvis  = int(safe_float(r["unitvisitnumber"]) or 1)
        sid   = r["patientunitstayid"]
        unit  = r["unittype"] or ""
        src   = r["unitadmitsource"] or ""
        apdx  = (r["apacheadmissiondx"] or "").strip()
        icu_death = int((r["unitdischargestatus"] or "").strip().lower() == "expired")
        hosp_mort = int((r["hospitaldischargestatus"] or "").strip().lower() == "expired")
        died_7d   = int((icu_death == 1 and los_m is not None and los_m <= 10080) or
                        (hosp_mort == 1 and h_off is not None and 0 <= h_off <= 10080))
        female = int((r["gender"] or "").strip().lower().startswith("f"))
        e_raw.append((r["uniquepid"], uvis, int(sid), sid, r["hospitalid"], los_m, h_off, int(age), female, unit, src, apdx, icu_death, hosp_mort, died_7d))

e_raw.sort()
seen_e = set()
e_stays = {}
for upid, uvis, sid_int, sid, hosp, los_m, h_off, age, female, unit, src, apdx, icu_death, hosp_mort, died_7d in e_raw:
    if upid in seen_e: continue
    seen_e.add(upid)
    if los_m is None or los_m <= 1440: continue
    e_stays[sid] = {
        "stay_id": sid, "hospitalid": hosp, "los_h": round(los_m / 60.0, 3), "los_m": los_m, "hosp_disch_m": h_off,
        "age": age, "female": female, "unittype": unit, "admitsource": src, "apacheadmissiondx": apdx,
        "op_from_or": int(src in ("Operating Room", "Recovery Room", "PACU")),
        "op_organ": "",
        "admit_parity": int(sid_int % 2),
        "icu_death": icu_death, "hosp_mort": hosp_mort, "died_7d": died_7d,
        "icd_delirium": 0,
        "vent_24h": 0, "vaso_24h": 0, "propofol_24h": 0, "benzo_24h": 0, "dex_24h": 0, "opioid_24h": 0,
        "any_prbc_24h": 0, "any_alb_24h": 0, "any_ffp_plt_24h": 0,
        "comorb_dm": 0, "comorb_ckd": 0, "comorb_hf": 0, "comorb_liver": 0, "comorb_dementia": 0, "comorb_alcohol": 0,
        "nc_hypothyroid": 0, "nc_gerd": 0,
    }

# Stream admissionDx.csv.gz to classify exact APACHE IV Operative vs Non-Operative & Organ System!
with gzip.open(E / "admissionDx.csv.gz", "rt", errors="replace") as f:
    for r in csv.DictReader(f):
        sid = r["patientunitstayid"]
        if sid not in e_stays: continue
        p = r["admitdxpath"] or ""
        nm = (r["admitdxname"] or "").strip()
        if "Was the patient admitted from the O.R." in p and nm.lower() == "yes":
            e_stays[sid]["op_from_or"] = 1
        elif "Operative Organ Systems|Organ System" in p:
            e_stays[sid]["op_organ"] = nm

# Enforce mutually exclusive perioperative partition in eICU-CRD (B5):
#    Exclude Neurologic operative or Neuro ICU (`is_neuro`)
#   Among operative (`op_from_or == 1` or `op_organ != ""`):
#     - Cardiac_Surgery: `op_organ == "Cardiovascular"` and cardiac/CT surgery dx or CSICU/CTICU (excluding medical CCU without OR!)
#     - NonCardiac_Surgery: operative and NOT Cardiac_Surgery
#   Medical_NonSurgical: non-operative (`op_from_or == 0` and `op_organ == ""`)
CARDIAC_OP_KW = re.compile(r"cabg|valve|coronary|aortic|cardiac|mitral|tricuspid|pericard|bentall|heart|thoracic.*aneurysm", re.I)
for sid, st in e_stays.items():
    ap = st["apacheadmissiondx"].lower()
    is_neuro = int(("Neuro" in st["unittype"]) or (st["op_organ"].lower() == "neurologic") or ("craniot" in ap) or ("subarachnoid" in ap) or ("intracranial" in ap))
    st["is_neuro"] = is_neuro
    is_op = int(st["op_from_or"] == 1 or bool(st["op_organ"]))
    is_cs = int(is_op == 1 and ((st["op_organ"].lower() == "cardiovascular" and (CARDIAC_OP_KW.search(ap) is not None or st["unittype"] in ("CSICU", "CTICU", "Cardiac ICU", "CCU-CTICU"))) or CARDIAC_OP_KW.search(ap) is not None))
    is_ncs = int(is_op == 1 and is_cs == 0)
    st["is_cardiac_surg"]    = is_cs
    st["is_noncardiac_surg"] = is_ncs
    st["is_surg"]            = int(is_cs == 1 or is_ncs == 1)
    st["periop_stratum"]     = "Cardiac_Surgery" if is_cs else ("NonCardiac_Surgery" if is_ncs else "Medical_NonSurgical")


eligible,rmap=run('eicu',e_stays)
e_lm={sid:e_stays[sid] for sid in eligible}
if (REF / "eicu_vaso_raw.csv").exists():
    with open(REF / "eicu_vaso_raw.csv") as f:
        rd = csv.reader(f); next(rd)
        for r in rd:
            if r[0] in e_lm:
                v = safe_float(r[1])
                if v is not None and 0 <= v < 1440:
                    e_lm[r[0]]["vaso_24h"] = 1

for row in csv.reader(stream_rg(E / "treatment.csv.gz", "mechanical ventilation|intubation|packed red|prbc|red blood|albumin|fresh frozen|plasma|platelet", ignore_case=True)):
    if len(row) >= 4 and row[1] in e_lm:
        v = safe_float(row[2])
        if v is None or not (-1440 <= v < 1440): continue
        txt = " ".join(row).lower()
        if ("mechanical ventilation" in txt or "intubation" in txt) and v >= -360:
            e_lm[row[1]]["vent_24h"] = 1
        elif "albumin" in txt:
            e_lm[row[1]]["any_alb_24h"] = 1
        elif any(k in txt for k in ("packed red", "prbc", "red blood")):
            e_lm[row[1]]["any_prbc_24h"] = 1
        elif any(k in txt for k in ("fresh frozen", "plasma", "platelet")):
            e_lm[row[1]]["any_ffp_plt_24h"] = 1

CARRIER_RE = re.compile(r"flush|piggyback|ivpb|pca|vanco|cefaz|cefep|metro|magnesium|potassium|kcl|fentanyl|morphine|hydromorph|dexmed|propofol|midazolam|norepi|epi|vaso|insulin|heparin|amiodar|pip|zosyn|levo|azithro|linezolid|meropenem|ampicillin", re.I)
HYP_RE = re.compile(
    r"(?:(?<![\d.])(?:2|3|5|7\.5|23\.4)\s*%\s*(?:nacl|na\s*\+?\s*cl|na\s*chl|ns\b|sodium\s*chloride|saline)"
    r"|(?:nacl|na\s*\+?\s*cl|na\s*chl|ns\b|sodium\s*chloride|saline)\s*(?:\([^)]*\)\s*)?(?<![\d.])(?:2|3|5|7\.5|23\.4)\s*%"
    r"|hypertonic\s*saline|hypertonic.*(?<![\d.])(?:2|3|5|7\.5|23\.4)\s*%"
    r"|\bmannitol\b)",
    re.I,
)
NON_IV_ROUTE_RE = re.compile(r"neb|inh|inhal|oral|\bpo\b|topical|ophth|otic|nasal|rectal|subq|\bim\b|intrathecal", re.I)
BAL_RE = re.compile(r"lactated\s*ringer|ringer'?s?\s*lactate|plasma[\s-]*lyte|plasmalyte|normosol|\blr\b", re.I)
NS_RE  = re.compile(r"(normal\s*saline|sodium\s*chloride\s*0\.9|0\.9\s*%\s*(ns|nss|nacl|saline)|nacl\s*0\.9)", re.I)
BIC_RE = re.compile(r"bicarb", re.I)
AP_RE  = re.compile(r"haloperidol|haldol|quetiapine|seroquel|olanzapine|zyprexa|risperidone|ziprasidone", re.I)

e_fl = collections.defaultdict(lambda: {"io_ns_ml": 0.0, "io_bal_ml": 0.0, "any_ns": 0, "any_bal": 0, "bicarb_tx_24h": 0, "hypertonic_24h": 0, "ap_pre": 0, "ap_post": 0})

with gzip.open(E / "intakeOutput.csv.gz", "rt", errors="replace") as f:
    for r in csv.DictReader(f):
        sid = r["patientunitstayid"]
        if sid not in e_lm: continue
        off = safe_float(r["intakeoutputoffset"]); val = safe_float(r["cellvaluenumeric"])
        if off is None or val is None or val <= 0: continue
        lbl = r["celllabel"] or ""; lbll = lbl.lower()
        if -1440 <= off < 1440:
            if "albumin" in lbll: e_lm[sid]["any_alb_24h"] = 1
            elif any(k in lbll for k in ("packed red", "prbc", "red blood", "rbc")): e_lm[sid]["any_prbc_24h"] = 1
            elif any(k in lbll for k in ("fresh frozen", "ffp", "platelet")): e_lm[sid]["any_ffp_plt_24h"] = 1
        if 0 <= off < 1440:
            if HYP_RE.search(lbl): e_fl[sid]["hypertonic_24h"] = 1
            elif BIC_RE.search(lbl): e_fl[sid]["bicarb_tx_24h"] = 1
            elif CARRIER_RE.search(lbl): continue
            elif BAL_RE.search(lbl) and val >= 100: e_fl[sid]["io_bal_ml"] += val; e_fl[sid]["any_bal"] = 1
            elif NS_RE.search(lbl) and val >= 100:  e_fl[sid]["io_ns_ml"]  += val; e_fl[sid]["any_ns"]  = 1

with gzip.open(E / "medication.csv.gz", "rt", errors="replace") as f:
    for r in csv.DictReader(f):
        sid = r["patientunitstayid"]
        if sid not in e_lm: continue
        off = safe_float(r["drugstartoffset"])
        if off is None or off < -2880 or off > 10080: continue
        nm = r["drugname"] or ""; nml = nm.lower()
        if AP_RE.search(nm):
            if off < 1440: e_fl[sid]["ap_pre"] = 1
            else:          e_fl[sid]["ap_post"] = 1
        if -360 <= off < 1440:
            if "propofol" in nml: e_lm[sid]["propofol_24h"] = 1
            elif "dexmedetomidine" in nml or "precedex" in nml: e_lm[sid]["dex_24h"] = 1
            elif any(k in nml for k in ("midazolam", "lorazepam", "diazepam")): e_lm[sid]["benzo_24h"] = 1
            elif any(k in nml for k in ("fentanyl", "hydromorphone", "morphine")): e_lm[sid]["opioid_24h"] = 1
            if HYP_RE.search(nm) and not NON_IV_ROUTE_RE.search(r.get("routeadmin") or ""): e_fl[sid]["hypertonic_24h"] = 1
            elif BIC_RE.search(nm): e_fl[sid]["bicarb_tx_24h"] = 1
            elif not CARRIER_RE.search(nm) and off >= 0:
                if BAL_RE.search(nm): e_fl[sid]["any_bal"] = 1
                elif NS_RE.search(nm): e_fl[sid]["any_ns"] = 1

with gzip.open(E / "infusionDrug.csv.gz", "rt", errors="replace") as f:
    for r in csv.DictReader(f):
        sid = r["patientunitstayid"]
        if sid not in e_lm: continue
        off = safe_float(r["infusionoffset"])
        if off is None or off < -1440 or off > 10080: continue
        nm = r["drugname"] or ""; nml = nm.lower()
        if AP_RE.search(nm):
            if off < 1440: e_fl[sid]["ap_pre"] = 1
            else:          e_fl[sid]["ap_post"] = 1
        if 0 <= off < 1440:
            if "propofol" in nml: e_lm[sid]["propofol_24h"] = 1
            elif "dexmedetomidine" in nml or "precedex" in nml: e_lm[sid]["dex_24h"] = 1
            elif any(k in nml for k in ("midazolam", "lorazepam", "diazepam")): e_lm[sid]["benzo_24h"] = 1
            elif any(k in nml for k in ("fentanyl", "hydromorphone", "morphine")): e_lm[sid]["opioid_24h"] = 1
            if HYP_RE.search(nm): e_fl[sid]["hypertonic_24h"] = 1
            elif BIC_RE.search(nm): e_fl[sid]["bicarb_tx_24h"] = 1
            elif not CARRIER_RE.search(nm):
                if BAL_RE.search(nm): e_fl[sid]["any_bal"] = 1
                elif NS_RE.search(nm): e_fl[sid]["any_ns"] = 1

with gzip.open(E / "pastHistory.csv.gz", "rt", errors="replace") as f:
    for r in csv.DictReader(f):
        sid = r["patientunitstayid"]
        if sid not in e_lm: continue
        off_ph = safe_float(r.get("pasthistoryoffset"))
        off_ent = safe_float(r.get("pasthistoryenteredoffset"))
        if (off_ph is not None and off_ph > 1440) or (off_ent is not None and off_ent > 1440): continue
        txt = ((r["pasthistorypath"] or "") + " " + (r["pasthistoryvalue"] or "")).lower()
        st = e_lm[sid]
        if "diabetes" in txt: st["comorb_dm"] = 1
        if "renal insufficiency" in txt or "renal failure" in txt or "dialysis" in txt: st["comorb_ckd"] = 1
        if "chf" in txt or "heart failure" in txt: st["comorb_hf"] = 1
        if "cirrhosis" in txt or "hepatic" in txt: st["comorb_liver"] = 1
        if "dementia" in txt or "alzheimer" in txt: st["comorb_dementia"] = 1
        if "alcohol" in txt: st["comorb_alcohol"] = 1
        if "hypothyroid" in txt: st["nc_hypothyroid"] = 1
        if "reflux" in txt or "gerd" in txt: st["nc_gerd"] = 1

with gzip.open(E / "diagnosis.csv.gz", "rt", errors="replace") as f:
    for r in csv.DictReader(f):
        sid = r["patientunitstayid"]
        if sid not in e_lm: continue
        off = safe_float(r.get("diagnosisoffset"))
        txt = ((r["diagnosisstring"] or "") + " " + (r["icd9code"] or "")).lower()
        st = e_lm[sid]
        if off is not None and off >= 1440 and ("delirium" in txt or "f05" in txt or "293.0" in txt):
            st["icd_delirium"] = 1
        if off is None or off <= 1440:
            if "diabetes" in txt or "250." in txt: st["comorb_dm"] = 1
            if "chronic kidney" in txt or "chronic renal" in txt or "585." in txt: st["comorb_ckd"] = 1
            if "heart failure" in txt or "428." in txt: st["comorb_hf"] = 1
            if "dementia" in txt or "290." in txt or "331.0" in txt: st["comorb_dementia"] = 1
            if "hypothyroid" in txt or "244." in txt or "e03" in txt: st["nc_hypothyroid"] = 1
            if "reflux" in txt or "gerd" in txt or "530.81" in txt or "k21" in txt: st["nc_gerd"] = 1
            if ("cirrhosis" in txt or "chronic liver" in txt or "chronic hepatic" in txt or "portal hypertension" in txt or "571." in txt or "k70" in txt or "k74" in txt) and not any(k in txt for k in ("encephalopath", "hepatic coma", "572.2", "k72")): st["comorb_liver"] = 1
            if ("alcohol" in txt or "etoh" in txt or "303." in txt or "305.0" in txt or "f10" in txt) and not any(k in txt for k in ("delirium", "291.0", "f10.131", "f10.231", "f10.931", "intoxicat", "acute alcohol", "toxicity")): st["comorb_alcohol"] = 1

E_LAB_MAP = {
    "bicarbonate": "bicarb", "hco3": "bicarb", "total co2": "bicarb",
    "sodium": "na", "chloride": "cl", "potassium": "k", "anion gap": "ag",
    "bun": "bun", "creatinine": "cr", "glucose": "glu", "bedside glucose": "glu",
    "lactate": "lac", "wbc x 1000": "wbc", "hgb": "hgb", "platelets x 1000": "plt",
}
e_labs = collections.defaultdict(lambda: collections.defaultdict(list))
labf=gzip.open(PRIV/'eicu_labs_r3.csv.gz.partial','wt',newline='',compresslevel=1)
labw=csv.writer(labf);labw.writerow(['stay_id','analyte','h','value','specimen_id'])
with gzip.open(E / "lab.csv.gz", "rt", errors="replace") as f:
    for r in csv.DictReader(f):
        sid = r["patientunitstayid"]
        if sid not in e_lm: continue
        k = E_LAB_MAP.get((r["labname"] or "").strip().lower())
        if k is None: continue
        off = safe_float(r["labresultoffset"]); val = safe_float(r["labresult"])
        if off is None or not core_in_bounds(k, val): continue
        dt_h = off / 60.0
        if -24.0 <= dt_h < 24.0:
            e_labs[sid][k].append((dt_h, val))
            labw.writerow([sid,k,dt_h,val,''])
labf.close();(PRIV/'eicu_labs_r3.csv.gz.partial').rename(PRIV/'eicu_labs_r3.csv.gz')

e_out = []
for sid in sorted(e_lm.keys()):
    st = dict(e_lm[sid])
    ef = e_fl[sid]
    st.update({
        "io_bal_ml_24h": round(ef["io_bal_ml"], 1),
        "io_ns_ml_24h": round(ef["io_ns_ml"], 1),
        "any_bal_24h": ef["any_bal"],
        "any_ns_24h": ef["any_ns"],
        "bicarb_tx_24h": ef["bicarb_tx_24h"],
        "hypertonic_24h": ef["hypertonic_24h"],
        "incident_antipsyc_rescue": None if ef["ap_pre"] == 1 else ef["ap_post"],
        "delirium_cam_or_icd": int(st["recorded_delirium_all"] == 1 or st["icd_delirium"] == 1),
    })
    ld = e_labs[sid]
    p_base = extract_cotimed_panel(ld, -24.0, 6.0, pick="first")
    p_lm24 = extract_cotimed_panel(ld, 0.0, 24.0, pick="last")
    for pfx, pdict in [("base", p_base), ("lm24", p_lm24)]:
        for k, v in pdict.items():
            st[f"{pfx}_{k}"] = v
    e_out.append(st)


with open(PRIV/'eicu_lm24_r3.csv.partial','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=e_out[0].keys());w.writeheader();w.writerows(e_out)
(PRIV/'eicu_lm24_r3.csv.partial').rename(PRIV/'eicu_lm24_r3.csv')
print('eicu complete',len(e_out),flush=True)
