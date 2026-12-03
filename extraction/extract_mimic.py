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

print("=== [MIMIC-IV v2.1] 1. Loading patients, admissions, services, ICD procedures & first ICU stays ===", flush=True)
patients = {}
with gzip.open(M / "hosp/patients.csv.gz", "rt") as f:
    for r in csv.DictReader(f):
        patients[r["subject_id"]] = (r["gender"], int(r["anchor_age"]), int(r["anchor_year"]), r["anchor_year_group"])

adm_info = {}
with gzip.open(M / "hosp/admissions.csv.gz", "rt") as f:
    for r in csv.DictReader(f):
        dt = None
        if r["deathtime"]:
            try: dt = datetime.strptime(r["deathtime"][:19], "%Y-%m-%d %H:%M:%S")
            except Exception: pass
        adm_info[r["hadm_id"]] = (
            r["subject_id"],
            datetime.strptime(r["admittime"][:19], "%Y-%m-%d %H:%M:%S"),
            int(r["hospital_expire_flag"]),
            dt,
            r["admission_type"],
        )

hadm_services = collections.defaultdict(list)
svc_src = REF / "mimic_services.csv"
if svc_src.exists():
    with open(svc_src) as f:
        for r in csv.DictReader(f):
            try: hadm_services[r["hadm_id"]].append((datetime.strptime(r["transfertime"][:19], "%Y-%m-%d %H:%M:%S"), r["curr_service"]))
            except Exception: pass
else:
    with gzip.open(M / "hosp/services.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            try: hadm_services[r["hadm_id"]].append((datetime.strptime(r["transfertime"][:19], "%Y-%m-%d %H:%M:%S"), r["curr_service"]))
            except Exception: pass
for h in hadm_services:
    hadm_services[h].sort()

# First-pass adult first ICU stays
raw_stays = []
with gzip.open(M / "icu/icustays.csv.gz", "rt") as f:
    for r in csv.DictReader(f):
        sid = r["stay_id"]; hadm = r["hadm_id"]; subj = r["subject_id"]
        if subj not in patients or hadm not in adm_info:
            continue
        sex, a_age, a_yr, yr_grp = patients[subj]
        try:
            intime = datetime.strptime(r["intime"][:19], "%Y-%m-%d %H:%M:%S")
            outtime = datetime.strptime(r["outtime"][:19], "%Y-%m-%d %H:%M:%S")
        except Exception:
            continue
        age = a_age + (intime.year - a_yr)
        if age < 18:
            continue
        los_h = (outtime - intime).total_seconds() / 3600.0
        svcs = [s for tt, s in hadm_services.get(hadm, []) if tt <= intime + timedelta(hours=6)]
        curr_svc = svcs[-1] if svcs else (hadm_services[hadm][0][1] if hadm in hadm_services else "UNK")
        raw_stays.append((subj, intime, sid, hadm, outtime, los_h, age, sex, yr_grp, curr_svc, r["first_careunit"]))

raw_stays.sort(key=lambda x: (x[0], x[1]))
seen = set()
stays = {}
hadm_to_sid = {}
for subj, intime, sid, hadm, outtime, los_h, age, sex, yr_grp, svc, unit in raw_stays:
    if subj in seen:
        continue
    seen.add(subj)
    if los_h < 6.0:
        continue
    _, admtime, hosp_exp, deathtime, adm_type = adm_info[hadm]
    icu_death = int((hosp_exp == 1) and (deathtime is not None) and (deathtime <= outtime + timedelta(hours=2)))
    died_7d   = int(((deathtime is not None) and ((deathtime - intime).total_seconds() / 3600.0 <= 168.0)) or (icu_death == 1 and los_h <= 168.0))
    death_rel_h = round((deathtime - intime).total_seconds() / 3600.0, 3) if deathtime is not None else None
    is_neuro  = int((svc == "NSURG") or ("Neuro" in unit))
    stays[sid] = {
        "stay_id": sid, "subject_id": subj, "hadm_id": hadm,
        "intime": intime, "outtime": outtime, "los_h": round(los_h, 3),
        "age": age, "female": int(sex.upper().startswith("F")), "yr_grp": yr_grp,
        "admission_type": adm_type,
        "is_elective": int(adm_type in ("ELECTIVE", "SURGICAL SAME DAY ADMISSION")),
        "service": svc, "careunit": unit, "is_neuro": is_neuro,
        "proc_cardiac": 0, "proc_noncardiac": 0, "or_intake_flag": 0,
        "admit_parity": int(intime.day % 2),
        "hosp_mort": hosp_exp, "icu_death": icu_death, "died_7d": died_7d, "death_rel_h": death_rel_h,
        "icd_delirium": 0, "icd_ver": 10 if yr_grp in ("2017 - 2019", "2020 - 2022") else 9,
        "comorb_dm": 0, "comorb_ckd": 0, "comorb_hf": 0, "comorb_liver": 0, "comorb_dementia": 0, "comorb_alcohol": 0,
        "nc_hypothyroid": 0, "nc_gerd": 0, "nc_bph": 0, "nc_oa": 0, "nc_eye": 0, "nc_hear": 0, "nc_gout": 0, "nc_rhin": 0,
    }
    hadm_to_sid[hadm] = sid

# Stream procedures_icd.csv.gz (chartdate <= intime.date() + 1 day) to verify genuine Cardiac vs Non-Cardiac Operative Procedures!
# ICD-9 Cardiac OR procedures: 35.*, 36.*, 37.1-37.5, 39.61 (CPB); ICD-10 PCS Cardiac OR: 02* (Heart and Great Vessels)
# Exclude minor bedside vascular/diagnostic procedures (ICD-9 38.9*, 87-99; ICD-10 03-04 percutaneous central line, B/C/D/F/G/H)
with gzip.open(M / "hosp/procedures_icd.csv.gz", "rt") as f:
    for r in csv.DictReader(f):
        sid = hadm_to_sid.get(r["hadm_id"])
        if sid is None:
            continue
        st = stays[sid]
        try:
            cd = datetime.strptime(r["chartdate"][:10], "%Y-%m-%d").date()
        except Exception:
            continue
        if cd > (st["intime"] + timedelta(days=1)).date():
            continue
        ver = r["icd_version"]
        c = r["icd_code"].strip().upper()
        if ver == "9":
            if c.startswith(("35", "36", "3961")) or c[:3] in ("371", "373", "374", "375"):
                st["proc_cardiac"] = 1
            elif c[:2].isdigit() and 1 <= int(c[:2]) <= 86 and not c.startswith(("389", "3995", "9604", "967", "332", "451", "452")):
                if not c.startswith(("01", "02", "03")):
                    st["proc_noncardiac"] = 1
        else:
            # ICD-10-PCS surgical section '0' (Medical and Surgical), excluding 00 (CNS), 02H/05H/06H percutaneous catheters, 0BH17 endotracheal
            if c.startswith("02") and len(c) >= 3 and c[2] not in ("H",):
                st["proc_cardiac"] = 1
            elif c.startswith("0") and not c.startswith(("00", "02")) and len(c) >= 3 and c[2] in ("B", "C", "D", "F", "J", "L", "M", "N", "P", "Q", "R", "S", "T", "U", "V", "W"):
                st["proc_noncardiac"] = 1

print(f"  Adult first ICU stays (LOS>=6h): {len(stays):,}", flush=True)

# ==============================================================================

lm24_sids,rass_map=run('mimic',stays)
print("=== [MIMIC-IV v2.1] 3. Streaming inputevents/outputevents/prescriptions (exact timestamps & pro-rated infusions) ===", flush=True)
NS_ITEMS    = {"225158", "225825"}
BAL_ITEMS   = {"225828", "225827"}
BIC_ITEMS   = {"220995", "227533", "225165"}
HYP_ITEMS   = {"225161", "228341"}
FREE_ITEMS  = {"225797", "225159", "220949"}
SED_PROP    = {"222168"}
SED_DEX     = {"225150", "229420"}
SED_BZO     = {"221668", "221385", "225149"}
SED_OPI     = {"221744", "225942", "225972", "221833", "225154"}
PRBC_IDS    = {"225168", "220996", "226368", "227070", "226370", "226372"}
ALB_IDS     = {"220861", "220862", "220863", "220864"}
FFP_PLT_IDS = {"220970", "226367", "226369", "226371", "227071", "227072", "225170"}
STARCH_IDS  = {"220979", "220980", "225174", "226365", "226376"}
MANN_IDS    = {"220988", "220989", "220990", "220991", "220992", "227531"}
OR_CRYST    = {"226364", "226375"}
HALO_IV     = {"221824"}

ALL_IE = (NS_ITEMS | BAL_ITEMS | BIC_ITEMS | HYP_ITEMS | FREE_ITEMS | SED_PROP | SED_DEX |
          SED_BZO | SED_OPI | PRBC_IDS | ALB_IDS | FFP_PLT_IDS | STARCH_IDS | MANN_IDS | OR_CRYST | HALO_IV)
IE_PAT = ",(" + "|".join(sorted(ALL_IE)) + "),"

with gzip.open(M / "icu/inputevents.csv.gz", "rt") as f:
    ie_hdr = next(csv.reader(f))
ie_sid = ie_hdr.index("stay_id"); ie_st = ie_hdr.index("starttime"); ie_et = ie_hdr.index("endtime")
ie_it  = ie_hdr.index("itemid");  ie_amt = ie_hdr.index("amount");   ie_uom = ie_hdr.index("amountuom")
ie_cat = ie_hdr.index("ordercategoryname"); ie_status = ie_hdr.index("statusdescription")

# Store raw timestamped events per stay so we can evaluate STRICTLY <= T0 once T0 = first_cryst_h is known!
cryst_bags = collections.defaultdict(list)   # sid -> list of (st_h, et_h, is_bal, ml)
sed_times  = collections.defaultdict(list)   # sid -> list of (st_h, drug_type)
blood_times= collections.defaultdict(list)   # sid -> list of (st_h, kind, ml)
ap_times   = collections.defaultdict(list)   # sid -> list of st_h
bicarb_times = collections.defaultdict(list)
hyp_mann_times = collections.defaultdict(list)

for row in csv.reader(stream_rg(M / "icu/inputevents.csv.gz", IE_PAT)):
    if len(row) <= max(ie_sid, ie_st, ie_et, ie_it, ie_amt, ie_uom, ie_cat, ie_status):
        continue
    sid = row[ie_sid]
    if sid not in stays or row[ie_status] == "Rewritten":
        continue
    it = row[ie_it]
    if it not in ALL_IE:
        continue
    try:
        t_s = datetime.strptime(row[ie_st][:19], "%Y-%m-%d %H:%M:%S")
        t_e = datetime.strptime(row[ie_et][:19], "%Y-%m-%d %H:%M:%S") if row[ie_et] else t_s
    except Exception:
        continue
    t0_icu = stays[sid]["intime"]
    sh = (t_s - t0_icu).total_seconds() / 3600.0
    eh = max((t_e - t0_icu).total_seconds() / 3600.0, sh)
    if sh < -24.0 or sh > 170.0:
        continue

    if it in SED_PROP: sed_times[sid].append((sh, "prop")); continue
    if it in SED_DEX:  sed_times[sid].append((sh, "dex"));  continue
    if it in SED_BZO:  sed_times[sid].append((sh, "bzo"));  continue
    if it in SED_OPI:  sed_times[sid].append((sh, "opi"));  continue
    if it in HALO_IV:  ap_times[sid].append(sh);            continue

    amt = safe_float(row[ie_amt])
    if amt is None or amt <= 0:
        continue
    uom = (row[ie_uom] or "").lower()
    ml  = amt * 1000.0 if uom == "l" else (amt if uom in ("ml", "") else 0.0)

    if it in (HYP_ITEMS | MANN_IDS):
        hyp_mann_times[sid].append(sh)
    elif it in BIC_ITEMS:
        bicarb_times[sid].append(sh)
    elif it in PRBC_IDS and ml > 0:
        blood_times[sid].append((sh, "prbc", ml))
    elif it in ALB_IDS and ml > 0:
        blood_times[sid].append((sh, "alb", ml))
    elif it in FFP_PLT_IDS and ml > 0:
        blood_times[sid].append((sh, "ffp_plt", ml))
    elif it in STARCH_IDS and ml > 0:
        blood_times[sid].append((sh, "colloid", ml))
    elif it in OR_CRYST and ml > 0:
        blood_times[sid].append((sh, "or_cryst", ml))
        if -24.0 <= sh <= 6.0:
            stays[sid]["or_intake_flag"] = 1
    elif it in (BAL_ITEMS | NS_ITEMS) and sh >= 0.0 and sh < 72.0 and ml > 0:
        cat = (row[ie_cat] or "").lower()
        is_carrier = ("piggyback" in cat) or ("drug" in cat) or (ml < 100.0)
        if not is_carrier:
            cryst_bags[sid].append((sh, eh, 1 if it in BAL_ITEMS else 0, ml))

# OR/PACU EBL from outputevents (226626, 226629)
ebl_times = collections.defaultdict(list)
for row in csv.reader(stream_rg(M / "icu/outputevents.csv.gz", ",(226626|226629),")):
    if len(row) < 9: continue
    sid = row[2]
    if sid in stays and row[6] in ("226626", "226629"):
        try:
            ct = datetime.fromisoformat(row[4][:19])
            val = float(row[7])
            dh = (ct - stays[sid]["intime"]).total_seconds() / 3600.0
            if -24.0 <= dh < 24.0 and val > 0:
                ebl_times[sid].append((dh, val))
                if dh <= 6.0: stays[sid]["or_intake_flag"] = 1
        except Exception:
            pass

# Prescriptions for Antipsychotic Rescue
for row in csv.reader(stream_rg(M / "hosp/prescriptions.csv.gz", "haloperidol|haldol|quetiapine|seroquel|olanzapine|zyprexa|risperidone|risperdal|ziprasidone|geodon", ignore_case=True)):
    if len(row) < 10: continue
    sid = hadm_to_sid.get(row[1])
    if sid is None or not row[6]: continue
    try:
        st_t = datetime.fromisoformat(row[6][:19])
        dh = (st_t - stays[sid]["intime"]).total_seconds() / 3600.0
        if -48.0 <= dh <= 170.0:
            ap_times[sid].append(dh)
    except Exception:
        pass

# Vent & Vaso exact start times
vent_intervals = collections.defaultdict(list)
vaso_intervals = collections.defaultdict(list)
for fname, store_d in [("mimic_vent.csv", vent_intervals), ("mimic_vaso.csv", vaso_intervals)]:
    with open(REF / fname) as f:
        for r in csv.DictReader(f):
            sid = r["stay_id"]
            if sid not in stays: continue
            try:
                s = (datetime.fromisoformat(r["starttime"].replace("Z", "")) - stays[sid]["intime"]).total_seconds() / 3600.0
                e = (datetime.fromisoformat(r["endtime"].replace("Z", "")) - stays[sid]["intime"]).total_seconds() / 3600.0
                store_d[sid].append((s, e))
            except Exception:
                pass

# Diagnoses ICD (chronic comorbidities excluding acute stroke index events, ICD delirium, and 8 ICD negative controls)
with gzip.open(M / "hosp/diagnoses_icd.csv.gz", "rt") as f:
    for r in csv.DictReader(f):
        sid = hadm_to_sid.get(r["hadm_id"])
        if sid is None: continue
        st = stays[sid]
        ver = r["icd_version"]
        st["icd_ver"] = int(ver)
        c = r["icd_code"].strip().upper()
        if (ver == "10" and c.startswith("F05")) or (ver == "9" and c.startswith(("2930", "2931"))):
            st["icd_delirium"] = 1
        if c.startswith(("E10", "E11", "E13", "250")): st["comorb_dm"] = 1
        elif c.startswith(("N18", "585")): st["comorb_ckd"] = 1
        elif c.startswith(("I50", "428")): st["comorb_hf"] = 1
        elif c.startswith(("K70", "K73", "K74", "K76", "571", "572")) and not c.startswith(("K704", "5722")): st["comorb_liver"] = 1
        elif c.startswith(("F01", "F02", "F03", "G30", "290", "2941", "3310")): st["comorb_dementia"] = 1
        elif c.startswith(("F10", "303", "3050")) and not c.startswith(("F10131", "F10231", "F10931")): st["comorb_alcohol"] = 1
        if (ver == "9" and c.startswith("244")) or (ver == "10" and c.startswith("E03")): st["nc_hypothyroid"] = 1
        if (ver == "9" and c.startswith("53081")) or (ver == "10" and c.startswith("K21")): st["nc_gerd"] = 1
        if (ver == "9" and c.startswith("600")) or (ver == "10" and c.startswith("N40")): st["nc_bph"] = 1
        if (ver == "9" and c.startswith("715")) or (ver == "10" and c.startswith(("M15","M16","M17","M18","M19"))): st["nc_oa"] = 1
        if (ver == "9" and c.startswith(("365","366"))) or (ver == "10" and c.startswith(("H25","H26","H40"))): st["nc_eye"] = 1
        if (ver == "9" and c.startswith("389")) or (ver == "10" and c.startswith(("H90","H91"))): st["nc_hear"] = 1
        if (ver == "9" and c.startswith("274")) or (ver == "10" and c.startswith("M10")): st["nc_gout"] = 1
        if (ver == "9" and c.startswith("477")) or (ver == "10" and c.startswith("J30")): st["nc_rhin"] = 1

# Finalize mutually exclusive procedure/service-verified surgical partition in MIMIC-IV (B5):
#   Cardiac_Surgery: service == 'CSURG' OR proc_cardiac == 1 (excludes medical CCU/CMED without cardiac OR procedure!)
#   NonCardiac_Surgery: NOT Cardiac_Surgery AND (service in non-cardiac surgical services OR proc_noncardiac == 1 OR or_intake_flag == 1)
#   Medical_NonSurgical: neither Cardiac_Surgery nor NonCardiac_Surgery
NONCARD_SURG_SVCS = {"SURG", "TSURG", "VSURG", "ORTHO", "TRAUM", "GU", "GYN", "ENT", "PLASTIC"}
for sid, st in stays.items():
    is_cs = int((st["service"] == "CSURG") or (st["proc_cardiac"] == 1))
    is_ncs = int((is_cs == 0) and ((st["service"] in NONCARD_SURG_SVCS) or (st["proc_noncardiac"] == 1) or (st["or_intake_flag"] == 1)))
    st["is_cardiac_surg"]    = is_cs
    st["is_noncardiac_surg"] = is_ncs
    st["is_surg"]            = int(is_cs == 1 or is_ncs == 1)
    st["proc_or_verified"]   = int((st["proc_cardiac"] == 1) or (st["proc_noncardiac"] == 1) or (st["or_intake_flag"] == 1) or (st["service"] in ({"CSURG"} | NONCARD_SURG_SVCS)))
    st["periop_stratum"]     = "Cardiac_Surgery" if is_cs else ("NonCardiac_Surgery" if is_ncs else "Medical_NonSurgical")


first_cryst_map={}
for sid,bags in cryst_bags.items():
    bags.sort(key=lambda x:x[0])
    first_cryst_map[sid]=bags[0][0]
needed_lab_sids=lm24_sids
LAB_MAP = {
    "50882": "bicarb", "50803": "bicarb",
    "50983": "na", "50902": "cl", "50971": "k",
    "50868": "ag", "52500": "ag",
    "51006": "bun", "52647": "bun", "50912": "cr",
    "50931": "glu", "50809": "glu",
    "50813": "lac", "52442": "lac", "53154": "lac",
    "51301": "wbc", "51755": "wbc", "51756": "wbc",
    "51222": "hgb", "50811": "hgb",
    "51265": "plt", "53189": "plt",
}
LAB_PAT = ",(" + "|".join(sorted(LAB_MAP.keys())) + "),"
labs_store = collections.defaultdict(lambda: collections.defaultdict(list))

labf=gzip.open(PRIV/'mimic_labs_r3.csv.gz.partial','wt',newline='',compresslevel=1)
labw=csv.writer(labf);labw.writerow(['stay_id','analyte','h','value','specimen_id'])
for row in csv.reader(stream_rg(M / "hosp/labevents.csv.gz", LAB_PAT)):
    if len(row) < 10: continue
    sid = hadm_to_sid.get(row[2])
    if sid is None or sid not in needed_lab_sids: continue
    k = LAB_MAP.get(row[4])
    if k is None: continue
    v = safe_float(row[9])
    if not core_in_bounds(k, v): continue
    try: t = datetime.fromisoformat(row[6][:19])
    except Exception: continue
    dt_h = (t - stays[sid]["intime"]).total_seconds() / 3600.0
    if -24.0 <= dt_h < 24.0:
        labs_store[sid][k].append((dt_h, v))
        labw.writerow([sid,k,dt_h,v,row[3]])
labf.close();(PRIV/'mimic_labs_r3.csv.gz.partial').rename(PRIV/'mimic_labs_r3.csv.gz')

def build_stay_exposures(sid, cutoff_h):
    """Evaluate organ support, sedatives, blood/colloid & RASS strictly in [-24h, cutoff_h]."""
    vt = int(any(s <= cutoff_h and e > 0.0 for s, e in vent_intervals.get(sid, [])))
    vs = int(any(s <= cutoff_h and e > 0.0 for s, e in vaso_intervals.get(sid, [])))
    seds = sed_times.get(sid, [])
    pr = int(any(-2.0 <= h <= cutoff_h and d == "prop" for h, d in seds))
    dx = int(any(-2.0 <= h <= cutoff_h and d == "dex"  for h, d in seds))
    bz = int(any(-2.0 <= h <= cutoff_h and d == "bzo"  for h, d in seds))
    op = int(any(-2.0 <= h <= cutoff_h and d == "opi"  for h, d in seds))
    r_pre = [v for h, v in rass_map.get(sid, []) if -2.0 <= h <= cutoff_h]
    r_min = min(r_pre) if r_pre else 0.0
    r_mean = round(sum(r_pre) / len(r_pre), 2) if r_pre else 0.0
    b_ev = blood_times.get(sid, [])
    prbc_ml = sum(ml for h, k, ml in b_ev if -24.0 <= h <= cutoff_h and k == "prbc")
    alb_ml  = sum(ml for h, k, ml in b_ev if -24.0 <= h <= cutoff_h and k == "alb")
    ffp_ml  = sum(ml for h, k, ml in b_ev if -24.0 <= h <= cutoff_h and k == "ffp_plt")
    col_ml  = sum(ml for h, k, ml in b_ev if -24.0 <= h <= cutoff_h and k == "colloid")
    orc_ml  = sum(ml for h, k, ml in b_ev if -24.0 <= h <= cutoff_h and k == "or_cryst")
    ebl_ml  = sum(ml for h, ml in ebl_times.get(sid, []) if -24.0 <= h <= cutoff_h)
    return {
        "vent": vt, "vaso": vs, "propofol": pr, "dex": dx, "benzo": bz, "opioid": op,
        "rass_min": r_min, "rass_mean": r_mean,
        "prbc_ml": round(prbc_ml, 1), "alb_ml": round(alb_ml, 1),
        "ffp_plt_ml": round(ffp_ml, 1), "colloid_ml": round(col_ml, 1),
        "or_cryst_ml": round(orc_ml, 1), "or_ebl_ml": round(ebl_ml, 1),
    }

# Assemble MIMIC LM24 table
lm24_out = []
for sid in sorted(lm24_sids):
    st = dict(stays[sid])
    st["intime"]  = st["intime"].isoformat(sep=" ")
    st["outtime"] = st["outtime"].isoformat(sep=" ")
    ft = first_cryst_map.get(sid)
    bags24 = [(sh, eh, ib, ml) for sh, eh, ib, ml in cryst_bags.get(sid, []) if 0.0 <= sh < 24.0]
    # Pro-rate bags overlapping [0, 24h)
    bal_24 = 0.0; ns_24 = 0.0
    for sh, eh, ib, ml in bags24:
        dur = max(eh - sh, 1e-4)
        frac_in_24 = min(max(min(eh, 24.0) - sh, 0.0) / dur, 1.0) if eh > sh + 0.083 else 1.0
        if ib == 1: bal_24 += ml * frac_in_24
        else:       ns_24  += ml * frac_in_24
    tot_24 = bal_24 + ns_24
    st["bal_ml_24h"]    = round(bal_24, 1)
    st["ns_ml_24h"]     = round(ns_24, 1)
    st["cryst_tot_24h"] = round(tot_24, 1)
    st["bal_frac_24h"]  = round(bal_24 / tot_24, 4) if tot_24 > 0 else None
    st["first_cryst_h"] = round(ft, 3) if ft is not None and ft < 24.0 else None
    st["first_cryst_type"] = ("BAL" if bags24[0][2] == 1 else "NS") if bags24 else ""
    st["bicarb_tx_24h"] = int(any(0.0 <= h < 24.0 for h in bicarb_times.get(sid, [])))
    st["hypertonic_24h"]= int(any(-24.0 <= h < 24.0 for h in hyp_mann_times.get(sid, [])))
    st["hypertonic_preT0"] = int(any(-24.0 <= h <= ft for h in hyp_mann_times.get(sid, []))) if ft is not None else 0

    ex24 = build_stay_exposures(sid, 23.999)
    for k, v in ex24.items():
        if k not in ('rass_min','rass_mean'):
            st[f"{k}_24h"] = v
    if ft is not None and ft < 24.0:
        ex_t0 = build_stay_exposures(sid, ft)
        for k, v in ex_t0.items():
            st[f"{k}_preT0"] = v
    else:
        for k in ex24:
            st[f"{k}_preT0"] = None

    # Antipsychotic rescue (24h..168h, strictly excluding any [-48h, 24h) antipsychotic)
    aps = ap_times.get(sid, [])
    ap_pre = any(-48.0 <= h < 24.0 for h in aps)
    ap_post = int(any(24.0 <= h <= 168.0 for h in aps))
    st["incident_antipsyc_rescue"] = None if ap_pre else ap_post
    st["delirium_cam_or_icd"]      = int(st["recorded_delirium_all"] == 1 or st["icd_delirium"] == 1)

    # 3 Co-Timed Lab Layers: base [-24, +6h) FIRST, prefl [-24, ft] LAST, lm24 STRICTLY [0, 24h) LAST!
    ld = labs_store[sid]
    p_base = extract_cotimed_panel(ld, -24.0, 6.0, pick="first")
    p_lm24 = extract_cotimed_panel(ld, 0.0, 24.0, pick="last")
    p_prefl= extract_cotimed_panel(ld, -24.0, ft + 1e-6, pick="last") if (ft is not None and ft < 24.0) else {k: None for k in p_base}

    for pfx, pdict in [("base", p_base), ("prefl", p_prefl), ("lm24", p_lm24)]:
        for k, v in pdict.items():
            st[f"{pfx}_{k}"] = v
    lm24_out.append(st)


with open(PRIV/'mimic_lm24_r3.csv.partial','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=lm24_out[0].keys());w.writeheader();w.writerows(lm24_out)
(PRIV/'mimic_lm24_r3.csv.partial').rename(PRIV/'mimic_lm24_r3.csv')
print('mimic complete',len(lm24_out),flush=True)
