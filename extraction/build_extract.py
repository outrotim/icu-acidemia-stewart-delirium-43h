"""Reuse the frozen v2.1 covariate code and substitute the audited R3 outcome modules."""
from pathlib import Path
import hashlib
r=Path(__file__).resolve().parent
source=r.parents[1]/'review_packet_r2/scripts/v21_01_extract_forensic_cohorts.py'
s=source.read_text()
def section(a,b):
    return s[s.index(a):s.index(b)]
pre="""import csv,gzip,json,math,re,subprocess,collections,os
from pathlib import Path
from datetime import datetime,timedelta
from strict_events import run,ROOT,PRIV,AUDIT
os.umask(0o077)
D21=PRIV
"""
pre+=section('M   = Path(', 'def stream_rg')
# v6.0 Unified Storage Routing Policy: redirect retired volume prefix to <PHYSIONET_DATA_ROOT>
pre=pre.replace('/Volumes/' + '2T H2/mimic_downloads/', '<PHYSIONET_DATA_ROOT> H2/mimic_downloads/')
pre+="""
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
"""
pre+="""def stream_rg(gz_path,pattern,ignore_case=False):
    first=subprocess.Popen(['igzip','-dc',str(gz_path)],stdout=subprocess.PIPE)
    second=subprocess.Popen(['rg']+(['-i'] if ignore_case else [])+[pattern],stdin=first.stdout,stdout=subprocess.PIPE,text=True,errors='replace')
    first.stdout.close()
    yield from second.stdout
    if second.wait() not in (0,1) or first.wait()!=0: raise RuntimeError(f'failed to scan {gz_path}')
"""
pre+=section('def safe_float','def nearest_rass')+section('def extract_cotimed_panel','# PART 1: MIMIC-IV')
pre+='\n'
counter=section('print("=== [MIMIC-IV v2.1] 1. Loading', '# [MIMIC-IV] 2. CAM-ICU')
mim=pre+counter+"""
lm24_sids,rass_map=run('mimic',stays)
"""
mim+=section('print("=== [MIMIC-IV v2.1] 3.', '# Identify True T0 =')
mim+="""
first_cryst_map={}
for sid,bags in cryst_bags.items():
    bags.sort(key=lambda x:x[0])
    first_cryst_map[sid]=bags[0][0]
needed_lab_sids=lm24_sids
"""
mim+=section('LAB_MAP = {','with open(D21 / "mimic_lm24_v21.csv"')
mim=mim.replace('for row in csv.reader(stream_rg(M / "hosp/labevents.csv.gz", LAB_PAT)):', '''labf=gzip.open(PRIV/'mimic_labs_r3.csv.gz.partial','wt',newline='',compresslevel=1)
labw=csv.writer(labf);labw.writerow(['stay_id','analyte','h','value','specimen_id'])
for row in csv.reader(stream_rg(M / "hosp/labevents.csv.gz", LAB_PAT)):''')
# v6.0 MODERATE-DATA fix: enforce declared physiological bounds BEFORE day-1 anchor selection
assert 'if v is None or v <= 0 or v > 5000: continue' in mim, 'Expected MIMIC core lab filter missing'
mim=mim.replace('if v is None or v <= 0 or v > 5000: continue', 'if not core_in_bounds(k, v): continue')
# v6.1 E28-DEFECT-1 fix: strip acute hepatic failure/encephalopathy (K72/5722/K704) & alcohol-withdrawal delirium (291*/F10*31)
old_m_liv = 'elif c.startswith(("K70", "K72", "K73", "K74", "K76", "571", "572")): st["comorb_liver"] = 1'
new_m_liv = 'elif c.startswith(("K70", "K73", "K74", "K76", "571", "572")) and not c.startswith(("K704", "5722")): st["comorb_liver"] = 1'
assert old_m_liv in mim, 'Expected MIMIC comorb_liver line missing'
mim=mim.replace(old_m_liv, new_m_liv)
old_m_alc = 'elif c.startswith(("F10", "303", "3050", "291")): st["comorb_alcohol"] = 1'
new_m_alc = 'elif c.startswith(("F10", "303", "3050")) and not c.startswith(("F10131", "F10231", "F10931")): st["comorb_alcohol"] = 1'
assert old_m_alc in mim, 'Expected MIMIC comorb_alcohol line missing'
mim=mim.replace(old_m_alc, new_m_alc)
mim=mim.replace('labs_store[sid][k].append((dt_h, v))','''labs_store[sid][k].append((dt_h, v))
        labw.writerow([sid,k,dt_h,v,row[3]])
labf.close();(PRIV/'mimic_labs_r3.csv.gz.partial').rename(PRIV/'mimic_labs_r3.csv.gz')''')
# Preserve strict landmark-only RASS summaries, avoiding old 2h pre-ICU extension.
mim=mim.replace('st[f"{k}_24h"] = v','''if k not in ('rass_min','rass_mean'):
            st[f"{k}_24h"] = v''')
mim+="""
with open(PRIV/'mimic_lm24_r3.csv.partial','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=lm24_out[0].keys());w.writeheader();w.writerows(lm24_out)
(PRIV/'mimic_lm24_r3.csv.partial').rename(PRIV/'mimic_lm24_r3.csv')
print('mimic complete',len(lm24_out),flush=True)
"""
ei=pre+section('e_raw = []','print("=== [eICU-CRD v2.1] 2.')+"""
eligible,rmap=run('eicu',e_stays)
e_lm={sid:e_stays[sid] for sid in eligible}
"""+section('if (REF / "eicu_vaso_raw.csv").exists():','with open(D21 / "eicu_lm24_v21.csv"')
# v6.0 CRITICAL-1 fix: require hypertonic saline / mannitol drug identity + numeric boundary + IV-compatible route
old_hyp = 'HYP_RE = re.compile(r"3\\s*%|23\\.4\\s*%|hypertonic|mannitol", re.I)'
new_hyp = (
    'HYP_RE = re.compile(\n'
    '    r"(?:(?<![\\d.])(?:2|3|5|7\\.5|23\\.4)\\s*%\\s*(?:nacl|na\\s*\\+?\\s*cl|na\\s*chl|ns\\b|sodium\\s*chloride|saline)"\n'
    '    r"|(?:nacl|na\\s*\\+?\\s*cl|na\\s*chl|ns\\b|sodium\\s*chloride|saline)\\s*(?:\\([^)]*\\)\\s*)?(?<![\\d.])(?:2|3|5|7\\.5|23\\.4)\\s*%"\n'
    '    r"|hypertonic\\s*saline|hypertonic.*(?<![\\d.])(?:2|3|5|7\\.5|23\\.4)\\s*%"\n'
    '    r"|\\bmannitol\\b)",\n'
    '    re.I,\n'
    ')\n'
    'NON_IV_ROUTE_RE = re.compile(r"neb|inh|inhal|oral|\\bpo\\b|topical|ophth|otic|nasal|rectal|subq|\\bim\\b|intrathecal", re.I)'
)
assert old_hyp in ei, 'Expected old HYP_RE missing in eICU template'
ei=ei.replace(old_hyp, new_hyp)
# Enforce IV-compatible route in medication.csv.gz (excludes inhaled/nebulized solutions)
old_med_hyp = '            if HYP_RE.search(nm): e_fl[sid]["hypertonic_24h"] = 1'
new_med_hyp = '            if HYP_RE.search(nm) and not NON_IV_ROUTE_RE.search(r.get("routeadmin") or ""): e_fl[sid]["hypertonic_24h"] = 1'
assert ei.count(old_med_hyp) == 2, f'Expected 2 occurrences of HYP_RE check (medication + infusionDrug), got {ei.count(old_med_hyp)}'
ei=ei.replace(old_med_hyp, new_med_hyp, 1)  # First occurrence is medication.csv.gz; second is infusionDrug.csv.gz (all IV infusions)
# v6.0 MODERATE-DATA fix: enforce declared physiological bounds BEFORE day-1 anchor selection (fixes 52 total CO2 > 55)
old_e_filt = 'if off is None or val is None or val <= 0 or val > 5000: continue'
assert old_e_filt in ei, 'Expected eICU core lab filter missing'
ei=ei.replace(old_e_filt, 'if off is None or not core_in_bounds(k, val): continue')
# v6.2 E28 time-zero fix: enforce pastHistory offset <= 1440 AND enteredoffset <= 1440 (no post-24h history leakage)
old_e_ph = (
    'with gzip.open(E / "pastHistory.csv.gz", "rt", errors="replace") as f:\n'
    '    for r in csv.DictReader(f):\n'
    '        sid = r["patientunitstayid"]\n'
    '        if sid not in e_lm: continue'
)
new_e_ph = (
    'with gzip.open(E / "pastHistory.csv.gz", "rt", errors="replace") as f:\n'
    '    for r in csv.DictReader(f):\n'
    '        sid = r["patientunitstayid"]\n'
    '        if sid not in e_lm: continue\n'
    '        off_ph = safe_float(r.get("pasthistoryoffset"))\n'
    '        off_ent = safe_float(r.get("pasthistoryenteredoffset"))\n'
    '        if (off_ph is not None and off_ph > 1440) or (off_ent is not None and off_ent > 1440): continue'
)
assert old_e_ph in ei, 'Expected eICU pastHistory anchor missing'
ei=ei.replace(old_e_ph, new_e_ph)
# v6.2 E28-DEFECT-2 / E27 fix: recover strictly pre-24h liver & alcohol-use/withdrawal diagnoses (excluding delirium, encephalopathy & acute intoxication)
old_e_diag = '            if "reflux" in txt or "gerd" in txt or "530.81" in txt or "k21" in txt: st["nc_gerd"] = 1'
new_e_diag = (
    '            if "reflux" in txt or "gerd" in txt or "530.81" in txt or "k21" in txt: st["nc_gerd"] = 1\n'
    '            if ("cirrhosis" in txt or "chronic liver" in txt or "chronic hepatic" in txt or "portal hypertension" in txt or "571." in txt or "k70" in txt or "k74" in txt) and not any(k in txt for k in ("encephalopath", "hepatic coma", "572.2", "k72")): st["comorb_liver"] = 1\n'
    '            if ("alcohol" in txt or "etoh" in txt or "303." in txt or "305.0" in txt or "f10" in txt) and not any(k in txt for k in ("delirium", "291.0", "f10.131", "f10.231", "f10.931", "intoxicat", "acute alcohol", "toxicity")): st["comorb_alcohol"] = 1'
)
assert old_e_diag in ei, 'Expected eICU diagnosis block anchor missing'
ei=ei.replace(old_e_diag, new_e_diag)
ei=ei.replace('with gzip.open(E / "lab.csv.gz", "rt", errors="replace") as f:',"""labf=gzip.open(PRIV/'eicu_labs_r3.csv.gz.partial','wt',newline='',compresslevel=1)
labw=csv.writer(labf);labw.writerow(['stay_id','analyte','h','value','specimen_id'])
with gzip.open(E / "lab.csv.gz", "rt", errors="replace") as f:""")
ei=ei.replace('e_labs[sid][k].append((dt_h, val))','''e_labs[sid][k].append((dt_h, val))
            labw.writerow([sid,k,dt_h,val,''])
labf.close();(PRIV/'eicu_labs_r3.csv.gz.partial').rename(PRIV/'eicu_labs_r3.csv.gz')''')
ei+="""
with open(PRIV/'eicu_lm24_r3.csv.partial','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=e_out[0].keys());w.writeheader();w.writerows(e_out)
(PRIV/'eicu_lm24_r3.csv.partial').rename(PRIV/'eicu_lm24_r3.csv')
print('eicu complete',len(e_out),flush=True)
"""
for name,script in [('mimic',mim),('eicu',ei)]:
    script=script.replace("datetime.strptime(row[4][:19], \"%Y-%m-%d %H:%M:%S\")","datetime.fromisoformat(row[4][:19])").replace("datetime.strptime(row[6][:19], \"%Y-%m-%d %H:%M:%S\")","datetime.fromisoformat(row[6][:19])")
    (r/f'extract_{name}.py').write_text('# Produced from frozen '+source.name+' SHA256 '+hashlib.sha256(source.read_bytes()).hexdigest()+'\n'+script)
