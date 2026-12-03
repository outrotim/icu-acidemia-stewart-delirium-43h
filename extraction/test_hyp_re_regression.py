#!/usr/bin/env python3
"""Regression tests for v6.0 eICU hypertonic saline regex + route guard + physiological bounds."""
import ast
import re
from pathlib import Path

SRC = Path(__file__).resolve().parent / "extract_eicu.py"
txt = SRC.read_text(encoding="utf-8")

# Execute only the regex & bounds definitions from extract_eicu.py
ns = {"re": re}
m_bounds = re.search(r"CORE_LAB_BOUNDS\s*=\s*\{.*?\}\ndef core_in_bounds\(k, v\):.*?(?=\ndef )", txt, re.S)
assert m_bounds, "CORE_LAB_BOUNDS / core_in_bounds not found"
exec(m_bounds.group(0), ns)

m_hyp = re.search(r"HYP_RE\s*=\s*re\.compile\(.*?\)\nNON_IV_ROUTE_RE\s*=\s*re\.compile\(.*?\)", txt, re.S)
assert m_hyp, "HYP_RE / NON_IV_ROUTE_RE not found"
exec(m_hyp.group(0), ns)

HYP_RE = ns["HYP_RE"]
NON_IV_ROUTE_RE = ns["NON_IV_ROUTE_RE"]
core_in_bounds = ns["core_in_bounds"]

def is_hypertonic(text: str, route: str = "") -> bool:
    return bool(HYP_RE.search(text)) and not bool(NON_IV_ROUTE_RE.search(route))

# 1. False positives that MUST return False (covering all 293 previously misclassified albuterol stays)
FALSE_CASES = [
    ("ALBUTEROL SULFATE (2.5 MG/3ML) 0.083% IN NEBU", "NEBULIZATION"),
    ("ALBUTEROL SULFATE (2.5 MG/3ML) 0.083% IN NEBU", "IN"),
    ("ALBUTEROL 0.083%", "INHL"),
    ("ALBUTEROL 0.083%", "INH"),
    ("ALBUTEROL 0.083%", "INHALATION"),
    ("ALBUTEROL 0.083%", ""),  # Must fail even without route!
    ("SODIUM CHLORIDE 0.9% IV", "IV"),
    ("0.9% NORMAL SALINE", "IV"),
    ("0.45% NaCl", "IV"),
    ("SODIUM CHLORIDE 3% NEBULIZED", "NEBULIZATION"),
    ("3% hypertonic saline", "INHALATION"),
    ("DEXTROSE 5% IN WATER", "IV"),
    ("LIDOCAINE 2% IV", "IV"),
]
for s, rt in FALSE_CASES:
    assert not is_hypertonic(s, rt), f"False positive on ({s!r}, {rt!r})"

# 2. True positives that MUST return True (covering all 4 non-neuro + 6 neuro true 3% NaCl stays + 23.4% + mannitol)
TRUE_CASES = [
    ("Volume (mL)-sodium chloride (hypertonic) 3 % solution", ""),
    ("3% saline (ml/hr)", ""),
    ("Hypertonic saline 3% ", ""),
    ("3% NS (ml/hr)", ""),
    ("3% NA+ CL (ml/hr)", ""),
    ("NA CHL 3% (ml/hr)", ""),
    ("23.4% NaCl bolus", "IV"),
    ("Sodium Chloride 23.4%", "IV"),
    ("Mannitol 20% IV", "IV"),
    ("MANNITOL 25 GM IV", "IVPB"),
]
for s, rt in TRUE_CASES:
    assert is_hypertonic(s, rt), f"False negative on ({s!r}, {rt!r})"

# 3. Core lab physiological bounds regression (52 eICU total CO2 > 55 & MIMIC glucose 0.12)
assert not core_in_bounds("bicarb", 55.4)
assert not core_in_bounds("bicarb", 95.5)
assert not core_in_bounds("bicarb", 1.3)
assert core_in_bounds("bicarb", 24.0)
assert not core_in_bounds("glu", 0.12)
assert not core_in_bounds("glu", 2085.0)
assert core_in_bounds("glu", 120.0)
assert not core_in_bounds("lac", 101.0)
assert core_in_bounds("lac", 2.4)

# 4. E28-DEFECT-1 & E28-DEFECT-2 chronic comorbidity & time-zero guards (MIMIC & eICU)
SRC_M = Path(__file__).resolve().parent / "extract_mimic.py"
txt_m = SRC_M.read_text(encoding="utf-8")
liv_line = [ln for ln in txt_m.splitlines() if 'st["comorb_liver"] = 1' in ln][0]
alc_line = [ln for ln in txt_m.splitlines() if 'st["comorb_alcohol"] = 1' in ln][0]
assert 'not c.startswith(("K704", "5722"))' in liv_line, "MIMIC acute hepatic failure/encephalopathy guard missing"
assert '"K72"' not in liv_line, "MIMIC K72 acute hepatic failure still mapped into comorb_liver"
assert 'not c.startswith(("F10131", "F10231", "F10931"))' in alc_line, "MIMIC alcohol withdrawal delirium guard missing"
assert '"291"' not in alc_line, "MIMIC 291* alcohol delirium still mapped into comorb_alcohol"
ph_block = txt.split('pastHistory.csv.gz')[1].split('diagnosis.csv.gz')[0]
assert 'pasthistoryoffset' in ph_block and 'pasthistoryenteredoffset' in ph_block and '> 1440' in ph_block, "eICU pastHistory <= 1440 time-zero guard missing"
diag_block = txt.split('diagnosis.csv.gz')[1]
assert 'comorb_alcohol"] = 1' in diag_block, "eICU diagnosis.csv.gz comorb_alcohol mapping missing"
assert 'comorb_liver"] = 1' in diag_block, "eICU diagnosis.csv.gz comorb_liver mapping missing"
assert '"delirium"' in diag_block and '"encephalopath"' in diag_block, "eICU acute delirium/encephalopathy exclusion guard missing"
assert '"intoxicat"' in diag_block, "eICU acute alcohol intoxication exclusion guard missing"

print("ALL REGRESSION TESTS PASSED (13 false-positive guards, 10 true-positive guards, 9 lab bound checks, 9 E28 time-zero/comorbidity guards = 41 checks).")
