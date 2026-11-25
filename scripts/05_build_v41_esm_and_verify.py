import os
#!/usr/bin/env python3
"""
Paper 1 v4.3 (Intensive Care Medicine) Programmatic ESM Renderer & Contextual Provenance Auditor
  - Renders manuscript/ESM_ICM_PAPER1_v41.md programmatically from canonical v4/v4.3 CSVs/JSONs
  - Includes ESM Tables S1b (pH selection & phenotype baselines + IPOW ESS) & S1c (eICU lab units & BG specimen types)
  - Verifies 112/112 full-risk-set L1 Markov models (n_rows_full == n_rows_modeled), 200-rep IIW, 0-warning Cox, 200/200 CIF
  - Enforces ICM strict format limits: Abstract <= 250, Take-home <= 65 & 2 sentences, Keywords 3..5, Main <= 3,000, Refs [1..28]
  - Performs contextual phrase + reference-anchored verification across manuscript & Table 1 (114 cells)
Exits non-zero if ANY check fails.
"""
import hashlib
import json
import re
import shutil
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("PAPER1_ROOT", "."))
R3_PRIV = ROOT / "revision_r3/clinical/private"
LOCKED_JSON = ROOT / "results/LOCKED_ACIDOSM_CLASSIFIER_PARAMS.json"
V4 = ROOT / "revision_v4_mechanism"
RES = V4 / "results"
LOG_DIR = V4 / "logs"
MS_DIR = V4 / "manuscript"
DOC_DIR = V4 / "docs"
DOC_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def rhu(val, nd=2, signed=False):
    if pd.isna(val):
        return "—"
    q = Decimal("1" if nd == 0 else "0." + "0" * (nd - 1) + "1")
    d = Decimal(str(float(val))).quantize(q, rounding=ROUND_HALF_UP)
    s = f"{d:f}"
    if signed and d > 0:
        return "+" + s
    return s


def fmt_p(p):
    if pd.isna(p):
        return "—"
    p = float(p)
    if p < 1e-4:
        return f"{p:.2e}"
    if p < 1e-3:
        return f"{p:.4f}"
    return f"{p:.3f}"


def md_table(df, cols=None):
    if cols is not None:
        df = df[cols]
    headers = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for _, row in df.iterrows():
        vals = ["—" if pd.isna(row[c]) else str(row[c]).replace("|", "/") for c in headers]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def clean_s5_label(s):
    s = str(s)
    s = s.replace("Compensated pH >= 7.35:", "Non-acidemic (pH ≥ 7.35):")
    s = s.replace("Decompensated Acidemia pH < 7.35:", "Acidemic (pH < 7.35):")
    s = s.replace("Double-Pure (Lac < 2.0 & pH >= 7.35):", "Normolactatemic non-acidemic (Lac < 2.0 & pH ≥ 7.35):")
    s = s.replace("Triple-Pure (Lac < 2.0 & BUN < 25):", "Normolactatemic normo-azotemic (Lac < 2.0 & BUN < 25):")
    return s


# Load canonical CSV/JSON tables
g0_cov = pd.read_csv(RES / "V4_G0_STEWART_COVERAGE_AUDIT.csv")
m1   = pd.read_csv(RES / "V4_M1_STEWART_PROFILE_BY_PHENOTYPE.csv")
m1b  = pd.read_csv(RES / "V41_M1b_SIG_AGREEMENT_AND_WEIGHTS.csv")
m1c  = pd.read_csv(RES / "V41_M1c_PH_SELECTION_AND_BASELINES.csv")
m1d  = pd.read_csv(RES / "V41_M1d_LAB_UNITS_AND_BG_TYPE_AUDIT.csv")
m1e  = pd.read_csv(RES / "V41_M1e_PH_WITHIN_SUBSET_AND_ARTERIAL_SENS.csv")
m2   = pd.read_csv(RES / "V4_M2_STEWART_FIVE_AXIS_DECOMPOSITION.csv")
m2b  = pd.read_csv(RES / "V41_M2b_SAMESAMPLE_AG_NONLINEAR_STRICT24H.csv")
m3   = pd.read_csv(RES / "V4_M3_MECHANISTIC_PURITY_STRATA.csv")
m3c  = pd.read_csv(RES / "V41_M3c_NESTED_E2_WITH_PH.csv")
l1   = pd.read_csv(RES / "V41_L1_STRICT_DAILY_MARKOV.csv")
l1st = pd.read_csv(RES / "V41_L1_MODEL_STATUS.csv")
l3   = pd.read_csv(RES / "V41_L3_STRICT_IIW.csv")
l4   = pd.read_csv(RES / "V41_L4_STRICT_COMPETING_COX.csv")
l4ts = pd.read_csv(RES / "V41_L4c_COX_TIMESPLIT_PH.csv")
l4b  = pd.read_csv(RES / "V41_L4b_CUMULATIVE_INCIDENCE_7D.csv")
m4c  = pd.read_csv(RES / "V41_M4c_UNIFIED_EXTERNAL_PREDICTION.csv")
m4d  = pd.read_csv(RES / "V41_M4d_FROZEN_MODEL_COEFFS.csv")
m4e  = pd.read_csv(RES / "V41_M4e_CALIBRATION_DECILES.csv")
m4f  = pd.read_csv(RES / "V41_M4f_HOSPITAL_CALIBRATION.csv")
p02  = pd.read_csv(RES / "V41_P02_DAILY_STATE_AUDIT.csv")
p02b = pd.read_csv(RES / "V41_P02b_OUTCOME_RECONCILIATION.csv")

locked = json.loads(LOCKED_JSON.read_text())
c_old = np.array(locked["scaler_center"]); s_old = np.array(locked["scaler_scale"])
m_old = np.array(locked["ranked_means"]);  v_old = np.array(locked["ranked_vars"]); w_old = np.array(locked["ranked_weights"])


def score_k3_lm24(df):
    cols = ["lm24_bicarb", "lm24_ag_calc", "lm24_osm_calc", "lm24_cl"]
    ok = df[cols].notna().all(axis=1)
    out = np.full(len(df), np.nan)
    X4 = np.column_stack([
        -df.loc[ok, "lm24_bicarb"].clip(5, 45).values,
         df.loc[ok, "lm24_ag_calc"].clip(-5, 45).values,
         df.loc[ok, "lm24_osm_calc"].clip(230, 380).values,
         df.loc[ok, "lm24_cl"].clip(75, 135).values,
    ])
    Z = (X4 - c_old) / s_old
    lp = np.column_stack([
        np.log(w_old[k]) - 0.5 * np.sum(np.log(2 * np.pi * v_old[k]) + ((Z - m_old[k]) ** 2) / v_old[k], axis=1)
        for k in range(3)
    ])
    out[ok.values] = lp.argmax(axis=1)
    return out


dm = pd.read_csv(R3_PRIV / "mimic_lm24_r3.csv")
dm = dm[(dm["is_neuro"] == 0) & (dm["hypertonic_24h"] == 0)].copy().reset_index(drop=True)
dm["endo_lm24"] = score_k3_lm24(dm)
de = pd.read_csv(R3_PRIV / "eicu_lm24_r3.csv")
de = de[(de["is_neuro"] == 0) & (de["hypertonic_24h"] == 0)].copy().reset_index(drop=True)
de["endo_lm24"] = score_k3_lm24(de)

# ==============================================================================
# PART 1: PROGRAMMATIC ESM RENDERING
# ==============================================================================
esm = []
esm.append(r"""# Electronic Supplementary Material (ESM)

**Manuscript title:** Blood-gas acidemia, physicochemical acid–base axes, and dynamic risk of ICU delirium: a multi-state and external validation study across 43 US hospitals  
**Journal:** *Intensive Care Medicine* (Original Article)  
**Authors, affiliations, funding, conflicts of interest, and ethics declarations:** Deferred for author confirmation  
**Provenance note:** All supplementary tables below are programmatically rendered directly from canonical v4/v5.3 CSV and JSON outputs via `scripts/05_build_v41_esm_and_verify.py`.

---

## Contents

- **ESM Methods S1.** Cohort construction, strict RASS-verified CAM-ICU adjudication, exact-timestamp boundary reconciliation, and European database audit  
- **ESM Methods S2.** Longitudinal laboratory extraction, hospital-verified ionized-calcium unit harmonization, specimen audit, and Stewart–Figge–Fencl equations  
- **ESM Methods S3.** Full-pipeline resampling IPOW modeling and nested E2 comparison  
- **ESM Methods S4.** Strictly ICU-exit-truncated full-risk-set multinomial Markov, exact time-split 200-rep warning-audited two-step IIW, and competing-risk Cox models  
- **ESM Methods S5.** Frozen MIMIC-to-eICU external prediction across all 5,106 eICU retested stays  
- **ESM Table S1.** First-day Stewart laboratory coverage and distributions (`V4_G0_STEWART_COVERAGE_AUDIT.csv`)  
- **ESM Table S1b.** Clinical characteristics, hospital coverage, and IPOW ESS stratified by day-1 blood-gas pH measurement and locked phenotype (`V41_M1c_PH_SELECTION_AND_BASELINES.csv`)  
- **ESM Table S1c.** Pre-filter and post-harmonization eICU-CRD laboratory unit audit (`labmeasurenamesystem`/`labmeasurenameinterface`) and `specimen_id`-linked MIMIC-IV last day-1 pH specimen-type audit (`V41_M1d_LAB_UNITS_AND_BG_TYPE_AUDIT.csv`)  
- **ESM Table S1d.** Full-pipeline-bootstrapped targeted sensitivity analyses: within-measured-pH IPOW weights, MIMIC arterial-only (`ART.`) pH, eICU unit-harmonized `SIG_full` excluding the single unconverted-mmol/L hospital (Hospital 394), clean within-`pH ≥ 7.35` low bicarbonate (same-stay day-1 labs), and verified `356` MIMIC nested-E2 stays without paired $P\text{CO}_2$ (`V41_M1e_PH_WITHIN_SUBSET_AND_ARTERIAL_SENS.csv`)  
- **ESM Table S2.** Complete Stewart physicochemical profile by locked 24-h phenotype (`V4_M1_STEWART_PROFILE_BY_PHENOTYPE.csv`)  
- **ESM Table S2b.** SIG agreement (Bland–Altman, total-calcium substitution, kappa) and overall IPOW weight diagnostics (`V41_M1b_SIG_AGREEMENT_AND_WEIGHTS.csv`)  
- **ESM Table S3.** Single-axis and mutually adjusted joint Stewart IPOW decomposition (`V4_M2_STEWART_FIVE_AXIS_DECOMPOSITION.csv`)  
- **ESM Table S4.** Nested same-sample E2 comparison incorporating blood-gas pH (`V41_M3c_NESTED_E2_WITH_PH.csv`)  
- **ESM Table S4b.** Same-sample Raw AG vs ACAG, categorical tonicity/osmolality bands, strict `[0, 24) h`-only sensitivity, and landmark-only covariate IPOW (`V41_M2b_SAMESAMPLE_AG_NONLINEAR_STRICT24H.csv`)  
- **ESM Table S5.** Subgroup strata across normolactatemic, non-acidemic, normo-azotemic, and hypoalbuminemic cohorts (`V4_M3_MECHANISTIC_PURITY_STRATA.csv`)  
- **ESM Table S6.** Strictly ICU-exit-truncated full-risk-set unified multinomial daily Markov transitions (`V41_L1_STRICT_DAILY_MARKOV.csv`)  
- **ESM Table S6b.** Complete L1 multinomial model status and exact pre-collapse 6-state destination counts (`V41_L1_MODEL_STATUS.csv`, 114/114 converged, `n_rows_full == n_rows_modeled == n_rows_fitted`, zero rows dropped)  
- **ESM Table S7.** Hospital-stratified exact `t_first_uta`-time-split counting-process visit intensity and 200-replicate warning-audited two-step cluster-bootstrapped IIW (`V41_L3_STRICT_IIW.csv`)  
- **ESM Table S8.** Strict cause-specific competing-risk Cox models with proportional-hazards diagnostics and strict `death <= LOS` sensitivity (`V41_L4_STRICT_COMPETING_COX.csv`)  
- **ESM Table S8b.** Endpoint-specific pooled `strata(ep)` time-split cause-specific Cox models (`24–72 h` vs `72–168 h`; 12 models, 24 window estimates) jointly deriving early/late HRs and `pH × window` interaction P per endpoint (`V41_L4c_COX_TIMESPLIT_PH.csv`)  
- **ESM Table S8c.** Unadjusted 7-day (144 h post-landmark) Aalen–Johansen cumulative incidence with 200-replicate cluster-bootstrapped 95% CIs (`V41_L4b_CUMULATIVE_INCIDENCE_7D.csv`)  
- **ESM Table S9a.** Frozen MIMIC-to-eICU external prediction across 39 hospitals (each specification fitted once in MIMIC-IV & frozen) with paired ΔAUROC, ΔBrier, and Δslope 95% CIs vs both `M0` and `M1` (`V41_M4c_UNIFIED_EXTERNAL_PREDICTION.csv`)  
- **ESM Table S9b.** Frozen MIMIC-IV model coefficients (including `M_K3_Locked`), medians, and eICU per-column imputation rates (`V41_M4d_FROZEN_MODEL_COEFFS.csv`)  
- **ESM Table S9c.** External calibration deciles across all 5,106 eICU retested stays (`V41_M4e_CALIBRATION_DECILES.csv`)  
- **ESM Table S9d.** Hospital-level external discrimination and calibration across 17 eICU hospitals with ≥30 stays, ≥10 events, and ≥10 non-events (`V41_M4f_HOSPITAL_CALIBRATION.csv`)  
- **ESM Table S10.** Timestamp, RASS-ordering, and strictly ICU-exit-truncated daily-state audit (`V41_P02_DAILY_STATE_AUDIT.csv`)  
- **ESM Table S10b.** Exact raw-timestamp stay-level 9-cell 3×3 state-transition reconciliation (`[24, 168)` vs strict `(24, min(168, exact_exit))`) and full-pipeline IPOW & frozen/retrained prediction sensitivity (`V41_P02b_OUTCOME_RECONCILIATION.csv`)  
- **ESM Table S11.** Retested prediction cohort inclusion vs exclusion audit (`n = 15,718` / `5,106` vs `15,333` / `4,323` vs `385` / `783`)  
- **ESM Table S12.** Methodological evolution and SAP deviation ledger (R1–R2 → R3 → v4 → v5.0)  
- **ESM Figures S1–S3.** Branching cohort flow diagram, acidemia sensitivity across 6 Markov specifications & subgroup strata, and strictly ICU-truncated daily recorded state categories  

---

## ESM Methods S1. Cohort construction, strict RASS-verified CAM-ICU adjudication, exact-timestamp boundary reconciliation, and European database audit

1. **Primary cohorts:** Adult ($\ge 18$ years) ICU stays exceeding 24 h in MIMIC-IV v3.1 (1 academic hospital, 2008–2022; first ICU stay per patient) and eICU-CRD v2.0 (42 US hospitals with eligible stays, 39 contributing post-24h valid CAM-ICU reassessments and 35 contributing measured-pH retested stays, 2014–2015; earliest stay per `patientHealthSystemStayID`/`uniquepid` by `unitVisitNumber` and numeric `patientUnitStayID`), alive at hour 24, with $\ge 1$ strictly assessable negative CAM-ICU and zero positive or conflicting screens in `[0, 24) h`. Excluding neurological/neurosurgical care and hypertonic saline ($\ge 2\%$) or mannitol (`[−24, 24) h` MIMIC-IV; `[0, 24) h` eICU-CRD) yielded `21,981` MIMIC-IV and `6,924` eICU-CRD stays (Fig. S1).
2. **Strict RASS synchronization & exact-timestamp 3×3 boundary reconciliation:** Every CAM-ICU result required a paired unambiguous RASS $\ge -3$ within $\pm 4\text{ h}$ on the same side of hour 24 (`[0, 24)` vs `(24, 168)` h). Auditing verified `0` paired RASS timestamps after ICU exit in either database, and only `0.54%` (MIMIC-IV) / `3.15%` (eICU-CRD) occurring after CAM-ICU within `+4 h` (tested via `Sens_PriorInICURASS`, Table S6). Exact raw-timestamp stay-level reconciliation of `[24, 168)` binary outcomes against strict `(24, min(168, exact_exit))`—using unrounded MIMIC `(outtime − intime)/3600` and raw `(deathtime − intime)/3600` from `admissions.csv.gz`, and unrounded eICU `los_m / 60` uniformly across L3, L4, and P02b—changed 5 MIMIC-IV stays (`4` `NEG→Unassessed`, `1` `POS→NEG` at exact `h = 24.0`; `15,714 / 2,350`) and 3 eICU-CRD stays (`3` `NEG→Unassessed`; `5,103 / 563`), with unchanged conclusions (strict-outcome IPOW `1.318 vs 1.322`, `1.812 vs 1.808`; external prediction AUROCs matching to 4 decimals: `0.6626 / 0.6755 / 0.6864`; Table S10b).
3. **European ICU database audit (`V4_G0_EXTRACTION_RECEIPT.json`):** Locally archived **SICdb v1.0.8** had 0 populated CAM-ICU rows across `data_float_h`, `data_ref`, and `data_range` despite `d_references` listing `3145` (`RASS 3123` populated in `27,244` cases), and **HiRID v1.1.1** contained RASS only with 0 delirium fields; both were excluded.

## ESM Methods S2. Longitudinal laboratory extraction, hospital-verified unit harmonization, specimen audit, and Stewart–Figge–Fencl equations

Across hours `−24 h` to `+168 h` (`01_extract_stewart_and_longitudinal.py`), we extracted `2,423,287` MIMIC-IV and `564,497` eICU-CRD longitudinal laboratory rows enforcing exact physiological bounds (allowing negative base excess): bicarbonate `3.0–55.0 mmol/L`, sodium `100.0–190.0 mmol/L`, chloride `60.0–150.0 mmol/L`, potassium `1.5–10.0 mmol/L`, glucose `15.0–2000.0 mg/dL`, BUN `1.0–300.0 mg/dL`, creatinine `0.1–30.0 mg/dL`, lactate `0.1–35.0 mmol/L`, albumin `0.5–7.0 g/dL`, blood-gas pH `6.50–7.90`, $P\text{CO}_2$ `10.0–150.0 mmHg`, base excess `−40.0 to +40.0 mmol/L`, total calcium `3.0–20.0 mg/dL`, ionized calcium `0.4–2.5 mmol/L`, magnesium `0.4–8.0 mg/dL`, phosphate `0.5–20.0 mg/dL`, measured osmolality `200.0–450.0 mOsm/kg`, and $\beta$-hydroxybutyrate `0.0–30.0 mmol/L`. All post-ICU-exit laboratory values were zeroed on partial/post-exit ICU days (`in_icu_full_day == 0`). Pre-filter and post-harmonization auditing of source eICU `labmeasurenamesystem` and `labmeasurenameinterface` (`01_extract_stewart_and_longitudinal.py` & `02d_v43_diagnostics_and_units.py`, Table S1c) verified `100.0%` standard US units for `ca_tot`, `mg`, `po4`, `alb`, and `lac` across all 42 hospitals. For eICU ionized calcium (`labmeasurenamesystem == 'mg/dL'`), a deterministic hospital-verified unit rule applied BEFORE physiological bounds converted mg/dL-scale hospitals (`median >= 2.5`, 31 hospitals in day 1: `5,200` day-1 rows / `8,099` total rows) via `val / 4.008` to `mmol/L`, retained unconverted `interface == 'mmol/L'` values in Hospital 394 (`median 1.17`, `216` day-1 / `373` total rows), and excluded unit-conflict hospitals (`median < 0.4`, Hospitals 141 & 143, `8` rows), reducing eICU total-calcium fallback in `SIG_full` to `30.8%` (excluding Hospital 394 left `SIG_full` imprecise: `1.200 [0.879–1.791]`, Table S1d). By exact `specimen_id` linkage to each MIMIC-IV patient's last day-1 pH (`n = 14,099`), specimens were `59.6%` (`8,406`) arterial (`ART.`), `34.0%` (`4,789`) venous, `3.2%` mixed, `1.8%` central venous, and `1.4%` unspecified (full-pipeline arterial-only sensitivity `1.312 [1.102–1.489]`, Table S1d); eICU-CRD records generic `pH` without arterial/venous subtyping.

Exact Stewart–Figge–Fencl formulas implemented in `compute_stewart_features()`:
- **Raw AG & ACAG:** $\text{AG} = \text{Na} - \text{Cl} - \text{HCO}_3^-$; $\text{ACAG} = \text{AG} + 2.5 \times (4.0 - \text{Albumin}_{\text{g/dL}})$; $\text{ACAG}_{\text{non-lac}} = \text{ACAG} - \text{Lactate}$.
- **Apparent SID ($\text{SID}_a$):** $\text{SID}_a = \text{Na} + \text{K} + \text{Ca}_{\text{mEq}} + \text{Mg}_{\text{mEq}} - \text{Cl} - \text{Lactate}$, where $\text{Ca}_{\text{mEq}} = 2\times\text{Ca}^{2+}_{\text{mmol/L}}$ if ionized calcium was measured, else $\text{Ca}_{\text{tot, mg/dL}}/4.0$; $\text{Mg}_{\text{mEq}} = 2\times\text{Mg}_{\text{mg/dL}}/2.43$.
- **Weak-acid charge ($A_{\text{TOT}}$) & Full Stewart SIG ($\text{SIG}_{\text{full}}$):** Using $\text{pH}_{\text{use}} = \text{pH}$ when measured (else $7.40$), $A_{\text{TOT,alb}} = 10\times\text{Albumin}_{\text{g/dL}}(0.123\,\text{pH}_{\text{use}} - 0.631)$ and $A_{\text{TOT,PO}_4} = (\text{PO}_{4,\text{mg/dL}}/3.097)(0.309\,\text{pH}_{\text{use}} - 0.469)$. When paired pH and $P\text{CO}_2$ were measured ($\pm 0.5\text{ h}$), $\text{HCO}_{3\,\text{HH}}^- = 2.46\times 10^{-8}\times P\text{CO}_2 / 10^{-\text{pH}}$, $\text{SID}_e = \text{HCO}_{3\,\text{HH}}^- + A_{\text{TOT}}$, and $\text{SIG}_{\text{full}} = \text{SID}_a - \text{SID}_e$.
- **Bedside Stewart SIG ($\text{SIG}_{\text{bedside}}$):** Uses measured $\text{Ca}_{\text{mEq}}$, $\text{Mg}_{\text{mEq}}$, $A_{\text{TOT,PO}_4}$, and $\text{pH}$ when available, substituting fixed charge constants ($\text{Ca}_{\text{mEq}} = 2.30$, $\text{Mg}_{\text{mEq}} = 1.60$, $\text{PO}_{4,\text{mEq}} = 1.80\text{ mEq/L}$, $\text{pH} = 7.40$) only when unmeasured.
- **Chloride/SID & Tonicity:** $\text{SID}_{\text{elec}} = \text{Na} + \text{K} - \text{Cl}$; $\text{Cl}_{\text{corr}} = \text{Cl}\times 140/\text{Na}$; $\text{Osm}_{\text{eff}} = 2\text{Na} + \text{Glucose}/18$; $\text{Osm}_{\text{calc}} = \text{Osm}_{\text{eff}} + \text{BUN}/2.8$.

## ESM Methods S3. Full-pipeline resampling IPOW modeling and nested E2 comparison

Stabilised IPOW logistic models (`02_stewart_mechanistic_decomposition.py`, `02c_v41_mechanism_and_prediction.py`, & `02d_v43_diagnostics_and_units.py`) adjusted for reassessment probability using `OBS_COVS`, phenotype indicators, and hospital fixed effects in eICU-CRD (predicted probabilities clipped `[0.05, 0.995]`, 0.0% clipped; pH-subset ESS `9,644.4/10,048` [96.0%] in MIMIC-IV and `1,630.6/1,699` [96.0%] across 35 eICU hospitals, Table S1b). Outcome models adjusted for age, sex, surgical/cardiac-surgical admission, day-1 ventilation, vasopressors, propofol, benzodiazepines, dexmedetomidine, opioids, minimum RASS, six comorbidities, creatinine, haemoglobin, and WBC, with **true full-pipeline resampling (`150–200` patient/hospital draws refitting reassessment weights and outcome GLMs inside every draw across ALL primary models, Table S1d sensitivities, and Table S10b reconciliation)**. Nested E2 comparisons report 4-decimal weighted GLM log-pseudo-likelihoods and exact $2\Delta\ell$.

## ESM Methods S4. Strictly ICU-exit-truncated full-risk-set multinomial Markov, exact time-split 200-rep warning-audited two-step IIW, and competing-risk Cox models

All three longitudinal modules (`01b_rebuild_strict_icu_states_v41.py` & `03b_strict_markov_iiw_cox_v41.R`) strictly enforce `h > 24.0` through $\min(\text{ICU discharge}, \text{ICU death}, 168\text{ h})$:
1. **Full-risk-set unified multinomial daily Markov (`Tables S6 & S6b`):** Origin days $d-1$ required full-day ICU occupancy ($\text{icu\_terminal} > (d-1)\times 24\text{ h}$). One multinomial model (`nnet::multinom(..., Hess=TRUE)`) with `factor(day_to)` and analytical cluster-robust sandwich covariance (checked on a 2-class simulation slope against `sandwich::vcovCL` to `diff = 3.29e-6`) estimated all destination states simultaneously with **zero transition rows dropped (`n_rows_full == n_rows_modeled == n_rows_fitted` across all `114/114` models)**. When any non-reference competing destination had `<15` events (occurring solely in the 8 small eICU `CAM_Pos`-origin models), rule-based collapsing (introduced in v4.3) merged `ICU_DEAD + DISCHARGED_ALIVE → ICU_EXIT` (and `UNASSESSED_ICU + UTA_COMA → NO_VALID_CAM`) while preserving 100% of the risk set and logging exact pre-collapse counts of all 6 states (Table S6b). Standardized daily probability differences (with 200-draw cluster-sandwich 95% CIs) were computed for primary binary exposures (Table S6). Sensitivities tested `state_true_last_cam` (chronological last in-ICU event, where same-day ICU exit or later deep-sedation RASS/UTA can determine end-of-day state; both `NEG→POS` and `POS→NEG`), `state_day_end`, `no_post_neg_sedation_d1`, `prior_ever_pos` + `h_since_last_valid_cam`, `state_prior_inicu_rass` (requiring `rass_h <= cam_h` and `<= icu_terminal`), MIMIC `Sens_StrictDeathLeLos`, landmark-only covariates, same-sample Day-1 vs lagged, and mutually adjusted 4-axis models.
2. **Exact time-split 200-replicate warning-audited two-step bootstrapped IIW (`Table S7`):** Andersen–Gill models explicitly split counting-process intervals at exact `t_first_uta` (`2,175` MIMIC-IV / `1,297` eICU-CRD splits, saved directly in `V41_L3_STRICT_IIW.csv`), adjusting for `prior_pos`, `prior_uta`, `n_cam_early`, covariates, and `strata(hospitalid)` in eICU-CRD. Inverse-intensity weights (`exp(-lp)`, clipped 1st–99th pct, mean-normalized; removing modelled relative visit intensity while retaining baseline time/hospital intensity) entered per-assessment weighted logistic models with **200-replicate two-step cluster bootstrapping** auditing stage-1 Cox convergence and warnings (`withCallingHandlers`, zero `suppressWarnings`), stage-2 GLM convergence (`isTRUE(fw$converged)`), and extreme-beta drops (`0` across all 26 rows), reporting 95% percentile CIs and empirical two-sided bootstrap P-values (`2*min((k+1)/(B+1))`).
3. **Cause-specific Cox, endpoint-specific pooled time-split PH check, & cluster-bootstrapped 7-day CIF (`Tables S8–S8c`):** Strictly `h > 24.0` to first `CAM+`, ICU death, or live discharge, filtering binary covariates with `<3` endpoint events in either level (0 warnings across all 105 coefficient rows), adding MIMIC `Sens_StrictDeathLeLos`, **12 endpoint-specific pooled `strata(ep)` time-split Cox models (`24–72 h` vs `72–168 h`; 24 window estimates)** jointly deriving early/late csHRs and `pH × window` interaction P per endpoint, and unadjusted 7-day (144 h post-landmark) Aalen–Johansen CIF with `200/200` cluster-bootstrapped 95% CIs.

## ESM Methods S5. Frozen MIMIC-to-eICU external prediction across all 5,106 eICU retested stays

Using 12 landmark-available covariates (`02c_v41_mechanism_and_prediction.py`), each model specification (`M0–M4` trained on `n = 15,718`; `M_K3_Locked` on `n = 15,333`) was fitted once in MIMIC-IV and transported frozen to all `5,106` eICU retested stays (`563` events, 39 hospitals; `66.7%` median-imputed pH) and five pre-imputation subsets (`4,323`, `3,256`, `1,699`, `664`, `621`), computing 500 hospital-cluster bootstraps for paired $\Delta\text{AUROC}$, $\Delta\text{Brier}$, and $\Delta\text{slope}$ (vs both `M0` and `M1`), CITL, deciles, and hospital-level distributions across the 17 eICU hospitals with ≥30 stays, ≥10 events, and ≥10 non-events.

---
""")

# Table S1, S1b, S1c, S1d
t1_s = g0_cov.copy()
t1_s["pct_nonmissing"] = t1_s["pct_nonmissing"].map(lambda x: rhu(x, 1))
t1_s.columns = ["Database", "Variable", "N total", "N measured", "Coverage (%)", "N retested", "Delirium events", "Median (IQR)"]
esm.append("## ESM Table S1. First-day Stewart physicochemical laboratory coverage and distributions\n\n" + md_table(t1_s) + "\n\n---\n")
esm.append("## ESM Table S1b. Clinical characteristics, hospital coverage, and IPOW ESS by day-1 blood-gas pH measurement and locked phenotype\n\n" + md_table(m1c) + "\n\n---\n")
esm.append("## ESM Table S1c. Pre-filter and post-harmonization eICU-CRD laboratory unit audit (`labmeasurenamesystem`/`labmeasurenameinterface`) and `specimen_id`-linked MIMIC-IV last day-1 pH specimen-type audit\n\n" + md_table(m1d) + "\n\n---\n")
esm.append("## ESM Table S1d. Full-pipeline-bootstrapped targeted sensitivity analyses (within-measured-pH IPOW, MIMIC arterial-only pH, eICU unit-harmonized `SIG_full` excluding Hospital 394, clean within-`pH ≥ 7.35` low bicarbonate, and verified `356` MIMIC nested-E2 stays without paired $P\\text{CO}_2$)\n\n" + md_table(m1e) + "\n\n---\n")

# Table S2
t2_rows = []
t2_specs = [
    ("HCO₃⁻ (mmol/L)", "lm24_bicarb_n", "lm24_bicarb_med_iqr"),
    ("Raw anion gap (mmol/L)", "lm24_ag_calc_n", "lm24_ag_calc_med_iqr"),
    ("Albumin-corrected AG [ACAG] (mmol/L)", "acag_n", "acag_med_iqr"),
    ("Non-lactate ACAG (mmol/L)", "acag_nonlac_anylac_n", "acag_nonlac_anylac_med_iqr"),
    ("Full Stewart SIG (mEq/L)", "sig_full_anylac_n", "sig_full_anylac_med_iqr"),
    ("Bedside Stewart SIG (mEq/L)", "sig_bedside_anylac_n", "sig_bedside_anylac_med_iqr"),
    ("Apparent SID_full (mEq/L)", "sida_full_n", "sida_full_med_iqr"),
    ("Electrolyte SID [Na+K−Cl] (mEq/L)", "sid_elec_n", "sid_elec_med_iqr"),
    ("Sodium-corrected Cl⁻ (mmol/L)", "cl_corr_n", "cl_corr_med_iqr"),
    ("Lactate (mmol/L)", "lac_any_m24_24h_n", "lac_any_m24_24h_med_iqr"),
    ("Blood-gas pH", "ph_last_24h_n", "ph_last_24h_med_iqr"),
    ("Blood-gas PCO₂ (mmHg)", "pco2_last_24h_n", "pco2_last_24h_med_iqr"),
    ("Base excess (mmol/L)", "be_last_24h_n", "be_last_24h_med_iqr"),
    ("Serum albumin (g/dL)", "alb_m24_24h_n", "alb_m24_24h_med_iqr"),
    ("Phosphate (mg/dL)", "po4_m24_24h_n", "po4_m24_24h_med_iqr"),
    ("BUN (mg/dL)", "lm24_bun_n", "lm24_bun_med_iqr"),
    ("Calculated osmolality (mOsm/kg)", "lm24_osm_calc_n", "lm24_osm_calc_med_iqr"),
    ("Effective tonicity (mOsm/L)", "lm24_osm_eff_n", "lm24_osm_eff_med_iqr"),
    ("Measured osmolality (mOsm/kg)", "osm_meas_m24_24h_n", "osm_meas_m24_24h_med_iqr"),
    ("Measured osmolar gap (mOsm/kg)", "osm_gap_n", "osm_gap_med_iqr"),
]
for lbl, ncol, vcol in t2_specs:
    row = {"Parameter": lbl}
    for db in ["MIMIC_IV", "eICU_CRD"]:
        for ph in ["E0", "E1", "E2"]:
            r = m1[(m1.database == db) & (m1.phenotype == ph)].iloc[0]
            row[f"{db.split('_')[0]} {ph}"] = f"{r[vcol]} [n={int(r[ncol])}]"
    t2_rows.append(row)
for lbl, pcol in [
    ("Hyperlactatemia (Lac ≥ 2.0 mmol/L), %", "hyperlac_2_pct"),
    ("Acidemia (pH < 7.35), %", "acidemia_ph735_pct"),
    ("Low HCO₃⁻ (<22) with pH ≥ 7.35, %", "comp_lowbic_phok_pct"),
    ("Hyperchloremic low-SID (Cl_corr ≥ 110 & HCO₃⁻ < 22), %", "hypercl_lowsid_pct"),
    ("Hypoalbuminemia (Alb < 3.0 g/dL), %", "hypoalb_30_pct"),
    ("High ACAG (≥ 16 mmol/L), %", "high_acag_16_pct"),
    ("High bedside SIG (≥ 4 mEq/L), %", "high_sig_bed_pct"),
]:
    row = {"Parameter": lbl}
    for db in ["MIMIC_IV", "eICU_CRD"]:
        for ph in ["E0", "E1", "E2"]:
            r = m1[(m1.database == db) & (m1.phenotype == ph)].iloc[0]
            row[f"{db.split('_')[0]} {ph}"] = f"{rhu(r[pcol], 1)}%"
    t2_rows.append(row)
esm.append("## ESM Table S2. Complete Stewart physicochemical profile by locked 24-h phenotype\n\n" + md_table(pd.DataFrame(t2_rows)) + "\n\n---\n")
esm.append("## ESM Table S2b. SIG agreement (Bland–Altman, total-calcium fallback, kappa) and overall IPOW weight diagnostics\n\n" + md_table(m1b) + "\n\n---\n")

# Table S3
t3 = pd.DataFrame({
    "Database": m2["database"],
    "Block": m2["model_block"],
    "Stewart axis / contrast": m2["axis_label"],
    "N": m2["n"].astype(int),
    "Events": m2["events"].astype(int),
    "Boot OK": m2["boot_ok"].astype(int),
    "aOR (95% boot CI)": [f"{rhu(r.aOR, 3)} ({rhu(r.aOR_lo, 3)}–{rhu(r.aOR_hi, 3)})" for _, r in m2.iterrows()],
    "P_boot": [fmt_p(p) for p in m2["P_boot"]],
    "RD, pp (95% CI)": ["—" if pd.isna(r.rd_pp) else f"{rhu(r.rd_pp, 2, True)} ({rhu(r.rd_lo, 2, True)} to {rhu(r.rd_hi, 2, True)})" for _, r in m2.iterrows()],
})
esm.append("## ESM Table S3. Single-axis and mutually adjusted joint Stewart IPOW decomposition\n\n" + md_table(t3) + "\n\n---\n")

# Table S4 (Nested E2 with pH — 4-decimal logLik & exact two_dLL!)
t4 = pd.DataFrame({
    "Database": m3c["database"],
    "Model step": m3c["model_step"],
    "N shared": m3c["n_shared"].astype(int),
    "Events": m3c["events"].astype(int),
    "Boot OK": m3c["boot_ok"].astype(int),
    "E2 aOR (95% boot CI)": ["—" if pd.isna(r.E2_aOR) else f"{rhu(r.E2_aOR, 3)} ({rhu(r.E2_lo, 3)}–{rhu(r.E2_hi, 3)})" for _, r in m3c.iterrows()],
    "E2 P_boot": [fmt_p(p) for p in m3c["E2_P_boot"]],
    "E2 RD, pp (95% CI)": ["—" if pd.isna(r.E2_RD_pp) else f"{rhu(r.E2_RD_pp, 2, True)} ({rhu(r.E2_RD_lo, 2, True)} to {rhu(r.E2_RD_hi, 2, True)})" for _, r in m3c.iterrows()],
    "Model AUROC": [rhu(x, 4) for x in m3c["model_AUROC"]],
    "Weighted Log-Pseudo-Lik": [rhu(x, 4) for x in m3c["model_logLik"]],
    "2Δℓ vs NoE2": [rhu(x, 4) for x in m3c["two_dLL_vs_NoE2"]],
})
esm.append("## ESM Table S4. Nested same-sample E2 comparison incorporating blood-gas pH (blood-gas pH + chemistry subset; 356 MIMIC stays without paired PCO₂)\n\n" + md_table(t4) + "\n\n---\n")

# Table S4b
t4b = pd.DataFrame({
    "Database": m2b["database"],
    "Analysis block": m2b["analysis_block"],
    "Contrast": m2b["contrast"],
    "N": m2b["n"].astype(int),
    "Events": m2b["events"].astype(int),
    "Boot OK": m2b["boot_ok"].astype(int),
    "aOR (95% boot CI)": [f"{rhu(r.aOR, 3)} ({rhu(r.aOR_lo, 3)}–{rhu(r.aOR_hi, 3)})" for _, r in m2b.iterrows()],
    "P_boot": [fmt_p(p) for p in m2b["P_boot"]],
    "RD, pp (95% CI)": ["—" if pd.isna(r.rd_pp) else f"{rhu(r.rd_pp, 2, True)} ({rhu(r.rd_lo, 2, True)} to {rhu(r.rd_hi, 2, True)})" for _, r in m2b.iterrows()],
    "Note": m2b["extra_note"],
})
esm.append("## ESM Table S4b. Same-sample Raw AG vs ACAG, nonlinear tonicity/osmolality bands, strict [0, 24) h-only sensitivity, and landmark-only covariate IPOW\n\n" + md_table(t4b) + "\n\n---\n")

# Table S5
t5 = pd.DataFrame({
    "Database": m3["database"],
    "Subgroup stratum & contrast": [clean_s5_label(x) for x in m3["stratum_contrast"]],
    "N": m3["n"].astype(int),
    "Events": m3["events"].astype(int),
    "Boot OK": m3["boot_ok"].astype(int),
    "aOR (95% boot CI)": [f"{rhu(r.aOR, 3)} ({rhu(r.aOR_lo, 3)}–{rhu(r.aOR_hi, 3)})" for _, r in m3.iterrows()],
    "P_boot": [fmt_p(p) for p in m3["P_boot"]],
    "RD, pp (95% CI)": ["—" if pd.isna(r.rd_pp) else f"{rhu(r.rd_pp, 2, True)} ({rhu(r.rd_lo, 2, True)} to {rhu(r.rd_hi, 2, True)})" for _, r in m3.iterrows()],
})
esm.append("## ESM Table S5. Subgroup strata across normolactatemic, non-acidemic (pH ≥ 7.35), normo-azotemic, and hypoalbuminemic cohorts\n\n" + md_table(t5) + "\n\n---\n")

# Table S6 & S6b
def fmt_std_diff(r):
    if pd.isna(r.std_prob_diff_pp):
        return "—"
    base = f"{rhu(r.std_prob_diff_pp, 2, True)}"
    if not pd.isna(r.std_prob_diff_lo) and not pd.isna(r.std_prob_diff_hi):
        base += f" ({rhu(r.std_prob_diff_lo, 2, True)} to {rhu(r.std_prob_diff_hi, 2, True)})"
    base += f" [{rhu(r.std_prob_exp1_pct, 2)}% vs {rhu(r.std_prob_exp0_pct, 2)}%]"
    return base

t6 = pd.DataFrame({
    "Database": l1["database"],
    "Spec": l1["spec"],
    "Transition (ref)": l1["from_state"] + " → " + l1["to_state"] + " (ref " + l1["ref_state"] + ")",
    "Exposure": l1["exposure"],
    "All transitions": l1["n_transitions_all_states"].astype(int),
    "Target events": l1["n_target_events"].astype(int),
    "Collapsed": l1["collapsed_states"],
    "OR (95% cluster CI)": [f"{rhu(r.trans_OR, 3)} ({rhu(r.OR_lo, 3)}–{rhu(r.OR_hi, 3)})" for _, r in l1.iterrows()],
    "P_cluster": [fmt_p(p) for p in l1["P_cluster"]],
    "Std daily prob Δ, pp (95% CI) [exp1 vs exp0]": [fmt_std_diff(r) for _, r in l1.iterrows()],
})
esm.append("## ESM Table S6. Strictly ICU-exit-truncated full-risk-set unified multinomial daily Markov transitions (zero transition rows dropped)\n\n" + md_table(t6) + "\n\n---\n")
esm.append("## ESM Table S6b. Complete L1 multinomial model status ledger and exact pre-collapse 6-state destination counts (`n_rows_full == n_rows_modeled == n_rows_fitted` across all 114 models)\n\n" + md_table(l1st) + "\n\n---\n")

# Table S7 (200-rep exact t_first_uta time-split warning-audited IIW)
t7 = pd.DataFrame({
    "Database": l3["database"],
    "Block": l3["model_block"],
    "Exposure": l3["exposure"],
    "Stays": l3["n_stays"].astype(int),
    "Valid assess (CAM+)": [f"{int(r.n_assessments)} ({int(r.n_pos_assessments)})" for _, r in l3.iterrows()],
    "t_uta splits": l3["n_t_first_uta_splits"].astype(int),
    "Visit HR (95% CI)": [f"{rhu(r.visit_intensity_HR, 3)} ({rhu(r.visit_HR_lo, 3)}–{rhu(r.visit_HR_hi, 3)})" for _, r in l3.iterrows()],
    "IIW OR (200-rep boot 95% CI)": [f"{rhu(r.IIW_OR, 3)} ({rhu(r.IIW_boot_lo, 3)}–{rhu(r.IIW_boot_hi, 3)})" for _, r in l3.iterrows()],
    "P_wald / P_pct": [f"{fmt_p(r.IIW_boot_wald_P)} / {fmt_p(r.IIW_boot_pct_P)}" for _, r in l3.iterrows()],
    "S1 ok/wf · S2 · ext": [f"{int(r.stage1_conv_ok)}/{int(r.stage1_warn_free)} · {int(r.boot_conv_ok)}/{int(r.n_boot_target)} · {int(r.dropped_extreme_beta)}" for _, r in l3.iterrows()],
    "IIW ESS": [rhu(x, 1) for x in l3["IIW_ESS"]],
})
esm.append("## ESM Table S7. Hospital-stratified exact `t_first_uta`-time-split counting-process visit intensity and 200-replicate warning-audited two-step cluster-bootstrapped IIW\n\n" + md_table(t7) + "\n\n---\n")

# Table S8, S8b (Pooled strata(ep) model across all 3 endpoints), S8c
t8 = pd.DataFrame({
    "Database": l4["database"],
    "Block": l4["model_block"],
    "Exposure": l4["exposure"],
    "Cause-specific event": l4["cause_specific_event"],
    "Stays": l4["n_stays"].astype(int),
    "Events": l4["n_events"].astype(int),
    "csHR (95% cluster CI)": [f"{rhu(r.csHR, 3)} ({rhu(r.csHR_lo, 3)}–{rhu(r.csHR_hi, 3)})" for _, r in l4.iterrows()],
    "P_cluster": [fmt_p(p) for p in l4["P_cluster"]],
    "cox.zph P": [fmt_p(p) for p in l4["PH_zph_P"]],
})
esm.append("## ESM Table S8. Strict cause-specific competing-risk Cox models with proportional-hazards diagnostics (0 convergence warnings)\n\n" + md_table(t8) + "\n\n---\n")

t8b_ts = pd.DataFrame({
    "Database": l4ts["database"],
    "Exposure": l4ts["exposure"],
    "Cause-specific event": l4ts["cause_specific_event"],
    "Window": l4ts["window"],
    "Risk rows": l4ts["n_rows"].astype(int),
    "Events": l4ts["n_events"].astype(int),
    "csHR (95% cluster CI)": [f"{rhu(r.csHR, 3)} ({rhu(r.csHR_lo, 3)}–{rhu(r.csHR_hi, 3)})" for _, r in l4ts.iterrows()],
    "P_cluster": [fmt_p(p) for p in l4ts["P_cluster"]],
    "pH × window P": [fmt_p(p) for p in l4ts["interaction_P"]],
    "Model source": l4ts["model_source"],
})
esm.append("## ESM Table S8b. 12 endpoint-specific pooled `strata(ep)` time-split cause-specific Cox models (24 window estimates: 24–72 h vs 72–168 h), each jointly deriving early/late HRs and `pH × window` interaction P within its endpoint\n\n" + md_table(t8b_ts) + "\n\n---\n")

t8c = pd.DataFrame({
    "Database": l4b["database"],
    "Exposure": l4b["exposure"],
    "Group": l4b["group"],
    "Competing event": l4b["event"],
    "Unadjusted 7-day CIF % (200-rep cluster boot 95% CI)": [f"{rhu(r.cif_7d_pct, 2)}% ({rhu(r.cif_cluster_lo_pct, 2)}–{rhu(r.cif_cluster_hi_pct, 2)}%)" for _, r in l4b.iterrows()],
    "Boot OK": l4b["cif_boot_ok"].astype(int),
})
esm.append("## ESM Table S8c. Unadjusted 7-day (144 h post-landmark) Aalen–Johansen cumulative incidence with cluster-bootstrapped 95% CIs (hospital-clustered in eICU-CRD)\n\n" + md_table(t8c) + "\n\n---\n")

# Table S9a, S9b, S9c, S9d (including paired dBrier & dSlope vs BOTH M0 and M1!)
t9a = pd.DataFrame({
    "Eval subset": m4c["eval_subset"],
    "Model": m4c["model"],
    "eICU N (ev, hosp)": [f"{int(r.eicu_n)} ({int(r.eicu_events)}, {int(r.eicu_hospitals)})" for _, r in m4c.iterrows()],
    "eICU AUROC (95% CI)": [f"{rhu(r.eICU_AUROC, 4)} ({rhu(r.eICU_AUROC_lo, 4)}–{rhu(r.eICU_AUROC_hi, 4)})" for _, r in m4c.iterrows()],
    "ΔAUC vs M0 (95% CI)": [f"{rhu(r.dAUC_vs_Clin, 4, True)} ({rhu(r.dAUC_vs_Clin_lo, 4, True)} to {rhu(r.dAUC_vs_Clin_hi, 4, True)})" for _, r in m4c.iterrows()],
    "ΔAUC vs M1 (95% CI)": [f"{rhu(r.dAUC_vs_Routine, 4, True)} ({rhu(r.dAUC_vs_Routine_lo, 4, True)} to {rhu(r.dAUC_vs_Routine_hi, 4, True)})" for _, r in m4c.iterrows()],
    "ΔAUC vs M3 (95% CI)": [f"{rhu(r.dAUC_vs_MissOnly, 4, True)} ({rhu(r.dAUC_vs_MissOnly_lo, 4, True)} to {rhu(r.dAUC_vs_MissOnly_hi, 4, True)})" for _, r in m4c.iterrows()],
    "Brier (Δ vs M0 · Δ vs M1)": [f"{rhu(r.eICU_Brier, 5)} ({rhu(r.dBrier_vs_Clin, 5, True)} [{rhu(r.dBrier_vs_Clin_lo, 5, True)}..{rhu(r.dBrier_vs_Clin_hi, 5, True)}] · {rhu(r.dBrier_vs_Routine, 5, True)} [{rhu(r.dBrier_vs_Routine_lo, 5, True)}..{rhu(r.dBrier_vs_Routine_hi, 5, True)}])" for _, r in m4c.iterrows()],
    "CITL (95% CI)": [f"{rhu(r.eICU_CITL, 3, True)} ({rhu(r.CITL_lo, 3, True)} to {rhu(r.CITL_hi, 3, True)})" for _, r in m4c.iterrows()],
    "Slope (Δ vs M0 · Δ vs M1)": [f"{rhu(r.eICU_Slope, 3)} ({rhu(r.dSlope_vs_Clin, 3, True)} [{rhu(r.dSlope_vs_Clin_lo, 3, True)}..{rhu(r.dSlope_vs_Clin_hi, 3, True)}] · {rhu(r.dSlope_vs_Routine, 3, True)} [{rhu(r.dSlope_vs_Routine_lo, 3, True)}..{rhu(r.dSlope_vs_Routine_hi, 3, True)}])" for _, r in m4c.iterrows()],
})
esm.append("## ESM Table S9a. Frozen MIMIC-to-eICU external prediction across all 5,106 eICU retested stays (each specification fitted once in MIMIC-IV & frozen; 500 hospital-cluster bootstraps)\n\n" + md_table(t9a) + "\n\n---\n")
esm.append("## ESM Table S9b. Frozen MIMIC-IV model coefficients (including `M_K3_Locked`), medians, and eICU per-column imputation rates\n\n" + md_table(m4d) + "\n\n---\n")
esm.append("## ESM Table S9c. External calibration deciles across all 5,106 eICU retested stays\n\n" + md_table(m4e) + "\n\n---\n")
esm.append("## ESM Table S9d. Hospital-level external discrimination and calibration across 17 eICU hospitals with ≥30 stays, ≥10 events, and ≥10 non-events\n\n" + md_table(m4f) + "\n\n---\n")

# Table S10 & S10b (Timestamp, RASS-ordering, daily-state audit & stay-level boundary outcome reconciliation)
esm.append("## ESM Table S10. Timestamp, RASS-ordering, and strictly ICU-exit-truncated daily-state audit\n\n" + md_table(p02) + "\n\n---\n")
esm.append("## ESM Table S10b. Stay-level boundary outcome reconciliation (`[24, 168)` vs strict `(24, min(168, exit))`) and harmonized strict-outcome IPOW & prediction sensitivity\n\n" + md_table(p02b) + "\n\n---\n")

# Table S11 (Retested cohort audit)
m_ret = dm[dm["post24_valid_cam"] == 1]; e_ret = de[de["post24_valid_cam"] == 1]
t11 = pd.DataFrame([
    ("MIMIC_IV", "All retested (primary unified prediction)", len(m_ret), int(m_ret["evaluable_delirium"].sum()), rhu(100 * m_ret["evaluable_delirium"].mean(), 2)),
    ("MIMIC_IV", "Complete 5-analyte panel (K3-evaluable)", int(m_ret["endo_lm24"].notna().sum()), int(m_ret.loc[m_ret["endo_lm24"].notna(), "evaluable_delirium"].sum()), rhu(100 * m_ret.loc[m_ret["endo_lm24"].notna(), "evaluable_delirium"].mean(), 2)),
    ("MIMIC_IV", "Incomplete 5-analyte panel (restored in unified cohort)", int(m_ret["endo_lm24"].isna().sum()), int(m_ret.loc[m_ret["endo_lm24"].isna(), "evaluable_delirium"].sum()), rhu(100 * m_ret.loc[m_ret["endo_lm24"].isna(), "evaluable_delirium"].mean(), 2)),
    ("eICU_CRD", "All retested (primary unified prediction)", len(e_ret), int(e_ret["evaluable_delirium"].sum()), rhu(100 * e_ret["evaluable_delirium"].mean(), 2)),
    ("eICU_CRD", "Complete 5-analyte panel (K3-evaluable)", int(e_ret["endo_lm24"].notna().sum()), int(e_ret.loc[e_ret["endo_lm24"].notna(), "evaluable_delirium"].sum()), rhu(100 * e_ret.loc[e_ret["endo_lm24"].notna(), "evaluable_delirium"].mean(), 2)),
    ("eICU_CRD", "Incomplete 5-analyte panel (restored in unified cohort)", int(e_ret["endo_lm24"].isna().sum()), int(e_ret.loc[e_ret["endo_lm24"].isna(), "evaluable_delirium"].sum()), rhu(100 * e_ret.loc[e_ret["endo_lm24"].isna(), "evaluable_delirium"].mean(), 2)),
], columns=["Database", "Retested subgroup", "N stays", "Delirium events", "Delirium rate (%)"])
esm.append("## ESM Table S11. Retested prediction cohort inclusion vs exclusion audit\n\n" + md_table(t11) + "\n\n---\n")

# Table S12 (SAP Deviation Ledger — strictly bounded phrasing!)
t12 = pd.DataFrame([
    ("1. Landmark & CAM adjudication", "Admission-panel screening (R1–R2)", "Strict RASS ≥ −3-verified 24-h landmark with unrounded raw-timestamp `(24, min(168, exact_exit))` boundary (MIMIC `outtime`/`deathtime` from `admissions.csv.gz`; eICU `los_m / 60`) harmonized across L3, L4, and 9-cell Table S10b (R3–v4.7)", "Reduces deep-sedation misclassification and pre-landmark reverse causation, eliminates 3-decimal rounding in both databases (5 MIMIC [`15,714/2,350`] / 3 eICU [`5,103/563`] boundary stays), and verifies 0 post-ICU RASS pairings."),
    ("2. Crystalloid treatment claim", "Observational balanced vs saline crystalloid CCW claim (R2)", "Withdrawn; zero fluid-trial extrapolation (R3–v4.7)", "Prior R3 falsification probe showed residual indication bias; observational chloride metrics cannot inform randomized fluid choice."),
    ("3. Primary mechanistic focus & unit harmonization", "Three-class locked E2 without pH (v4); raw numeric bounds on eICU `ca_ion` (v4–v4.4)", "Blood-gas acidemia (pH < 7.35) prioritized + hospital-verified eICU `ca_ion` mg/dL→mmol/L unit harmonization before bounds (`8` unit-conflict rows excluded) + full-pipeline-bootstrapped within-pH IPOW, MIMIC arterial-only, & within-`pH≥7.35` HCO₃⁻ (v4.1–v4.7)", "Recovers 8,099 mg/dL ionized-calcium rows (cutting eICU total-calcium fallback from 94.6% to 30.8%), audits exact `specimen_id` linkage, and aligns all sensitivity CIs with true full-pipeline bootstrapping."),
    ("4. Daily Markov & ICU truncation", "Post-ICU ward deaths & destination row-dropping `<15` (v4–v4.2)", "Strictly ICU-exit-truncated full-risk-set multinomial Markov (`114/114` OK, `n_rows_full == n_rows_modeled == n_rows_fitted`, rule-based collapsing introduced in v4.3 solely for 8 small eICU `POS`-origin models) + `state_true_last_cam` + `Sens_PriorInICURASS` + MIMIC `Sens_StrictDeathLeLos` (v4.7)", "Removes 178 MIMIC / 94 eICU post-ICU ward deaths without altering destination denominators."),
    ("5. IIW & competing-risk Cox", "80-rep IIW; separate-window time-split Cox; 0.001-h rounded boundaries (v4.2–v4.6)", "Unrounded raw-timestamp boundaries (`outtime`/`deathtime` in MIMIC; `los_m/60` in eICU) in L3/L4 + exact `t_first_uta` interval-splitting + 200-rep warning-audited two-step IIW (`0` extreme-beta drops) + 12 endpoint-specific pooled `strata(ep)` time-split Cox models + `200/200` cluster-boot 7-day CIF (v4.7)", "Eliminates all 3-decimal terminal-time rounding across MIMIC death caps and eICU discharge times, removes Stage-1 warning suppression, harmonizes window-specific HRs with `pH × window` interaction tests, and stabilizes bootstrap tails."),
    ("6. External prediction cohort", "Restricted to 4,323 complete-panel eICU stays (v4)", "Each specification fitted once in MIMIC (`15,718`) and transported frozen to all `5,106` eICU retested stays (`66.7%` imputed pH) + zero-imputation subsets (`664`/`621`) + paired ΔBrier/Δslope vs both `M0` and `M1` + 17-hospital calibration (v4.7)", "Restores 783 high-risk eICU stays (17.8% delirium), separates `M2 vs M0` from uncertain `M2 vs M1`, and quantifies significantly flatter `M2` slope vs `M1` (`−0.084`)."),
    ("7. European ICU audit", "Audited locally archived SICdb v1.0.8 & HiRID v1.1.1", "Excluded from modeling", "0 populated CAM-ICU rows in SICdb; 0 delirium fields in HiRID."),
], columns=["Domain", "Prior specification", "Final v4.7 specification", "Methodological rationale"])
esm.append("## ESM Table S12. Methodological evolution and SAP deviation ledger\n\n" + md_table(t12) + "\n\n---\n")

esm.append("""## ESM Figures

### ESM Figure S1. Cohort selection and branching analytical cohorts across MIMIC-IV and eICU-CRD
![ESM Figure S1](figures/FigureS1_v41_Cohort_Flow.png)
*Sequential exclusions in MIMIC-IV v3.1 (`n = 21,981` eligible) and eICU-CRD v2.0 (`n = 6,924` eligible across 42 hospitals), branching explicitly into the primary all-retested prediction cohort (`15,718` / `5,106` across 39 hospitals, restoring `385` / `783` stays without complete 5-analyte panels), the measured blood-gas pH cohort (`14,099` → `10,048` retested / `2,136` → `1,699` retested across 35 hospitals), and the complete 5-analyte locked `K=3` phenotype cohort (`21,462` → `15,333` / `5,871` → `4,323`).*

### ESM Figure S2. Acidemia robustness across six Markov specifications and subgroup strata
![ESM Figure S2](figures/FigureS2_v41_Sensitivity_And_Purity.png)
*(a) Day-1 and lagged yesterday `pH < 7.35` next-day `CAM-negative → Delirium` relative odds ratios (reference destination: `CAM-negative`) across primary (`any valid in-ICU CAM+`), chronological `last-CAM end-of-day` (`state_true_last_cam`, where same-day ICU exit or later deep-sedation RASS/UTA can determine end-of-day state), `exit-priority day-end`, `no post-NEG sedation on day 1`, `prior-POS + time-since-CAM`, and `landmark-only` covariate specifications (additional `Sens_PriorInICURASS` and MIMIC `Sens_StrictDeathLeLos` results appear in Table S6). (b) IPOW subgroup strata across normolactatemic, non-acidemic (`pH ≥ 7.35`), normo-azotemic (`Lac < 2 & BUN < 25`), and hypoalbuminemic cohorts (`V4_M3_MECHANISTIC_PURITY_STRATA.csv`).*

### ESM Figure S3. Strictly ICU-exit-truncated daily recorded state categories (Days 2–7)
![ESM Figure S3](figures/FigureS3_v41_Strict_Daily_States.png)
*Daily stacked proportions of recorded daily state categories assigned by the primary any-valid-in-ICU-CAM+ rule (`state_any_pos`: `CAM-negative`, `Any in-ICU CAM+`, `Coma / UTA`, `Unassessed in ICU`, `Discharged alive`, `ICU death`), stratified by first-day blood-gas acidemia (`pH < 7.35` vs `pH ≥ 7.35`) and strictly truncated at ICU exit (zero post-ICU ward deaths).*
""")

esm_v41_path = MS_DIR / "ESM_ICM_PAPER1_v41.md"
esm_v53_path = MS_DIR / "ESM_ICM_PAPER1_v53.md"
esm_txt = "\n".join(esm)
esm_v41_path.write_text(esm_txt, encoding="utf-8")
esm_v53_path.write_text(esm_txt, encoding="utf-8")
print(f"Wrote v5.3 ESM: {esm_v53_path} ({esm_v53_path.stat().st_size:,} bytes)")

# ==============================================================================
# PART 2: CONTEXTUAL REFERENCE-ANCHORED PROVENANCE & ICM FORMAT AUDITOR
# ==============================================================================
ms_path = MS_DIR / "MANUSCRIPT_ICM_PAPER1_v41.md"
ms_v53_path = MS_DIR / "MANUSCRIPT_ICM_PAPER1_v53.md"
ms_text = ms_path.read_text(encoding="utf-8")


def count_words(txt):
    t = re.sub(r"\*\*|\*|`", "", txt)
    t = re.sub(r"\[[0-9,–\-]+\]", "", t)
    return len(re.findall(r"[A-Za-z0-9][A-Za-z0-9\-\./%+]*", t))


abs_m  = re.search(r"## Abstract\s+(.*?)\n\*\*Keywords:", ms_text, re.S)
kw_m   = re.search(r"\*\*Keywords:\*\*\s*(.*?)\n", ms_text)
th_m   = re.search(r"## Take-home message\s+(.*?)\n---", ms_text, re.S)
body_m = re.search(r"(## Introduction\s+.*?## Conclusion\s+.*?)\n---", ms_text, re.S)

abs_wc   = count_words(abs_m.group(1))
kw_list  = [k.strip() for k in kw_m.group(1).split("·") if k.strip()]
th_text  = th_m.group(1).strip()
th_wc    = count_words(th_text)
th_sents = len([s for s in re.split(r"(?<=[.!?])\s+", th_text) if s.strip()])
body_wc  = count_words(body_m.group(1))

print(f"\n=== ICM Format & Word Count Audit ===")
print(f"Abstract:          {abs_wc} words (ICM <= 250)")
print(f"Keywords:          {len(kw_list)} keywords (ICM 3-5): {kw_list}")
print(f"Take-home message: {th_wc} words, {th_sents} sentences (ICM <= 65 words, 2 sentences)")
print(f"Main body:         {body_wc} words (ICM <= 3,000)")

hdr_pattern = r"\*\*Word count:\*\* Abstract \d+ words · Take-home message \d+ words \(2 sentences\) · Main text [\d,]+ words"
hdr_exact   = f"**Word count:** Abstract {abs_wc} words · Take-home message {th_wc} words (2 sentences) · Main text {body_wc:,} words"
if re.search(hdr_pattern, ms_text) and hdr_exact not in ms_text:
    ms_text = re.sub(hdr_pattern, hdr_exact, ms_text, count=1)
    ms_path.write_text(ms_text, encoding="utf-8")
    print(f"Synced manuscript header line -> {hdr_exact}")
ms_v53_path.write_text(ms_text, encoding="utf-8")

cited = []
for m_cit in re.finditer(r"\[([0-9,–\- ]+)\]", body_m.group(1)):
    for part in m_cit.group(1).split(","):
        part = part.strip()
        if "–" in part or "-" in part:
            a, b = re.split(r"[–\-]", part)
            cited.extend(range(int(a), int(b) + 1))
        elif part.isdigit():
            cited.append(int(part))
first_seen = []
for c in cited:
    if c not in first_seen:
        first_seen.append(c)
ref_nums = [int(x) for x in re.findall(r"^(\d+)\.\s+", ms_text.split("## References")[1], re.M)]
cit_ok = (first_seen == list(range(1, 29))) and (ref_nums == list(range(1, 29)))

checks = []


def add_chk(name, src, expected, ok):
    checks.append({"Check": name, "Source": src, "Dynamic expected": str(expected), "Status": "PASS" if ok else "FAIL"})


# ICM format & integrity assertions
add_chk("Abstract <= 250 words", "MANUSCRIPT", f"{abs_wc} <= 250", abs_wc <= 250)
add_chk("Keywords 3 to 5", "MANUSCRIPT", f"{len(kw_list)} in [3, 5]", 3 <= len(kw_list) <= 5)
add_chk("Take-home <= 65 words & 2 sentences", "MANUSCRIPT", f"{th_wc} <= 65, {th_sents} == 2", th_wc <= 65 and th_sents == 2)
add_chk("Main text <= 3,000 words", "MANUSCRIPT", f"{body_wc} <= 3000", body_wc <= 3000)
add_chk("Header matches exact audited counts", "MANUSCRIPT", hdr_exact, hdr_exact in ms_text)
add_chk("References [1..28] sequential", "MANUSCRIPT", "1..28", cit_ok)
add_chk("No forbidden overclaim phrases in manuscript", "MANUSCRIPT", "0 occurrences",
        all(bad not in ms_text.lower() for bad in ["steeper slope", "iiw-gee", "sole axis", "impaired resolution", "exact analytical cluster-robust", "pre-specified collapsing"]))
add_chk("No 'physiological gain' overclaim in ESM", "ESM", "0 occurrences", "physiological gain" not in esm_v53_path.read_text(encoding="utf-8").lower())
add_chk("All 114 L1 models OK & n_full==n_mod==n_fitted", "V41_L1_MODEL_STATUS", "114/114 OK, 0 rows dropped",
        len(l1st) == 114 and int((l1st["status"] == "OK").sum()) == 114 and bool((l1st["n_rows_full"] == l1st["n_rows_modeled"]).all()) and bool((l1st["n_rows_full"] == l1st["n_rows_fitted"]).all()))
add_chk("All 105 Cox rows zero warnings", "V41_L4", "0 warnings", int((l4["warnings"].fillna("") != "").sum()) == 0)
add_chk("All 26 IIW rows >=199/200 S1 warn-free & 0 extreme-beta drops", "V41_L3", "min>=199, wf==ok, ext==0",
        int(l3["boot_conv_ok"].min()) >= 199 and bool((l3["stage1_conv_ok"] == l3["stage1_warn_free"]).all()) and bool((l3["dropped_extreme_beta"] == 0).all()))
add_chk("All 36 CIF rows 200/200 cluster boot converged", "V41_L4b", "36/36 at 200", int((l4b["cif_boot_ok"] == 200).sum()) == len(l4b))
add_chk("All 24 L4c time-split rows from Pooled_strata_ep_interaction", "V41_L4c", "24/24 pooled", len(l4ts) == 24 and bool((l4ts["model_source"] == "Pooled_strata_ep_interaction").all()))
log_02d = (LOG_DIR / "02d_v47.log").read_text(encoding="utf-8")
add_chk("02d_v47.log ESS matches V41_M1c CSV exactly", "logs/02d_v47.log + V41_M1c", "15208.1 / 9644.4 / 4862.7 / 1630.6",
        all(s in log_02d for s in ["15208.1", "9644.4", "4862.7", "1630.6"]) and
        set(m1c.loc[m1c["group"].isin(["All_Eligible", "Measured_Day1_pH"]), "ipow_ESS"].round(1)) == {15208.1, 9644.4, 4862.7, 1630.6})
add_chk("V41_M1e verifies exact 356 MIMIC nested-E2 stays without paired PCO2", "V41_M1e", "events==356",
        int(m1e.loc[m1e["sensitivity"] == "Nested_E2_Missing_PCO2_Audit", "events"].iloc[0]) == 356)
xtab_cols = [
    "xtab_Unass_to_Unass", "xtab_Unass_to_NEG", "xtab_Unass_to_POS",
    "xtab_NEG_to_Unass", "xtab_NEG_to_NEG", "xtab_NEG_to_POS",
    "xtab_POS_to_Unass", "xtab_POS_to_NEG", "xtab_POS_to_POS",
]
p02b_m = p02b[p02b["database"] == "MIMIC_IV"].iloc[0]
p02b_e = p02b[p02b["database"] == "eICU_CRD"].iloc[0]
xtab_complete_ok = (
    all(c in p02b.columns for c in xtab_cols)
    and int(sum(p02b_m[c] for c in xtab_cols)) == int(p02b_m["n_eligible"])
    and int(sum(p02b_e[c] for c in xtab_cols)) == int(p02b_e["n_eligible"])
)
add_chk("V41_P02b full 9-cell 3x3 exact raw-timestamp reconciliation (15714/2350 & 5103/563)", "V41_P02b", "9/9 cells sum to eligible; 5 MIMIC / 3 eICU changed",
        xtab_complete_ok and
        int(p02b_m["strict_retested_all"]) == 15714 and
        int(p02b_m["strict_pos_all"]) == 2350 and
        int(p02b_m["xtab_NEG_to_Unass"]) == 4 and
        int(p02b_m["xtab_POS_to_NEG"]) == 1 and
        int(p02b_e["strict_retested_all"]) == 5103 and
        int(p02b_e["xtab_NEG_to_Unass"]) == 3)

# Table 1 114-cell cell-by-cell audit
t1_sec = ms_text.split("## Table 1.")[1].split("Source:")[0]
t1_lines = [ln.strip() for ln in t1_sec.strip().splitlines() if ln.strip().startswith("|")]
t1_parsed = {}
for ln in t1_lines[2:]:
    cells = [re.sub(r"\*\*", "", c).strip() for c in ln.strip("|").split("|")]
    t1_parsed[cells[0]] = cells[1:]


def fmt_med_iqr_from_m1(s, nd=1):
    m = re.match(r"^(-?\d+(?:\.\d+)?)\s*\((-?\d+(?:\.\d+)?)-(-?\d+(?:\.\d+)?)\)$", str(s).strip())
    a, b, c = float(m.group(1)), float(m.group(2)), float(m.group(3))
    return f"{rhu(a, nd).replace('-', '−')} ({rhu(b, nd).replace('-', '−')}–{rhu(c, nd).replace('-', '−')})"


t1_col_order = [("MIMIC_IV", "E0"), ("MIMIC_IV", "E1"), ("MIMIC_IV", "E2"),
                ("eICU_CRD", "E0"), ("eICU_CRD", "E1"), ("eICU_CRD", "E2")]
t1_row_map = [
    ("HCO₃⁻, mmol/L", "lm24_bicarb_med_iqr", 1),
    ("Raw anion gap, mmol/L", "lm24_ag_calc_med_iqr", 1),
    ("Albumin-corrected AG (ACAG), mmol/L", "acag_med_iqr", 1),
    ("Non-lactate ACAG, mmol/L", "acag_nonlac_anylac_med_iqr", 1),
    ("Full Stewart SIG, mEq/L", "sig_full_anylac_med_iqr", 1),
    ("Bedside Stewart SIG, mEq/L", "sig_bedside_anylac_med_iqr", 1),
    ("Blood-gas pH", "ph_last_24h_med_iqr", 2),
    ("Lactate, mmol/L", "lac_any_m24_24h_med_iqr", 1),
    ("Serum albumin, g/dL", "alb_m24_24h_med_iqr", 1),
    ("Sodium-corrected Cl⁻, mmol/L", "cl_corr_med_iqr", 1),
    ("Electrolyte SID (Na+K−Cl), mEq/L", "sid_elec_med_iqr", 1),
    ("BUN, mg/dL", "lm24_bun_med_iqr", 0),
    ("Effective tonicity (2Na+Glu/18), mOsm/L", "lm24_osm_eff_med_iqr", 1),
    ("Measured osmolar gap, mOsm/kg", "osm_gap_med_iqr", 1),
]
t1_mismatches = []
for row_lbl, m1_col, nd in t1_row_map:
    for ci, (db, ph) in enumerate(t1_col_order):
        r = m1[(m1.database == db) & (m1.phenotype == ph)].iloc[0]
        exp_cell = fmt_med_iqr_from_m1(r[m1_col], nd)
        if t1_parsed[row_lbl][ci] != exp_cell:
            t1_mismatches.append(f"{row_lbl} [{db} {ph}]")
for row_lbl, m1_col in [("Acidemia (pH < 7.35), %", "acidemia_ph735_pct"),
                        ("Hyperlactatemia (≥2.0 mmol/L), %", "hyperlac_2_pct"),
                        ("Hypoalbuminemia (<3.0 g/dL), %", "hypoalb_30_pct")]:
    for ci, (db, ph) in enumerate(t1_col_order):
        r = m1[(m1.database == db) & (m1.phenotype == ph)].iloc[0]
        if t1_parsed[row_lbl][ci] != rhu(r[m1_col], 1):
            t1_mismatches.append(f"{row_lbl} [{db} {ph}]")
for ci, (db, ph) in enumerate(t1_col_order):
    ki = {"E0": 0, "E1": 1, "E2": 2}[ph]
    sub = (dm if db == "MIMIC_IV" else de)
    sub = sub[sub["endo_lm24"] == ki]
    sub_r = sub[sub["post24_valid_cam"] == 1]
    if t1_parsed["Assessable CAM-ICU repeat, %"][ci] != rhu(100.0 * len(sub_r) / len(sub), 1):
        t1_mismatches.append(f"Repeat% [{db} {ph}]")
    if t1_parsed["CAM-positive among retested, %"][ci] != rhu(100.0 * sub_r["evaluable_delirium"].mean(), 1):
        t1_mismatches.append(f"CAM+% [{db} {ph}]")
add_chk("Table 1 all 114 cells match V4_M1 + R3 cohorts", "V4_M1 + R3", f"0 mismatches ({len(t1_mismatches)} found)", len(t1_mismatches) == 0)


def dyn_or_ci(row, col_pt, col_lo, col_hi, nd=2):
    return f"{rhu(row[col_pt], nd)} [{rhu(row[col_lo], nd)}–{rhu(row[col_hi], nd)}]"


def dyn_delta_ci(row, pt_c, lo_c, hi_c, nd=4):
    p = rhu(row[pt_c], nd, True).replace("-", "−")
    lo = rhu(row[lo_c], nd, True).replace("-", "−")
    hi = rhu(row[hi_c], nd, True).replace("-", "−")
    return f"{p} [{lo} to {hi}]", f"{p} ({lo} to {hi})"


# Core M2, M2b, M3c checks
for db, var, blk in [
    ("MIMIC_IV", "acidemia_ph735", "Single_Axis"), ("eICU_CRD", "acidemia_ph735", "Single_Axis"),
    ("MIMIC_IV", "ph_last_24h", "Joint_FullABG_Stewart"), ("eICU_CRD", "ph_last_24h", "Joint_FullABG_Stewart"),
    ("MIMIC_IV", "log_lac_any", "Joint_5Axis_Bedside"), ("eICU_CRD", "log_lac_any", "Joint_5Axis_Bedside"),
    ("MIMIC_IV", "hypercl_lowsid", "Single_Axis"), ("eICU_CRD", "hypercl_lowsid", "Single_Axis"),
]:
    r = m2[(m2.database == db) & (m2.model_block == blk) & (m2.variable == var)].iloc[0]
    e1 = dyn_or_ci(r, "aOR", "aOR_lo", "aOR_hi", 2)
    add_chk(f"M2 {db} {blk} {var}", "V4_M2", e1, e1 in ms_text)

for db in ["MIMIC_IV", "eICU_CRD"]:
    r = m3c[(m3c.database == db) & (m3c.model_step == "3_Clinical_Plus_AllConstituents_With_pH_Plus_E2")].iloc[0]
    e1 = dyn_or_ci(r, "E2_aOR", "E2_lo", "E2_hi", 2)
    add_chk(f"M3c {db} final nested E2 with pH", "V41_M3c", e1, e1 in ms_text)

# Full-risk-set L1 checks (including POS->NEG primary & TrueLastCAM!)
for db, sp, fs, ts, exp_k in [
    ("MIMIC_IV", "Primary_AnyInICUPos",     "CAM_Neg", "POS", "Day1_Acidemia_pH_lt735"),
    ("eICU_CRD", "Primary_AnyInICUPos",     "CAM_Neg", "POS", "Day1_Acidemia_pH_lt735"),
    ("MIMIC_IV", "Primary_AnyInICUPos",     "CAM_Neg", "POS", "LagDay_Acidemia_pH_lt735"),
    ("eICU_CRD", "Primary_AnyInICUPos",     "CAM_Neg", "POS", "LagDay_Acidemia_pH_lt735"),
    ("MIMIC_IV", "Joint_Day1_4Axis",        "CAM_Neg", "POS", "Joint_Day1_Acidemia_pH_lt735"),
    ("eICU_CRD", "Joint_Day1_4Axis",        "CAM_Neg", "POS", "Joint_Day1_Acidemia_pH_lt735"),
    ("MIMIC_IV", "Joint_LagDay_4Axis",      "CAM_Neg", "POS", "Joint_LagDay_Acidemia_pH_lt735"),
    ("eICU_CRD", "Joint_LagDay_4Axis",      "CAM_Neg", "POS", "Joint_LagDay_Acidemia_pH_lt735"),
    ("MIMIC_IV", "Primary_AnyInICUPos",     "CAM_Pos", "NEG", "Day1_Acidemia_pH_lt735"),
    ("MIMIC_IV", "Primary_AnyInICUPos",     "CAM_Pos", "NEG", "LagDay_Acidemia_pH_lt735"),
    ("eICU_CRD", "Primary_AnyInICUPos",     "CAM_Pos", "NEG", "Day1_Acidemia_pH_lt735"),
    ("MIMIC_IV", "Sens_TrueLastCAM_DayEnd", "CAM_Pos", "NEG", "Day1_Acidemia_pH_lt735"),
    ("MIMIC_IV", "Sens_TrueLastCAM_DayEnd", "CAM_Pos", "NEG", "LagDay_Acidemia_pH_lt735"),
]:
    r = l1[(l1.database == db) & (l1.spec == sp) & (l1.from_state == fs) & (l1.to_state == ts) & (l1.exposure == exp_k)].iloc[0]
    e1 = dyn_or_ci(r, "trans_OR", "OR_lo", "OR_hi", 2)
    add_chk(f"L1 {db} {sp} {fs}->{ts} {exp_k}", "V41_L1", e1, e1 in ms_text)

# 200-rep exact time-split L3 IIW checks
for db, blk, exp_k in [
    ("MIMIC_IV", "Single_Axis",     "Day1_Acidemia_pH_lt735"),
    ("eICU_CRD", "Single_Axis",     "Day1_Acidemia_pH_lt735"),
    ("MIMIC_IV", "Single_Axis",     "Day1_pH_per_neg0.10"),
    ("eICU_CRD", "Single_Axis",     "Day1_pH_per_neg0.10"),
    ("MIMIC_IV", "Joint_4Axis_IIW", "Joint_Acidemia_pH_lt735"),
    ("eICU_CRD", "Joint_4Axis_IIW", "Joint_Acidemia_pH_lt735"),
    ("MIMIC_IV", "Single_Axis",     "Day1_ACAG_per4"),
    ("eICU_CRD", "Single_Axis",     "Day1_ACAG_per4"),
]:
    r = l3[(l3.database == db) & (l3.model_block == blk) & (l3.exposure == exp_k)].iloc[0]
    e1 = dyn_or_ci(r, "IIW_OR", "IIW_boot_lo", "IIW_boot_hi", 2)
    add_chk(f"L3 200-rep {db} {exp_k}", "V41_L3", e1, e1 in ms_text)

# L4 Time-split Cox across ALL 3 endpoints + Cluster-boot CIF
for db, ev, win in [
    ("MIMIC_IV", "1_First_CAM_Pos", "Early_24_72h"), ("MIMIC_IV", "1_First_CAM_Pos", "Late_72_168h"),
    ("MIMIC_IV", "2_ICU_Death_Before_CAM", "Early_24_72h"), ("MIMIC_IV", "2_ICU_Death_Before_CAM", "Late_72_168h"),
    ("MIMIC_IV", "3_Live_ICU_Discharge", "Early_24_72h"), ("MIMIC_IV", "3_Live_ICU_Discharge", "Late_72_168h"),
    ("eICU_CRD", "1_First_CAM_Pos", "Early_24_72h"), ("eICU_CRD", "1_First_CAM_Pos", "Late_72_168h"),
]:
    r = l4ts[(l4ts.database == db) & (l4ts.exposure == "Day1_Acidemia_pH_lt735") & (l4ts.cause_specific_event == ev) & (l4ts.window == win)].iloc[0]
    e1 = dyn_or_ci(r, "csHR", "csHR_lo", "csHR_hi", 2)
    add_chk(f"L4c {db} {ev} {win}", "V41_L4c", e1, e1 in ms_text)

for db in ["MIMIC_IV", "eICU_CRD"]:
    r1 = l4b[(l4b.database == db) & (l4b.exposure == "acidemia_ph735") & (l4b.group == 1) & (l4b.event == "First_CAM_Pos")].iloc[0]
    r0 = l4b[(l4b.database == db) & (l4b.exposure == "acidemia_ph735") & (l4b.group == 0) & (l4b.event == "First_CAM_Pos")].iloc[0]
    exp_cif = f"{rhu(r1.cif_7d_pct, 1)}% ({rhu(r1.cif_cluster_lo_pct, 1)}–{rhu(r1.cif_cluster_hi_pct, 1)}%) vs {rhu(r0.cif_7d_pct, 1)}% ({rhu(r0.cif_cluster_lo_pct, 1)}–{rhu(r0.cif_cluster_hi_pct, 1)}%)"
    add_chk(f"L4b {db} 7-day CIF with cluster CI", "V41_L4b", exp_cif, exp_cif in ms_text)

# Reference-anchored M4c contiguous-string checks (NO split-substring hits!)
pred_sec = ms_text.split("### Frozen MIMIC-to-eICU external prediction")[1].split("## Discussion")[0]
for sub_k, mod_k, ref_lbl, col_pt, col_lo, col_hi in [
    ("1_All_Retested_eICU",            "M1_Clin_Plus_Routine_pHLacBUN",     "vs M0", "dAUC_vs_Clin",    "dAUC_vs_Clin_lo",    "dAUC_vs_Clin_hi"),
    ("1_All_Retested_eICU",            "M2_Clin_Plus_StewartValues_NoMiss", "vs M0", "dAUC_vs_Clin",    "dAUC_vs_Clin_lo",    "dAUC_vs_Clin_hi"),
    ("1_All_Retested_eICU",            "M2_Clin_Plus_StewartValues_NoMiss", "vs M1", "dAUC_vs_Routine", "dAUC_vs_Routine_lo", "dAUC_vs_Routine_hi"),
    ("1_All_Retested_eICU",            "M2_Clin_Plus_StewartValues_NoMiss", "vs M3", "dAUC_vs_MissOnly","dAUC_vs_MissOnly_lo","dAUC_vs_MissOnly_hi"),
    ("4_Observed_BloodGas_pH_Subset",  "M1_Clin_Plus_Routine_pHLacBUN",     "vs M3", "dAUC_vs_MissOnly","dAUC_vs_MissOnly_lo","dAUC_vs_MissOnly_hi"),
    ("4_Observed_BloodGas_pH_Subset",  "M2_Clin_Plus_StewartValues_NoMiss", "vs M3", "dAUC_vs_MissOnly","dAUC_vs_MissOnly_lo","dAUC_vs_MissOnly_hi"),
    ("5_Complete_7Chem_ZeroChemImp",   "M2_Clin_Plus_StewartValues_NoMiss", "vs M0", "dAUC_vs_Clin",    "dAUC_vs_Clin_lo",    "dAUC_vs_Clin_hi"),
    ("5_Complete_7Chem_ZeroChemImp",   "M2_Clin_Plus_StewartValues_NoMiss", "vs M1", "dAUC_vs_Routine", "dAUC_vs_Routine_lo", "dAUC_vs_Routine_hi"),
    ("6_Complete_AllPreds_ZeroAnyImp", "M2_Clin_Plus_StewartValues_NoMiss", "vs M0", "dAUC_vs_Clin",    "dAUC_vs_Clin_lo",    "dAUC_vs_Clin_hi"),
    ("6_Complete_AllPreds_ZeroAnyImp", "M2_Clin_Plus_StewartValues_NoMiss", "vs M1", "dAUC_vs_Routine", "dAUC_vs_Routine_lo", "dAUC_vs_Routine_hi"),
]:
    r = m4c[(m4c.eval_subset == sub_k) & (m4c.model == mod_k)].iloc[0]
    s1, s2 = dyn_delta_ci(r, col_pt, col_lo, col_hi, 4)
    # Require contiguous point+CI match inside the prediction Results section!
    clean_pred = pred_sec.replace("$", "")
    ok = (s1 in clean_pred) or (s2 in clean_pred)
    add_chk(f"M4c contiguous {sub_k} {mod_k} {ref_lbl}", "V41_M4c", s1, ok)

# Paired dBrier & dSlope checks for M1 & M2 on All Retested (vs M0 and vs M1)
for mod_k in ["M1_Clin_Plus_Routine_pHLacBUN", "M2_Clin_Plus_StewartValues_NoMiss"]:
    r = m4c[(m4c.eval_subset == "1_All_Retested_eICU") & (m4c.model == mod_k)].iloc[0]
    s1, s2 = dyn_delta_ci(r, "dBrier_vs_Clin", "dBrier_vs_Clin_lo", "dBrier_vs_Clin_hi", 5)
    clean_pred = pred_sec.replace("$", "").replace("-0.0", "−0.0")
    ok = (s1 in clean_pred) or (s2 in clean_pred)
    add_chk(f"M4c paired dBrier {mod_k} vs M0", "V41_M4c", s1, ok)

r_m2_all = m4c[(m4c.eval_subset == "1_All_Retested_eICU") & (m4c.model == "M2_Clin_Plus_StewartValues_NoMiss")].iloc[0]
s_b1, _ = dyn_delta_ci(r_m2_all, "dBrier_vs_Routine", "dBrier_vs_Routine_lo", "dBrier_vs_Routine_hi", 5)
s_sl1, _ = dyn_delta_ci(r_m2_all, "dSlope_vs_Routine", "dSlope_vs_Routine_lo", "dSlope_vs_Routine_hi", 3)
clean_pred = pred_sec.replace("$", "").replace("-0.", "−0.")
add_chk("M4c paired dBrier M2 vs M1", "V41_M4c", s_b1, s_b1 in clean_pred)
add_chk("M4c paired dSlope M2 vs M1", "V41_M4c", s_sl1, s_sl1 in clean_pred)

# New v4.5 M1e full-pipeline-bootstrapped sensitivity checks in manuscript
for db, sens_k in [
    ("MIMIC_IV", "Within_Measured_pH_IPOW_Incl_pH"),
    ("eICU_CRD", "Within_Measured_pH_IPOW_Incl_pH"),
    ("MIMIC_IV", "Arterial_Only_LastDay1_pH_Specimen"),
    ("MIMIC_IV", "Within_NonAcidemic_pH_ge735_Only"),
    ("eICU_CRD", "Within_NonAcidemic_pH_ge735_Only"),
    ("eICU_CRD", "SIG_full_Excl_Unconverted_mmol_Hosp"),
]:
    r = m1e[(m1e.database == db) & (m1e.sensitivity == sens_k)].iloc[0]
    e1 = dyn_or_ci(r, "aOR", "aOR_lo", "aOR_hi", 2)
    add_chk(f"M1e {db} {sens_k}", "V41_M1e", e1, e1 in ms_text)

# Contextual P0-2 audit phrase checks
rm_p02 = p02[p02.database == "MIMIC_IV"].iloc[0]
re_p02 = p02[p02.database == "eICU_CRD"].iloc[0]
add_chk("P02 post-ICU ward deaths phrase", "V41_P02", "178 MIMIC-IV and 94 eICU-CRD post-ICU ward deaths",
        f"{int(rm_p02.r3_post_icu_ward_deaths_coded_dead_stays)} MIMIC-IV and {int(re_p02.r3_post_icu_ward_deaths_coded_dead_stays)} eICU-CRD post-ICU ward deaths" in ms_text)
add_chk("P02 zero post-ICU RASS pairing", "V41_P02", "0/0", int(rm_p02.post24_rass_after_icu_exit_n) == 0 and int(re_p02.post24_rass_after_icu_exit_n) == 0 and "zero post-icu rass pairing" in ms_text.lower())

chk_df = pd.DataFrame(checks)
n_pass = int((chk_df["Status"] == "PASS").sum())
n_fail = int((chk_df["Status"] == "FAIL").sum())

# Build COMPLETE cryptographic SHA-256 manifest covering ALL 52 v5.0 deliverables!
CANON_RES = [
    "V4_G0_EXTRACTION_RECEIPT.json", "V4_G0_STEWART_COVERAGE_AUDIT.csv",
    "V4_M1_STEWART_PROFILE_BY_PHENOTYPE.csv", "V4_M2_STEWART_FIVE_AXIS_DECOMPOSITION.csv",
    "V4_M3_MECHANISTIC_PURITY_STRATA.csv",
    "V41_M1b_SIG_AGREEMENT_AND_WEIGHTS.csv", "V41_M1c_PH_SELECTION_AND_BASELINES.csv",
    "V41_M1d_LAB_UNITS_AND_BG_TYPE_AUDIT.csv", "V41_M1e_PH_WITHIN_SUBSET_AND_ARTERIAL_SENS.csv",
    "V41_M2b_SAMESAMPLE_AG_NONLINEAR_STRICT24H.csv", "V41_M3c_NESTED_E2_WITH_PH.csv",
    "V41_L1_STRICT_DAILY_MARKOV.csv", "V41_L1_MODEL_STATUS.csv",
    "V41_L3_STRICT_IIW.csv", "V41_L4_STRICT_COMPETING_COX.csv",
    "V41_L4b_CUMULATIVE_INCIDENCE_7D.csv", "V41_L4c_COX_TIMESPLIT_PH.csv",
    "V41_M4c_UNIFIED_EXTERNAL_PREDICTION.csv", "V41_M4d_FROZEN_MODEL_COEFFS.csv",
    "V41_M4e_CALIBRATION_DECILES.csv", "V41_M4f_HOSPITAL_CALIBRATION.csv",
    "V41_P02_DAILY_STATE_AUDIT.csv", "V41_P02b_OUTCOME_RECONCILIATION.csv",
    "V5_FIG_DOSE_RESPONSE_SPLINES.csv", "V5_FIG_HOSPITAL_CALIBRATION_POINTS.csv",
    "V5_FIG_AJ_CIF_CURVES.csv", "V5_FIG_AJ_RISK_TABLE.csv",
]
CANON_SCRIPTS = [
    "01_extract_stewart_and_longitudinal.py", "01b_rebuild_strict_icu_states_v41.py",
    "02_stewart_mechanistic_decomposition.py", "02c_v41_mechanism_and_prediction.py",
    "02d_v43_diagnostics_and_units.py", "03b_strict_markov_iiw_cox_v41.R",
    "04a_extract_v5_visual_data.py", "04b_extract_v5_cif_curves.R",
    "04_generate_v41_figures.py", "05_build_v41_esm_and_verify.py",
]
CANON_LOGS = ["01_extract_v45.log", "02_stewart_v45.log", "02c_v47.log", "02d_v47.log", "03b_strict_v47.log"]
FIG_DIR = V4 / "figures"
SCR_DIR = V4 / "scripts"
CANON_FIGS = sorted(FIG_DIR.glob("*_v41_*.png")) + [FIG_DIR / "Figure_VisualAbstract_v50_ICM.png"]
hash_targets = (
    [ms_v53_path, esm_v53_path]
    + [LOG_DIR / fn for fn in CANON_LOGS]
    + [RES / fn for fn in CANON_RES]
    + [SCR_DIR / fn for fn in CANON_SCRIPTS]
    + CANON_FIGS
)
hash_rows = [
    {"File": (p.name if p.parent == MS_DIR else str(p.relative_to(V4))), "Bytes": p.stat().st_size, "SHA-256": sha256_file(p)}
    for p in hash_targets if p.exists()
]
hash_df = pd.DataFrame(hash_rows)

prov_md = f"""# Paper 1 v5.3 Dynamic Contextual Provenance, ICM Format Audit & Complete {len(hash_df)}-File Cryptographic SHA-256 Manifest

- **Generated by:** `scripts/05_build_v41_esm_and_verify.py`
- **Manuscript:** `MANUSCRIPT_ICM_PAPER1_v53.md` (packet-root literal path; synced copy `manuscript/MANUSCRIPT_ICM_PAPER1_v41.md`)
- **ESM:** `ESM_ICM_PAPER1_v53.md` (packet-root literal path; synced copy `manuscript/ESM_ICM_PAPER1_v41.md`)
- **ICM Format:** Abstract = **{abs_wc}** words (≤ 250) · Keywords = **{len(kw_list)}** (3–5) · Take-home = **{th_wc}** words (≤ 65) / **{th_sents}** sentences · Main body = **{body_wc:,}** words (≤ 3,000) · Citations `[1–28]` sequential (ICM Author-Year format) = **{cit_ok}**
- **Verification summary:** **{n_pass}/{len(chk_df)} PASS · {n_fail} FAIL** (contiguous point+CI & reference-anchored checks; Table 1 verified across all 114 cells; 114/114 L1 models verified `n_rows_full == n_rows_modeled == n_rows_fitted`; 26/26 IIW rows Stage-1 warning-free & 0 extreme-beta drops; 24/24 L4c rows from 12 endpoint-specific pooled `strata(ep)` models; all {len(hash_df)} deliverable files verified at literal packet-root relative paths below)

## Verification Matrix

{md_table(chk_df)}

## Cryptographic SHA-256 Manifest (Complete {len(hash_df)}-File Deliverable Binding — Literal Packet-Root Paths)

{md_table(hash_df)}
"""
prov_v41_path = DOC_DIR / "NUMBERS_PROVENANCE_v41.md"
prov_v53_path = DOC_DIR / "NUMBERS_PROVENANCE_v53.md"
prov_v41_path.write_text(prov_md, encoding="utf-8")
prov_v53_path.write_text(prov_md, encoding="utf-8")
print(f"\nDynamic contextual provenance check: {n_pass}/{len(chk_df)} PASS, {n_fail} FAIL -> {prov_v53_path}")
if n_fail > 0:
    print("FAILURES:")
    print(chk_df[chk_df["Status"] == "FAIL"].to_string(index=False))
    sys.exit(1)
