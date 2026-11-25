# Reproducibility & Open-Code Package (Paper 1 — v5.8)

**Manuscript:** *Blood-gas acidemia, physicochemical acid–base axes, and dynamic risk of ICU delirium: a multi-state and external validation study across 43 US hospitals*  
**Package Version:** `v5.8` (Conservative-Submission Strengthening Release — includes 17-hospital local recalibration, decision curve analysis [DCA], and `IPW-of-pH-testing` sensitivity)  
**Target Repository:** `https://github.com/outrotim/icu-acidemia-stewart-delirium-43h`

---

## 1. Data Access, Governance, Ethics, and PhysioNet DUA Compliance

This study analyses two publicly available, de-identified US critical-care electronic health record (EHR) databases distributed through **PhysioNet** under credentialed access:

| Database | Version | Coverage | Primary Citation | Access Requirement |
|---|---|---|---|---|
| **MIMIC-IV** | `v3.1` | 1 US academic medical center (Beth Israel Deaconess Medical Center, Boston, MA; 2008–2022) | Johnson AEW et al., *Sci Data* 2023; 10:1 | PhysioNet Credentialed Health Data Use Agreement (DUA) + CITI *Data or Specimens Only Research* |
| **eICU-CRD** | `v2.0` | 208 US hospitals (42 eligible hospitals contributing 6,924 stays; 39 repeat-screened; 35 measured-pH; 2014–2015) | Pollard TJ et al., *Sci Data* 2018; 5:180178 | PhysioNet Credentialed Health Data Use Agreement (DUA) + CITI *Data or Specimens Only Research* |

### Audited European ICU Databases (Excluded)
Two locally archived European ICU databases were formally audited prior to analysis (`results/V4_G0_EXTRACTION_RECEIPT.json`) and excluded due to absent delirium assessment exports:
- **SICdb v1.0.8**: `0` populated CAM-ICU rows across `data_float_h`, `data_ref`, and `data_range` despite `d_references` listing `3145` (`RASS 3123` populated in `27,244` cases).
- **HiRID v1.1.1**: RASS recorded without any exported delirium assessment fields (`0` CAM-ICU / ICDSC fields).

### Ethics Waiver & PhysioNet Credentialing Statement (Submission Template — Author to Confirm)
> **Ethics approval and consent to participate:** Analyses of MIMIC-IV v3.1 and eICU-CRD v2.0 were conducted using de-identified, publicly available critical-care databases distributed via PhysioNet. Collection of patient data and creation of the MIMIC-IV research resource was reviewed by the Institutional Review Board at Beth Israel Deaconess Medical Center, which granted a waiver of informed consent and approved the data-sharing initiative. The eICU Collaborative Research Database is certified as compliant with the US Health Insurance Portability and Accountability Act (HIPAA) Safe Harbor de-identification standard (Privacert, Cambridge, MA; Certification No. 1031219-2) and is exempt from institutional review board approval. Author `[FIRST/CORRESPONDING AUTHOR NAME]` completed the Collaborative Institutional Training Initiative (CITI) *Data or Specimens Only Research* course (`Record ID: [INSERT CITI RECORD ID]`) and signed the PhysioNet Credentialed Health Data Use Agreements for MIMIC-IV v3.1 and eICU-CRD v2.0.
>
> **Data and code availability:** Raw patient-level EHR tables cannot be redistributed under the PhysioNet DUA and must be obtained directly from PhysioNet (`https://physionet.org/content/mimiciv/3.1/` and `https://physionet.org/content/eicu-crd/2.0/`). All cohort-extraction, Stewart physicochemical computation, IPOW/Markov/IIW/competing-risk, frozen external validation, local recalibration, decision-curve analysis, and figure-reproduction scripts, together with aggregate canonical CSV/JSON outputs and locked classifier parameters, are archived at `https://github.com/outrotim/icu-acidemia-stewart-delirium-43h`.

### Privacy & Secret Audit Checklist (Pre-Upload)
Before publishing the code repository to GitHub/Zenodo, **EXCLUDE** the following local directories (already git-ignored in release layout):
- `private/` and `../revision_r3/clinical/private/` (patient-level derived `.csv` extracts and local environment files)
- `private/.deepseek.env` or any local API credentials (strictly excluded; never committed)
- All files in `scripts/` and `results/` contain **zero patient identifiers (`subject_id`, `hadm_id`, `stay_id`, `patientunitstayid`), zero free-text notes, and zero credentials**.

---

## 2. Software Environment & Dependencies

| Component | Tested Version / Requirement | Key Packages |
|---|---|---|
| **Python** | `Python 3.11+` | `numpy`, `pandas`, `scipy`, `scikit-learn`, `statsmodels`, `matplotlib`, `python-docx` |
| **R** | `R 4.3+` | `nnet`, `survival`, `data.table`, `sandwich` |
| **Document Export (optional)** | LibreOffice (`soffice --headless`) | Converts synchronized `.docx` review drafts to `.pdf` |

---

## 3. Deterministic Execution Order

### Stage 0 — Upstream Clinical Landmark Extraction (`../revision_r3/clinical/`)
Generates strict RASS-verified (`±4 h`, same side of hour 24, `RASS ≥ −3`) 24-h delirium-free landmark cohorts (`21,981` MIMIC-IV; `6,924` eICU-CRD across 42 hospitals):
1. `bash cache_events.sh mimic` & `bash cache_events.sh eicu`
2. `python3 profile.py mimic` & `python3 profile.py eicu`, then `python3 build_extract.py`
3. `python3 -u extract_mimic.py` & `python3 -u extract_eicu.py`
4. `python3 eligibility_audit.py mimic`, `python3 eligibility_audit.py eicu`, and `python3 verify_clinical.py`

### Stage 1 — Longitudinal Stewart Labs & Strict ICU-Exit-Truncated States (`revision_v4_mechanism/scripts/`)
1. `python3 scripts/01_extract_stewart_and_longitudinal.py`  
   Extracts `2,423,287` MIMIC-IV and `564,497` eICU-CRD labs (`−24 to +168 h`), enforces hospital-verified eICU ionized-calcium unit harmonization (`mg/dL → mmol/L`, `/4.008` before physiological bounds), audits MIMIC-IV `specimen_id` blood-gas types, and computes Stewart–Figge–Fencl axes (`ACAG`, `SIG_full`, `SIG_bedside`, `SID_elec`, `Cl_corr`, effective tonicity).
2. `python3 scripts/01b_rebuild_strict_icu_states_v41.py`  
   Constructs strictly ICU-exit-truncated daily states (`h > 24.0` to unrounded `min(ICU exit, ICU death, 168 h)`), removing `178` MIMIC-IV and `94` eICU-CRD post-ICU ward deaths (`0` post-ICU RASS pairings).

### Stage 2 — Mechanistic Decomposition, Longitudinal Dynamics, & Frozen External Validation
3. `python3 scripts/02_stewart_mechanistic_decomposition.py`  
   Single-axis and mutually adjusted 5-axis IPOW models (full-pipeline resampling) + locked K=3 phenotype profiling (`V4_M1_*`, `V4_M2_*`, `V4_M3_*`).
4. `python3 scripts/02c_v41_mechanism_and_prediction.py`  
   Nested E2-with-pH (`2Δℓ`), same-sample AG vs ACAG, categorical tonicity (`<275`, `275–290`, `>290 mOsm/L`), strict `[0, 24) h` & landmark-only sensitivities, and frozen MIMIC-to-eICU external validation across all `5,106` eICU repeat-screened stays (39 hospitals, 500 hospital-cluster bootstraps; `V41_M4c–M4f`).
5. `python3 scripts/02d_v43_diagnostics_and_units.py`  
   Targeted bootstrapped sensitivities (within-pH IPOW, arterial-only MIMIC, eICU `SIG_full` excluding Hospital 394, clean non-acidemic low bicarbonate, exact-timestamp 3×3 reconciliation; `V41_M1c–M1e`, `V41_P02b`).
6. `Rscript scripts/03b_strict_markov_iiw_cox_v41.R`  
   Strictly ICU-exit-truncated full-risk-set multinomial Markov (`114/114` converged, zero rows dropped; `V41_L1_*`), exact `t_first_uta`-time-split 200-replicate warning-audited two-step cluster-bootstrapped IIW (`V41_L3_STRICT_IIW.csv`), cause-specific competing-risk Cox (`V41_L4_*`), 12 pooled time-split Cox models (`24–72 h vs 72–168 h`; `V41_L4c_*`), and 200-boot 7-day Aalen–Johansen CIF (`V41_L4b_*`).

### Stage 3 — v5.8 Strengthening Analyses (Local Recalibration, DCA, & `IPW-of-pH-Testing`)
7. `python3 scripts/09_recalibration_dca_and_ph_ipw.py`  
   Verifies exact canonical frozen metrics (`AUROC 0.6626 / 0.6755 / 0.6864`, `Brier 0.09818 / 0.09696 / 0.09871`), then executes:
   - **Out-of-fold Local Recalibration Demo** (5-fold stratified OOF pooled & within-hospital across the 17 eligible eICU hospitals; `V57_LOCAL_RECALIBRATION_SUMMARY.csv`, `V57_HOSPITAL_RECALIBRATION_17H.csv`).
   - **Decision Curve Analysis (DCA)** (`pt = 5%–35%`, 500 hospital-cluster bootstraps; `V57_DCA_CURVES.csv`, `V57_DCA_BOOTSTRAP_SUMMARY.csv`).
   - **`IPW-of-pH-Testing` Selection Sensitivity** (200-rep full-pipeline bootstrap across MIMIC-IV `21,981`, eICU-CRD `6,924`, and positivity-respecting 35 pH-recording hospitals; `V57_IPW_PH_TESTING_SENS.csv`, `V57_IPW_PH_BALANCE_SMD.csv`).

### Stage 4 — Figures, Verification, & Publication Deliverables
8. `python3 scripts/04a_extract_v5_visual_data.py` & `Rscript scripts/04b_extract_v5_cif_curves.R`
9. `MPLCONFIGDIR=/tmp/mpl python3 scripts/04_generate_v41_figures.py` (Main Figures 1–4, Graphical Abstract, ESM Figures S1–S3)
10. `MPLCONFIGDIR=/tmp/mpl python3 scripts/10_generate_v57_figure_s4.py` (ESM Figure S4: Recalibration, DCA, & `IPW-of-pH-Testing`)
11. `python3 scripts/05_build_v41_esm_and_verify.py` (Canonical provenance verification)

---

## 4. Key Output Artifacts (Canonical + v5.8 Additive)

- **Main Manuscripts:**
  - `manuscript/MANUSCRIPT_GENERAL_PAPER1_v57.md` — Decompressed submission manuscript (~3,500–3,700 words) with 2-track journal framing (Track A: *Annals of Medicine / JTM / JIC / JCC*; Track B: *JMIR / BMC MIDM*), full exclusion flow, Table 1 analyte denominators, local recalibration, DCA, and `IPW-of-pH-testing`.
  - `manuscript/MANUSCRIPT_ICM_PAPER1_v56.md` — Preserved strict 3,000-word *Intensive Care Medicine* manuscript (untouched).
- **Electronic Supplementary Material:**
  - `manuscript/ESM_PAPER1_v57.md` — Expanded ESM adding Tables S1e (`IPW-of-pH-testing`) and S9e (`Local Recalibration & DCA`) plus Figure S4.
- **Reporting Checklists:**
  - `docs/CHECKLIST_RECORD_TRIPOD_AI_v57.md` — Completed item-by-item RECORD + TRIPOD+AI dual checklist anchored to `v5.8` manuscript and ESM sections.
- **Frozen Review Packet:**
  - `review_packet_v53/` — Preserved read-only SHA-256 verified archival packet (`52/52` files untouched).
