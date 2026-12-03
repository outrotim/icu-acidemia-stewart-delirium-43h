# Reproducibility & Open-Code Package (Paper 1 — v6.0)

**Manuscript (Track A — Clinical & Critical Care):** *Blood-gas acidemia, physicochemical acid–base axes, and ICU delirium: a 43-hospital multi-state validation study*  
**Manuscript (Track B — Clinical Informatics):** *Blood-gas acidemia, irregular EHR screening, and external calibration transport for ICU delirium: a 43-hospital validation study*  
**Package Version:** `v6.3` (Post-Gate-14 & G3.6-Adversarial Remediated Final Release — incorporates E28 clean chronic comorbidity extraction & strictly pre-24h eICU `pastHistory` [`41/41` regression tests], strict IV hypertonic exclusion, uniform pre-anchor laboratory bounds, exact `[0, 24.0]` vs `(24.0, 168)` landmark boundary unification, real-time 24-hour laboratory availability sensitivities, exact 12 official MIT-LCP `urine_output.sql` ICU itemids streamed from raw MIMIC `outputevents.csv.gz` [`21,624/21,982 = 98.4%`] & non-PaO2 modified 6-organ SOFA/GCS/vitals + APACHE-IV extraction [`01c`], severity-augmented entropy-calibrated `IPOW × IPW-of-pH-testing` excluding blood-gas acid–base and oxygenation indices [`pH`, `PaO2`, `HCO3-`, `AG`, locked phenotypes; rare `1.5%` Hgb / `0.9%` glucose MIMIC POC cartridge fallback disclosed] balancing `34/34` MIMIC-IV rows [`max |SMD| = 0.0215`, `ESS 81.8%`] and `36/36` eICU-CRD 35H FE rows [all `34` non-BG rows `< 0.04`, unmodeled ABG-incorporating `APACHE-IV/APS = 0.094/0.095 < 0.10`, `ESS 42.8%`], simultaneous joint bias stress test with strictly pre-landmark weights + all `9/9` chronic negative control outcomes + modified `SOFA+Vitals` frozen & strict train-fold 39-hospital `APACHE-IV` LOHO benchmarks [`13`], `pre_lock_data_sanity_gate.py v3.1 status=PASS | FAIL=0` on both cohorts [MIMIC `WARN=0`; eICU `WARN=2` advisory for unmodeled ABG-incorporating `APACHE-IV/APS < 0.10`], measured-`SIG_full` external sensitivity, 17-hospital local recalibration & DCA, and strict 5-fold hospital-grouped full-refit cluster-bootstrapped recalibration & DCA)  
**Public Repository:** `https://github.com/outrotim/icu-acidemia-stewart-delirium-43h` (Zenodo archival DOI minted upon final release tag)

---

## 1. Data Access, Governance, Ethics, and PhysioNet DUA Compliance

This study analyses two non-overlapping, de-identified US critical-care electronic health record (EHR) databases distributed through **PhysioNet** under credentialed access:

| Database | Version | Coverage | Primary Citation | Access Requirement |
|---|---|---|---|---|
| **MIMIC-IV** | `v3.1` | 1 US academic medical center (Beth Israel Deaconess Medical Center, Boston, MA; 21,982 eligible stays; 15,715 repeat-screened; 14,099 measured-pH; 2008–2022) | Johnson AEW et al., *Sci Data* 2023; 10:1 | PhysioNet Credentialed Health Data Use Agreement (DUA) + CITI *Data or Specimens Only Research* |
| **eICU-CRD** | `v2.0` | 208 US hospitals (42 eligible hospitals contributing 7,217 stays; 39 repeat-screened contributing 5,350 stays; 35 measured-pH contributing 2,248 stays; 2014–2015) | Pollard TJ et al., *Sci Data* 2018; 5:180178 | PhysioNet Credentialed Health Data Use Agreement (DUA) + CITI *Data or Specimens Only Research* |

### Audited European ICU Databases (Excluded Prior to Modeling)
Two locally archived European ICU databases were formally audited prior to analysis (`results/V4_G0_EXTRACTION_RECEIPT.json`) and excluded due to absent delirium assessment exports:
- **SICdb v1.0.8**: `0` populated CAM-ICU rows across `data_float_h`, `data_ref`, and `data_range` despite `d_references` listing `3145` (`RASS 3123` populated in `27,244` cases).
- **HiRID v1.1.1**: RASS recorded without any exported delirium assessment fields (`0` CAM-ICU / ICDSC fields).

### Ethics Waiver & PhysioNet Credentialing Statement (Portal Submission Template — Author to Confirm)
> **Ethics approval and consent to participate:** Analyses of MIMIC-IV v3.1 and eICU-CRD v2.0 were conducted using de-identified, publicly available critical-care databases distributed via PhysioNet. Collection of patient data and creation of the MIMIC-IV research resource was reviewed by the Institutional Review Board at Beth Israel Deaconess Medical Center, which granted a waiver of informed consent and approved the data-sharing initiative. The eICU Collaborative Research Database is certified as compliant with the US Health Insurance Portability and Accountability Act (HIPAA) Safe Harbor de-identification standard (Privacert, Cambridge, MA; Certification No. 1031219-2) and is exempt from institutional review board approval. Author `[INSERT AUTHOR]` completed the Collaborative Institutional Training Initiative (CITI) *Data or Specimens Only Research* course (`Record ID: [INSERT CITI ID]`) and signed the PhysioNet Credentialed Health Data Use Agreements for MIMIC-IV v3.1 and eICU-CRD v2.0.
>
> **Data and code availability:** Raw patient-level EHR tables cannot be redistributed under the PhysioNet DUA and must be obtained directly from PhysioNet (`https://physionet.org/content/mimiciv/3.1/` and `https://physionet.org/content/eicu-crd/2.0/`). All cohort-extraction, regression unit tests, Stewart physicochemical computation, IPOW/Markov/IIW/competing-risk, frozen external validation, measured-`SIG_full`, local and hospital-grouped full-refit recalibration, decision-curve analysis, and figure-reproduction scripts, together with aggregate canonical CSV/JSON outputs and locked classifier parameters, are archived at `https://github.com/outrotim/icu-acidemia-stewart-delirium-43h`.

### Privacy & Secret Audit Checklist
All staged release files are cryptographically audited (`00_MANIFEST_SHA256.csv`) and strictly **EXCLUDE**:
- `private/` and `../revision_r3/clinical/private/` (patient-level derived `.csv` extracts and local environment files)
- Any `.env` files or API credentials (strictly excluded; never committed)
- All files in `extraction/`, `scripts/`, `results/`, and `docs/` contain **zero patient identifiers (`subject_id`, `hadm_id`, `stay_id`, `patientunitstayid`), zero free-text clinical notes, zero local usernames, and zero credentials**.

---

## 2. Software Environment & Dependencies

| Component | Tested Version / Requirement | Key Packages |
|---|---|---|
| **Python** | `Python 3.11+` | `numpy`, `pandas`, `scipy`, `scikit-learn`, `statsmodels`, `matplotlib`, `python-docx` |
| **R** | `R 4.3+` | `nnet`, `survival`, `data.table`, `sandwich` |
| **Document Export (optional)** | LibreOffice (`soffice --headless`) | Converts synchronized `.docx` review drafts to `.pdf` |

Set `PAPER1_ROOT` to your local workspace root (default `.`). Before running from raw PhysioNet tables:
- In downstream scripts (`scripts/01_extract_stewart_and_longitudinal.py` and `scripts/02d_v43_diagnostics_and_units.py`), update the `MIMIC_DIR` and `EICU_DIR` path constants to your credentialed PhysioNet raw table directories.
- In upstream extractors (`extraction/extract_mimic.py` and `extraction/extract_eicu.py`), update the `M` (MIMIC-IV root), `E` (eICU-CRD root), and `REF` (derived reference tables) path constants; upstream extraction also reads pre-generated event scan caches (`PRIV/mimic_event_scan.csv.gz`, `PRIV/eicu_event_scan.csv.gz` via `extraction/strict_events.py`) and MIMIC ventilation/vasopressor extracts (`REF/mimic_vent.csv`, `REF/mimic_vaso.csv`).

---

## 3. Deterministic Execution Order (v6.0)

### Stage 0 — Upstream Clinical Landmark Extraction & Regression Tests (`extraction/`)
Generates strict RASS-verified (`±4 h`, same side of hour 24, `RASS ≥ −3`) 24-hour delirium-free landmark cohorts (`21,982` MIMIC-IV; `7,217` eICU-CRD across 42 hospitals; `29,199` total across 43 US hospitals), with E28 clean chronic liver/alcohol definitions (excluding acute hepatic failure/encephalopathy, alcohol-withdrawal delirium, and acute intoxication; enforcing strictly pre-24h eICU `pastHistory` offset & entry offset `<= 1440` min, yielding `n=172` liver & `n=136` alcohol-use/withdrawal in eICU-CRD), uniform pre-anchor laboratory physiological bounds, and strict intravenous hypertonic saline regex + non-inhalation route guard (verified by 41/41 unit tests):
1. `python3 -B extraction/test_hyp_re_regression.py` (`41/41` standalone regression assertions pass without patient data)
2. After configuring `M`, `E`, `REF`, event scan caches (`mimic_event_scan.csv.gz` / `eicu_event_scan.csv.gz`), and MIMIC reference tables (`mimic_vent.csv` / `mimic_vaso.csv`), run `python3 -u extraction/extract_mimic.py` and `python3 -u extraction/extract_eicu.py` (`extraction/build_extract.py` is archived as the provenance record of the upstream v2.1 → v6.2 extractor patch; note that running standalone from this release repo requires pointing `R3_PRIV` in downstream scripts to `extraction/private/` or copying `*_lm24_r3.csv` to `revision_r3/clinical/private/`)

### Stage 1 — Longitudinal Stewart Labs, Day-1 Organ Severity & Strict ICU-Exit-Truncated States (`scripts/`)
1. `python3 scripts/01_extract_stewart_and_longitudinal.py`  
   Streams MIMIC-IV and eICU-CRD longitudinal labs (`−24 to +168 h`) under uniform physiological bounds, enforces hospital-verified eICU ionized-calcium unit harmonization (`mg/dL → mmol/L`, `/4.008` before bounds), extracts real-time 24-hour finalized blood-gas pH (`storetime <= 24 h` / `labresultrevisedoffset <= 24 h`), and computes Stewart–Figge–Fencl axes (`ACAG`, `SIG_full`, `SIG_bedside`, `SID_elec`, `Cl_corr`, effective tonicity).
2. `python3 scripts/01b_rebuild_strict_icu_states_v41.py`  
   Constructs strictly ICU-exit-truncated daily states (`h > 24.0` to unrounded `min(ICU exit, ICU death, 168 h)`), removing `178` MIMIC-IV and `101` eICU-CRD post-ICU ward deaths (`0` post-ICU RASS pairings; `V41_P02_DAILY_STATE_AUDIT.csv`).
3. `python3 scripts/01c_extract_day1_severity_and_pre24_comorbs.py`  
   Extracts exposure-free day-1 organ severity (`SOFA` non-CNS & total, `GCS` min, day-1 vital signs, platelets, bilirubin, MIMIC careunits, eICU `APACHE-IV`/`APS`, `PaO2`, and pre-registered chronic negative control outcomes) directly from raw PhysioNet tables (`V61_DAY1_SEVERITY_EXTRACTION_RECEIPT.json`).

### Stage 2 — Mechanistic Decomposition, Longitudinal Dynamics, & Frozen External Validation
4. `python3 scripts/02_stewart_mechanistic_decomposition.py`  
   Single-axis and mutually adjusted 5-axis IPOW models (full-pipeline resampling) + locked `K=3` phenotype profiling (`V4_M1_*`, `V4_M2_*`, `V4_M3_*`).
5. `python3 scripts/02c_v41_mechanism_and_prediction.py`  
   Nested E2-with-pH (`2Δℓ`), same-sample AG vs ACAG, categorical tonicity (`<275`, `275–290`, `>290 mOsm/L`), strict `[0, 24) h` & landmark-only sensitivities, frozen MIMIC-to-eICU external validation across all `5,350` eICU repeat-screened stays (`39` hospitals, 500 hospital-cluster bootstraps; `V41_M4c–M4f`, including `M_K3_Locked` trained on `n = 15,330`), and measured-`SIG_full` subset prediction sensitivity (`V60_MEASURED_SIG_FULL_PREDICTION.csv`, MIMIC-IV `n = 3,161` → eICU-CRD `n = 561` across 32 hospitals).
6. `python3 scripts/02d_v43_diagnostics_and_units.py`  
   Targeted full-pipeline bootstrapped sensitivities (within-pH IPOW, arterial-only MIMIC, eICU `SIG_full` excluding Hospital 394, clean non-acidemic low bicarbonate, exact-timestamp 3×3 boundary reconciliation [`0` stays changed; `V41_P02b`], and real-time 24-hour laboratory availability sensitivities [`storetime <= 24 h`, `labresultrevisedoffset <= 24 h`, and strict chronological `labresultoffset <= labresultrevisedoffset <= 24 h`; `V60_STORETIME_REALTIME_SENS.csv`]).
7. `Rscript scripts/03b_strict_markov_iiw_cox_v41.R`  
   Strictly ICU-exit-truncated full-risk-set multinomial Markov (`114/114` converged, zero rows dropped, explicit non-convergence exclusion; `V41_L1_*`), exact `t_first_uta`-time-split 200-replicate warning-audited two-step cluster-bootstrapped IIW (`V41_L3_STRICT_IIW.csv`), cause-specific competing-risk Cox (`V41_L4_*`), 12 pooled time-split Cox models (`24–72 h vs 72–168 h`; `V41_L4c_*`), and 200-boot 7-day Aalen–Johansen CIF (`V41_L4b_*`).

### Stage 3 — Recalibration, Decision Curve Analysis, Severity-Augmented Testing Propensity & Joint Bias Stress Testing
8. `python3 scripts/09_recalibration_dca_and_ph_ipw.py`  
   Verifies exact canonical frozen external metrics across all `5,350` eICU repeat-screened stays (`M0 / M1 / M2` AUROC **`0.6601 / 0.6752 / 0.6825`**, Brier **`0.09779 / 0.09646 / 0.09901`**), then executes:
   - **Out-of-fold Pooled & 17-Hospital Local Recalibration** (`n = 5,350` pooled, `n = 1,799` measured-pH, and `n = 4,271` across 17 eligible eICU hospitals; `V57_LOCAL_RECALIBRATION_SUMMARY.csv`, `V57_HOSPITAL_RECALIBRATION_17H.csv`).
   - **Pooled Decision Curve Analysis (DCA)** (`pt = 5%–35%`, 500 hospital-cluster bootstraps; `V57_DCA_CURVES.csv`, `V57_DCA_BOOTSTRAP_SUMMARY.csv`).
   - **Severity-Augmented Entropy-Calibrated Joint `IPOW × IPW-of-pH-Testing` Selection Sensitivity** (200-rep full-pipeline bootstrap across MIMIC-IV `21,982`, eICU-CRD `7,217`, and positivity-preserving 35 pH-recording hospitals `n = 6,969`, excluding blood-gas acid–base and oxygenation indices [`pH`, `PaO₂`, `HCO₃⁻`, `AG`, locked phenotypes] and auditing `34/34` MIMIC-IV rows to `max |SMD| = 0.0215` and `36/36` eICU-CRD 35H FE rows with all `34` non-BG rows `< 0.04` and ABG-incorporating `APACHE-IV/APS` `< 0.10` [`0.094/0.095`]; `V57_IPW_PH_TESTING_SENS.csv`, `V61_IPW_PH_FULL_DERIVED_SMD.csv`, `V61_IPW_PH_POSTT0_OUTCOME_AUDIT.csv`).
9. `python3 scripts/12_hospital_grouped_oof_recalibration.py`  
   Executes strict 5-fold hospital-grouped (leave-hospitals-out, zero local data) OOF recalibration & full-refit 500-draw hospital-cluster-bootstrapped DCA (`V58_HOSP_GROUPED_OOF_RECALIBRATION.csv`, `V58_HOSP_GROUPED_OOF_DCA.csv`), alongside 17-hospital local intercept-updated DCA (`V60_LOCAL_HOSP_DCA.csv`).
10. `python3 scripts/13_g36_joint_stress_nco_and_severity_benchmark.py`  
    Executes the 150-bootstrap simultaneous strict pre-landmark joint bias stress test (`S3_JOINT`, `S4_ULTRA`, eICU `PaO2 >= 60 mmHg` arterial proxy; `V61_G36_JOINT_BIAS_STRESS_TEST.csv`), all `9/9` estimable chronic negative control outcomes (2 SAP-named + 6 extracted MIMIC controls + eICU hypothyroidism; `V61_G36_PREREGISTERED_NCO_AUDIT.csv`), frozen modified `SOFA+Vitals` external benchmark with Harrell's C-index (`V61_G36_PREDICTION_SEVERITY_BENCHMARK.csv`), and strict within-training-fold imputed 39-hospital `APACHE-IV` leave-one-hospital-out benchmark inside eICU-CRD (`V61_G36_EICU_LOHO_APACHE_BENCHMARK.csv`).

### Stage 4 — Figures & Verification
11. `python3 scripts/04a_extract_v5_visual_data.py` & `Rscript scripts/04b_extract_v5_cif_curves.R`
12. `MPLCONFIGDIR=/tmp/mpl python3 scripts/04_generate_v41_figures.py` (Main Figures 1–4, Graphical Abstract, ESM Figures S1–S3)
13. `MPLCONFIGDIR=/tmp/mpl python3 scripts/10_generate_v57_figure_s4.py` (ESM Figure S4: Recalibration, DCA, & Severity-Augmented `IPW-of-pH-Testing` + Joint Bias Stress)

---

## 4. Key Staged Outputs (`results/` & `docs/`)

- **Canonical Aggregate Results (`results/`):** All locked CSV/JSON summary outputs (`V4_*`, `V41_*`, `V57_*`, `V58_*`, `V60_*`, `V61_*`) plus `LOCKED_ACIDOSM_CLASSIFIER_PARAMS.json`.
- **Reporting Checklists & Audits (`docs/`):**
  - `docs/CHECKLIST_RECORD_TRIPOD_AI_v60.md` — Completed item-by-item RECORD + TRIPOD+AI dual checklist anchored to `v6.0` Track A / Track B manuscripts and `ESM_PAPER1_v60.md`.
  - `docs/PROSE_AND_NUMBERS_UNION_AUDIT_v60.json` — Automated Table 1 (`114/114`), canonical union (`100.0%`), and medical prose audit receipt.
  - `docs/ADMIN_SUBMISSION_FILL_LIST.md` — Portal-entry checklist for personal authorship, ORCID, PhysioNet CITI Record ID, funding, and COI fields intentionally deferred from AI auto-fill.
- **Cryptographic Integrity Manifest:** `00_MANIFEST_SHA256.csv` verifies every file in this release repository.
