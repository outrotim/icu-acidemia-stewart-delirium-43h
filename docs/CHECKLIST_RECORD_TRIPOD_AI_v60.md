# Dual Reporting Checklist: RECORD & TRIPOD+AI (Paper 1 — v6.0)

**Manuscript:** *Blood-gas acidemia, physicochemical acid–base axes, and dynamic risk of ICU delirium: a multi-state and external validation study across 43 US hospitals*  
**Primary Sources:**
- **RECORD Statement** (Benchimol EI et al., *PLoS Med* 2015; 12:e1001885) — Observational studies using routinely collected health data.
- **TRIPOD+AI Statement** (Collins GS et al., *BMJ* 2024; 385:e078378) — Clinical prediction model development and external validation.

**Status Key:** `Complete` = reported and verified in `MANUSCRIPT_TRACKA_JIC_ANNMED_v60.md / MANUSCRIPT_TRACKB_IJMI_JMIR_v60.md` / `ESM_PAPER1_v60.md`; `Author to Confirm` = administrative/authorship field intentionally deferred for author verification prior to portal upload.

---

## Part I — RECORD Checklist (Routinely Collected Health Data Extensions to STROBE)

| Item No. | RECORD / STROBE Topic | Reporting Location in `v6.0` | Status |
|---|---|---|---|
| **1.1** | Type of data used specified in title or abstract | Title & Abstract (`MIMIC-IV v3.1`, `eICU-CRD v2.0`, 43 US hospitals) | Complete |
| **1.2** | Geographic region and timeframe specified in title or abstract | Abstract & Methods (`2008–2022` MIMIC-IV; `2014–2015` eICU-CRD; 43 US hospitals) | Complete |
| **1.3** | Linkage between databases described (if applicable) | Methods & ESM Methods S1 (independent two-database architecture; zero cross-database patient linkage; within-MIMIC `specimen_id` linkage audited in Table S1c) | Complete |
| **2–3** | Scientific background, rationale, and specific objectives | Introduction (three explicit aims: five-axis decomposition, dynamic longitudinal triangulation, frozen 39-hospital transport + local recalibration/DCA) | Complete |
| **4–5** | Study design, setting, dates, follow-up window | Methods (`Cohorts and 24-h delirium-free landmark`: 24-h landmark, strict ICU-exit-truncated `h > 24.0` to `min(ICU exit, ICU death, 168 h)`) | Complete |
| **6.1** | Methods of study population selection (codes/algorithms) | Methods, Results (exact funnel counts from `51,838`/`96,456` stays >24 h to `21,982`/`7,217`), ESM Methods S1, ESM Fig. S1, `revision_r3/clinical/CLINICAL_METHODS.md` | Complete |
| **6.2** | Validation studies of codes/algorithms used to select population | Methods & ESM Methods S1 (MIMIC-IV nursing summary `228332` vs feature concordance `146,323/146,403 [99.95%]`; eICU same-minute `CAM-ICU`/`RASS` verification; European database audit excluding SICdb/HiRID) | Complete |
| **6.3** | Record linkage details & linkage quality evaluation | Methods & ESM Methods S2 / Table S1c (`specimen_id` blood-gas linkage in MIMIC-IV `n = 14,099`; `0` post-ICU RASS pairings; exact-timestamp 3×3 reconciliation in Table S10b) | Complete |
| **7.1** | Complete list of codes/algorithms to classify exposures, outcomes, confounders, effect modifiers | Methods (`Longitudinal laboratories and Stewart axes`), ESM Methods S2 (exact Stewart–Figge–Fencl equations, physiological bounds, eICU ionized-calcium `/4.008` harmonization rule), ESM Tables S1c & S12, open code scripts `01`–`12` & `extraction/` | Complete |
| **8–11** | Data sources, measurement, bias mitigation, study size, quantitative variables | Methods (`Statistical analysis`: full-pipeline IPOW, `IPW-of-pH-testing`, ICU-exit-truncated Markov, time-split 200-rep IIW, competing-risk Cox/CIF; nonlinear splines & clinical cutpoints) | Complete |
| **12.1** | Description of data-cleaning methods (implausible values, unit conflicts, timestamp boundaries) | Methods, Results, ESM Methods S1–S2, Tables S1c, S10, S10b (physiological bounds, eICU `ca_ion` unit harmonization & Hospital 141/143/394 audit, post-ICU lab zeroing, removal of 279 post-ICU ward deaths (178 MIMIC-IV, 101 eICU-CRD)) | Complete |
| **12.2** | Person-level / institutional-level data access & linkage extent | Methods, ESM Methods S1, & `docs/README_REPRODUCIBILITY_v60.md` (de-identified PhysioNet credentialed datasets; hospital-level `hospitalid` clustering in eICU-CRD) | Complete |
| **13.1** | Selection of persons included at each stage (flow diagram + exact counts) | Results (`Study cohorts and acid–base phenotypes` — full exclusion funnel in text) & ESM Fig. S1 (`V57_COHORT_FUNNEL_AND_TABLE1_DENOMS.csv`) | Complete |
| **14–16** | Descriptive data, missingness denominators, outcome events, unadjusted & adjusted estimates | Table 1 (with explicit per-phenotype measured denominators for pH, lactate, albumin), Results, Figs. 1–3, ESM Tables S1–S8c | Complete |
| **17** | Subgroup and sensitivity analyses | Results & ESM Tables S1d, S1e (`IPW-of-pH-testing`), S4, S4b, S5, S6, S8b, S10b, ESM Fig. S2, ESM Fig. S4d | Complete |
| **19.1** | Implications of using routinely collected health data not created for research (misclassification, unmeasured confounding, testing indication, changing coding) | Discussion (`Strengths and boundaries`: blood-gas indication bias & `IPW-of-pH-testing` residual unmeasured confounding, unsubtyped eICU specimens, collection vs `storetime` timestamps, irregular CAM-ICU screening, severity confounding) | Complete |
| **22.1** | Information on how to access supplemental information, programming code, and raw data | `docs/README_REPRODUCIBILITY_v60.md` & Manuscript `Declarations` (PhysioNet DUA URLs + https://github.com/outrotim/icu-acidemia-stewart-delirium-43h (+ Zenodo DOI upon final release tag)) | Complete (GitHub live; Zenodo DOI upon tag) |
| **22 (Funding / Ethics / CITI)** | Funding sources, conflicts of interest, IRB waiver, PhysioNet CITI record ID | Manuscript `Declarations` & `docs/README_REPRODUCIBILITY_v60.md` template | Author to Confirm |

---

## Part II — TRIPOD+AI Checklist (Clinical Prediction Model Development & External Validation)

| Item No. | TRIPOD+AI Topic | Reporting Location in `v6.0` | Status |
|---|---|---|---|
| **1–2** | Title & Structured Abstract identifying development + external validation, target population, outcome, discrimination, calibration, clinical utility | Title (Track A & Track B options), Abstract (`Frozen external prediction, local recalibration, and DCA`) | Complete |
| **3a–3c** | Rationale, clinical context, intended use (surveillance / trial enrichment, NOT standalone treatment trigger), and objectives | Introduction & Discussion (`Clinical and research implications`) | Complete |
| **4–5** | Source of data, eligibility criteria, setting, dates, treatments/exclusions | Methods (`Cohorts and 24-h delirium-free landmark`: MIMIC-IV derivation `n = 15,715`, eICU-CRD 39-hospital validation `n = 5,350`) | Complete |
| **6a–6c** | Outcome definition, timing (`h > 24` to `min(ICU exit, 168 h)`), blinding/ascertainment | Methods (`Cohorts` & `Statistical analysis`), ESM Methods S1 & S5 (`RASS ≥ −3`-verified CAM-ICU; exact-timestamp reconciliation in Table S10b) | Complete |
| **7** | Predictors: exact list, timing (all landmark-available within `[0, 24) h`), scaling, zero retrospective ICD/surgery leakage | Methods (`Frozen external prediction, local recalibration, and DCA`), ESM Methods S5, Table S9b (`12` landmark covariates `M0`, `+3` routine labs `M1`, `+7` expanded physicochemical analytes `M2` (+ measured-`SIG_full` sensitivity Table S9f), missingness indicators `M3/M4`) | Complete |
| **8** | Sample size & events-per-parameter adequacy | Results (`15,715` derivation stays with `2,351` events; `5,350` external stays with `583` events across 39 hospitals; `17` hospitals with `≥30` stays, `≥10` events, `≥10` non-events [`n = 4,271`, `515` events]) | Complete |
| **9** | Handling of missing data in derivation and external validation | Methods & Results (`frozen MIMIC-IV medians` applied once without refitting; per-column eICU imputation rates audited in Table S9b [`66.4%` pH, `52.8%` lactate, `36.3%` ACAG]; missingness indicators explicitly separated into `M3`/`M4` to diagnose ordering-pattern leakage; zero-imputation subsets `n = 698` & `654`) | Complete |
| **10–12** | Model specification, development (single frozen logistic fit), updating/recalibration, evaluation metrics | Methods (`Frozen external prediction, local recalibration, and DCA`), ESM Table S9b (all frozen coefficients & medians), ESM Table S9e (three complementary 5-fold OOF designs (within-hospital 17-center local, patient-stratified pooled, and strict hospital-grouped leave-hospitals-out OOF with zero hospital overlap); AUROC, Brier, Scaled Brier IPA, CITL, Slope, Decile ECE, Top-decile calibration, DCA net benefit across `pt = 5%–35%` with 500 hospital-cluster bootstraps) | Complete |
| **13** | Fairness, subgroup/site heterogeneity, & missingness-bias audit | Results & Figs. 4c, S4a–c (39-hospital transport, 17-hospital CITL/slope spread before & after local intercept updating, incomplete-panel subgroup `n = 816` with `17.6%` vs `9.7%` delirium, measured-pH subgroup `n = 1,799`) | Complete |
| **14–16** | Patient/public involvement (if any), ethical approval, funding, conflicts, open code/data availability | Manuscript `Declarations` & `docs/README_REPRODUCIBILITY_v60.md` (no patient/public involvement in retrospective PhysioNet analysis; author to confirm IRB/CITI/funding/COI/repo URL) | Author to Confirm (admin fields) |
| **17–18** | Participant flow, baseline comparisons between derivation and external validation cohorts | Results, Table 1, ESM Tables S1, S1b, S11, ESM Fig. S1 | Complete |
| **19–22** | Full model specification, discrimination, calibration, heterogeneity, recalibration, and clinical utility (DCA) results | Results (`Frozen MIMIC-to-eICU external prediction, local recalibration, and decision curve analysis`), Fig. 4, ESM Fig. S4a–c, ESM Tables S9a–S9e | Complete |
| **23–25** | Interpretation, clinical implications, limitations (reassessment conditioning, imputation, modest threshold-dependent DCA gain, need for prospective fixed-schedule & reporting-time validation) | Discussion (`Clinical and research implications` & `Strengths and boundaries`) | Complete |
| **26** | Protocol / SAP registration and deviations | ESM Table S12 (`Methodological evolution and SAP deviation ledger`; retrospective observational study without prospective trial registration) | Complete |

---

## Pre-Submission Administrative Action Items (Author Confirmation Required)
1. Insert complete author list, affiliations, ORCIDs, CRediT contributor roles, and corresponding author email.
2. Insert PhysioNet CITI *Data or Specimens Only Research* Record ID in the Ethics/Data Access statement.
3. Confirm funding grant numbers (or "No specific funding") and competing interests declaration.
4. Push sanitized code (`scripts/`, `results/`, `docs/README_REPRODUCIBILITY_v60.md`, excluding `private/`) to GitHub and mint a Zenodo DOI; replace `[INSERT GITHUB / ZENODO DOI URL]` in Manuscript & README.


### v6.0 Gate-14 Remediation Addendum
- **Hypertonic saline exclusion regex & pre-anchor lab bounds (`build_extract.py`, `test_hyp_re_regression.py`):** Restored 293 nebulized 0.083% albuterol false exclusions in eICU-CRD; enforced uniform `total CO2 <= 55` and `glucose >= 15` bounds before anchor selection; unified exact `h = 24.0` CAM boundary (`0` stays changed in `V41_P02b`).
- **Full-refit hospital-cluster bootstrap DCA (`12_hospital_grouped_oof_recalibration.py`) & 17-hospital local DCA (`V60_LOCAL_HOSP_DCA.csv`):** Refits 5-fold hospital-grouped recalibrator inside all 500 bootstrap draws; explicitly separates positive 25%–35% net benefit under 17-hospital local intercept updating from slightly negative zero-local-data unseen-hospital transport.
- **M2 terminology & measured-`SIG_full` sensitivity (`V60_MEASURED_SIG_FULL_PREDICTION.csv`):** Explicitly labels M2 as the expanded 7-analyte physicochemical panel and reports complete-case measured-`SIG_full` external validation (`Table S9f`).
- **Real-time 24-h availability (`V60_STORETIME_REALTIME_SENS.csv`):** Verifies invariant acidemia aORs under `storetime <= 24 h` (MIMIC-IV), `labresultrevisedoffset <= 24 h` (eICU-CRD), and strict chronological `0 <= labresultoffset < 1440 min` with `labresultoffset <= labresultrevisedoffset <= 1440 min` (`Table S10b`).
