import os
#!/usr/bin/env python3
"""
Paper 1 v5.8 B-Grade Strengthening (`scripts/12_hospital_grouped_oof_recalibration.py`):
5-Fold Hospital-Grouped Out-of-Fold (Leave-Hospitals-Out) Pooled Recalibration & DCA.

Eliminates any concern of within-hospital leakage in pooled OOF recalibration by
strictly partitioning eICU-CRD hospitals into 5 event-balanced folds using
StratifiedGroupKFold(n_splits=5) grouped on `hospitalid`, ensuring ZERO stays from
the same hospital ever appear in both training and validation folds!

Outputs (strictly additive):
  - results/V58_HOSP_GROUPED_OOF_RECALIBRATION.csv
  - results/V58_HOSP_GROUPED_OOF_DCA.csv
"""
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

V4 = Path(os.environ.get("PAPER1_ROOT", ".")) / "revision_v4_mechanism"
RES = V4 / "results"

spec = importlib.util.spec_from_file_location("v57_mod", V4 / "scripts" / "09_recalibration_dca_and_ph_ipw.py")
m09 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m09)


def hospital_grouped_oof_recalibrate(y, p, hosp_ids, n_splits=5):
    """5-fold StratifiedGroupKFold grouped strictly by hospitalid (zero hospital overlap)."""
    y = np.asarray(y, dtype=int)
    lp = m09.safe_logit(p)
    g = np.asarray(hosp_ids)
    n_uniq_g = len(np.unique(g))
    k_use = min(n_splits, n_uniq_g)
    p_int = np.zeros(len(y), dtype=float)
    p_log = np.zeros(len(y), dtype=float)

    sgkf = StratifiedGroupKFold(n_splits=k_use)
    for fold_i, (tr, te) in enumerate(sgkf.split(np.zeros(len(y)), y, groups=g)):
        assert len(set(g[tr]).intersection(set(g[te]))) == 0, "Hospital overlap detected!"
        # 1-param intercept-only
        f_int = sm.GLM(y[tr], np.ones((len(tr), 1)), family=sm.families.Binomial(), offset=lp[tr]).fit()
        p_int[te] = m09.safe_expit(float(f_int.params[0]) + lp[te])
        # 2-param logistic
        f_log = sm.GLM(y[tr], sm.add_constant(lp[tr]), family=sm.families.Binomial()).fit()
        p_log[te] = m09.safe_expit(float(f_log.params[0]) + float(f_log.params[1]) * lp[te])
    return p_int, p_log


def main():
    print("=== [v6.0] 5-Fold Hospital-Grouped (Leave-Hospitals-Out) OOF Recalibration & Refit-Bootstrap DCA ===", flush=True)
    params = m09.load_locked_params()
    m_df, _ = m09.load_merged("mimic", params)
    e_df, _ = m09.load_merged("eicu", params)

    m_all = m_df[m_df["post24_valid_cam"] == 1].copy().reset_index(drop=True)
    e_all = e_df[e_df["post24_valid_cam"] == 1].copy().reset_index(drop=True)
    for dd in (m_all, e_all):
        dd["obs_ph"] = dd["ph_last_24h"].notna()
    frozen_meds = {c: float(m_all[c].median()) for c in m09.IMP_ALL}
    for dd in (m_all, e_all):
        for c in m09.IMP_ALL:
            dd[c + "_imp"] = dd[c].fillna(frozen_meds[c])

    ym = m_all["evaluable_delirium"].astype(int).values
    ye = e_all["evaluable_delirium"].astype(int).values

    CORE_SPECS = [
        ("M0_Clinical_Landmark", m09.LM_IMP),
        ("M1_Clin_Plus_Routine_pHLacBUN", m09.LM_IMP + m09.ROUT_IMP),
        ("M2_Clin_Plus_7AnalytePanel_NoMiss", m09.LM_IMP + m09.STEW_IMP),
    ]
    pe_frozen = {}
    for mnm, cols in CORE_SPECS:
        fit = sm.Logit(ym, sm.add_constant(m_all[cols].astype(float))).fit(disp=False)
        pe_frozen[mnm] = fit.predict(sm.add_constant(e_all[cols].astype(float), has_constant="add")).values

    SUBSETS = [
        ("1_All_Retested_eICU", np.ones(len(e_all), dtype=bool)),
        ("4_Observed_BloodGas_pH_Subset", e_all["obs_ph"].values),
    ]
    rec_rows = []
    dca_rows = []
    pts_key = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35]

    for sub_lbl, smask in SUBSETS:
        idx = np.where(smask)[0]
        ys = ye[idx]
        hs = e_all["hospitalid"].values[idx]
        uh = np.unique(hs)
        hmap = {h: np.where(hs == h)[0] for h in uh}
        prev = float(ys.mean())

        preds = {}
        for mnm, _ in CORE_SPECS:
            p0 = pe_frozen[mnm][idx]
            p_int, p_log = hospital_grouped_oof_recalibrate(ys, p0, hs, n_splits=5)
            preds[(mnm, "Frozen")] = p0
            preds[(mnm, "HospGrouped_Intercept_OOF")] = p_int
            preds[(mnm, "HospGrouped_Logistic_OOF")] = p_log

        # Pre-generate 500 hospital-cluster bootstrap draws AND refit 5-fold hospital-grouped
        # recalibrators INSIDE EVERY SINGLE DRAW (all resampled copies of the same hospital
        # stay strictly in the SAME fold -> zero cross-fold hospital leakage!).
        rng = np.random.default_rng(20261125)
        boot_refit = []  # list of (yb, {mnm: (p0_b, p_int_b, p_log_b)}, bi)
        for _ in range(500):
            chosen_h = rng.choice(uh, size=len(uh), replace=True)
            bi = np.concatenate([hmap[h] for h in chosen_h])
            yb = ys[bi]
            hb = hs[bi]
            if yb.sum() < 15 or len(np.unique(hb)) < 5:
                continue
            try:
                bmod = {}
                for mnm, _ in CORE_SPECS:
                    p0_b = preds[(mnm, "Frozen")][bi]
                    pi_b, pl_b = hospital_grouped_oof_recalibrate(yb, p0_b, hb, n_splits=5)
                    bmod[mnm] = (p0_b, pi_b, pl_b)
                boot_refit.append((yb, bmod, bi))
            except Exception:
                continue
        n_boot_ok = len(boot_refit)
        print(f"  {sub_lbl}: {n_boot_ok}/500 full-refit hospital-cluster bootstraps converged.", flush=True)

        for mnm, _ in CORE_SPECS:
            p0 = preds[(mnm, "Frozen")]
            for strat_idx, strat in enumerate(["Frozen", "HospGrouped_Intercept_OOF", "HospGrouped_Logistic_OOF"]):
                p_use = preds[(mnm, strat)]
                auc = float(roc_auc_score(ys, p_use))
                br = float(brier_score_loss(ys, p_use))
                ipa = m09.scaled_brier_pct(ys, p_use)
                citl, sl = m09.cal_metrics(ys, p_use)
                ece, tp, to = m09.ece_decile(ys, p_use, n_bins=10)

                d_br_refit = []
                d_br_fixed = []
                for yb, bmod, bi in boot_refit:
                    p0_b = bmod[mnm][0]
                    pu_b = bmod[mnm][strat_idx]
                    d_br_refit.append(float(brier_score_loss(yb, pu_b) - brier_score_loss(yb, p0_b)))
                    d_br_fixed.append(float(brier_score_loss(yb, p_use[bi]) - brier_score_loss(yb, p0[bi])))

                rec_rows.append({
                    "eval_subset": sub_lbl,
                    "model": mnm,
                    "strategy": strat,
                    "eicu_n": len(ys),
                    "eicu_events": int(ys.sum()),
                    "eicu_hospitals": len(uh),
                    "boot_refit_ok": n_boot_ok,
                    "AUROC": round(auc, 4),
                    "Brier": round(br, 5),
                    "dBrier_vs_Frozen": round(br - float(brier_score_loss(ys, p0)), 5),
                    "dBrier_vs_Frozen_lo": round(float(np.percentile(d_br_refit, 2.5)), 5),
                    "dBrier_vs_Frozen_hi": round(float(np.percentile(d_br_refit, 97.5)), 5),
                    "dBrier_vs_Frozen_fixed_lo": round(float(np.percentile(d_br_fixed, 2.5)), 5),
                    "dBrier_vs_Frozen_fixed_hi": round(float(np.percentile(d_br_fixed, 97.5)), 5),
                    "Scaled_Brier_IPA_pct": round(ipa, 2),
                    "CITL": round(citl, 3),
                    "Slope": round(sl, 3),
                    "Decile_ECE_pp": round(100.0 * ece, 2),
                    "TopDecile_Pred_pct": round(tp, 2),
                    "TopDecile_Obs_pct": round(to, 2),
                })

        for pt in pts_key:
            nb_all = prev - (1.0 - prev) * (pt / (1.0 - pt))
            for mnm, _ in CORE_SPECS:
                p_cur = preds[(mnm, "HospGrouped_Logistic_OOF")]
                p_m0 = preds[("M0_Clinical_Landmark", "HospGrouped_Logistic_OOF")]
                p_m1 = preds[("M1_Clin_Plus_Routine_pHLacBUN", "HospGrouped_Logistic_OOF")]
                p_frz = preds[(mnm, "Frozen")]

                nb_pt = m09.net_benefit(ys, p_cur, pt)
                dm0_pt = nb_pt - m09.net_benefit(ys, p_m0, pt)
                dm1_pt = nb_pt - m09.net_benefit(ys, p_m1, pt)
                dfrz_pt = nb_pt - m09.net_benefit(ys, p_frz, pt)

                b_nb_r, b_dm0_r, b_dm1_r, b_dfrz_r = [], [], [], []
                b_dm0_f, b_dm1_f = [], []
                for yb, bmod, bi in boot_refit:
                    # Full-refit bootstrap (recalibrator refitted inside draw)
                    vr = m09.net_benefit(yb, bmod[mnm][2], pt)
                    b_nb_r.append(vr)
                    b_dm0_r.append(vr - m09.net_benefit(yb, bmod["M0_Clinical_Landmark"][2], pt))
                    b_dm1_r.append(vr - m09.net_benefit(yb, bmod["M1_Clin_Plus_Routine_pHLacBUN"][2], pt))
                    b_dfrz_r.append(vr - m09.net_benefit(yb, bmod[mnm][0], pt))
                    # Fixed-OOF bootstrap (reported solely for sensitivity comparison)
                    vf = m09.net_benefit(yb, p_cur[bi], pt)
                    b_dm0_f.append(vf - m09.net_benefit(yb, p_m0[bi], pt))
                    b_dm1_f.append(vf - m09.net_benefit(yb, p_m1[bi], pt))

                dca_rows.append({
                    "eval_subset": sub_lbl,
                    "pt_pct": int(round(100 * pt)),
                    "model": mnm + "_HospGrouped_OOF",
                    "boot_refit_ok": n_boot_ok,
                    "NB_Treat_All": round(nb_all, 5),
                    "NB": round(nb_pt, 5),
                    "NB_refit_lo": round(float(np.percentile(b_nb_r, 2.5)), 5),
                    "NB_refit_hi": round(float(np.percentile(b_nb_r, 97.5)), 5),
                    "dNB_vs_M0": round(dm0_pt, 5),
                    "dNB_vs_M0_lo": round(float(np.percentile(b_dm0_r, 2.5)), 5),
                    "dNB_vs_M0_hi": round(float(np.percentile(b_dm0_r, 97.5)), 5),
                    "dNB_vs_M0_fixed_lo": round(float(np.percentile(b_dm0_f, 2.5)), 5),
                    "dNB_vs_M0_fixed_hi": round(float(np.percentile(b_dm0_f, 97.5)), 5),
                    "dNB_vs_M1": round(dm1_pt, 5),
                    "dNB_vs_M1_lo": round(float(np.percentile(b_dm1_r, 2.5)), 5),
                    "dNB_vs_M1_hi": round(float(np.percentile(b_dm1_r, 97.5)), 5),
                    "dNB_vs_M1_fixed_lo": round(float(np.percentile(b_dm1_f, 2.5)), 5),
                    "dNB_vs_M1_fixed_hi": round(float(np.percentile(b_dm1_f, 97.5)), 5),
                    "dNB_vs_Frozen": round(dfrz_pt, 5),
                    "dNB_vs_Frozen_lo": round(float(np.percentile(b_dfrz_r, 2.5)), 5),
                    "dNB_vs_Frozen_hi": round(float(np.percentile(b_dfrz_r, 97.5)), 5),
                    "Net_TP_per1000_vs_M0": round(1000.0 * dm0_pt, 2),
                })

    rec_df = pd.DataFrame(rec_rows)
    dca_df = pd.DataFrame(dca_rows)
    rec_df.to_csv(RES / "V58_HOSP_GROUPED_OOF_RECALIBRATION.csv", index=False)
    dca_df.to_csv(RES / "V58_HOSP_GROUPED_OOF_DCA.csv", index=False)

    print("\nHospital-Grouped (Leave-Hospitals-Out) 5-Fold OOF Recalibration:", flush=True)
    print(rec_df[[
        "eval_subset", "model", "strategy", "Brier", "dBrier_vs_Frozen",
        "dBrier_vs_Frozen_lo", "dBrier_vs_Frozen_hi", "CITL", "Slope", "TopDecile_Pred_pct", "TopDecile_Obs_pct"
    ]].to_string(index=False), flush=True)

    print("\nHospital-Grouped OOF DCA (pt = 15%, 20%, 25%, 30%, 35%; FULL-REFIT CIs):", flush=True)
    print(dca_df[dca_df["pt_pct"].isin([15, 20, 25, 30, 35])][[
        "eval_subset", "pt_pct", "model", "NB", "dNB_vs_M0", "dNB_vs_M0_lo", "dNB_vs_M0_hi", "dNB_vs_Frozen"
    ]].to_string(index=False), flush=True)
    print("\n=== v6.0 HOSPITAL-GROUPED OOF (FULL-REFIT BOOTSTRAP) COMPLETED ===", flush=True)


if __name__ == "__main__":
    main()
