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
    p_int = np.zeros(len(y), dtype=float)
    p_log = np.zeros(len(y), dtype=float)

    sgkf = StratifiedGroupKFold(n_splits=n_splits)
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
    print("=== [v5.8] 5-Fold Hospital-Grouped (Leave-Hospitals-Out) OOF Recalibration & DCA ===", flush=True)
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
        ("M2_Clin_Plus_StewartValues_NoMiss", m09.LM_IMP + m09.STEW_IMP),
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
    pts_key = [0.10, 0.15, 0.20, 0.25]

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

            for strat, p_use in [
                ("Frozen", p0),
                ("HospGrouped_Intercept_OOF", p_int),
                ("HospGrouped_Logistic_OOF", p_log),
            ]:
                auc = float(roc_auc_score(ys, p_use))
                br = float(brier_score_loss(ys, p_use))
                ipa = m09.scaled_brier_pct(ys, p_use)
                citl, sl = m09.cal_metrics(ys, p_use)
                ece, tp, to = m09.ece_decile(ys, p_use, n_bins=10)

                rng = np.random.default_rng(20261125)
                d_br_list = []
                for _ in range(500):
                    bi = np.concatenate([hmap[h] for h in rng.choice(uh, size=len(uh), replace=True)])
                    if ys[bi].sum() < 15:
                        continue
                    d_br_list.append(float(brier_score_loss(ys[bi], p_use[bi]) - brier_score_loss(ys[bi], p0[bi])))

                rec_rows.append({
                    "eval_subset": sub_lbl,
                    "model": mnm,
                    "strategy": strat,
                    "eicu_n": len(ys),
                    "eicu_events": int(ys.sum()),
                    "eicu_hospitals": len(uh),
                    "AUROC": round(auc, 4),
                    "Brier": round(br, 5),
                    "dBrier_vs_Frozen": round(br - float(brier_score_loss(ys, p0)), 5),
                    "dBrier_vs_Frozen_lo": round(float(np.percentile(d_br_list, 2.5)), 5),
                    "dBrier_vs_Frozen_hi": round(float(np.percentile(d_br_list, 97.5)), 5),
                    "Scaled_Brier_IPA_pct": round(ipa, 2),
                    "CITL": round(citl, 3),
                    "Slope": round(sl, 3),
                    "Decile_ECE_pp": round(100.0 * ece, 2),
                    "TopDecile_Pred_pct": round(tp, 2),
                    "TopDecile_Obs_pct": round(to, 2),
                })

        # 500 hospital-cluster bootstraps for Hospital-Grouped OOF DCA
        rng = np.random.default_rng(20261125)
        b_samples = []
        for _ in range(500):
            bi = np.concatenate([hmap[h] for h in rng.choice(uh, size=len(uh), replace=True)])
            if ys[bi].sum() >= 15:
                b_samples.append(bi)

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

                b_dm0, b_dm1, b_dfrz = [], [], []
                for bi in b_samples:
                    yb = ys[bi]
                    v = m09.net_benefit(yb, p_cur[bi], pt)
                    b_dm0.append(v - m09.net_benefit(yb, p_m0[bi], pt))
                    b_dm1.append(v - m09.net_benefit(yb, p_m1[bi], pt))
                    b_dfrz.append(v - m09.net_benefit(yb, p_frz[bi], pt))

                dca_rows.append({
                    "eval_subset": sub_lbl,
                    "pt_pct": int(round(100 * pt)),
                    "model": mnm + "_HospGrouped_OOF",
                    "NB_Treat_All": round(nb_all, 5),
                    "NB": round(nb_pt, 5),
                    "dNB_vs_M0": round(dm0_pt, 5),
                    "dNB_vs_M0_lo": round(float(np.percentile(b_dm0, 2.5)), 5),
                    "dNB_vs_M0_hi": round(float(np.percentile(b_dm0, 97.5)), 5),
                    "dNB_vs_M1": round(dm1_pt, 5),
                    "dNB_vs_M1_lo": round(float(np.percentile(b_dm1, 2.5)), 5),
                    "dNB_vs_M1_hi": round(float(np.percentile(b_dm1, 97.5)), 5),
                    "dNB_vs_Frozen": round(dfrz_pt, 5),
                    "Net_TP_per1000_vs_M0": round(1000.0 * dm0_pt, 2),
                })

    rec_df = pd.DataFrame(rec_rows)
    dca_df = pd.DataFrame(dca_rows)
    rec_df.to_csv(RES / "V58_HOSP_GROUPED_OOF_RECALIBRATION.csv", index=False)
    dca_df.to_csv(RES / "V58_HOSP_GROUPED_OOF_DCA.csv", index=False)

    print("\nHospital-Grouped (Leave-Hospitals-Out) 5-Fold OOF Recalibration:", flush=True)
    print(rec_df[[
        "eval_subset", "model", "strategy", "Brier", "dBrier_vs_Frozen",
        "CITL", "Slope", "Decile_ECE_pp", "TopDecile_Pred_pct", "TopDecile_Obs_pct"
    ]].to_string(index=False), flush=True)

    print("\nHospital-Grouped OOF DCA (pt = 15%, 20%, 25%):", flush=True)
    print(dca_df[dca_df["pt_pct"].isin([15, 20, 25])][[
        "eval_subset", "pt_pct", "model", "NB", "dNB_vs_M0", "dNB_vs_M0_lo", "dNB_vs_M0_hi", "dNB_vs_Frozen"
    ]].to_string(index=False), flush=True)
    print("\n=== v5.8 HOSPITAL-GROUPED OOF COMPLETED ===", flush=True)


if __name__ == "__main__":
    main()
