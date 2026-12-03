import os
#!/usr/bin/env python3
"""
Generate ESM Figure S4 for Paper 1 v6.0 (`scripts/10_generate_v57_figure_s4.py`):
  Panel a: Pooled Out-of-Fold Recalibration Deciles (all eICU retested stays) + 17-Hospital Local Update Box
  Panel b: Decision Curve Analysis (pt 5%-35%) — All eICU Retested Stays (Frozen, Unseen-Hospital OOF, & 17-Hospital Local Intercept)
  Panel c: Decision Curve Analysis (pt 5%-35%) — Measured-pH eICU Subset (35 Hospitals)
  Panel d: IPW-of-pH-Testing Selection-Bias Sensitivity Forest Plot (200 Full-Pipeline Bootstraps) & SMD Balance (marginal + doubly-observed joint)

100% CSV-driven from locked v6.0 results. Zero hardcoded cohort denominators.
Outputs 300 DPI PNG + Type-42 vector PDF.
"""
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, NullLocator

V4 = Path(os.environ.get("PAPER1_ROOT", ".")) / "revision_v4_mechanism"
RES = V4 / "results"
FIG = V4 / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.fontsize": 6.9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_M = "#1b5e63"      # MIMIC teal
C_E = "#c45125"      # eICU coral
C_M0 = "#5f6c7b"     # M0 slate
C_M1 = "#1b7862"     # M1 emerald/teal
C_M2 = "#7b3f8c"     # M2 plum
C_LOC = "#d97706"    # 17-hospital local intercept amber
C_ALL = "#999999"


def rhu(val, nd=1):
    q = Decimal("1" if nd == 0 else "0." + "0" * (nd - 1) + "1")
    return f"{Decimal(str(float(val))).quantize(q, rounding=ROUND_HALF_UP):f}"


def ptag(ax, lbl, x=-0.12, y=1.05):
    ax.text(x, y, lbl, transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom", ha="left", color="#111111")


def main():
    fun = pd.read_csv(RES / "V57_COHORT_FUNNEL_AND_TABLE1_DENOMS.csv").set_index("database")
    rec = pd.read_csv(RES / "V57_LOCAL_RECALIBRATION_SUMMARY.csv")
    dec = pd.read_csv(RES / "V57_LOCAL_RECALIBRATION_DECILES.csv")
    h17 = pd.read_csv(RES / "V57_HOSPITAL_RECALIBRATION_17H.csv")
    loc_dca = pd.read_csv(RES / "V60_LOCAL_HOSP_DCA.csv")
    dca = pd.read_csv(RES / "V57_DCA_CURVES.csv")
    dcab = pd.read_csv(RES / "V57_DCA_BOOTSTRAP_SUMMARY.csv")
    hg_dca = pd.read_csv(RES / "V58_HOSP_GROUPED_OOF_DCA.csv")
    ph_ipw = pd.read_csv(RES / "V57_IPW_PH_TESTING_SENS.csv")
    m2_can = pd.read_csv(RES / "V4_M2_STEWART_FIVE_AXIS_DECOMPOSITION.csv")
    m1e_can = pd.read_csv(RES / "V41_M1e_PH_WITHIN_SUBSET_AND_ARTERIAL_SENS.csv")
    g36_st = pd.read_csv(RES / "V61_G36_JOINT_BIAS_STRESS_TEST.csv")

    n_e_ret = int(fun.loc["eICU_CRD", "retested_n"])
    n_e_elg = int(fun.loc["eICU_CRD", "eligible_n"])
    n_e_ph = int(fun.loc["eICU_CRD", "measured_ph_retested_n"])
    n_m_elg = int(fun.loc["MIMIC_IV", "eligible_n"])
    n_m_ph = int(fun.loc["MIMIC_IV", "measured_ph_retested_n"])
    prev_e_all = 100.0 * float(fun.loc["eICU_CRD", "delirium_events_n"]) / n_e_ret
    prev_e_ph = 100.0 * float(fun.loc["eICU_CRD", "measured_ph_delirium_n"]) / n_e_ph

    fig = plt.figure(figsize=(14.8, 9.8), facecolor="white")
    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.44, width_ratios=[1.0, 1.08], height_ratios=[1.0, 1.02])

    # ==========================================================================
    # PANEL A: External Calibration Before vs After OOF Logistic Recalibration
    # ==========================================================================
    ax = fig.add_subplot(gs[0, 0])
    ptag(ax, "a", x=-0.11, y=1.04)
    ax.plot([0, 47], [0, 47], color="#333333", ls=":", lw=1.0, label="Perfect calibration")

    r_m1_f = rec[(rec["eval_subset"] == "1_All_Retested_eICU") & (rec["model"] == "M1_Clin_Plus_Routine_pHLacBUN") & (rec["strategy"] == "Frozen")].iloc[0]
    r_m1_o = rec[(rec["eval_subset"] == "1_All_Retested_eICU") & (rec["model"] == "M1_Clin_Plus_Routine_pHLacBUN") & (rec["strategy"] == "Pooled_Logistic_OOF")].iloc[0]
    r_m2_f = rec[(rec["eval_subset"] == "1_All_Retested_eICU") & (rec["model"] == "M2_Clin_Plus_StewartValues_NoMiss") & (rec["strategy"] == "Frozen")].iloc[0]
    r_m2_o = rec[(rec["eval_subset"] == "1_All_Retested_eICU") & (rec["model"] == "M2_Clin_Plus_StewartValues_NoMiss") & (rec["strategy"] == "Pooled_Logistic_OOF")].iloc[0]

    plot_specs = [
        ("M1_Clin_Plus_Routine_pHLacBUN", "Frozen", C_M1, "--", "o", 0.55, f"M1 (pH+Lac+BUN) frozen (slope {rhu(r_m1_f['Slope'],2)})"),
        ("M1_Clin_Plus_Routine_pHLacBUN", "Pooled_Logistic_OOF", C_M1, "-", "o", 0.98, f"M1 OOF recalibrated (slope {rhu(r_m1_o['Slope'],2)})"),
        ("M2_Clin_Plus_StewartValues_NoMiss", "Frozen", C_M2, "--", "s", 0.55, f"M2 (7-analyte panel) frozen (slope {rhu(r_m2_f['Slope'],2)})"),
        ("M2_Clin_Plus_StewartValues_NoMiss", "Pooled_Logistic_OOF", C_M2, "-", "s", 0.98, f"M2 OOF recalibrated (slope {rhu(r_m2_o['Slope'],2)})"),
    ]
    for mod, st, col, ls, mk, al, lbl in plot_specs:
        sub = dec[(dec["model"] == mod) & (dec["strategy"] == st)].sort_values("decile")
        ax.plot(sub["pred_mean_pct"], sub["obs_mean_pct"], color=col, ls=ls, marker=mk,
                ms=4.3, lw=1.55 if ls == "-" else 1.25, alpha=al, label=lbl)

    m2_frz_top = dec[(dec["model"] == "M2_Clin_Plus_StewartValues_NoMiss") & (dec["strategy"] == "Frozen")].iloc[-1]
    m2_rec_top = dec[(dec["model"] == "M2_Clin_Plus_StewartValues_NoMiss") & (dec["strategy"] == "Pooled_Logistic_OOF")].iloc[-1]
    ax.annotate(
        f"M2 top decile:\n{rhu(m2_frz_top['pred_mean_pct'],1)}% → {rhu(m2_rec_top['pred_mean_pct'],1)}%\n(obs {rhu(m2_rec_top['obs_mean_pct'],1)}%)",
        xy=(m2_rec_top["pred_mean_pct"] + 0.6, m2_rec_top["obs_mean_pct"] - 0.5),
        xytext=(31.0, 12.2),
        fontsize=7.2, fontweight="bold", color=C_M2,
        bbox=dict(boxstyle="round,pad=0.3", fc="#f9f4fb", ec=C_M2, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_M2, lw=1.1, connectionstyle="arc3,rad=-0.15"),
    )

    m1_17_f = h17[(h17["model"] == "M1_Clin_Plus_Routine_pHLacBUN") & (h17["strategy"] == "Frozen")].iloc[0]
    m1_17_i = h17[(h17["model"] == "M1_Clin_Plus_Routine_pHLacBUN") & (h17["strategy"] == "Local_Intercept_OOF")].iloc[0]
    m2_17_i = h17[(h17["model"] == "M2_Clin_Plus_StewartValues_NoMiss") & (h17["strategy"] == "Local_Intercept_OOF")].iloc[0]
    n_h17 = int(m1_17_i["n_hospitals"])
    n_s17 = int(m1_17_i["total_stays_17h"])
    citl_f = str(m1_17_f["hosp_absCITL_med_iqr"]).split(" ")[0]
    citl_i = str(m1_17_i["hosp_absCITL_med_iqr"]).split(" ")[0]
    badge_txt = (
        f"{n_h17}-Hospital OOF Local Intercept Update (n = {n_s17:,}):\n"
        f"• M1 median |CITL|: {citl_f} → {citl_i} (Brier ↓ in {int(m1_17_i['n_hosp_brier_improved_vs_frozen'])}/{n_h17} hosp)\n"
        f"• M1 pooled slope: {rhu(m1_17_f['pooled17_Slope'],2)} → {rhu(m1_17_i['pooled17_Slope'],2)}; "
        f"M2 Brier ↓ in {int(m2_17_i['n_hosp_brier_improved_vs_frozen'])}/{n_h17} hosp"
    )
    ax.text(0.03, 0.97, badge_txt, transform=ax.transAxes, va="top", ha="left", fontsize=6.9,
            color="#1b2a34", bbox=dict(boxstyle="round,pad=0.35", fc="#f1f7f8", ec="#8eb5be", lw=0.8))

    ax.set_xlim(0, 48)
    ax.set_ylim(0, 36)
    ax.set_xlabel("Predicted 7-day delirium probability (%)")
    ax.set_ylabel("Observed 7-day delirium incidence (%)")
    ax.set_title(f"External calibration before vs after OOF recalibration (n = {n_e_ret:,})", loc="left", pad=8)
    ax.legend(frameon=False, loc="lower right", fontsize=6.9)
    ax.grid(alpha=0.22, lw=0.6)

    # ==========================================================================
    # PANEL B: Decision Curve Analysis (pt 5%-35%) — All eICU Retested Stays
    #          Explicitly contrasts Frozen vs Unseen-Hospital OOF vs 17H Local Update
    # ==========================================================================
    ax = fig.add_subplot(gs[0, 1])
    ptag(ax, "b", x=-0.11, y=1.04)
    d_all = dca[(dca["eval_subset"] == "1_All_Retested_eICU") & (dca["pt"] <= 0.351)].copy()
    x_pt = d_all["pt"] * 100.0

    ax.axhline(0.0, color="#222222", lw=0.95, ls="-", label="Treat none")
    ax.plot(x_pt, d_all["NB_Treat_All"], color=C_ALL, lw=1.1, ls=":", label=f"Treat all (prev {prev_e_all:.1f}%)")
    ax.plot(x_pt, d_all["NB_M0_Recal_OOF"], color=C_M0, lw=1.35, ls="-", label="M0 clinical (pooled OOF)")
    ax.plot(x_pt, d_all["NB_M1_Frozen"], color=C_M1, lw=1.15, ls="--", alpha=0.65, label="M1 pH+Lac+BUN (frozen)")
    ax.plot(x_pt, d_all["NB_M1_Recal_OOF"], color=C_M1, lw=1.75, ls="-", label="M1 pH+Lac+BUN (pooled OOF)")
    ax.plot(x_pt, d_all["NB_M2_Recal_OOF"], color=C_M2, lw=1.65, ls="-", label="M2 7-analyte panel (pooled OOF)")

    # Overlay 17-hospital local intercept updating M1 (positive at 25%-35%) vs leave-hospitals-out M1 (negative at 25%-35%)
    loc_m1 = loc_dca[(loc_dca["model"] == "M1_Clin_Plus_Routine_pHLacBUN") & (loc_dca["strategy"] == "Local_Intercept_OOF")].sort_values("pt_pct")
    hg_m1 = hg_dca[(hg_dca["eval_subset"] == "1_All_Retested_eICU") & (hg_dca["model"] == "M1_Clin_Plus_Routine_pHLacBUN_HospGrouped_OOF")].sort_values("pt_pct")
    ax.plot(loc_m1["pt_pct"], loc_m1["NB"], color=C_LOC, lw=1.6, ls="-.", marker="^", ms=4.2,
            label=f"M1 {n_h17}-hosp local intercept (n={n_s17:,})")
    ax.plot(hg_m1["pt_pct"], hg_m1["NB"], color="#2563eb", lw=1.3, ls=":", marker="d", ms=3.8,
            label="M1 leave-hospitals-out OOF")

    ax.axvspan(25.0, 35.0, color="#fcebe6", alpha=0.50, zorder=0)
    ax.text(30.0, 0.025, "pt ≥ 25%:\n17H local intercept > 0;\nunseen-hosp OOF < 0", ha="center", va="top",
            fontsize=6.6, color="#9e3015", fontweight="bold")

    r20 = dcab[(dcab["eval_subset"] == "1_All_Retested_eICU") & (dcab["pt_pct"] == 20) & (dcab["model"] == "M1_Recal_OOF")].iloc[0]
    hg20 = hg_dca[(hg_dca["eval_subset"] == "1_All_Retested_eICU") & (hg_dca["pt_pct"] == 20) & (hg_dca["model"] == "M1_Clin_Plus_Routine_pHLacBUN_HospGrouped_OOF")].iloc[0]
    ax.annotate(
        f"pt = 20% (M1 vs M0):\nPooled: +{rhu(r20['Net_TP_per1000_vs_M0'],1)} TP/1,000\n"
        f"Unseen-hosp: +{rhu(hg20['Net_TP_per1000_vs_M0'],1)} (refit CI crosses 0)",
        xy=(20.0, r20["NB"] + 0.0005), xytext=(11.8, 0.036),
        fontsize=6.4, color=C_M1, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="#eef8f5", ec=C_M1, lw=0.75),
        arrowprops=dict(arrowstyle="->", color=C_M1, lw=1.0),
    )

    ax.set_xlim(5, 35)
    ax.set_ylim(-0.015, 0.076)
    ax.set_xlabel("Decision threshold probability, pt (%)")
    ax.set_ylabel("Net benefit")
    ax.set_title(f"Decision curve analysis (5%–35%): all {n_e_ret:,} eICU stays", loc="left", pad=8)
    ax.legend(frameon=False, loc="upper right", fontsize=6.4, ncol=1)
    ax.grid(alpha=0.22, lw=0.6)

    # ==========================================================================
    # PANEL C: Decision Curve Analysis (pt 5%-35%) — Measured-pH Subset
    # ==========================================================================
    ax = fig.add_subplot(gs[1, 0])
    ptag(ax, "c", x=-0.11, y=1.04)
    d_ph = dca[(dca["eval_subset"] == "4_Observed_BloodGas_pH_Subset") & (dca["pt"] <= 0.351)].copy()
    x_pt = d_ph["pt"] * 100.0

    ax.axhline(0.0, color="#222222", lw=0.95, ls="-", label="Treat none")
    ax.plot(x_pt, d_ph["NB_Treat_All"], color=C_ALL, lw=1.1, ls=":", label=f"Treat all (prev {prev_e_ph:.1f}%)")
    ax.plot(x_pt, d_ph["NB_M0_Frozen"], color=C_M0, lw=1.15, ls="--", alpha=0.65, label="M0 clinical (frozen)")
    ax.plot(x_pt, d_ph["NB_M0_Recal_OOF"], color=C_M0, lw=1.5, ls="-", label="M0 clinical (pooled OOF)")
    ax.plot(x_pt, d_ph["NB_M1_Recal_OOF"], color=C_M1, lw=1.9, ls="-", label="M1 pH+Lac+BUN (pooled OOF)")
    ax.plot(x_pt, d_ph["NB_M2_Recal_OOF"], color=C_M2, lw=1.9, ls="-", label="M2 7-analyte panel (pooled OOF)")

    r15_m1 = dcab[(dcab["eval_subset"] == "4_Observed_BloodGas_pH_Subset") & (dcab["pt_pct"] == 15) & (dcab["model"] == "M1_Recal_OOF")].iloc[0]
    r15_m2 = dcab[(dcab["eval_subset"] == "4_Observed_BloodGas_pH_Subset") & (dcab["pt_pct"] == 15) & (dcab["model"] == "M2_Recal_OOF")].iloc[0]
    hg15 = hg_dca[(hg_dca["eval_subset"] == "4_Observed_BloodGas_pH_Subset") & (hg_dca["pt_pct"] == 15) & (hg_dca["model"] == "M1_Clin_Plus_Routine_pHLacBUN_HospGrouped_OOF")].iloc[0]
    ax.annotate(
        f"pt = 15% (measured-pH):\nM1 vs M0 pooled: +{rhu(r15_m1['Net_TP_per1000_vs_M0'],1)} TP/1,000\n"
        f"Unseen-hosp: +{rhu(hg15['Net_TP_per1000_vs_M0'],1)} (refit CI crosses 0)\n"
        f"M2 vs M1: {((r15_m2['NB']-r15_m1['NB'])*1000):+.1f} (CI crosses 0)",
        xy=(15.0, r15_m1["NB"]), xytext=(19.2, 0.048),
        fontsize=6.8, color="#145848", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#eef8f5", ec=C_M1, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_M1, lw=1.05),
    )

    ax.set_xlim(5, 35)
    ax.set_ylim(-0.025, 0.150)
    ax.set_xlabel("Decision threshold probability, pt (%)")
    ax.set_ylabel("Net benefit")
    ax.set_title(f"Decision curve analysis (5%–35%): measured-pH subset (n = {n_e_ph:,})", loc="left", pad=8)
    ax.legend(frameon=False, loc="upper right", fontsize=6.7)
    ax.grid(alpha=0.22, lw=0.6)

    # ==========================================================================
    # PANEL D: IPW-of-pH-Testing Selection-Bias Sensitivity Forest Plot
    # ==========================================================================
    ax = fig.add_subplot(gs[1, 1])
    ptag(ax, "d", x=-0.16, y=1.04)

    m_prim = m2_can[(m2_can["database"] == "MIMIC_IV") & (m2_can["model_block"] == "Single_Axis") & (m2_can["variable"] == "acidemia_ph735")].iloc[0]
    e_prim = m2_can[(m2_can["database"] == "eICU_CRD") & (m2_can["model_block"] == "Single_Axis") & (m2_can["variable"] == "acidemia_ph735")].iloc[0]
    m_clip = ph_ipw[(ph_ipw["database"] == "MIMIC_IV") & (ph_ipw["spec"] == "IPOW_x_IPW_pH_Clipped1_99") & (ph_ipw["exposure"] == "acidemia_ph735")].iloc[0]
    e_clip = ph_ipw[(ph_ipw["database"] == "eICU_CRD") & (ph_ipw["spec"] == "IPOW_x_IPW_pH_ClinicalProp_42H_Clip1_99") & (ph_ipw["exposure"] == "acidemia_ph735")].iloc[0]
    m_sev  = ph_ipw[(ph_ipw["database"] == "MIMIC_IV") & (ph_ipw["spec"] == "IPOW_x_IPW_pH_SevAug_Clip1_99") & (ph_ipw["exposure"] == "acidemia_ph735")].iloc[0]
    e_sev42 = ph_ipw[(ph_ipw["database"] == "eICU_CRD") & (ph_ipw["spec"] == "IPOW_x_IPW_pH_SevAug_42H_Clip1_99") & (ph_ipw["exposure"] == "acidemia_ph735")].iloc[0]
    e_sev35 = ph_ipw[(ph_ipw["database"] == "eICU_CRD") & (ph_ipw["spec"] == "IPOW_x_IPW_pH_SevAug_HospFE_35H_Clip1_99") & (ph_ipw["exposure"] == "acidemia_ph735")].iloc[0]
    m_s3   = g36_st[(g36_st["database"] == "MIMIC_IV") & (g36_st["exposure"] == "acidemia_ph735") & (g36_st["stress_spec"] == "S3_JOINT_FullBias_IPOW")].iloc[0]
    e_s3   = g36_st[(g36_st["database"] == "eICU_CRD") & (g36_st["exposure"] == "acidemia_ph735") & (g36_st["stress_spec"] == "S3_JOINT_FullBias_IPOW")].iloc[0]
    m_s4   = g36_st[(g36_st["database"] == "MIMIC_IV") & (g36_st["exposure"] == "acidemia_ph735") & (g36_st["stress_spec"] == "S4_ULTRA_OverAdj_APACHE_SOFA")].iloc[0]
    e_s4   = g36_st[(g36_st["database"] == "eICU_CRD") & (g36_st["exposure"] == "acidemia_ph735") & (g36_st["stress_spec"] == "S4_ULTRA_OverAdj_APACHE_SOFA")].iloc[0]
    e_art  = g36_st[(g36_st["database"] == "eICU_CRD") & (g36_st["exposure"] == "acidemia_ph735") & (g36_st["stress_spec"] == "S3_JOINT_LikelyArterial_PaO2ge60")].iloc[0]

    def _norm(r):
        return {"aOR": float(r["aOR"]), "aOR_lo": float(r["aOR_lo"] if "aOR_lo" in r else r["lo"]), "aOR_hi": float(r["aOR_hi"] if "aOR_hi" in r else r["hi"])}

    forest_rows = [
        ("Primary IPOW\n(clean comorbs)",          _norm(m_prim), _norm(e_prim)),
        ("21-cov IPOW×IPW-pH\n(clipped 1–99%)",    _norm(m_clip), _norm(e_clip)),
        ("Non-BG Sev-Aug IPW-pH\n(42H / MIMIC)",   _norm(m_sev),  _norm(e_sev42)),
        ("Non-BG Sev-Aug IPW-pH\n(35H FE; non-BG <0.04)", None,    _norm(e_sev35)),
        ("Joint Stress S3\n(Strict Pre-t0+Sev)",   _norm(m_s3),   _norm(e_s3)),
        ("Ultra Stress S4\n(+SOFA/APACHE-IV)",     _norm(m_s4),   _norm(e_s4)),
        ("eICU PaO₂ ≥ 60\n(arterial proxy)",       None,          _norm(e_art)),
    ]

    ypos = np.arange(len(forest_rows))[::-1]
    X_COL = 4.25
    for idx, (lbl, rm, re_) in enumerate(forest_rows):
        y = ypos[idx]
        if rm is not None:
            ax.errorbar(rm["aOR"], y + 0.16,
                        xerr=[[rm["aOR"] - rm["aOR_lo"]], [rm["aOR_hi"] - rm["aOR"]]],
                        fmt="o", color=C_M, ms=4.8, lw=1.4, capsize=2.3,
                        label=f"MIMIC-IV (n = {n_m_ph:,} / {n_m_elg:,})" if idx == 0 else None)
            ax.text(X_COL, y + 0.16, f"{rhu(rm['aOR'],2)} ({rhu(rm['aOR_lo'],2)}–{rhu(rm['aOR_hi'],2)})",
                    va="center", ha="left", fontsize=6.7, color=C_M, fontweight="bold")
        if re_ is not None:
            off_e = -0.16 if rm is not None else 0.0
            ax.errorbar(re_["aOR"], y + off_e,
                        xerr=[[re_["aOR"] - re_["aOR_lo"]], [re_["aOR_hi"] - re_["aOR"]]],
                        fmt="s", color=C_E, ms=4.6, lw=1.4, capsize=2.3,
                        label=f"eICU-CRD (n = {n_e_ph:,} / {n_e_elg:,})" if idx == 0 else None)
            ax.text(X_COL, y + off_e, f"{rhu(re_['aOR'],2)} ({rhu(re_['aOR_lo'],2)}–{rhu(re_['aOR_hi'],2)})",
                    va="center", ha="left", fontsize=6.7, color=C_E, fontweight="bold")

    ax.axvline(1.0, color="#333333", ls="--", lw=0.9)
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks([0.85, 1.0, 1.5, 2.0, 3.0])
    ax.set_xticklabels(["0.85", "1.0", "1.5", "2.0", "3.0"])
    ax.set_xlim(0.84, 8.35)
    ax.set_ylim(-2.05, len(forest_rows) + 0.45)
    ax.set_yticks(ypos)
    ax.set_yticklabels([r[0] for r in forest_rows], fontsize=7.0)
    ax.set_xlabel("Adjusted OR for delirium (acidemia pH < 7.35; 150–200 full-pipeline boots)")
    ax.set_title("Severity-augmented IPW-pH & joint bias stress test", loc="left", pad=10)
    ax.text(X_COL, len(forest_rows) - 0.35, "aOR (95% CI)", fontsize=7.0, fontweight="bold", color="#222222")

    bal_txt = (
        "Pre-t0 Balance (excl. blood-gas pH/PaO₂/HCO₃⁻/AG/phenotypes; incl. unmodeled SOFA & APACHE-IV):\n"
        f"• MIMIC-IV (34 rows): max |SMD| {rhu(m_clip['max_abs_SMD_all_baseline_derived'],3)} (21-cov) → {m_sev['max_abs_SMD_all_baseline_derived']:.4f} (Sev-Aug; ESS {m_sev['joint_ESS_pct']:.1f}%)\n"
        f"• eICU-CRD (36 rows): max |SMD| {rhu(e_clip['max_abs_SMD_all_baseline_derived'],3)} (21-cov) → {rhu(e_sev42['max_abs_SMD_all_baseline_derived'],3)} (42H) / {rhu(e_sev35['max_abs_SMD_all_baseline_derived'],3)} (35H FE; all 34 non-BG <0.04)"
    )
    ax.text(0.02, 0.02, bal_txt, transform=ax.transAxes, va="bottom", ha="left", fontsize=6.4,
            color="#1b2a34", bbox=dict(boxstyle="round,pad=0.30", fc="#f6f8f9", ec="#9fb3bd", lw=0.75))
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.92,
              loc="upper left", bbox_to_anchor=(0.0, 1.005), ncol=2, fontsize=6.5, columnspacing=0.9)
    ax.grid(axis="x", alpha=0.22, lw=0.6)

    fig.savefig(FIG / "FigureS4_v57_Recalibration_DCA_and_pHIPW.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / "FigureS4_v57_Recalibration_DCA_and_pHIPW.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved v6.0 FigureS4_v57_Recalibration_DCA_and_pHIPW.{png,pdf}")


if __name__ == "__main__":
    main()
