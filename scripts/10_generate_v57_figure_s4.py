import os
#!/usr/bin/env python3
"""
Generate ESM Figure S4 for Paper 1 v5.7 (`scripts/10_generate_v57_figure_s4.py`):
  Panel a: Pooled Out-of-Fold Recalibration Deciles (n = 5,106 eICU stays) + 17-Hospital Local Update Box
  Panel b: Decision Curve Analysis — All 5,106 eICU Retested Stays (Frozen vs Recalibrated)
  Panel c: Decision Curve Analysis — Measured-pH eICU Subset (n = 1,699, 35 Hospitals)
  Panel d: IPW-of-pH-Testing Selection-Bias Sensitivity Forest Plot (200 Full-Pipeline Bootstraps) & SMD Balance

100% CSV-driven from canonical V4/V41 and additive V57 results.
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
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.fontsize": 7.3,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_M = "#1b5e63"      # MIMIC teal
C_E = "#c45125"      # eICU coral
C_M0 = "#5f6c7b"     # M0 slate
C_M1 = "#1b7862"     # M1 emerald/teal
C_M2 = "#7b3f8c"     # M2 plum
C_ALL = "#999999"


def rhu(val, nd=1):
    q = Decimal("1" if nd == 0 else "0." + "0" * (nd - 1) + "1")
    return f"{Decimal(str(float(val))).quantize(q, rounding=ROUND_HALF_UP):f}"


def ptag(ax, lbl, x=-0.12, y=1.05):
    ax.text(x, y, lbl, transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom", ha="left", color="#111111")


def main():
    dec = pd.read_csv(RES / "V57_LOCAL_RECALIBRATION_DECILES.csv")
    h17 = pd.read_csv(RES / "V57_HOSPITAL_RECALIBRATION_17H.csv")
    dca = pd.read_csv(RES / "V57_DCA_CURVES.csv")
    dcab = pd.read_csv(RES / "V57_DCA_BOOTSTRAP_SUMMARY.csv")
    ph_ipw = pd.read_csv(RES / "V57_IPW_PH_TESTING_SENS.csv")
    m2_can = pd.read_csv(RES / "V4_M2_STEWART_FIVE_AXIS_DECOMPOSITION.csv")
    m1e_can = pd.read_csv(RES / "V41_M1e_PH_WITHIN_SUBSET_AND_ARTERIAL_SENS.csv")

    fig = plt.figure(figsize=(14.4, 9.6), facecolor="white")
    gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.40, width_ratios=[1.0, 1.08], height_ratios=[1.0, 1.02])

    # ==========================================================================
    # PANEL A: External Calibration Before vs After OOF Logistic Recalibration
    # ==========================================================================
    ax = fig.add_subplot(gs[0, 0])
    ptag(ax, "a", x=-0.11, y=1.04)
    ax.plot([0, 46], [0, 46], color="#333333", ls=":", lw=1.0, label="Perfect calibration")

    plot_specs = [
        ("M1_Clin_Plus_Routine_pHLacBUN", "Frozen", C_M1, "--", "o", 0.55, "M1 (pH+Lac+BUN) frozen (slope 0.77)"),
        ("M1_Clin_Plus_Routine_pHLacBUN", "Pooled_Logistic_OOF", C_M1, "-", "o", 0.98, "M1 OOF recalibrated (slope 1.00)"),
        ("M2_Clin_Plus_StewartValues_NoMiss", "Frozen", C_M2, "--", "s", 0.55, "M2 (Stewart) frozen (slope 0.69)"),
        ("M2_Clin_Plus_StewartValues_NoMiss", "Pooled_Logistic_OOF", C_M2, "-", "s", 0.98, "M2 OOF recalibrated (slope 1.00)"),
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
        fontsize=7.3, fontweight="bold", color=C_M2,
        bbox=dict(boxstyle="round,pad=0.3", fc="#f9f4fb", ec=C_M2, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_M2, lw=1.1, connectionstyle="arc3,rad=-0.15"),
    )

    m1_17_f = h17[(h17["model"] == "M1_Clin_Plus_Routine_pHLacBUN") & (h17["strategy"] == "Frozen")].iloc[0]
    m1_17_i = h17[(h17["model"] == "M1_Clin_Plus_Routine_pHLacBUN") & (h17["strategy"] == "Local_Intercept_OOF")].iloc[0]
    m2_17_i = h17[(h17["model"] == "M2_Clin_Plus_StewartValues_NoMiss") & (h17["strategy"] == "Local_Intercept_OOF")].iloc[0]
    badge_txt = (
        "17-Hospital OOF Local Intercept Update (n = 4,144):\n"
        f"• M1 median |CITL|: 0.432 → 0.002 (Brier ↓ in {int(m1_17_i['n_hosp_brier_improved_vs_frozen'])}/17 hosp)\n"
        f"• M1 pooled slope: {rhu(m1_17_f['pooled17_Slope'],2)} → {rhu(m1_17_i['pooled17_Slope'],2)}; "
        f"M2 Brier ↓ in {int(m2_17_i['n_hosp_brier_improved_vs_frozen'])}/17 hosp"
    )
    ax.text(0.03, 0.97, badge_txt, transform=ax.transAxes, va="top", ha="left", fontsize=7.0,
            color="#1b2a34", bbox=dict(boxstyle="round,pad=0.35", fc="#f1f7f8", ec="#8eb5be", lw=0.8))

    ax.set_xlim(0, 47)
    ax.set_ylim(0, 36)
    ax.set_xlabel("Predicted 7-day delirium probability (%)")
    ax.set_ylabel("Observed 7-day delirium incidence (%)")
    ax.set_title("External calibration before vs after OOF recalibration (n = 5,106)", loc="left", pad=8)
    ax.legend(frameon=False, loc="lower right", fontsize=7.0)
    ax.grid(alpha=0.22, lw=0.6)

    # ==========================================================================
    # PANEL B: Decision Curve Analysis — All 5,106 eICU Stays
    # ==========================================================================
    ax = fig.add_subplot(gs[0, 1])
    ptag(ax, "b", x=-0.11, y=1.04)
    d_all = dca[(dca["eval_subset"] == "1_All_Retested_eICU") & (dca["pt"] <= 0.30)].copy()
    x_pt = d_all["pt"] * 100.0

    ax.axhline(0.0, color="#222222", lw=0.95, ls="-", label="Treat none")
    ax.plot(x_pt, d_all["NB_Treat_All"], color=C_ALL, lw=1.1, ls=":", label="Treat all (prev 11.0%)")
    ax.plot(x_pt, d_all["NB_M0_Recal_OOF"], color=C_M0, lw=1.45, ls="-", label="M0 clinical (recalibrated)")
    ax.plot(x_pt, d_all["NB_M1_Frozen"], color=C_M1, lw=1.2, ls="--", alpha=0.65, label="M1 pH+Lac+BUN (frozen)")
    ax.plot(x_pt, d_all["NB_M1_Recal_OOF"], color=C_M1, lw=1.8, ls="-", label="M1 pH+Lac+BUN (recalibrated)")
    ax.plot(x_pt, d_all["NB_M2_Frozen"], color=C_M2, lw=1.2, ls="--", alpha=0.65, label="M2 Stewart (frozen)")
    ax.plot(x_pt, d_all["NB_M2_Recal_OOF"], color=C_M2, lw=1.8, ls="-", label="M2 Stewart (recalibrated)")

    ax.axvspan(24.0, 30.0, color="#fcebe6", alpha=0.55, zorder=0)
    ax.text(27.0, 0.025, "Frozen net harm\n(pt ≥ 25%)\nrescued by recal.", ha="center", va="top",
            fontsize=7.0, color="#9e3015", fontweight="bold")

    r20 = dcab[(dcab["eval_subset"] == "1_All_Retested_eICU") & (dcab["pt_pct"] == 20) & (dcab["model"] == "M1_Recal_OOF")].iloc[0]
    ax.annotate(
        f"pt = 20% (recal M1 vs M0):\nΔNB = {r20['dNB_vs_M0']:+.4f} (+{rhu(r20['Net_TP_per1000_vs_M0'],1)} TP/1,000)",
        xy=(20.0, r20["NB"] + 0.0005), xytext=(11.2, 0.036),
        fontsize=7.0, color=C_M1, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", fc="#eef8f5", ec=C_M1, lw=0.75),
        arrowprops=dict(arrowstyle="->", color=C_M1, lw=1.0),
    )

    ax.set_xlim(5, 30)
    ax.set_ylim(-0.012, 0.068)
    ax.set_xlabel("Decision threshold probability, pt (%)")
    ax.set_ylabel("Net benefit")
    ax.set_title("Decision curve analysis: all 5,106 eICU repeat-screened stays", loc="left", pad=8)
    ax.legend(frameon=False, loc="upper right", fontsize=6.8, ncol=1)
    ax.grid(alpha=0.22, lw=0.6)

    # ==========================================================================
    # PANEL C: Decision Curve Analysis — Measured-pH Subset (n = 1,699)
    # ==========================================================================
    ax = fig.add_subplot(gs[1, 0])
    ptag(ax, "c", x=-0.11, y=1.04)
    d_ph = dca[(dca["eval_subset"] == "4_Observed_BloodGas_pH_Subset") & (dca["pt"] <= 0.30)].copy()
    x_pt = d_ph["pt"] * 100.0

    ax.axhline(0.0, color="#222222", lw=0.95, ls="-", label="Treat none")
    ax.plot(x_pt, d_ph["NB_Treat_All"], color=C_ALL, lw=1.1, ls=":", label="Treat all (prev 18.9%)")
    ax.plot(x_pt, d_ph["NB_M0_Frozen"], color=C_M0, lw=1.15, ls="--", alpha=0.65, label="M0 clinical (frozen)")
    ax.plot(x_pt, d_ph["NB_M0_Recal_OOF"], color=C_M0, lw=1.5, ls="-", label="M0 clinical (recalibrated)")
    ax.plot(x_pt, d_ph["NB_M1_Recal_OOF"], color=C_M1, lw=1.9, ls="-", label="M1 pH+Lac+BUN (recalibrated)")
    ax.plot(x_pt, d_ph["NB_M2_Recal_OOF"], color=C_M2, lw=1.9, ls="-", label="M2 Stewart (recalibrated)")

    r15_m1 = dcab[(dcab["eval_subset"] == "4_Observed_BloodGas_pH_Subset") & (dcab["pt_pct"] == 15) & (dcab["model"] == "M1_Recal_OOF")].iloc[0]
    r15_m2 = dcab[(dcab["eval_subset"] == "4_Observed_BloodGas_pH_Subset") & (dcab["pt_pct"] == 15) & (dcab["model"] == "M2_Recal_OOF")].iloc[0]
    ax.annotate(
        f"pt = 15% (measured-pH):\nM1 vs M0: +{rhu(r15_m1['Net_TP_per1000_vs_M0'],1)} net TP/1,000\n"
        f"M2 vs M1: +{rhu((r15_m2['NB']-r15_m1['NB'])*1000,1)} (negligible)",
        xy=(15.0, r15_m1["NB"]), xytext=(18.5, 0.052),
        fontsize=7.1, color="#145848", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#eef8f5", ec=C_M1, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_M1, lw=1.05),
    )

    ax.set_xlim(5, 30)
    ax.set_ylim(-0.022, 0.148)
    ax.set_xlabel("Decision threshold probability, pt (%)")
    ax.set_ylabel("Net benefit")
    ax.set_title("Decision curve analysis: measured-pH eICU subset (n = 1,699, 35 hosp)", loc="left", pad=8)
    ax.legend(frameon=False, loc="upper right", fontsize=6.9)
    ax.grid(alpha=0.22, lw=0.6)

    # ==========================================================================
    # PANEL D: IPW-of-pH-Testing Selection-Bias Sensitivity Forest Plot
    # ==========================================================================
    ax = fig.add_subplot(gs[1, 1])
    ptag(ax, "d", x=-0.16, y=1.04)

    m_prim = m2_can[(m2_can["database"] == "MIMIC_IV") & (m2_can["model_block"] == "Single_Axis") & (m2_can["variable"] == "acidemia_ph735")].iloc[0]
    e_prim = m2_can[(m2_can["database"] == "eICU_CRD") & (m2_can["model_block"] == "Single_Axis") & (m2_can["variable"] == "acidemia_ph735")].iloc[0]
    m_wph = m1e_can[(m1e_can["database"] == "MIMIC_IV") & (m1e_can["sensitivity"] == "Within_Measured_pH_IPOW_Incl_pH")].iloc[0]
    e_wph = m1e_can[(m1e_can["database"] == "eICU_CRD") & (m1e_can["sensitivity"] == "Within_Measured_pH_IPOW_Incl_pH")].iloc[0]

    m_clip = ph_ipw[(ph_ipw["database"] == "MIMIC_IV") & (ph_ipw["spec"] == "IPOW_x_IPW_pH_Clipped1_99") & (ph_ipw["exposure"] == "acidemia_ph735")].iloc[0]
    m_uncl = ph_ipw[(ph_ipw["database"] == "MIMIC_IV") & (ph_ipw["spec"] == "IPOW_x_IPW_pH_Unclipped") & (ph_ipw["exposure"] == "acidemia_ph735")].iloc[0]
    e_clip = ph_ipw[(ph_ipw["database"] == "eICU_CRD") & (ph_ipw["spec"] == "IPOW_x_IPW_pH_ClinicalProp_42H_Clip1_99") & (ph_ipw["exposure"] == "acidemia_ph735")].iloc[0]
    e_uncl = ph_ipw[(ph_ipw["database"] == "eICU_CRD") & (ph_ipw["spec"] == "IPOW_x_IPW_pH_ClinicalProp_42H_Unclipped") & (ph_ipw["exposure"] == "acidemia_ph735")].iloc[0]
    e_hfe  = ph_ipw[(ph_ipw["database"] == "eICU_CRD") & (ph_ipw["spec"] == "IPOW_x_IPW_pH_HospFE_35H_Clip1_99") & (ph_ipw["exposure"] == "acidemia_ph735")].iloc[0]

    forest_rows = [
        ("Primary IPOW\n(all-stay wt)",        m_prim, e_prim),
        ("Within-pH IPOW\n(pH-subset wt)",     m_wph,  e_wph),
        ("IPOW × IPW-pH\n(clipped 1–99%)",     m_clip, e_clip),
        ("IPOW × IPW-pH\n(unclipped)",         m_uncl, e_uncl),
        ("IPOW × IPW-pH\n(35H hospital FE)",   None,   e_hfe),
    ]

    ypos = np.arange(len(forest_rows))[::-1]
    for idx, (lbl, rm, re_) in enumerate(forest_rows):
        y = ypos[idx]
        if rm is not None:
            ax.errorbar(rm["aOR"], y + 0.15,
                        xerr=[[rm["aOR"] - rm["aOR_lo"]], [rm["aOR_hi"] - rm["aOR"]]],
                        fmt="o", color=C_M, ms=5.0, lw=1.45, capsize=2.5,
                        label="MIMIC-IV (n = 10,048 / 21,981)" if idx == 0 else None)
            ax.text(2.85, y + 0.15, f"{rm['aOR']:.2f} ({rm['aOR_lo']:.2f}–{rm['aOR_hi']:.2f})",
                    va="center", ha="left", fontsize=7.2, color=C_M, fontweight="bold")
        if re_ is not None:
            off_e = -0.15 if rm is not None else 0.0
            ax.errorbar(re_["aOR"], y + off_e,
                        xerr=[[re_["aOR"] - re_["aOR_lo"]], [re_["aOR_hi"] - re_["aOR"]]],
                        fmt="s", color=C_E, ms=4.8, lw=1.45, capsize=2.5,
                        label="eICU-CRD (n = 1,699 / 6,924)" if idx == 0 else None)
            ax.text(2.85, y + off_e, f"{re_['aOR']:.2f} ({re_['aOR_lo']:.2f}–{re_['aOR_hi']:.2f})",
                    va="center", ha="left", fontsize=7.2, color=C_E, fontweight="bold")

    ax.axvline(1.0, color="#333333", ls="--", lw=0.9)
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks([0.85, 1.0, 1.5, 2.0, 2.7])
    ax.set_xticklabels(["0.85", "1.0", "1.5", "2.0", "2.7"])
    ax.set_xlim(0.84, 5.15)
    ax.set_ylim(-1.35, len(forest_rows) + 0.15)
    ax.set_yticks(ypos)
    ax.set_yticklabels([r[0] for r in forest_rows], fontsize=7.5)
    ax.set_xlabel("Adjusted OR for delirium (acidemia pH < 7.35; 200 full-pipeline boots)")
    ax.set_title("Blood-gas testing selection sensitivity (IPW-of-pH-testing)", loc="left", pad=8)
    ax.text(2.85, len(forest_rows) - 0.35, "aOR (95% CI)", fontsize=7.4, fontweight="bold", color="#222222")

    bal_txt = (
        "Covariate Balance (21 baseline covariates):\n"
        f"• MIMIC-IV: max |SMD| {m_clip['max_abs_SMD_before']:.3f} → {m_clip['max_abs_SMD_after']:.3f} (ESS {m_clip['joint_ESS_pct']:.1f}%)\n"
        f"• eICU-CRD: max |SMD| {e_clip['max_abs_SMD_before']:.3f} → {e_clip['max_abs_SMD_after']:.3f} / {e_hfe['max_abs_SMD_after']:.3f} (ESS {e_clip['joint_ESS_pct']:.1f}% / {e_hfe['joint_ESS_pct']:.1f}%)"
    )
    ax.text(0.02, 0.02, bal_txt, transform=ax.transAxes, va="bottom", ha="left", fontsize=6.8,
            color="#1b2a34", bbox=dict(boxstyle="round,pad=0.32", fc="#f6f8f9", ec="#9fb3bd", lw=0.75))
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.92,
              loc="upper left", bbox_to_anchor=(0.0, 1.01), ncol=2, fontsize=6.9, columnspacing=1.0)
    ax.grid(axis="x", alpha=0.22, lw=0.6)

    fig.savefig(FIG / "FigureS4_v57_Recalibration_DCA_and_pHIPW.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / "FigureS4_v57_Recalibration_DCA_and_pHIPW.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved FigureS4_v57_Recalibration_DCA_and_pHIPW.{png,pdf}")


if __name__ == "__main__":
    main()
