import os
#!/usr/bin/env python3
"""
Paper 1 v5.0 (Intensive Care Medicine) Publication-Grade Figure Suite (`04_generate_v41_figures.py`)
100% canonical-row-driven from verified v4/v4.7 statistical CSVs + v5 read-only visual extracts.
Generates:
  - Main Figures 1-4 (vector PDF + 300 DPI PNG)
  - ESM Figures S1-S3 (vector PDF + 300 DPI PNG)
  - ICM Graphical / Visual Abstract (vector PDF + 300 DPI PNG)
"""
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.ticker import NullFormatter, NullLocator
from matplotlib.lines import Line2D

ROOT = Path(os.environ.get("PAPER1_ROOT", "."))
V4 = ROOT / "revision_v4_mechanism"
RES = V4 / "results"
PRIV = V4 / "private"
FIG = V4 / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def rhu(val, nd=2, signed=False):
    q = Decimal("1" if nd == 0 else "0." + "0" * (nd - 1) + "1")
    d = Decimal(str(float(val))).quantize(q, rounding=ROUND_HALF_UP)
    s = f"{d:f}"
    if signed and d > 0:
        return "+" + s
    return s.replace("-", "−")


# Crisp Intensive Care Medicine / Lancet editorial styling (calibrated for 180 mm double-column print!)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 9.4,
    "axes.titlesize": 10.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.4,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.85,
    "xtick.color": "#222222",
    "ytick.color": "#222222",
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.fontsize": 8.3,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_M    = "#0f5c6e"  # Deep Ocean Teal (MIMIC-IV / Acidemia)
C_E    = "#c84b26"  # Terracotta Coral (eICU-CRD / Alert)
C_M1   = "#1f8a5b"  # Bright Emerald (Routine M1 — mid luminance, solid triangle)
C_M2   = "#1b365d"  # Deep Navy (Stewart M2 — dark luminance, dashed square for B&W/colorblind contrast)
C_REF  = "#7d8c9a"  # Muted Slate (Non-acidemic / Clinical M0 — light luminance, dotted circle)
C_MISS = "#b38148"  # Warm Ochre (Ordering missingness)
C_ZEB  = "#f4f7f9"  # Subtle editorial zebra stripe
C_WARN = "#fcece8"  # Soft warm alert shading
C_OK   = "#eaf4f0"  # Soft normal band shading


def ptag(ax, lbl, x=-0.08, y=1.04):
    ax.text(x, y, lbl, transform=ax.transAxes, fontsize=13.5, fontweight="bold",
            color="#111111", va="bottom", ha="left")


def save_both(fig, stem):
    fig.savefig(FIG / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


# Load canonical results + v5 read-only curve data
m2   = pd.read_csv(RES / "V4_M2_STEWART_FIVE_AXIS_DECOMPOSITION.csv")
m2b  = pd.read_csv(RES / "V41_M2b_SAMESAMPLE_AG_NONLINEAR_STRICT24H.csv")
m1e  = pd.read_csv(RES / "V41_M1e_PH_WITHIN_SUBSET_AND_ARTERIAL_SENS.csv")
m3c  = pd.read_csv(RES / "V41_M3c_NESTED_E2_WITH_PH.csv")
m3   = pd.read_csv(RES / "V4_M3_MECHANISTIC_PURITY_STRATA.csv")
spl  = pd.read_csv(RES / "V5_FIG_DOSE_RESPONSE_SPLINES.csv")
l1   = pd.read_csv(RES / "V41_L1_STRICT_DAILY_MARKOV.csv")
l3   = pd.read_csv(RES / "V41_L3_STRICT_IIW.csv")
l4   = pd.read_csv(RES / "V41_L4_STRICT_COMPETING_COX.csv")
l4c  = pd.read_csv(RES / "V41_L4c_COX_TIMESPLIT_PH.csv")
cif  = pd.read_csv(RES / "V5_FIG_AJ_CIF_CURVES.csv")
rtab = pd.read_csv(RES / "V5_FIG_AJ_RISK_TABLE.csv")
m4c  = pd.read_csv(RES / "V41_M4c_UNIFIED_EXTERNAL_PREDICTION.csv")
fun  = pd.read_csv(RES / "V57_COHORT_FUNNEL_AND_TABLE1_DENOMS.csv").set_index("database")
h17_sum = pd.read_csv(RES / "V57_HOSPITAL_RECALIBRATION_17H.csv")
hg_dca = pd.read_csv(RES / "V58_HOSP_GROUPED_OOF_DCA.csv")
loc_dca = pd.read_csv(RES / "V60_LOCAL_HOSP_DCA.csv")
g0_aud = pd.read_csv(RES / "V4_G0_STEWART_COVERAGE_AUDIT.csv")
g36_st = pd.read_csv(RES / "V61_G36_JOINT_BIAS_STRESS_TEST.csv") if (RES / "V61_G36_JOINT_BIAS_STRESS_TEST.csv").exists() else pd.DataFrame()
g36_loho = pd.read_csv(RES / "V61_G36_EICU_LOHO_APACHE_BENCHMARK.csv") if (RES / "V61_G36_EICU_LOHO_APACHE_BENCHMARK.csv").exists() else pd.DataFrame()

N_M_STR  = int(fun.loc["MIMIC_IV", "strict_landmark_n"])
N_E_STR  = int(fun.loc["eICU_CRD", "strict_landmark_n"])
N_M_EXCL = int(fun.loc["MIMIC_IV", "excl_neuro_or_hypertonic_total"])
N_E_EXCL = int(fun.loc["eICU_CRD", "excl_neuro_or_hypertonic_total"])
N_M_ELG  = int(fun.loc["MIMIC_IV", "eligible_n"])
N_E_ELG  = int(fun.loc["eICU_CRD", "eligible_n"])
N_TOT_ELG = N_M_ELG + N_E_ELG
N_M_RET  = int(fun.loc["MIMIC_IV", "retested_n"])
N_E_RET  = int(fun.loc["eICU_CRD", "retested_n"])
N_M_EV   = int(fun.loc["MIMIC_IV", "delirium_events_n"])
N_E_EV   = int(fun.loc["eICU_CRD", "delirium_events_n"])
N_M_PH_E = int(fun.loc["MIMIC_IV", "measured_ph_elig_n"])
N_E_PH_E = int(fun.loc["eICU_CRD", "measured_ph_elig_n"])
N_M_PH_R = int(fun.loc["MIMIC_IV", "measured_ph_retested_n"])
N_E_PH_R = int(fun.loc["eICU_CRD", "measured_ph_retested_n"])
N_M_PH_EV = int(fun.loc["MIMIC_IV", "measured_ph_delirium_n"])
N_E_PH_EV = int(fun.loc["eICU_CRD", "measured_ph_delirium_n"])
N_M_K3_E = int(fun.loc["MIMIC_IV", "k3_complete_elig_n"])
N_E_K3_E = int(fun.loc["eICU_CRD", "k3_complete_elig_n"])
N_M_K3_INC = int(fun.loc["MIMIC_IV", "k3_incomplete_elig_n"])
N_E_K3_INC = int(fun.loc["eICU_CRD", "k3_incomplete_elig_n"])
cal  = pd.read_csv(RES / "V41_M4e_CALIBRATION_DECILES.csv")
h17  = pd.read_csv(RES / "V5_FIG_HOSPITAL_CALIBRATION_POINTS.csv")

# ==============================================================================
# FIGURE 1: Acid-Base & Stewart Disentanglement + Continuous Dose-Response Curves
#   a: Single-axis IPOW forest plot with right-aligned tabular aOR (95% CI) columns
#   b: Continuous blood-gas pH dose-response (IPOW natural cubic spline + density)
#   c: Effective tonicity J-shaped / threshold (>290 mOsm/L) dose-response curve
#   d: Nested E2 attenuation step-down after adding blood-gas pH & continuous labs
# ==============================================================================
fig = plt.figure(figsize=(13.6, 8.9), facecolor="white")
gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], width_ratios=[1.15, 1.0],
                      hspace=0.40, wspace=0.72)

# --- Panel a: Forest plot with right-aligned tabular numeric columns ---
ax = fig.add_subplot(gs[0, 0]); ptag(ax, "a", x=-0.42, y=1.04)
f1_rows = [
    ("m2",  "acidemia_ph735",                  "Blood-gas acidemia (pH < 7.35)"),
    ("m2",  "ph_last_24h",                     "Blood-gas pH (per −0.10 unit)"),
    ("m2",  "log_lac_any",                     "Lactate (per +1 log[1+mmol/L])"),
    ("m2",  "high_acag_16",                    "Albumin-corrected AG ≥ 16 mmol/L"),
    ("m2",  "high_sig_bed",                    "Bedside Stewart SIG ≥ 4 mEq/L"),
    ("m2",  "hypoalb_30",                      "Hypoalbuminemia (<3.0 g/dL)"),
    ("m2",  "acag",                            "Albumin-corrected AG (+4 mmol/L)"),
    ("m2b", "Eff_Tonicity >290 vs 275-290",    "Hypertonicity (>290 vs 275–290)"),
    ("m1e", "Within_NonAcidemic_pH_ge735_Only",r"Low HCO$_3^-$ (<22) within pH ≥ 7.35"),
    ("m2",  "hypercl_lowsid",                  "Hyperchloremic low-SID acidosis"),
    ("m2",  "lm24_osm_eff",                    "Effective tonicity (linear, +10)"),
]
ypos = np.arange(len(f1_rows))[::-1]
for i, y in enumerate(ypos):
    if i % 2 == 1:
        ax.axhspan(y - 0.45, y + 0.45, color=C_ZEB, zorder=0, lw=0)

# Subtle divider above null chloride/linear-tonicity axes
ax.axhline(1.5, color="#888888", ls=":", lw=0.9, zorder=1)
ax.axvline(1.0, color="#222222", ls="--", lw=0.9, zorder=1)

# Right-side tabular headers in axes-fraction x > 1.02
ax.text(1.03, 1.01, "MIMIC-IV", transform=ax.transAxes, fontsize=8.4, fontweight="bold", color=C_M, va="bottom")
ax.text(1.33, 1.01, "eICU-CRD", transform=ax.transAxes, fontsize=8.4, fontweight="bold", color=C_E, va="bottom")

for idx, (src, var, lbl) in enumerate(f1_rows):
    y = ypos[idx]
    vals_txt = {}
    for db, col, mk, off in [("MIMIC_IV", C_M, "o", 0.17), ("eICU_CRD", C_E, "s", -0.17)]:
        if src == "m2":
            r = m2[(m2.database == db) & (m2.model_block == "Single_Axis") & (m2.variable == var)]
        elif src == "m1e":
            r = m1e[(m1e.database == db) & (m1e.sensitivity == var)]
        else:
            r = m2b[(m2b.database == db) & (m2b.contrast == var)]
        if r.empty:
            continue
        r = r.iloc[0]
        ax.errorbar(r.aOR, y + off,
                    xerr=[[max(r.aOR - r.aOR_lo, 0)], [max(r.aOR_hi - r.aOR, 0)]],
                    fmt=mk, color=col, ms=4.8, capsize=2.1, lw=1.45, zorder=3,
                    label=f"{'MIMIC-IV' if db=='MIMIC_IV' else 'eICU-CRD'}" if idx == 0 else None)
        vals_txt[db] = f"{rhu(r.aOR, 2)} ({rhu(r.aOR_lo, 2)}–{rhu(r.aOR_hi, 2)})"
    # Print aligned tabular values cleanly in data-y / axes-x coordinates
    trans_mix = ax.get_yaxis_transform()
    ax.text(1.03, y, vals_txt.get("MIMIC_IV", ""), transform=trans_mix, fontsize=7.8, color=C_M, va="center")
    ax.text(1.33, y, vals_txt.get("eICU_CRD", ""), transform=trans_mix, fontsize=7.8, color=C_E, va="center")

ax.set_xscale("log")
ax.xaxis.set_minor_locator(NullLocator()); ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xticks([0.7, 1.0, 1.5, 2.0, 3.0]); ax.set_xticklabels(["0.7", "1.0", "1.5", "2.0", "3.0"])
ax.set_xlim(0.68, 3.15); ax.set_ylim(-0.6, len(f1_rows) - 0.35)
ax.set_yticks(ypos); ax.set_yticklabels([x[2] for x in f1_rows], fontsize=8.6)
ax.set_xlabel("IPOW-adjusted odds ratio for 7-day delirium (95% bootstrap CI)")
ax.set_title("Single-axis physicochemical decomposition", loc="left", pad=12)
ax.legend(frameon=False, loc="lower right", ncol=2, bbox_to_anchor=(1.0, 0.01))

# --- Panel b: Blood-Gas pH Continuous Dose-Response Spline ---
ax_b = fig.add_subplot(gs[0, 1]); ptag(ax_b, "b", x=-0.13, y=1.04)

ax_b.axvspan(7.25, 7.35, color=C_WARN, alpha=0.70, zorder=0)
ax_b.axvline(7.35, color=C_E, ls="--", lw=1.1, zorder=1)
ax_b.text(7.345, 7.2, "Acidemia\n(pH < 7.35)", color=C_E, fontsize=8.4, fontweight="bold", ha="right", va="bottom")

for db, col, ls_s, lbl in [("MIMIC_IV", C_M, "-", f"MIMIC-IV (n = {N_M_PH_R:,})"),
                           ("eICU_CRD", C_E, "--", f"eICU-CRD (n = {N_E_PH_R:,})")]:
    sub = spl[(spl.database == db) & (spl.variable == "BloodGas_pH") & (spl.x >= 7.25) & (spl.x <= 7.49)].sort_values("x")
    ax_b.fill_between(sub.x, sub.ci_lo_pct, sub.ci_hi_pct, color=col, alpha=0.16, lw=0, zorder=2)
    ax_b.plot(sub.x, sub.prob_pct, color=col, lw=2.3, ls=ls_s, label=lbl, zorder=3)

# Subtle density bars at bottom (MIMIC observed pH distribution)
sub_hist = spl[(spl.database == "MIMIC_IV") & (spl.variable == "BloodGas_pH") & (spl.x >= 7.25) & (spl.x <= 7.49)].sort_values("x")
h_norm = 4.2 * sub_hist.obs_count.values / max(sub_hist.obs_count.max(), 1)
ax_b.bar(sub_hist.x.values, h_norm, width=0.0085, bottom=0.0, color="#adb8c2", alpha=0.45, lw=0, zorder=1)

ax_b.set_xlim(7.25, 7.49); ax_b.set_ylim(0, 38.5)
ax_b.set_xticks([7.25, 7.30, 7.35, 7.40, 7.45])
ax_b.set_xlabel("Day-1 blood-gas pH")
ax_b.set_ylabel("Adjusted 7-day delirium probability (%)")
ax_b.set_title("Continuous blood-gas pH dose–response", loc="left", pad=12)
ax_b.legend(frameon=False, loc="upper right")

# --- Panel c: Effective Tonicity Threshold (>290 mOsm/L) Dose-Response ---
ax_c = fig.add_subplot(gs[1, 0]); ptag(ax_c, "c", x=-0.12, y=1.05)
ax_c.axvspan(275, 290, color=C_OK, alpha=0.65, zorder=0)
ax_c.axvspan(290, 301, color=C_WARN, alpha=0.70, zorder=0)
ax_c.axvline(275, color=C_M1, ls=":", lw=1.0, zorder=1)
ax_c.axvline(290, color=C_E, ls="--", lw=1.1, zorder=1)
ax_c.text(282.5, 22.0, "Reference\n(275–290)", color=C_M1, fontsize=8.2, fontweight="bold", ha="center", va="top")
_ton_m = m2b[(m2b.database == "MIMIC_IV") & (m2b.contrast == "Eff_Tonicity >290 vs 275-290")].iloc[0]
_ton_e = m2b[(m2b.database == "eICU_CRD") & (m2b.contrast == "Eff_Tonicity >290 vs 275-290")].iloc[0]
ax_c.text(290.8, 22.0, f"Exploratory (>290)\nPrimary: {rhu(_ton_m.aOR,2)} / {rhu(_ton_e.aOR,2)}\n(eICU null under joint stress)",
          color=C_E, fontsize=7.6, fontweight="bold", ha="left", va="top")

for db, col, ls_s, lbl in [("MIMIC_IV", C_M, "-", f"MIMIC-IV (n = {int(_ton_m.n):,})"),
                           ("eICU_CRD", C_E, "--", f"eICU-CRD (n = {int(_ton_e.n):,})")]:
    sub = spl[(spl.database == db) & (spl.variable == "Effective_Tonicity") & (spl.x >= 266) & (spl.x <= 300)].sort_values("x")
    ax_c.fill_between(sub.x, sub.ci_lo_pct, sub.ci_hi_pct, color=col, alpha=0.16, lw=0, zorder=2)
    ax_c.plot(sub.x, sub.prob_pct, color=col, lw=2.3, ls=ls_s, label=lbl, zorder=3)

sub_th = spl[(spl.database == "MIMIC_IV") & (spl.variable == "Effective_Tonicity") & (spl.x >= 266) & (spl.x <= 300)].sort_values("x")
ht_norm = 3.2 * sub_th.obs_count.values / max(sub_th.obs_count.max(), 1)
ax_c.bar(sub_th.x.values, ht_norm, width=0.82, bottom=0.0, color="#adb8c2", alpha=0.45, lw=0, zorder=1)

ax_c.set_xlim(266, 300.5); ax_c.set_ylim(0, 23.2)
ax_c.set_xlabel("Effective tonicity, 2×Na + Glucose/18 (mOsm/L)")
ax_c.set_ylabel("Adjusted 7-day delirium probability (%)")
ax_c.set_title("Exploratory effective tonicity spline & >290 band", loc="left", pad=10)
ax_c.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.01, 0.16))

# --- Panel d: Nested E2 Attenuation Step-Down (MIMIC pH + Chemistry Subset) ---
ax_d = fig.add_subplot(gs[1, 1]); ptag(ax_d, "d", x=-0.13, y=1.05)

_m3c_3 = m3c[(m3c.database == "MIMIC_IV") & (m3c.model_step == "3_Clinical_Plus_AllConstituents_With_pH_Plus_E2")].iloc[0]
e2_steps = [
    ("0_Clinical_Plus_E2",                             "Clinical + Composite E2\n(base)"),
    ("1_Clinical_Plus_pH_Plus_E2",                     "+ Blood-gas pH"),
    ("2_Clinical_Plus_Routine_pHLacBUN_Plus_E2",       "+ Routine pH, Lac, BUN"),
    ("3_Clinical_Plus_AllConstituents_With_pH_Plus_E2",f"+ All continuous chemistry\n(incl. pH; 2Δℓ = {rhu(_m3c_3.two_dLL_vs_NoE2, 2)})"),
]
ye2 = np.arange(len(e2_steps))[::-1]
for i, y in enumerate(ye2):
    if i % 2 == 1:
        ax_d.axhspan(y - 0.42, y + 0.42, color=C_ZEB, zorder=0, lw=0)
ax_d.axvline(1.0, color="#222222", ls="--", lw=0.95, zorder=1)

pts_x, pts_y = [], []
for idx, (st, lbl) in enumerate(e2_steps):
    r = m3c[(m3c.database == "MIMIC_IV") & (m3c.model_step == st)].iloc[0]
    col = C_M if idx < 3 else C_REF
    pts_x.append(r.E2_aOR); pts_y.append(ye2[idx])
    ax_d.errorbar(r.E2_aOR, ye2[idx],
                  xerr=[[r.E2_aOR - r.E2_lo], [r.E2_hi - r.E2_aOR]],
                  fmt="o", color=col, ms=6.5, capsize=3.0, lw=1.8, zorder=4)
    ax_d.text(r.E2_hi * 1.045, ye2[idx],
              f"aOR {rhu(r.E2_aOR, 2)}\n({rhu(r.E2_RD_pp, 1, True)} pp)",
              va="center", fontsize=8.3, fontweight="bold" if idx in (0, 3) else "normal", color=col)
ax_d.plot(pts_x, pts_y, color="#8fa8b0", lw=1.3, ls=":", zorder=2)

ax_d.set_xscale("log")
ax_d.xaxis.set_minor_locator(NullLocator()); ax_d.xaxis.set_minor_formatter(NullFormatter())
ax_d.set_xticks([0.6, 1.0, 1.5, 2.0, 2.5]); ax_d.set_xticklabels(["0.6", "1.0", "1.5", "2.0", "2.5"])
ax_d.set_xlim(0.58, 3.45); ax_d.set_ylim(-0.55, 3.55)
ax_d.set_yticks(ye2); ax_d.set_yticklabels([x[1] for x in e2_steps], fontsize=8.5)
ax_d.set_xlabel(f"Residual E2 vs E0 aOR (MIMIC pH + chemistry, n = {int(_m3c_3.n_shared):,})")
ax_d.set_title("Adding pH & continuous labs attenuated E2", loc="left", pad=10)

save_both(fig, "Figure1_v41_AcidBase_Physicochemical_Disentanglement")

# ==============================================================================
# FIGURE 2: Strictly ICU-Truncated Daily Multi-State Delirium Transitions
#   a: Clean 6-state competing-state ICU Markov architecture schematic
#   b: Core next-day CAM-neg -> Delirium & persistence forest plot + daily Δpp
#   c: Daily in-ICU Delirium (%) & cumulative ICU death (%) across Days 2-7
# ==============================================================================
fig = plt.figure(figsize=(13.4, 8.8), facecolor="white")
gs = fig.add_gridspec(2, 2, height_ratios=[1.28, 1.0], width_ratios=[0.84, 1.36],
                      hspace=0.44, wspace=0.62)

# --- Panel a: 6-State Competing-State Markov Architecture Schematic (Minimal Editorial Flow) ---
ax_s = fig.add_subplot(gs[0, 0]); ptag(ax_s, "a", x=-0.10, y=1.03)
ax_s.axis("off"); ax_s.set_xlim(0, 10.2); ax_s.set_ylim(-0.85, 10.15)
ax_s.set_title("Daily ICU multi-state transition model", loc="left", pad=10)

def state_box(ax_, x, y, w, h, title, sub, fc, ec, tc="#111111", lw=0.95):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.10,rounding_size=0.24",
                         fc=fc, ec=ec, lw=lw, zorder=3)
    ax_.add_patch(box)
    ax_.text(x + w/2, y + h*0.64, title, ha="center", va="center", fontsize=8.6, fontweight="bold", color=tc, zorder=4)
    if sub:
        ax_.text(x + w/2, y + h*0.27, sub, ha="center", va="center", fontsize=7.3, color=tc, zorder=4)

# Column headers with clean hairline rules
ax_s.text(1.65, 9.65, "Day d−1 (In ICU)", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#22313b")
ax_s.plot([0.35, 2.95], [9.25, 9.25], color="#c8d6df", lw=0.9)
ax_s.text(7.95, 9.65, "Day d (Competing states)", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#22313b")
ax_s.plot([6.05, 9.85], [9.25, 9.25], color="#c8d6df", lw=0.9)

# Origin cards (left — light minimal editorial tint)
state_box(ax_s, 0.15, 6.10, 3.00, 1.95, "CAM-negative", "Delirium-free\nICU origin", "#eef7f3", C_M1, "#0f4231", lw=1.15)
state_box(ax_s, 0.15, 1.85, 3.00, 1.95, "CAM-positive", "Delirium in-ICU\norigin", "#fdf1ed", C_E, "#7a2611", lw=1.15)

# Destination cards (right — evenly spaced across 6 competing destinations, zero internal audit boast)
dest_specs = [
    (7.85, "CAM-negative (ref)", "Remained delirium-free", "#eef7f3", C_M1, "#0f4231"),
    (6.20, "Delirium (CAM+)",    f"Acidemia OR {rhu(l1[(l1.database=='MIMIC_IV')&(l1.spec=='Primary_AnyInICUPos')&(l1.from_state=='CAM_Neg')&(l1.to_state=='POS')&(l1.exposure=='Day1_Acidemia_pH_lt735')].iloc[0].trans_OR,2)}–{rhu(l1[(l1.database=='eICU_CRD')&(l1.spec=='Primary_AnyInICUPos')&(l1.from_state=='CAM_Neg')&(l1.to_state=='POS')&(l1.exposure=='Day1_Acidemia_pH_lt735')].iloc[0].trans_OR,2)}",  "#fbdcd3", C_E,  "#7a2611"),
    (4.55, "Coma / UTA",         "RASS ≤ −4 or unable",    "#f3ecf8", "#7a4d96", "#46265c"),
    (2.90, "Unassessed in ICU",  "No valid screen on d",   "#fcf6e4", "#b8902a", "#5e470e"),
    (1.25, "Discharged alive",   "Absorbing live ICU exit","#eef2f5", C_REF, "#2b3b47"),
    (-0.40,"ICU death",          "Absorbing ICU mortality","#263038", "#111111", "white"),
]
for dy, dt, ds, dfc, dec, dtc in dest_specs:
    state_box(ax_s, 5.95, dy, 4.00, 1.18, dt, ds, dfc, dec, dtc, lw=1.25 if dt.startswith("Delirium") else 0.90)

def arrow(ax_, p1, p2, col="#666666", lw=1.15, rad=0.0, ls="-", alpha=0.90, z=2):
    ar = FancyArrowPatch(p1, p2, connectionstyle=f"arc3,rad={rad}",
                         arrowstyle="-|>,head_length=5.2,head_width=2.8",
                         color=col, lw=lw, ls=ls, alpha=alpha, zorder=z)
    ax_.add_patch(ar)

# Clean curved flow arrows from CAM-negative origin to all 6 destinations
arrow(ax_s, (3.26, 7.60), (5.84, 8.55), C_M1,      1.35, -0.08, alpha=0.85)
arrow(ax_s, (3.26, 7.12), (5.84, 6.80), C_E,       2.55,  0.00, alpha=1.00, z=4)
arrow(ax_s, (3.26, 6.84), (5.84, 5.15), "#7a4d96", 1.00,  0.07, alpha=0.68)
arrow(ax_s, (3.26, 6.62), (5.84, 3.50), "#b8902a", 0.95,  0.10, alpha=0.65)
arrow(ax_s, (3.26, 6.44), (5.84, 1.85), C_REF,     0.95,  0.12, alpha=0.65)
arrow(ax_s, (3.26, 6.28), (5.84, 0.20), "#263038", 1.15,  0.14, alpha=0.75)

# POS -> NEG resolution arrow routed smoothly along open mid arc
arrow(ax_s, (3.26, 3.10), (5.84, 8.20), C_M, 1.90, -0.24, ls="--", alpha=0.95, z=3)

# Crisp frameless-style tags in open whitespace
ax_s.text(4.56, 7.48, "Onset", fontsize=7.7, fontweight="bold", color=C_E,
          ha="center", va="center", zorder=5,
          bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=C_E, lw=0.75))
_res_m = rhu(l1[(l1.database=='MIMIC_IV')&(l1.spec=='Primary_AnyInICUPos')&(l1.from_state=='CAM_Pos')&(l1.to_state=='NEG')&(l1.exposure=='Day1_Acidemia_pH_lt735')].iloc[0].trans_OR, 2)
_res_e = rhu(l1[(l1.database=='eICU_CRD')&(l1.spec=='Primary_AnyInICUPos')&(l1.from_state=='CAM_Pos')&(l1.to_state=='NEG')&(l1.exposure=='Day1_Acidemia_pH_lt735')].iloc[0].trans_OR, 2)
ax_s.text(3.68, 4.55, f"Resolution\nPOS→NEG\n({_res_m} / {_res_e})", fontsize=7.0, fontweight="bold", color=C_M,
          ha="center", va="center", zorder=5,
          bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C_M, lw=0.70))

# Clean subtle model scope note (no internal governance/verification box!)
ax_s.text(0.15, 0.40, "Days 2–7 · Full risk set\nTruncated at ICU exit",
          fontsize=7.6, color="#4a5b68", va="center", linespacing=1.35, style="italic")

# --- Panel b: Core Next-Day Transition Forest Plot + Tabular OR & Daily Δpp ---
ax_m = fig.add_subplot(gs[0, 1]); ptag(ax_m, "b", x=-0.34, y=1.03)
f2_rows = [
    ("Primary_AnyInICUPos", "CAM_Neg", "POS", "LagDay_Acidemia_pH_lt735",       "Yesterday pH < 7.35 (lagged)"),
    ("Primary_AnyInICUPos", "CAM_Neg", "POS", "Day1_Acidemia_pH_lt735",         "Day-1 pH < 7.35 (fixed)"),
    ("Joint_Day1_4Axis",    "CAM_Neg", "POS", "Joint_Day1_Acidemia_pH_lt735",   "Day-1 pH < 7.35 [4-axis joint*]"),
    ("Joint_LagDay_4Axis",  "CAM_Neg", "POS", "Joint_LagDay_Acidemia_pH_lt735", "Yesterday pH < 7.35 [4-axis joint*]"),
    ("Primary_AnyInICUPos", "CAM_Neg", "POS", "LagDay_Locked_E2_vs_E0",         "Yesterday E2 vs E0 (lagged)"),
    ("Primary_AnyInICUPos", "CAM_Neg", "POS", "Day1_ACAG_per4",                 "Day-1 ACAG (+4 mmol/L)"),
    ("Primary_AnyInICUPos", "CAM_Neg", "POS", "Day1_Lactate_log1p",             "Day-1 Lactate (+1 log-unit)"),
    ("Primary_AnyInICUPos", "CAM_Neg", "POS", "Day1_Hyperchloremic_LowSID",     "Day-1 Hyperchloremic low-SID"),
    ("Primary_AnyInICUPos", "CAM_Pos", "NEG", "Day1_Acidemia_pH_lt735",         "Day-1 pH < 7.35: CAM+ → CAM−"),
    ("Primary_AnyInICUPos", "CAM_Pos", "NEG", "LagDay_Acidemia_pH_lt735",       "Yesterday pH < 7.35: CAM+ → CAM−"),
]
ym = np.arange(len(f2_rows))[::-1]
for i, y in enumerate(ym):
    if i % 2 == 1:
        ax_m.axhspan(y - 0.45, y + 0.45, color=C_ZEB, zorder=0, lw=0)
ax_m.axhline(1.5, color="#888888", ls=":", lw=0.9, zorder=1)
ax_m.axvline(1.0, color="#222222", ls="--", lw=0.9, zorder=1)

ax_m.text(1.02, 1.01, "MIMIC-IV OR (Δpp/d)", transform=ax_m.transAxes, fontsize=7.3, fontweight="bold", color=C_M, va="bottom")
ax_m.text(1.32, 1.01, "eICU-CRD OR (Δpp/d)", transform=ax_m.transAxes, fontsize=7.3, fontweight="bold", color=C_E, va="bottom")

for idx, (sp, fs, ts, ex_k, lbl) in enumerate(f2_rows):
    y = ym[idx]
    txts = {}
    for db, col, mk, off in [("MIMIC_IV", C_M, "o", 0.17), ("eICU_CRD", C_E, "s", -0.17)]:
        r = l1[(l1.database == db) & (l1.spec == sp) & (l1.from_state == fs) & (l1.to_state == ts) & (l1.exposure == ex_k)]
        if r.empty: continue
        r = r.iloc[0]
        ax_m.errorbar(r.trans_OR, y + off,
                      xerr=[[max(r.trans_OR - r.OR_lo, 0)], [max(r.OR_hi - r.trans_OR, 0)]],
                      fmt=mk, color=col, ms=4.5, capsize=2.0, lw=1.35, zorder=3,
                      label="MIMIC-IV" if (idx == 0 and db == "MIMIC_IV") else ("eICU-CRD" if (idx == 0 and db == "eICU_CRD") else None))
        dpp = "" if pd.isna(r.std_prob_diff_pp) else f" ({rhu(r.std_prob_diff_pp, 1, True)})"
        txts[db] = f"{rhu(r.trans_OR, 2)}{dpp}"
    tm = ax_m.get_yaxis_transform()
    ax_m.text(1.02, y, txts.get("MIMIC_IV", ""), transform=tm, fontsize=7.2, color=C_M, va="center")
    ax_m.text(1.32, y, txts.get("eICU_CRD", ""), transform=tm, fontsize=7.2, color=C_E, va="center")

ax_m.set_xscale("log")
ax_m.xaxis.set_minor_locator(NullLocator()); ax_m.xaxis.set_minor_formatter(NullFormatter())
ax_m.set_xticks([0.5, 0.7, 1.0, 1.5, 2.0, 2.5]); ax_m.set_xticklabels(["0.5", "0.7", "1.0", "1.5", "2.0", "2.5"])
ax_m.set_xlim(0.42, 2.65); ax_m.set_ylim(-0.6, len(f2_rows) - 0.35)
ax_m.set_yticks(ym); ax_m.set_yticklabels([x[4] for x in f2_rows], fontsize=7.9)
ax_m.set_xlabel("Next-day multinomial transition OR (95% cluster CI; *adjusts pH, Lac, ACAG, Alb)")
ax_m.set_title("Next-day delirium onset (CAM−→CAM+) & persistence (CAM+→CAM−)", loc="left", pad=18)
ax_m.legend(frameon=False, loc="upper left", ncol=2, bbox_to_anchor=(0.0, 1.02))
# Narrow ax_m slightly so right-hand tabular column fits inside canvas cleanly
pos_m = ax_m.get_position()
ax_m.set_position([pos_m.x0, pos_m.y0, pos_m.width * 0.78, pos_m.height])

# --- Panel c (Bottom full-width): Daily Active In-ICU Delirium Share & Cumulative ICU Death (Days 2-7) ---
gs_bot = gs[1, :].subgridspec(1, 2, wspace=0.22)
days = [2, 3, 4, 5, 6, 7]
for ci, (db_k, db_t) in enumerate([("mimic", "MIMIC-IV"), ("eicu", "eICU-CRD")]):
    ax_t = fig.add_subplot(gs_bot[0, ci])
    if ci == 0:
        ptag(ax_t, "c", x=-0.10, y=1.06)
    dp = pd.read_csv(PRIV / f"{db_k}_daily_panel_v41.csv.gz")
    d1 = pd.read_csv(PRIV / f"{db_k}_stewart_day1_v4.csv")
    d1["stay_id"] = d1["stay_id"].astype(str); dp["stay_id"] = dp["stay_id"].astype(str)
    d1_ph = d1[["stay_id", "ph_last_24h"]].dropna().copy()
    d1_ph["acid"] = (d1_ph["ph_last_24h"] < 7.35).astype(int)
    sids = d1_ph["stay_id"].values
    piv = dp[dp["stay_id"].isin(set(sids)) & (dp["icu_day"] >= 2)].pivot(
        index="stay_id", columns="icu_day", values="state_any_pos").reindex(sids).ffill(axis=1)
    piv["acid"] = d1_ph.set_index("stay_id").loc[sids, "acid"].values

    for g_val, col, ls_s, lbl in [(1, C_E, "-", "Acidemia (pH < 7.35)"),
                                  (0, C_M, "-", "Non-acidemic (pH ≥ 7.35)")]:
        sub_p = piv[piv["acid"] == g_val]
        # Delirium prevalence among patients still in ICU on day d (with valid CAM or in-ICU denominator)
        in_icu_pct = []
        del_among_inicu = []
        cum_death = []
        for d in days:
            st_d = sub_p[d]
            still_in = ~st_d.isin(["DISCHARGED_ALIVE", "ICU_DEAD"])
            n_in = max(int(still_in.sum()), 1)
            del_among_inicu.append(100.0 * float((st_d == "POS").sum()) / n_in)
            cum_death.append(100.0 * float((st_d == "ICU_DEAD").sum()) / len(sub_p))
            in_icu_pct.append(n_in)
        ax_t.plot(days, del_among_inicu, color=col, lw=2.3, marker="o", ms=5.2,
                  label=f"{lbl} — In-ICU CAM+ (n={len(sub_p):,})")
        ax_t.plot(days, cum_death, color=col, lw=1.6, ls="--", marker="^", ms=4.2, alpha=0.80,
                  label=f"{lbl} — Cum. ICU death")
        # Annotate Day 2 & Day 7 endpoints
        ax_t.text(days[-1] + 0.12, del_among_inicu[-1], f"{del_among_inicu[-1]:.1f}%",
                  color=col, fontsize=7.6, fontweight="bold", va="center")
        ax_t.text(days[-1] + 0.12, cum_death[-1], f"{cum_death[-1]:.1f}%",
                  color=col, fontsize=7.2, va="center")

    ax_t.set_xlim(1.8, 7.65); ax_t.set_ylim(0, 44 if db_k == "mimic" else 34)
    ax_t.set_xticks(days); ax_t.set_xticklabels([f"Day {d}" for d in days])
    ax_t.set_ylabel("Proportion (%)" if ci == 0 else "")
    ax_t.set_title(f"{db_t}: recorded in-ICU CAM+ share (solid) & cum. ICU death (dashed)",
                   loc="left", pad=8, fontsize=8.6)
    ax_t.legend(frameon=False, loc="upper left", fontsize=7.2)

save_both(fig, "Figure2_v41_Strict_Daily_Markov_Transitions")

# ==============================================================================
# FIGURE 3: 7-Day Competing-Risk CIF Curves (with Risk Tables) & Irregular-Screening Robustness
#   a: MIMIC-IV Aalen-Johansen 24-168 h CIF (First CAM+ & ICU Death) + Risk Table
#   b: eICU-CRD Aalen-Johansen 24-168 h CIF (First CAM+ & ICU Death) + Risk Table
#   c: Triangulation across Visit Intensity HR, 200-rep IIW-OR, & Cause-Specific Cox HR
# ==============================================================================
fig = plt.figure(figsize=(12.6, 8.8), facecolor="white")
gs = fig.add_gridspec(2, 1, height_ratios=[1.12, 1.0], hspace=0.46)
gs_top = gs[0].subgridspec(1, 2, wspace=0.22)
gs_bot = gs[1].subgridspec(1, 3, wspace=0.14)

def _fmt_p(p):
    p = float(p)
    if p < 1e-3:
        return f"{p:.1e}".replace("e-0", "e−").replace("e-", "e−")
    return f"{p:.3f}" if p < 0.05 else f"{p:.2f}"

def _ts_note(db_lbl):
    c_e = l4c[(l4c.database == db_lbl) & (l4c.exposure == "Day1_Acidemia_pH_lt735") & (l4c.cause_specific_event == "1_First_CAM_Pos") & (l4c.window == "Early_24_72h")].iloc[0]
    c_l = l4c[(l4c.database == db_lbl) & (l4c.exposure == "Day1_Acidemia_pH_lt735") & (l4c.cause_specific_event == "1_First_CAM_Pos") & (l4c.window == "Late_72_168h")].iloc[0]
    d_e = l4c[(l4c.database == db_lbl) & (l4c.exposure == "Day1_Acidemia_pH_lt735") & (l4c.cause_specific_event == "2_ICU_Death_Before_CAM") & (l4c.window == "Early_24_72h")].iloc[0]
    d_l = l4c[(l4c.database == db_lbl) & (l4c.exposure == "Day1_Acidemia_pH_lt735") & (l4c.cause_specific_event == "2_ICU_Death_Before_CAM") & (l4c.window == "Late_72_168h")].iloc[0]
    return (
        f"Time-split csHR (24–72 h vs 72–168 h)\n"
        f"CAM+: {rhu(c_e.csHR,2)} vs {rhu(c_l.csHR,2)} (" + r"$P_{\mathrm{int}}$" + f" = {_fmt_p(c_e.interaction_P)})\n"
        f"Death: {rhu(d_e.csHR,2)} vs {rhu(d_l.csHR,2)} (" + r"$P_{\mathrm{int}}$" + f" = {_fmt_p(d_e.interaction_P)})"
    )

for ci, (db_lbl, db_t, early_txt) in enumerate([
    ("MIMIC_IV", f"MIMIC-IV (n = {N_M_PH_E:,} measured-pH)", _ts_note("MIMIC_IV")),
    ("eICU_CRD", f"eICU-CRD (35 hospitals, n = {N_E_PH_E:,})", _ts_note("eICU_CRD")),
]):
    # Subgrid with curve on top and compact Risk Table underneath
    sub_g = gs_top[0, ci].subgridspec(2, 1, height_ratios=[4.2, 1.15], hspace=0.06)
    ax_c = fig.add_subplot(sub_g[0])
    ptag(ax_c, "a" if ci == 0 else "b", x=-0.11, y=1.05)

    # Shaded early 24-72 h high-hazard window (vivid coral-tinted highlight)
    ax_c.axvspan(24, 72, color=C_WARN, alpha=0.70, zorder=0)
    ax_c.axvline(72, color=C_E, ls=":", lw=1.05, alpha=0.75, zorder=1)
    ax_c.text(48, 25.4, "Early window\n24–72 h", fontsize=7.8, color=C_E,
              ha="center", va="top", fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.18", fc="#fff8f6", ec=C_E, lw=0.65, alpha=0.94))

    for g_val, col, lbl_g in [(1, C_E, "Acidemia (pH < 7.35)"), (0, C_M, "Non-acidemic (pH ≥ 7.35)")]:
        sc_cam = cif[(cif.database == db_lbl) & (cif.acidemia == g_val) & (cif.event == "First_CAM_Pos")].sort_values("icu_hour")
        sc_dth = cif[(cif.database == db_lbl) & (cif.acidemia == g_val) & (cif.event == "ICU_Death_Before_CAM")].sort_values("icu_hour")
        ax_c.fill_between(sc_cam.icu_hour, sc_cam.ci_lo_pct, sc_cam.ci_hi_pct, color=col, alpha=0.16, lw=0, zorder=2)
        ax_c.plot(sc_cam.icu_hour, sc_cam.cif_pct, color=col, lw=2.4, zorder=3,
                  label=f"{lbl_g}: First CAM+ ({sc_cam.cif_pct.iloc[-1]:.1f}%)")
        ax_c.plot(sc_dth.icu_hour, sc_dth.cif_pct, color=col, lw=1.55, ls="--", zorder=3,
                  label=f"{lbl_g}: ICU death ({sc_dth.cif_pct.iloc[-1]:.1f}%)")
        # End-of-curve clean labels
        ax_c.text(169.8, sc_cam.cif_pct.iloc[-1], f"{sc_cam.cif_pct.iloc[-1]:.1f}%",
                  color=col, fontsize=8.4, fontweight="bold", va="center")
        ax_c.text(169.8, sc_dth.cif_pct.iloc[-1], f"{sc_dth.cif_pct.iloc[-1]:.1f}%",
                  color=col, fontsize=7.8, va="center")

    ax_c.text(0.955, 0.225 if ci == 0 else 0.265, early_txt, transform=ax_c.transAxes, ha="right", va="bottom",
              fontsize=7.2, color="#22313b", linespacing=1.22,
              bbox=dict(boxstyle="round,pad=0.25", fc="#fbfdfe", ec="#b7c6d0", lw=0.80, alpha=0.95))
    ax_c.set_xlim(14, 181); ax_c.set_ylim(0, 27.4)
    ax_c.set_xticks([24, 48, 72, 96, 120, 144, 168])
    ax_c.set_xticklabels([])
    ax_c.set_ylabel("Cumulative incidence (%)" if ci == 0 else "")
    ax_c.set_title(f"{db_t}: 7-day competing-risk CIF", loc="left", pad=10, fontsize=9.8)
    ax_c.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.31, 0.99), fontsize=7.5)

    # Compact Risk Table directly beneath
    ax_r = fig.add_subplot(sub_g[1])
    ax_r.set_xlim(14, 180); ax_r.set_ylim(-0.6, 1.6)
    ax_r.set_xticks([24, 48, 72, 96, 120, 144, 168])
    ax_r.set_xticklabels(["24 h", "48 h", "72 h", "96 h", "120 h", "144 h", "168 h"], fontsize=7.6)
    ax_r.set_yticks([1, 0])
    ax_r.set_yticklabels(["pH < 7.35", "pH ≥ 7.35"], fontsize=7.3, fontweight="bold")
    ax_r.get_yticklabels()[0].set_color(C_E)
    ax_r.get_yticklabels()[1].set_color(C_M)
    ax_r.spines["left"].set_visible(False); ax_r.spines["bottom"].set_color("#cccccc")
    ax_r.tick_params(axis="y", length=0)
    ax_r.set_xlabel("Time since ICU admission (hours; landmark = 24 h)", fontsize=7.8)
    for g_val, y_r, col in [(1, 1, C_E), (0, 0, C_M)]:
        sr = rtab[(rtab.database == db_lbl) & (rtab.acidemia == g_val)]
        for _, rr in sr.iterrows():
            ax_r.text(rr.icu_hour, y_r, f"{int(rr.n_at_risk):,}", ha="center", va="center",
                      fontsize=7.2, color=col)

# --- Panel c (Bottom 3 aligned panels): Visit HR, 200-rep IIW-OR, Cause-Specific Cox HR ---
f3_exps = [
    ("Single_Axis",     "Day1_Acidemia_pH_lt735",     "Acidemia (pH < 7.35)"),
    ("Joint_4Axis_IIW", "Joint_Acidemia_pH_lt735",    "Acidemia [4-axis joint*]"),
    ("Single_Axis",     "Day1_pH_per_neg0.10",        "Blood-gas pH (−0.10)"),
    ("Single_Axis",     "Day1_ACAG_per4",             "Albumin-corrected AG (+4)"),
    ("Single_Axis",     "Day1_SIG_bedside_per4",      "Bedside Stewart SIG (+4)"),
    ("Single_Axis",     "Day1_Locked_E2_vs_E0",       "Composite E2 vs E0"),
    ("Single_Axis",     "Day1_Lactate_log1p",         "Lactate (+1 log-unit)"),
    ("Single_Axis",     "Day1_Hyperchloremic_LowSID", "Hyperchloremic low-SID"),
]
y3 = np.arange(len(f3_exps))[::-1]
ax3s = [fig.add_subplot(gs_bot[0, k]) for k in range(3)]
ptag(ax3s[0], "c", x=-0.42, y=1.06)

for axk in ax3s:
    for i, y in enumerate(y3):
        if i % 2 == 1:
            axk.axhspan(y - 0.44, y + 0.44, color=C_ZEB, zorder=0, lw=0)
    axk.axvline(1.0, color="#222222", ls="--", lw=0.9, zorder=1)

# Subpanel 1: Visit intensity HR
ax = ax3s[0]
for idx, (blk, ex_k, lbl) in enumerate(f3_exps):
    for db, col, mk, off in [("MIMIC_IV", C_M, "o", 0.17), ("eICU_CRD", C_E, "s", -0.17)]:
        r = l3[(l3.database == db) & (l3.model_block == blk) & (l3.exposure == ex_k)]
        if r.empty: continue
        r = r.iloc[0]
        ax.errorbar(r.visit_intensity_HR, y3[idx] + off,
                    xerr=[[max(r.visit_intensity_HR - r.visit_HR_lo, 0)], [max(r.visit_HR_hi - r.visit_intensity_HR, 0)]],
                    fmt=mk, color=col, ms=4.5, capsize=1.9, lw=1.35, zorder=3,
                    label="MIMIC-IV" if (idx == 0 and db == "MIMIC_IV") else ("eICU-CRD" if (idx == 0 and db == "eICU_CRD") else None))
ax.set_xlim(0.76, 1.18); ax.set_xticks([0.8, 0.9, 1.0, 1.1])
ax.set_yticks(y3); ax.set_yticklabels([x[2] for x in f3_exps], fontsize=8.6)
ax.set_xlabel("Visit intensity HR (time-split at first UTA)")
ax.set_title("CAM-ICU screening rate (near-unity)", loc="left", pad=8, fontsize=9.6)
h_f3, l_f3 = ax.get_legend_handles_labels()

# Subpanel 2: 200-rep IIW-OR
ax = ax3s[1]
for idx, (blk, ex_k, lbl) in enumerate(f3_exps):
    for db, col, mk, off in [("MIMIC_IV", C_M, "o", 0.17), ("eICU_CRD", C_E, "s", -0.17)]:
        r = l3[(l3.database == db) & (l3.model_block == blk) & (l3.exposure == ex_k)]
        if r.empty: continue
        r = r.iloc[0]
        ax.errorbar(r.IIW_OR, y3[idx] + off,
                    xerr=[[max(r.IIW_OR - r.IIW_boot_lo, 0)], [max(r.IIW_boot_hi - r.IIW_OR, 0)]],
                    fmt=mk, color=col, ms=4.5, capsize=1.9, lw=1.35, zorder=3)
ax.set_xscale("log"); ax.xaxis.set_minor_locator(NullLocator()); ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xticks([0.5, 1.0, 1.5, 2.0, 2.5]); ax.set_xticklabels(["0.5", "1.0", "1.5", "2.0", "2.5"])
ax.set_xlim(0.40, 3.10); ax.set_yticks(y3); ax.set_yticklabels([])
ax.set_xlabel("Per-assessment IIW OR (200-rep cluster boot)")
ax.set_title("Inverse-intensity weighted positivity", loc="left", pad=8, fontsize=9.6)

# Subpanel 3: Competing-risk Cause-specific Cox HR
ax = ax3s[2]
for idx, (blk, ex_k, lbl) in enumerate(f3_exps):
    cblk = "Joint_4Axis_Cox" if blk == "Joint_4Axis_IIW" else "Single_Axis"
    for db, col, mk, off in [("MIMIC_IV", C_M, "o", 0.17), ("eICU_CRD", C_E, "s", -0.17)]:
        r = l4[(l4.database == db) & (l4.model_block == cblk) & (l4.exposure == ex_k) &
               (l4.cause_specific_event == "1_First_CAM_Pos")]
        if r.empty: continue
        r = r.iloc[0]
        ax.errorbar(r.csHR, y3[idx] + off,
                    xerr=[[max(r.csHR - r.csHR_lo, 0)], [max(r.csHR_hi - r.csHR, 0)]],
                    fmt=mk, color=col, ms=4.5, capsize=1.9, lw=1.35, zorder=3)
ax.set_xscale("log"); ax.xaxis.set_minor_locator(NullLocator()); ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xticks([0.7, 1.0, 1.4, 2.0]); ax.set_xticklabels(["0.7", "1.0", "1.4", "2.0"])
ax.set_xlim(0.68, 2.15); ax.set_yticks(y3); ax.set_yticklabels([])
ax.set_xlabel("Cause-specific HR (first CAM+ before exit)")
ax.set_title("Competing-risk cause-specific Cox", loc="left", pad=8, fontsize=9.6)

fig.legend(h_f3, l_f3, loc="lower center", bbox_to_anchor=(0.50, -0.03), ncol=2, frameon=False, fontsize=8.6)
save_both(fig, "Figure3_v41_IIW_CompetingCox")

# ==============================================================================
# FIGURE 4: Frozen MIMIC-to-eICU External Prediction & 17-Hospital Calibration Spread
#   a: Paired ΔAUROC vs Clinical M0 (highlighting parsimonious Routine M1)
#   b: Pooled External Decile Calibration across ALL 5,106 eICU retested stays
#   c: 17-Hospital External Calibration Heterogeneity (CITL vs Slope bubbles, M1 vs M2)
# ==============================================================================
fig = plt.figure(figsize=(13.4, 5.4), facecolor="white")
gs = fig.add_gridspec(1, 3, width_ratios=[1.18, 1.0, 1.02], wspace=0.38)

# --- Panel a: Paired ΔAUROC vs M0 ---
ax = fig.add_subplot(gs[0, 0]); ptag(ax, "a", x=-0.42, y=1.05)
_n_e_k3ret = int(m4c[(m4c.eval_subset == "2_Complete_K3_Panel_Subset") & (m4c.model == "M0_Clinical_Landmark")].iloc[0].eicu_n)
_n_e_7c = int(m4c[(m4c.eval_subset == "5_Complete_7Chem_ZeroChemImp") & (m4c.model == "M0_Clinical_Landmark")].iloc[0].eicu_n)
f4_rows = [
    (f"All ({N_E_RET:,}): + Routine pH/Lac/BUN (M1)",       "1_All_Retested_eICU",            "M1_Clin_Plus_Routine_pHLacBUN",     C_M1,  True),
    (f"All ({N_E_RET:,}): + 7-analyte panel (M2)",         "1_All_Retested_eICU",            "M2_Clin_Plus_StewartValues_NoMiss", C_M2,  False),
    (f"All ({N_E_RET:,}): + Ordering miss only (M3)",      "1_All_Retested_eICU",            "M3_Clin_Plus_OrderingMissOnly",     C_MISS,False),
    (f"All ({N_E_RET:,}): + 7-analyte & ordering (M4)",    "1_All_Retested_eICU",            "M4_Clin_Plus_Stewart_And_Miss",     "#223843", False),
    (f"Complete panel ({_n_e_k3ret:,}): + Composite K=3",  "2_Complete_K3_Panel_Subset",     "M_K3_Locked",                       C_REF, False),
    (f"Measured pH ({N_E_PH_R:,}): + Ordering miss",       "4_Observed_BloodGas_pH_Subset",  "M3_Clin_Plus_OrderingMissOnly",     C_MISS,False),
    (f"Measured pH ({N_E_PH_R:,}): + Routine (M1)",        "4_Observed_BloodGas_pH_Subset",  "M1_Clin_Plus_Routine_pHLacBUN",     C_M1,  True),
    (f"Measured pH ({N_E_PH_R:,}): + 7-analyte (M2)",      "4_Observed_BloodGas_pH_Subset",  "M2_Clin_Plus_StewartValues_NoMiss", C_E,   False),
    (f"Complete 7-chem ({_n_e_7c:,}): + 7-analyte (M2)",   "5_Complete_7Chem_ZeroChemImp",   "M2_Clin_Plus_StewartValues_NoMiss", "#7a1f3d", False),
]
y4 = np.arange(len(f4_rows))[::-1]
for i, y in enumerate(y4):
    if f4_rows[i][4]:
        ax.axhspan(y - 0.43, y + 0.43, color=C_OK, alpha=0.80, zorder=0, lw=0)
    elif i % 2 == 1:
        ax.axhspan(y - 0.43, y + 0.43, color=C_ZEB, zorder=0, lw=0)

for idx, (lbl, sub_k, mod_k, col, is_hi) in enumerate(f4_rows):
    r = m4c[(m4c.eval_subset == sub_k) & (m4c.model == mod_k)].iloc[0]
    ax.errorbar(r.dAUC_vs_Clin, y4[idx],
                xerr=[[max(r.dAUC_vs_Clin - r.dAUC_vs_Clin_lo, 0)], [max(r.dAUC_vs_Clin_hi - r.dAUC_vs_Clin, 0)]],
                fmt="D" if is_hi else "o", color=col, ms=5.8 if is_hi else 5.0, capsize=2.5, lw=1.7, zorder=3)
    ax.text(r.dAUC_vs_Clin_hi + 0.0025, y4[idx], f"{rhu(r.dAUC_vs_Clin, 3, True)}",
            va="center", fontsize=8.2, color=col, fontweight="bold")
ax.axvline(0.0, color="#222222", ls="--", lw=0.95, zorder=1)
for sep_y in [4.5, 3.5, 0.5]:
    ax.axhline(sep_y, color="#bbbbbb", ls=":", lw=0.85)
ax.set_yticks(y4); ax.set_yticklabels([x[0] for x in f4_rows], fontsize=8.3)
ax.set_xlim(-0.015, 0.108)
ax.set_xlabel("Paired ΔAUROC vs clinical M0\n(frozen MIMIC-IV models; 500 hospital boots)")
ax.set_title("External discrimination gain (eICU)", loc="left", pad=10)

# --- Panel b: Pooled External Calibration Deciles (ALL eICU retested; Colorblind & Grayscale Distinct!) ---
ax = fig.add_subplot(gs[0, 1]); ptag(ax, "b", x=-0.13, y=1.05)
ax.plot([0, 46], [0, 46], color="#777777", ls="--", lw=1.0, label="Ideal calibration")
_r_m0 = m4c[(m4c.eval_subset == "1_All_Retested_eICU") & (m4c.model == "M0_Clinical_Landmark")].iloc[0]
_r_m1 = m4c[(m4c.eval_subset == "1_All_Retested_eICU") & (m4c.model == "M1_Clin_Plus_Routine_pHLacBUN")].iloc[0]
_r_m2 = m4c[(m4c.eval_subset == "1_All_Retested_eICU") & (m4c.model == "M2_Clin_Plus_StewartValues_NoMiss")].iloc[0]
for mod_k, col, mk, ls_m, lw_m, lbl in [
    ("M0_Clinical_Landmark",              C_REF, "o", ":",  1.6, f"Clinical M0 (AUC {rhu(_r_m0.eICU_AUROC,3)} · slope {rhu(_r_m0.eICU_Slope,2)} · Brier {rhu(_r_m0.eICU_Brier,4)})"),
    ("M1_Clin_Plus_Routine_pHLacBUN",     C_M1,  "^", "-",  2.2, f"Routine M1 (AUC {rhu(_r_m1.eICU_AUROC,3)} · slope {rhu(_r_m1.eICU_Slope,2)} · Brier {rhu(_r_m1.eICU_Brier,4)})"),
    ("M2_Clin_Plus_StewartValues_NoMiss", C_M2,  "s", "--", 1.9, f"7-Analyte M2 (AUC {rhu(_r_m2.eICU_AUROC,3)} · slope {rhu(_r_m2.eICU_Slope,2)} · Brier {rhu(_r_m2.eICU_Brier,4)})"),
]:
    sc = cal[cal.model == mod_k].sort_values("decile")
    ax.plot(sc.pred_mean_pct, sc.obs_mean_pct, marker=mk, color=col, ls=ls_m, lw=lw_m,
            ms=5.2, markeredgecolor="white", markeredgewidth=0.5, label=lbl, zorder=3)

# Symmetrically annotate BOTH M1 and M2 top-decile over-prediction (100% CSV-driven; zero selective highlighting)
_m1_top = cal[cal.model == "M1_Clin_Plus_Routine_pHLacBUN"].sort_values("decile").iloc[-1]
_m2_top = cal[cal.model == "M2_Clin_Plus_StewartValues_NoMiss"].sort_values("decile").iloc[-1]
ax.annotate(f"M1 top decile:\n{rhu(_m1_top.pred_mean_pct,1)}% pred vs {rhu(_m1_top.obs_mean_pct,1)}% obs",
            xy=(_m1_top.pred_mean_pct, _m1_top.obs_mean_pct), xytext=(18.0, 26.8),
            fontsize=7.4, fontweight="bold", color=C_M1,
            arrowprops=dict(arrowstyle="->", color=C_M1, lw=1.05, connectionstyle="arc3,rad=-0.16"),
            bbox=dict(boxstyle="round,pad=0.25", fc="#eef8f5", ec=C_M1, lw=0.75))
ax.annotate(f"M2 top decile:\n{rhu(_m2_top.pred_mean_pct,1)}% pred vs {rhu(_m2_top.obs_mean_pct,1)}% obs",
            xy=(_m2_top.pred_mean_pct, _m2_top.obs_mean_pct), xytext=(24.0, 9.2),
            fontsize=7.4, fontweight="bold", color=C_M2,
            arrowprops=dict(arrowstyle="->", color=C_M2, lw=1.05, connectionstyle="arc3,rad=0.18"),
            bbox=dict(boxstyle="round,pad=0.25", fc="#f1f4f9", ec=C_M2, lw=0.75))
ax.set_xlim(0, 47.5); ax.set_ylim(0, 35.5)
ax.set_xlabel("Frozen MIMIC-IV predicted delirium risk (%)")
ax.set_ylabel("Observed eICU-CRD delirium rate (%)")
ax.set_title(f"Pooled calibration (all {N_E_RET:,} stays)", loc="left", pad=10)
ax.legend(frameon=False, loc="upper left", fontsize=7.0)

# --- Panel c: 17-Hospital External Calibration Heterogeneity (ALL 34/34 frozen points!) ---
ax = fig.add_subplot(gs[0, 2]); ptag(ax, "c", x=-0.13, y=1.05)
h_m1 = h17[h17.model == "M1_Clin_Plus_Routine_pHLacBUN"].set_index("hospitalid")
h_m2 = h17[h17.model == "M2_Clin_Plus_StewartValues_NoMiss"].set_index("hospitalid")
common_h = sorted(set(h_m1.index) & set(h_m2.index))

all_x = np.concatenate([h_m1.loc[common_h, "CITL"].values, h_m2.loc[common_h, "CITL"].values])
all_y = np.concatenate([h_m1.loc[common_h, "Slope"].values, h_m2.loc[common_h, "Slope"].values])
x_pad = 0.12 * max(all_x.max() - all_x.min(), 1.0)
y_pad = 0.10 * max(all_y.max() - all_y.min(), 1.0)
xlim_lo, xlim_hi = min(all_x.min() - x_pad, -1.05), max(all_x.max() + x_pad, 0.72)
ylim_lo, ylim_hi = min(all_y.min() - y_pad, -0.10), max(all_y.max() + y_pad, 1.55)
assert (all_x >= xlim_lo).all() and (all_x <= xlim_hi).all()
assert (all_y >= ylim_lo).all() and (all_y <= ylim_hi).all()

ax.axvline(0.0, color="#666666", ls="--", lw=0.85, zorder=1)
ax.axhline(1.0, color="#666666", ls="--", lw=0.85, zorder=1)
ax.axhline(0.0, color="#aaaaaa", ls=":", lw=0.75, zorder=1)
ax.axhspan(0.8, 1.2, color=C_OK, alpha=0.35, zorder=0)

# Highlighted Ideal Calibration Target Zone (CITL in [-0.25, +0.25], Slope in [0.8, 1.2])
ax.add_patch(FancyBboxPatch((-0.25, 0.80), 0.50, 0.40,
                            boxstyle="square,pad=0.0",
                            fc="#d7efe5", ec=C_M1, ls="--", lw=1.0, alpha=0.72, zorder=1))
ax.annotate("Ideal target zone\n(CITL ±0.25, slope 0.8–1.2)",
            xy=(0.25, 1.15), xytext=(0.45, 1.58),
            fontsize=7.2, fontweight="bold", color=C_M1, ha="center",
            arrowprops=dict(arrowstyle="->", color=C_M1, lw=0.95, connectionstyle="arc3,rad=-0.15"),
            bbox=dict(boxstyle="round,pad=0.22", fc="#f3faf7", ec=C_M1, lw=0.75), zorder=5)

# Paired hospital shift connectors (M1 -> M2)
for hid in common_h:
    ax.plot([h_m1.loc[hid, "CITL"], h_m2.loc[hid, "CITL"]],
            [h_m1.loc[hid, "Slope"], h_m2.loc[hid, "Slope"]],
            color="#c3ced6", lw=0.90, zorder=2)

s_sizes = 22 + 0.17 * h_m1.loc[common_h, "n_stays"].values
ax.scatter(h_m1.loc[common_h, "CITL"], h_m1.loc[common_h, "Slope"],
           s=s_sizes, marker="^", color=C_M1, alpha=0.88, edgecolors="white", lw=0.65, zorder=4,
           label=f"Routine M1 (med slope {h_m1.Slope.median():.2f})")
ax.scatter(h_m2.loc[common_h, "CITL"], h_m2.loc[common_h, "Slope"],
           s=s_sizes, marker="s", color=C_M2, alpha=0.88, edgecolors="white", lw=0.65, zorder=4,
           label=f"7-Analyte M2 (med slope {h_m2.Slope.median():.2f})")

# Median crosshair markers (dark rim = 17-hospital median)
ax.scatter([h_m1.CITL.median()], [h_m1.Slope.median()], s=125, marker="^", color=C_M1, edgecolors="#111111", lw=1.35, zorder=5)
ax.scatter([h_m2.CITL.median()], [h_m2.Slope.median()], s=115, marker="s", color=C_M2, edgecolors="#111111", lw=1.35, zorder=5)

ax.set_xlim(xlim_lo, max(xlim_hi, 1.42)); ax.set_ylim(ylim_lo, max(ylim_hi, all_y.max() + 0.38))
ax.set_xlabel("Hospital CITL (ideal = 0; bubble size ~ stay n)")
ax.set_ylabel("Hospital calibration slope (ideal = 1)")
ax.set_title("Inter-hospital calibration spread (17 hospitals)", loc="left", pad=10, fontsize=9.8)
ax.legend(frameon=True, facecolor="white", edgecolor="#d5dfe6", framealpha=0.94,
          loc="upper left", fontsize=7.4)
ax.text(0.98, 0.03, "Dark rim = 17-hosp median", transform=ax.transAxes,
        fontsize=7.2, color="#4a5b68", va="bottom", ha="right", style="italic")

save_both(fig, "Figure4_v41_Unified_External_Prediction_Transport")

# ==============================================================================
# BONUS: ICM GRAPHICAL / VISUAL ABSTRACT (16:9 Editorial Infographic + 3 Mini-Curves)
# ==============================================================================
fig = plt.figure(figsize=(14.2, 8.0), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1])
ax.axis("off")
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)

# --- 1. Top Editorial Masthead Banner ---
ax.add_patch(FancyBboxPatch((1.6, 88.4), 96.8, 9.8,
                            boxstyle="round,pad=0.2,rounding_size=1.1",
                            fc=C_M, ec="none", zorder=1))
ax.plot([3.0, 97.0], [88.65, 88.65], color="#5bc0be", lw=1.6, solid_capstyle="round", zorder=2)
ax.text(50.0, 94.9,
        "Blood-Gas Acidemia, Physicochemical Acid–Base Axes, and ICU Delirium",
        ha="center", va="center", fontsize=14.6, fontweight="bold", color="white", zorder=3)
ax.text(50.0, 91.0,
        f"Strict 24-h RASS-Verified Landmark Across {N_TOT_ELG:,} Non-Neurological ICU Adults in 43 US Hospitals (MIMIC-IV & eICU-CRD)",
        ha="center", va="center", fontsize=9.4, color="#d7eef2", zorder=3)

# --- 2. Compact 4-Step Study-Design Process Ribbon ---
ribbon_steps = [
    ("1. Cohorts",        f"{N_TOT_ELG:,} ICU Adults",  f"{N_M_ELG:,} MIMIC · {N_E_ELG:,} eICU (42 hosp)", "#2c4c5b"),
    ("2. Adjudication",   "Strict 24-h Landmark",       "RASS ≥ −3 verified · 0 post-ICU",                  C_M),
    ("3. Time-Varying",   "Competing Risks & IIW",      "Markov · 200-rep IIW · Cox CIF",                   C_E),
    ("4. Transport",      "Zero-Refit Validation",      f"{N_E_RET:,} eICU stays · 39 hospitals",           C_M1),
]
rx_starts = [1.8, 26.4, 51.0, 75.6]
rw = 22.6
for idx_r, (rx, (rtag, rhead, rsub, rcol)) in enumerate(zip(rx_starts, ribbon_steps)):
    ax.add_patch(FancyBboxPatch((rx, 77.6), rw, 8.6,
                                boxstyle="round,pad=0.18,rounding_size=0.9",
                                fc="#f4f8fa", ec="#c8d6df", lw=1.0, zorder=1))
    ax.add_patch(FancyBboxPatch((rx + 0.12, 77.72), 0.72, 8.36,
                                boxstyle="round,pad=0.05,rounding_size=0.35",
                                fc=rcol, ec="none", zorder=2))
    ax.text(rx + 1.7, 84.3, rtag.upper(), ha="left", va="center",
            fontsize=6.9, fontweight="bold", color=rcol, zorder=3)
    ax.text(rx + 1.7, 81.8, rhead, ha="left", va="center",
            fontsize=9.1, fontweight="bold", color="#162129", zorder=3)
    ax.text(rx + 1.7, 79.3, rsub, ha="left", va="center",
            fontsize=7.3, color="#465766", zorder=3)
    if idx_r < 3:
        ax.annotate("", xy=(rx_starts[idx_r + 1] - 0.35, 81.9),
                    xytext=(rx + rw + 0.35, 81.9),
                    arrowprops=dict(arrowstyle="-|>", color="#6b7f8e", lw=1.35, mutation_scale=11),
                    zorder=3)

# --- 3. Three Flagship Visual Storyboard Cards ---
def va_story_card(x, hdr, badge, hdr_col, kpi_bg, kpi_main, kpi_sub, bullets):
    w, y, h = 30.8, 6.2, 69.0
    # Card frame
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.22,rounding_size=1.1",
                                fc="#ffffff", ec="#cbd6df", lw=1.15, zorder=1))
    # Header bar
    ax.add_patch(FancyBboxPatch((x, y + h - 6.0), w, 6.0,
                                boxstyle="round,pad=0.22,rounding_size=1.0",
                                fc=hdr_col, ec="none", zorder=2))
    ax.text(x + 1.3, y + h - 3.0, hdr, va="center", ha="left",
            fontsize=9.0, fontweight="bold", color="white", zorder=3)
    ax.text(x + w - 1.2, y + h - 3.0, badge, va="center", ha="right",
            fontsize=7.4, fontweight="bold", color="#fff3cd", zorder=3)
    # Hero KPI strip
    ax.add_patch(FancyBboxPatch((x + 1.0, 57.2), w - 2.0, 10.6,
                                boxstyle="round,pad=0.12,rounding_size=0.8",
                                fc=kpi_bg, ec="none", zorder=2))
    if isinstance(kpi_main, tuple):
        left_txt, right_txt = kpi_main
        ax.text(x + w / 2.0 - 0.7, 64.4, left_txt, va="center", ha="right",
                fontsize=13.2, fontweight="bold", color=hdr_col, zorder=3)
        ax.text(x + w / 2.0, 64.4, "|", va="center", ha="center",
                fontsize=12.4, color="#9ab0bc", zorder=3)
        ax.text(x + w / 2.0 + 0.7, 64.4, right_txt, va="center", ha="left",
                fontsize=12.6, fontweight="bold", color="#647583", zorder=3)
    else:
        ax.text(x + w / 2.0, 64.4, kpi_main, va="center", ha="center",
                fontsize=13.4, fontweight="bold", color=hdr_col, zorder=3)
    ax.text(x + w / 2.0, 59.8, kpi_sub, va="center", ha="center",
            fontsize=7.3, color="#2f3f4c", fontweight="bold", zorder=3)
    # Divider above takeaways
    ax.plot([x + 1.2, x + w - 1.2], [19.2, 19.2], color="#dbe3e9", lw=0.95, zorder=2)
    # Two bounded bottom takeaway bullets
    by = 16.8
    for b_bold, b_rest in bullets:
        ax.text(x + 1.4, by, "•", va="top", ha="left", fontsize=8.8,
                fontweight="bold", color=hdr_col, zorder=3)
        ax.text(x + 2.5, by, b_bold, va="top", ha="left", fontsize=7.6,
                fontweight="bold", color="#162129", zorder=3)
        ax.text(x + 2.5, by - 2.45, b_rest, va="top", ha="left", fontsize=7.15,
                color="#465766", zorder=3)
        by -= 5.65

_cif_m0 = cif[(cif.database=="MIMIC_IV")&(cif.acidemia==0)&(cif.event=="First_CAM_Pos")&(cif.icu_hour==168)].iloc[0].cif_pct
_cif_m1 = cif[(cif.database=="MIMIC_IV")&(cif.acidemia==1)&(cif.event=="First_CAM_Pos")&(cif.icu_hour==168)].iloc[0].cif_pct
_cif_e0 = cif[(cif.database=="eICU_CRD")&(cif.acidemia==0)&(cif.event=="First_CAM_Pos")&(cif.icu_hour==168)].iloc[0].cif_pct
_cif_e1 = cif[(cif.database=="eICU_CRD")&(cif.acidemia==1)&(cif.event=="First_CAM_Pos")&(cif.icu_hour==168)].iloc[0].cif_pct
_ipow_m = m2[(m2.database=="MIMIC_IV")&(m2.model_block=="Single_Axis")&(m2.variable=="acidemia_ph735")].iloc[0].aOR
_ipow_e = m2[(m2.database=="eICU_CRD")&(m2.model_block=="Single_Axis")&(m2.variable=="acidemia_ph735")].iloc[0].aOR
_mk_d1_m = l1[(l1.database=="MIMIC_IV")&(l1.spec=="Primary_AnyInICUPos")&(l1.from_state=="CAM_Neg")&(l1.to_state=="POS")&(l1.exposure=="Day1_Acidemia_pH_lt735")].iloc[0].trans_OR
_mk_d1_e = l1[(l1.database=="eICU_CRD")&(l1.spec=="Primary_AnyInICUPos")&(l1.from_state=="CAM_Neg")&(l1.to_state=="POS")&(l1.exposure=="Day1_Acidemia_pH_lt735")].iloc[0].trans_OR
_mk_lg_m = l1[(l1.database=="MIMIC_IV")&(l1.spec=="Primary_AnyInICUPos")&(l1.from_state=="CAM_Neg")&(l1.to_state=="POS")&(l1.exposure=="LagDay_Acidemia_pH_lt735")].iloc[0]
_mk_lg_e = l1[(l1.database=="eICU_CRD")&(l1.spec=="Primary_AnyInICUPos")&(l1.from_state=="CAM_Neg")&(l1.to_state=="POS")&(l1.exposure=="LagDay_Acidemia_pH_lt735")].iloc[0]
_iiw_m = l3[(l3.database=="MIMIC_IV")&(l3.model_block=="Joint_4Axis_IIW")&(l3.exposure=="Joint_Acidemia_pH_lt735")].iloc[0].IIW_OR
_iiw_e = l3[(l3.database=="eICU_CRD")&(l3.model_block=="Joint_4Axis_IIW")&(l3.exposure=="Joint_Acidemia_pH_lt735")].iloc[0].IIW_OR
_hcl_m = m2[(m2.database=="MIMIC_IV")&(m2.model_block=="Single_Axis")&(m2.variable=="hypercl_lowsid")].iloc[0].aOR
_hcl_e = m2[(m2.database=="eICU_CRD")&(m2.model_block=="Single_Axis")&(m2.variable=="hypercl_lowsid")].iloc[0].aOR
_e2_0 = m3c[(m3c.database=="MIMIC_IV")&(m3c.model_step=="0_Clinical_Plus_E2")].iloc[0].E2_aOR
_e2_3 = m3c[(m3c.database=="MIMIC_IV")&(m3c.model_step=="3_Clinical_Plus_AllConstituents_With_pH_Plus_E2")].iloc[0]
_r_m1_all = m4c[(m4c.eval_subset=="1_All_Retested_eICU")&(m4c.model=="M1_Clin_Plus_Routine_pHLacBUN")].iloc[0]
_r_m2_all = m4c[(m4c.eval_subset=="1_All_Retested_eICU")&(m4c.model=="M2_Clin_Plus_StewartValues_NoMiss")].iloc[0]

va_story_card(
    1.8, "1. ACIDEMIA PRECEDES DELIRIUM", "Core Signal", C_E, "#fdf3ef",
    f"+{rhu(_cif_m1-_cif_m0,1)} pp (MIMIC)  ·  +{rhu(_cif_e1-_cif_e0,1)} pp (eICU)",
    f"Unadjusted 7-day CIF: {rhu(_cif_m1,1)} vs {rhu(_cif_m0,1)}% · {rhu(_cif_e1,1)} vs {rhu(_cif_e0,1)}%",
    [
        ("Prior-day (d−1) pH < 7.35:", f"OR {rhu(_mk_lg_m.trans_OR,2)} / {rhu(_mk_lg_e.trans_OR,2)} (+{rhu(_mk_lg_m.std_prob_diff_pp,1)} to +{rhu(_mk_lg_e.std_prob_diff_pp,1)} pp/day)"),
        ("Consistent Longitudinal Signal:", f"IPOW {rhu(_ipow_m,2)}/{rhu(_ipow_e,2)} · Markov {rhu(_mk_d1_m,2)}/{rhu(_mk_d1_e,2)} · 4-axis IIW {rhu(_iiw_m,2)}/{rhu(_iiw_e,2)}"),
    ],
)

_s3_m = g36_st[(g36_st.database=="MIMIC_IV")&(g36_st.exposure=="acidemia_ph735")&(g36_st.stress_spec=="S3_JOINT_FullBias_IPOW")].iloc[0].aOR if len(g36_st) else _ipow_m
_s3_e = g36_st[(g36_st.database=="eICU_CRD")&(g36_st.exposure=="acidemia_ph735")&(g36_st.stress_spec=="S3_JOINT_FullBias_IPOW")].iloc[0].aOR if len(g36_st) else _ipow_e
_s3_hcl_m = g36_st[(g36_st.database=="MIMIC_IV")&(g36_st.exposure=="hypercl_lowsid")&(g36_st.stress_spec=="S3_JOINT_FullBias_IPOW")].iloc[0].aOR if len(g36_st) else _hcl_m
_s3_hcl_e = g36_st[(g36_st.database=="eICU_CRD")&(g36_st.exposure=="hypercl_lowsid")&(g36_st.stress_spec=="S3_JOINT_FullBias_IPOW")].iloc[0].aOR if len(g36_st) else _hcl_e

va_story_card(
    34.6, "2. JOINT BIAS & SPECIFICITY", "Pre-t0 + Severity", C_M, "#eff6f8",
    (f"aOR {rhu(_s3_m,2)} / {rhu(_s3_e,2)}", f"{rhu(_s3_hcl_m,2)} / {rhu(_s3_hcl_e,2)}"),
    "Joint-Stress Acidemia  ·  Null HyperCl Low-SID",
    [
        ("9/9 Chronic NCOs Null:", "Acidemia null across NCOs; tonicity attenuated in eICU"),
        ("Adding pH & Labs Attenuated E2:", f"Composite E2 aOR {rhu(_e2_0,2)} → {rhu(_e2_3.E2_aOR,2)} (2Δℓ = {rhu(_e2_3.two_dLL_vs_NoE2,2)})"),
    ],
)

_l5_all = g36_loho[(g36_loho.eval_subset=="All_39H_eICU_5350")&(g36_loho.model=="L5_APACHE_FullClin_Plus_Rout3")].iloc[0] if len(g36_loho) else None
_l6_all = g36_loho[(g36_loho.eval_subset=="All_39H_eICU_5350")&(g36_loho.model=="L6_APACHE_FullClin_Plus_7Chem")].iloc[0] if len(g36_loho) else None

va_story_card(
    67.4, "3. PARSIMONY & CALIBRATION", "39 Hospitals", C_M1, "#eef7f3",
    f"M1 Slope {rhu(_r_m1_all.eICU_Slope,2)}  ·  M2 {rhu(_r_m2_all.eICU_Slope,2)}",
    f"Frozen M1/M2 slopes · eICU LOHO+APACHE: {rhu(_l5_all.LOHO_Pooled_AUROC,3)} vs {rhu(_l6_all.LOHO_Pooled_AUROC,3)}" if _l5_all is not None else f"Routine M1 vs Clinical M0 (M2 slope {rhu(_r_m2_all.eICU_Slope,2)})",
    [
        ("Parsimony Over 7-Analyte Panel:", "Routine pH+Lac+BUN matches/beats 7-analyte & SIG_full"),
        ("Local Site Recalibration Needed:", "Both M1 & M2 overpredict frozen; 17H local intercept fixes"),
    ],
)

def style_mini_ax(sub_ax, title_txt):
    sub_ax.set_facecolor("#fbfdfe")
    sub_ax.spines["top"].set_visible(False)
    sub_ax.spines["right"].set_visible(False)
    sub_ax.spines["left"].set_color("#556673")
    sub_ax.spines["bottom"].set_color("#556673")
    sub_ax.spines["left"].set_linewidth(0.75)
    sub_ax.spines["bottom"].set_linewidth(0.75)
    sub_ax.tick_params(labelsize=7.1, length=2.8, pad=2.0, colors="#2c3a45")
    sub_ax.grid(axis="y", color="#e3eaef", lw=0.6, zorder=0)
    sub_ax.set_title(title_txt, loc="left", fontsize=8.0, fontweight="bold",
                     color="#1b2b34", pad=5.5)

# --- Mini-Plot 1 (Card 1): Aalen-Johansen 7-Day CIF Curves ---
ax_va1 = fig.add_axes([0.062, 0.258, 0.244, 0.268])
style_mini_ax(ax_va1, "Unadjusted 7-day First CAM+ CIF")
ax_va1.axvspan(24, 72, color=C_WARN, alpha=0.58, zorder=0)
ax_va1.text(48, 21.8, "24–72 h\nseparation", ha="center", va="top",
            fontsize=6.5, fontweight="bold", color=C_E)

cif_va = cif[cif.event == "First_CAM_Pos"]
for db, ls_s, lw_s, show_ci in [("MIMIC_IV", "-", 1.9, True), ("eICU_CRD", "--", 1.5, False)]:
    for ac, col in [(1, C_E), (0, C_M)]:
        sub_c = cif_va[(cif_va.database == db) & (cif_va.acidemia == ac)].sort_values("icu_hour")
        if show_ci:
            ax_va1.fill_between(sub_c.icu_hour, sub_c.ci_lo_pct, sub_c.ci_hi_pct,
                                color=col, alpha=0.14, lw=0, zorder=1)
        ax_va1.plot(sub_c.icu_hour, sub_c.cif_pct, color=col, ls=ls_s, lw=lw_s, zorder=3)

# Direct endpoint labels at 168 h (clean vertical separation)
end_pts = [
    ("eICU_CRD", 1, C_E, +0.45),
    ("MIMIC_IV", 1, C_E, -0.55),
    ("eICU_CRD", 0, C_M, +0.45),
    ("MIMIC_IV", 0, C_M, -0.55),
]
for db, ac, col, dy in end_pts:
    val = cif_va[(cif_va.database == db) & (cif_va.acidemia == ac) & (cif_va.icu_hour == 168)].iloc[0].cif_pct
    ax_va1.text(170.5, val + dy, f"{val:.1f}%", va="center", ha="left",
                fontsize=6.9, fontweight="bold", color=col)

ax_va1.set_xlim(24, 192)
ax_va1.set_ylim(0, 23.0)
ax_va1.set_xticks([24, 72, 120, 168])
ax_va1.set_yticks([0, 5, 10, 15, 20])
ax_va1.set_xlabel("ICU hour (landmark 24 to 168 h)", fontsize=7.4, labelpad=2.5)
ax_va1.set_ylabel("First CAM+ (%)", fontsize=7.4, labelpad=2.5)
va1_handles = [
    Line2D([0], [0], color=C_E, lw=1.9, ls="-", label="pH < 7.35 (MIMIC — / eICU --)"),
    Line2D([0], [0], color=C_M, lw=1.9, ls="-", label="pH ≥ 7.35 (MIMIC — / eICU --)"),
]
ax_va1.legend(handles=va1_handles, frameon=False, loc="upper left",
              bbox_to_anchor=(0.0, 0.89), fontsize=6.3, handlelength=1.6, labelspacing=0.25)

# --- Mini-Plot 2 (Card 2): Continuous Blood-Gas pH Dose-Response Spline (Core Monotonic Signal) ---
ax_va2 = fig.add_axes([0.390, 0.258, 0.244, 0.268])
style_mini_ax(ax_va2, "Day-1 blood-gas pH dose–response")
ax_va2.axvspan(7.25, 7.35, color=C_WARN, alpha=0.68, zorder=0)
ax_va2.axvline(7.35, color=C_E, ls="--", lw=1.0, zorder=1)
ax_va2.text(7.345, 7.0, "Acidemia\n< 7.35", ha="right", va="bottom",
            fontsize=6.5, fontweight="bold", color=C_E)

for db, col, ls_s, lbl in [("MIMIC_IV", C_M, "-", "MIMIC-IV"), ("eICU_CRD", C_E, "--", "eICU-CRD")]:
    sub_s = spl[(spl.database == db) & (spl.variable == "BloodGas_pH")
                & (spl.x >= 7.25) & (spl.x <= 7.49)].sort_values("x")
    ax_va2.fill_between(sub_s.x, sub_s.ci_lo_pct, sub_s.ci_hi_pct,
                        color=col, alpha=0.16, lw=0, zorder=2)
    ax_va2.plot(sub_s.x, sub_s.prob_pct, color=col, ls=ls_s, lw=1.9, label=lbl, zorder=3)

ax_va2.set_xlim(7.25, 7.49)
ax_va2.set_ylim(0, 38.5)
ax_va2.set_xticks([7.25, 7.30, 7.35, 7.40, 7.45])
ax_va2.set_yticks([0, 10, 20, 30])
ax_va2.set_xlabel("Day-1 blood-gas pH", fontsize=7.4, labelpad=2.5)
ax_va2.set_ylabel("Adj. 7-day risk (%)", fontsize=7.4, labelpad=2.5)
ax_va2.legend(frameon=False, loc="upper right", fontsize=6.6, handlelength=1.6, labelspacing=0.25)

# --- Mini-Plot 3 (Card 3): Pooled External Calibration Deciles (Dual M1 + M2 Top-Decile Disclosure) ---
ax_va3 = fig.add_axes([0.718, 0.258, 0.244, 0.268])
style_mini_ax(ax_va3, f"Pooled eICU calibration (n = {N_E_RET:,})")
ax_va3.plot([0, 45], [0, 45], color="#778896", ls="--", lw=0.95, label="Ideal", zorder=1)
for mod_k, col, mk, ls_m, lw_m, lbl in [
    ("M0_Clinical_Landmark",              C_REF, "o", ":",  1.35, "Clinical M0"),
    ("M1_Clin_Plus_Routine_pHLacBUN",     C_M1,  "^", "-",  1.80, "Routine M1"),
    ("M2_Clin_Plus_StewartValues_NoMiss", C_M2,  "s", "--", 1.55, "7-Analyte M2"),
]:
    sc = cal[cal.model == mod_k].sort_values("decile")
    ax_va3.plot(sc.pred_mean_pct, sc.obs_mean_pct, marker=mk, color=col, ls=ls_m,
                lw=lw_m, ms=3.9, markeredgecolor="white", markeredgewidth=0.4, label=lbl, zorder=3)

ax_va3.annotate(f"Top decile overprediction:\nM1 {rhu(_m1_top.pred_mean_pct,1)}%→{rhu(_m1_top.obs_mean_pct,1)}% · M2 {rhu(_m2_top.pred_mean_pct,1)}%→{rhu(_m2_top.obs_mean_pct,1)}%",
                xy=(_m2_top.pred_mean_pct, _m2_top.obs_mean_pct), xytext=(14.5, 4.5),
                fontsize=6.0, fontweight="bold", color="#22303c",
                arrowprops=dict(arrowstyle="->", color=C_M2, lw=0.95, connectionstyle="arc3,rad=0.18"),
                bbox=dict(boxstyle="round,pad=0.22", fc="#f4f7f9", ec="#7a8c99", lw=0.75), zorder=4)
ax_va3.set_xlim(0, 46.5)
ax_va3.set_ylim(0, 35.0)
ax_va3.set_xticks([0, 15, 30, 45])
ax_va3.set_yticks([0, 10, 20, 30])
ax_va3.set_xlabel("Frozen MIMIC predicted risk (%)", fontsize=7.4, labelpad=2.5)
ax_va3.set_ylabel("Observed eICU (%)", fontsize=7.4, labelpad=2.5)
ax_va3.legend(frameon=False, loc="upper left", fontsize=6.4, handlelength=1.6, labelspacing=0.22)

# --- 4. Editorial Footer ---
ax.text(50.0, 2.7,
        "43-Hospital Validation  ·  Prospective testing warranted for early surveillance & local recalibration  ·  Observational risk stratification",
        ha="center", va="center", fontsize=8.0, style="italic", color="#546675")

save_both(fig, "Figure_VisualAbstract_v50_ICM")

# ==============================================================================
# SUPPLEMENTARY FIGURES S1, S2, S3 (Preserved & Typography-Polished)
# ==============================================================================
# --- ESM Figure S1: Branching Cohort Flow ---
fig, ax = plt.subplots(figsize=(10.4, 6.8), facecolor="white")
ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 100)

def box_s1(x, y, w, h, txt, fc="#f6f9fa", ec="#2b5c6b", fw="normal", fs=7.7):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.2", fc=fc, ec=ec, lw=1.15)
    ax.add_patch(p)
    ax.text(x + w/2, y + h/2, txt, ha="center", va="center", fontsize=fs, fontweight=fw, color="#1a1a1a")

def arr_s1(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#444444", lw=1.15))

_m_k3_ret = int(m4c[(m4c.eval_subset == "2_Complete_K3_Panel_Subset") & (m4c.model == "M_K3_Locked")].iloc[0].train_n_frozen)
_m_k3_inc_ret = N_M_RET - _m_k3_ret
_e_k3_inc_ret = N_E_RET - _n_e_k3ret
_n_e_allp = int(m4c[(m4c.eval_subset == "6_Complete_AllPreds_ZeroAnyImp") & (m4c.model == "M0_Clinical_Landmark")].iloc[0].eicu_n)
_m_mk_n = int(l1[(l1.database=="MIMIC_IV")&(l1.spec=="Primary_AnyInICUPos")&(l1.from_state=="CAM_Neg")&(l1.exposure=="Day1_Acidemia_pH_lt735")].iloc[0].n_transitions_all_states)
_e_mk_n = int(l1[(l1.database=="eICU_CRD")&(l1.spec=="Primary_AnyInICUPos")&(l1.from_state=="CAM_Neg")&(l1.exposure=="Day1_Acidemia_pH_lt735")].iloc[0].n_transitions_all_states)

ax.text(50, 97.5, "Branching Cohort Flow Across MIMIC-IV v3.1 and eICU-CRD v2.0",
        ha="center", va="top", fontsize=11.0, fontweight="bold")
box_s1(3,  83, 42, 10, f"MIMIC-IV v3.1 (1 hospital, 2008–2022)\n{N_M_STR:,} adult first ICU stays (>24 h, alive at 24 h,\n≥1 RASS≥−3-verified NEG CAM-ICU in [0,24] h, 0 POS/conflict)", "#eaf2f5", C_M, "bold")
box_s1(55, 83, 42, 10, f"eICU-CRD v2.0 (42 US hospitals, 2014–2015)\n{N_E_STR:,} unique adult ICU patients (>24 h, alive at 24 h,\n≥1 RASS≥−3-verified NEG CAM-ICU in [0,24] h, 0 POS/conflict)", "#fbf0ec", C_E, "bold")
arr_s1(24, 82.6, 24, 81.3); arr_s1(76, 82.6, 76, 81.3)
box_s1(5,  74.5, 38, 6.5, f"Excluded: {N_M_EXCL:,} neuro/neurosurgical\nadmissions or IV hypertonic saline/mannitol", "#f8f8f8", "#888888", fs=7.3)
box_s1(57, 74.5, 38, 6.5, f"Excluded: {N_E_EXCL:,} neuro/neurosurgical\nadmissions or IV hypertonic saline/mannitol", "#f8f8f8", "#888888", fs=7.3)
arr_s1(24, 74.1, 24, 67.4); arr_s1(76, 74.1, 76, 67.4)
box_s1(5,  58, 38, 9, f"MIMIC-IV Eligible Cohort: n = {N_M_ELG:,}\n2,423,379 labs extracted (−24 to +168 h)\nDay-1 pH measured: {N_M_PH_E:,} ({100*N_M_PH_E/N_M_ELG:.1f}%)", "#dceef2", C_M, "bold")
box_s1(57, 58, 38, 9, f"eICU-CRD Eligible Cohort: n = {N_E_ELG:,} (42 hosp)\n583,105 labs extracted (−24 to +168 h)\nDay-1 pH measured: {N_E_PH_E:,} ({100*N_E_PH_E/N_E_ELG:.1f}%)", "#f9e3dc", C_E, "bold")
arr_s1(14, 58, 14, 48); arr_s1(24, 58, 24, 31); arr_s1(34, 58, 34, 48)
arr_s1(66, 58, 66, 48); arr_s1(76, 58, 76, 31); arr_s1(86, 58, 86, 48)
box_s1(1,  37, 20, 11, f"Measured-pH Cohort\nn = {N_M_PH_E:,}\nRetested: {N_M_PH_R:,}\nCAM+: {N_M_PH_EV:,} ({100*N_M_PH_EV/N_M_PH_R:.1f}%)", "#f3f8fa", C_M, fs=7.2)
box_s1(26, 37, 21, 11, f"Complete 5-Analyte K3\nn = {N_M_K3_E:,} ({N_M_K3_INC:,} incomp.)\nRetested: {_m_k3_ret:,}\n(+{_m_k3_inc_ret:,} restored below)", "#f3f8fa", C_M, fs=7.2)
box_s1(53, 37, 20, 11, f"Measured-pH Cohort\nn = {N_E_PH_E:,} (35 hosp)\nRetested: {N_E_PH_R:,}\nCAM+: {N_E_PH_EV:,} ({100*N_E_PH_EV/N_E_PH_R:.1f}%)", "#fdf6f3", C_E, fs=7.2)
box_s1(78, 37, 21, 11, f"Complete 5-Analyte K3\nn = {N_E_K3_E:,} ({N_E_K3_INC:,} incomp.)\nRetested: {_n_e_k3ret:,}\n(+{_e_k3_inc_ret:,} restored below)", "#fdf6f3", C_E, fs=7.2)
box_s1(6,  14, 36, 16, f"ALL RETESTED PREDICTION COHORT\nn = {N_M_RET:,} ({N_M_EV:,} CAM+, {100*N_M_EV/N_M_RET:.1f}%)\nEach spec fitted ONCE in MIMIC & frozen\nStrict longitudinal (h > 24 to ICU exit):\n{_m_mk_n:,} pH Markov days", "#e4f2ed", C_M1, "bold", fs=7.3)
box_s1(58, 14, 36, 16, f"ALL RETESTED EXTERNAL VALIDATION\nn = {N_E_RET:,} ({N_E_EV:,} CAM+, {100*N_E_EV/N_E_RET:.1f}%, 39 hosp)\nIncl. {_e_k3_inc_ret:,} incomplete-panel stays\nZero-imputation subsets: n = {_n_e_7c:,} / {_n_e_allp:,}\nStrict longitudinal: {_e_mk_n:,} pH Markov days", "#e4f2ed", C_M1, "bold", fs=7.3)
box_s1(5, 2, 90, 8.2, "Audited European ICU Databases (Excluded): SICdb v1.0.8 (0 populated CAM-ICU rows across all value tables)\nHiRID v1.1.1 (0 delirium fields; RASS only)", "#f5f5f5", "#666666", fs=7.5)
save_both(fig, "FigureS1_v41_Cohort_Flow")

# --- ESM Figure S2: Acidemia Markov Robustness & Subgroup Strata ---
fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.8), gridspec_kw={"wspace": 0.62}, facecolor="white")
ax = axes[0]; ptag(ax, "a", x=-0.12, y=1.04)
rob_rows = [
    ("Primary_AnyInICUPos",      "Day1_Acidemia_pH_lt735",   "Day-1: Primary (any in-ICU CAM+)"),
    ("Sens_TrueLastCAM_DayEnd",  "Day1_Acidemia_pH_lt735",   "Day-1: True last-CAM end-of-day"),
    ("Sens_DayEnd_ExitPriority", "Day1_Acidemia_pH_lt735",   "Day-1: Exit-priority day-end"),
    ("Sens_NoPostNegSed_D1",     "Day1_Acidemia_pH_lt735",   "Day-1: No post-NEG sedation/UTA"),
    ("Sens_PriorPos_TimeSince",  "Day1_Acidemia_pH_lt735",   "Day-1: + Prior POS & Δt since CAM"),
    ("Sens_PriorInICURASS",      "Day1_Acidemia_pH_lt735",   "Day-1: Prior & in-ICU RASS only"),
    ("Sens_LandmarkOnly_Covs",   "Day1_Acidemia_pH_lt735",   "Day-1: Landmark-only covariates"),
    ("Primary_AnyInICUPos",      "LagDay_Acidemia_pH_lt735", "Lagged (d−1): Primary"),
    ("Sens_TrueLastCAM_DayEnd",  "LagDay_Acidemia_pH_lt735", "Lagged (d−1): True last-CAM"),
    ("Sens_PriorInICURASS",      "LagDay_Acidemia_pH_lt735", "Lagged (d−1): Prior & in-ICU RASS"),
    ("Sens_PriorPos_TimeSince",  "LagDay_Acidemia_pH_lt735", "Lagged (d−1): + Prior POS & Δt"),
]
yr = np.arange(len(rob_rows))[::-1]
for i, y in enumerate(yr):
    if i % 2 == 1: ax.axhspan(y - 0.44, y + 0.44, color=C_ZEB, zorder=0, lw=0)
for idx, (sp, ex_k, lbl) in enumerate(rob_rows):
    for db, col, mk, off in [("MIMIC_IV", C_M, "o", 0.17), ("eICU_CRD", C_E, "s", -0.17)]:
        r = l1[(l1.database == db) & (l1.spec == sp) & (l1.from_state == "CAM_Neg") & (l1.to_state == "POS") & (l1.exposure == ex_k)]
        if r.empty: continue
        r = r.iloc[0]
        ax.errorbar(r.trans_OR, yr[idx] + off, xerr=[[max(r.trans_OR - r.OR_lo, 0)], [max(r.OR_hi - r.trans_OR, 0)]],
                    fmt=mk, color=col, ms=4.2, capsize=1.8, lw=1.25, zorder=3,
                    label="MIMIC-IV" if (idx == 0 and db == "MIMIC_IV") else ("eICU-CRD" if (idx == 0 and db == "eICU_CRD") else None))
ax.axvline(1.0, color="#222222", ls="--", lw=0.9)
ax.axhline(3.5, color="#aaaaaa", ls=":", lw=0.8)
ax.set_xscale("log"); ax.xaxis.set_minor_locator(NullLocator()); ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xticks([0.8, 1.0, 1.5, 2.0, 2.5]); ax.set_xticklabels(["0.8", "1.0", "1.5", "2.0", "2.5"])
ax.set_xlim(0.78, 2.55); ax.set_yticks(yr); ax.set_yticklabels([x[2] for x in rob_rows], fontsize=7.8)
ax.set_xlabel("Next-day transition OR: CAM-negative → Delirium")
ax.set_title("Acidemia robustness across Markov specs", loc="left", pad=8)
h_s2, l_s2 = ax.get_legend_handles_labels()

ax = axes[1]; ptag(ax, "b", x=-0.12, y=1.04)
s2_order = [
    ("Normolactatemic (Lac < 2.0): E2 vs E0",                   "Lac < 2.0: E2 vs E0"),
    ("Normolactatemic (Lac < 2.0): Non-Lac ACAG (+4)",          "Lac < 2.0: Non-Lac ACAG (+4)"),
    ("Normolactatemic (Lac < 2.0): SIG_bedside (+4)",           "Lac < 2.0: SIG_bedside (+4)"),
    ("Hyperlactatemic (Lac >= 2.0): E2 vs E0",                  "Lac ≥ 2.0: E2 vs E0"),
    ("Compensated pH >= 7.35: E2 vs E0",                        "pH ≥ 7.35: E2 vs E0"),
    ("Compensated pH >= 7.35: ACAG (+4)",                       "pH ≥ 7.35: ACAG (+4)"),
    ("Decompensated Acidemia pH < 7.35: E2 vs E0",              "pH < 7.35: E2 vs E0"),
    ("Double-Pure (Lac < 2.0 & pH >= 7.35): Non-Lac ACAG (+4)", "Lac<2 & pH≥7.35: Non-Lac ACAG"),
    ("Triple-Pure (Lac < 2.0 & BUN < 25): Non-Lac ACAG (+4)",   "Lac<2 & BUN<25: Non-Lac ACAG"),
    ("Hypoalbuminemia (Alb < 3.0): ACAG (+4)",                  "Alb < 3.0: ACAG (+4)"),
    ("Hypoalbuminemia (Alb < 3.0): Raw AG (+4)",                "Alb < 3.0: Raw AG (+4)"),
]
ys2 = np.arange(len(s2_order))[::-1]
for i, y in enumerate(ys2):
    if i % 2 == 1: ax.axhspan(y - 0.44, y + 0.44, color=C_ZEB, zorder=0, lw=0)
for idx, (st, lbl) in enumerate(s2_order):
    for db, col, mk, off in [("MIMIC_IV", C_M, "o", 0.17), ("eICU_CRD", C_E, "s", -0.17)]:
        r = m3[(m3.database == db) & (m3.stratum_contrast == st)]
        if r.empty: continue
        r = r.iloc[0]
        ax.errorbar(r.aOR, ys2[idx] + off, xerr=[[max(r.aOR - r.aOR_lo, 0)], [max(r.aOR_hi - r.aOR, 0)]],
                    fmt=mk, color=col, ms=4.2, capsize=1.8, lw=1.25, zorder=3)
ax.axvline(1.0, color="#222222", ls="--", lw=0.9)
ax.set_xscale("log"); ax.xaxis.set_minor_locator(NullLocator()); ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xticks([0.4, 0.7, 1.0, 1.5, 2.5, 3.5]); ax.set_xticklabels(["0.4", "0.7", "1.0", "1.5", "2.5", "3.5"])
ax.set_xlim(0.28, 4.0); ax.set_yticks(ys2); ax.set_yticklabels([x[1] for x in s2_order], fontsize=7.8)
ax.set_xlabel("IPOW-adjusted OR (95% full-pipeline boot CI)")
ax.set_title("Subgroup strata (lactate, pH, BUN, Alb)", loc="left", pad=8)
fig.legend(h_s2, l_s2, loc="lower center", bbox_to_anchor=(0.50, -0.05), ncol=2, frameon=False, fontsize=8.4)
save_both(fig, "FigureS2_v41_Sensitivity_And_Purity")

# --- ESM Figure S3: Strictly ICU-Exit-Truncated 6-State Stacked Proportions (Days 2-7) ---
fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.4), sharey=True, gridspec_kw={"hspace": 0.42, "wspace": 0.14}, facecolor="white")
st_order = ["NEG", "POS", "UTA_COMA", "UNASSESSED_ICU", "DISCHARGED_ALIVE", "ICU_DEAD"]
st_cols  = {"NEG": C_M1, "POS": C_E, "UTA_COMA": "#8e5ea2", "UNASSESSED_ICU": "#d9b343",
            "DISCHARGED_ALIVE": "#b8cad4", "ICU_DEAD": "#222222"}
st_lbls  = {"NEG": "CAM-negative", "POS": "Any in-ICU CAM+", "UTA_COMA": "Coma / UTA",
            "UNASSESSED_ICU": "Unassessed in ICU", "DISCHARGED_ALIVE": "Discharged alive", "ICU_DEAD": "ICU death"}

for row_i, (db_k, db_t) in enumerate([("mimic", "MIMIC-IV"), ("eicu", "eICU-CRD")]):
    dp = pd.read_csv(PRIV / f"{db_k}_daily_panel_v41.csv.gz")
    d1 = pd.read_csv(PRIV / f"{db_k}_stewart_day1_v4.csv")
    d1["stay_id"] = d1["stay_id"].astype(str); dp["stay_id"] = dp["stay_id"].astype(str)
    d1_ph = d1[["stay_id", "ph_last_24h"]].dropna().copy()
    d1_ph["grp"] = np.where(d1_ph["ph_last_24h"] < 7.35, "Acidemia (pH < 7.35)", "Non-acidemic (pH ≥ 7.35)")
    sids = d1_ph["stay_id"].values
    piv = dp[dp["stay_id"].isin(set(sids)) & (dp["icu_day"] >= 2)].pivot(
        index="stay_id", columns="icu_day", values="state_any_pos").reindex(sids).ffill(axis=1)
    piv["grp"] = d1_ph.set_index("stay_id").loc[sids, "grp"].values
    for col_i, g_lbl in enumerate(["Non-acidemic (pH ≥ 7.35)", "Acidemia (pH < 7.35)"]):
        ax = axes[row_i, col_i]
        sub_p = piv[piv["grp"] == g_lbl]
        bot = np.zeros(len(days))
        for st in st_order:
            vals = [100.0 * (sub_p[d] == st).mean() for d in days]
            ax.bar(days, vals, bottom=bot, color=st_cols[st], width=0.70,
                   label=st_lbls[st] if (row_i == 0 and col_i == 0) else None)
            bot += np.array(vals)
        ax.set_title(f"{db_t}: {g_lbl} (n={len(sub_p):,})", loc="left", fontsize=8.6)
        ax.set_xticks(days); ax.set_xticklabels([f"Day {d}" for d in days], fontsize=7.6)
        if col_i == 0: ax.set_ylabel("Cohort proportion (%)")
        ax.set_ylim(0, 100)

h_s3, l_s3 = axes[0, 0].get_legend_handles_labels()
fig.legend(h_s3, l_s3, loc="lower center", bbox_to_anchor=(0.50, -0.04), ncol=3, frameon=False, fontsize=8.2)
save_both(fig, "FigureS3_v41_Strict_Daily_States")

print("Generated v5.0 ICM publication figures:", sorted(p.name for p in FIG.glob("*.png") if ("v41" in p.name or "VisualAbstract" in p.name)))
