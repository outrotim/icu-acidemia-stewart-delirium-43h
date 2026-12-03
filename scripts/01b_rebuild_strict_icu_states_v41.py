import os
#!/usr/bin/env python3
"""
Paper 1 v4.1 — Pillar A (Closing Codex P0-2 & P1-3):
Rebuild strictly ICU-exit-truncated daily states (`state_first_event` primary &
`state_day_end` sensitivity) directly from timestamped CAM-ICU, RASS, ICU exit,
and ICU death records. Zero post-ICU ward deaths; zero post-ICU lab transitions.

Runs 100% inside sandbox (reads R3 read-only caches + v4 daily lab cache).
Outputs:
  - private/{mimic,eicu}_daily_panel_v41.csv.gz
  - private/{mimic,eicu}_stay_audit_v41.csv
  - results/V41_P02_DAILY_STATE_AUDIT.csv
"""
import csv
import gzip
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("PAPER1_ROOT", "."))
R3_PRIV = ROOT / "revision_r3/clinical/private"
V4 = ROOT / "revision_v4_mechanism"
V4_PRIV = V4 / "private"
V4_RES = V4 / "results"


def load_standalone_rass(db, stay_intime_map, stay_ids_set):
    """Extract all valid RASS timestamps (-5..+4) in [0, 168) h for eligible stays."""
    rass_by_stay = defaultdict(list)  # sid -> list of (h, val)
    if db == "mimic":
        with gzip.open(R3_PRIV / "mimic_event_scan.csv.gz", "rt", errors="replace") as f:
            for r in csv.reader(f):
                if len(r) < 9:
                    continue
                sid = r[2]
                if sid not in stay_ids_set or r[6] != "228096":
                    continue
                h = (datetime.fromisoformat(r[4]) - stay_intime_map[sid]).total_seconds() / 3600.0
                if not (0.0 <= h < 168.0):
                    continue
                v_str = r[7].strip().lower()
                try:
                    val = float(r[8] or v_str.split()[0])
                except Exception:
                    continue
                if val.is_integer() and -5 <= val <= 4:
                    rass_by_stay[sid].append((h, int(val)))
    else:
        sed_scale = defaultdict(lambda: defaultdict(set))
        sed_score = defaultdict(lambda: defaultdict(set))
        with gzip.open(R3_PRIV / "eicu_event_scan.csv.gz", "rt", errors="replace") as f:
            for r in csv.reader(f):
                if len(r) < 8:
                    continue
                sid = r[1]
                if sid not in stay_ids_set:
                    continue
                if r[5] != "Sedation Scale/Score/Goal":
                    continue
                name = r[6].strip()
                if name not in ("Sedation Scale", "Sedation Score"):
                    continue
                off = int(r[2])
                if not (0 <= off < 10080):
                    continue
                h = off / 60.0
                v = r[7].strip().lower()
                if name == "Sedation Scale":
                    sed_scale[sid][h].add(v)
                else:
                    sed_score[sid][h].add(v)
        for sid, ts in sed_score.items():
            for h, vals in ts.items():
                if sed_scale[sid].get(h) != {"rass"}:
                    continue
                parsed = set()
                for v in vals:
                    try:
                        fv = float(v)
                        if fv.is_integer() and -5 <= fv <= 4:
                            parsed.add(int(fv))
                    except Exception:
                        pass
                if len(parsed) == 1:
                    rass_by_stay[sid].append((h, next(iter(parsed))))
    for sid in rass_by_stay:
        rass_by_stay[sid].sort(key=lambda x: x[0])
    return rass_by_stay


def process_db(db_key, db_label):
    print(f"\n=== Processing {db_label} ({db_key}) ===", flush=True)
    r3 = pd.read_csv(R3_PRIV / f"{db_key}_lm24_r3.csv")
    r3 = r3[(r3["is_neuro"] == 0) & (r3["hypertonic_24h"] == 0)].copy().reset_index(drop=True)
    r3["stay_id"] = r3["stay_id"].astype(str)
    stay_ids_set = set(r3["stay_id"])

    stay_intime = {}
    if db_key == "mimic":
        for sid, it in zip(r3["stay_id"], r3["intime"]):
            stay_intime[sid] = datetime.fromisoformat(str(it))

    # Load strict timestamped CAM events
    cam_df = pd.read_csv(R3_PRIV / f"{db_key}_strict_cam_events.csv.gz")
    cam_df["stay_id"] = cam_df["stay_id"].astype(str)
    cam_df = cam_df[cam_df["stay_id"].isin(stay_ids_set)].copy()

    cam_by_stay = defaultdict(list)
    n_post_valid = 0
    n_post_cross_day_rass = 0
    n_h24_exact = 0
    n_h24_pos = 0
    for r in cam_df.itertuples(index=False):
        h = float(r.icu_h)
        sc = str(r.strict_cam)
        rh = float(r.rass_h) if pd.notna(r.rass_h) else np.nan
        cam_by_stay[r.stay_id].append((h, sc, str(r.raw_cam), rh))
        if h > 24.0 and sc in ("POS", "NEG"):
            n_post_valid += 1
            if np.isfinite(rh) and int(rh // 24) != int(h // 24):
                n_post_cross_day_rass += 1
        if abs(h - 24.0) < 1e-9:
            n_h24_exact += 1
            if sc == "POS":
                n_h24_pos += 1

    # Standalone RASS timestamps
    rass_by_stay = load_standalone_rass(db_key, stay_intime, stay_ids_set)

    # Load existing v4 daily labs panel (stay_id, icu_day, labs...)
    dp_old = pd.read_csv(V4_PRIV / f"{db_key}_daily_panel_v4.csv.gz")
    dp_old["stay_id"] = dp_old["stay_id"].astype(str)
    lab_cols = [c for c in dp_old.columns if c not in ("stay_id", "icu_day", "state")]
    lab_lookup = {}
    for r in dp_old.itertuples(index=False):
        lab_lookup[(r.stay_id, int(r.icu_day))] = {c: getattr(r, c) for c in lab_cols}

    # Audit counters
    n_stays = len(r3)
    h_last_neg_gaps = []
    n_deep_after_last_neg_d1 = 0
    n_uta_after_last_neg_d1 = 0
    n_post_icu_ward_death_stays_r3 = 0
    n_post_icu_ward_death_days_r3 = 0
    n_sameday_pos_before_icu_death = 0
    n_sameday_pos_before_disch = 0
    n_trans_total_r3 = 0
    n_trans_changed_first_event = 0
    n_trans_changed_day_end = 0
    n_r3_neg_to_dead_removed_non_icu = 0
    n_r3_neg_to_dead_removed_precedence = 0
    n_mimic_death_gt_los_2h = 0
    n_full_day_pos_ending_neg = 0
    n_full_day_pos_starting_neg = 0
    n_post_cam_attempts_total = 0
    n_post_cam_uta_total = 0
    n_post_cam_valid_total = 0
    n_post_rass_after_cam = 0
    n_post_rass_after_exit = 0

    new_panel_rows = []
    stay_audit_rows = []

    for r in r3.itertuples(index=False):
        sid = r.stay_id
        los_h = float(r.los_h)
        icu_death = int(r.icu_death)
        death_rel = float(r.death_rel_h) if (db_key == "mimic" and pd.notna(r.death_rel_h)) else np.nan
        if db_key == "mimic" and icu_death == 1 and np.isfinite(death_rel) and death_rel > los_h:
            n_mimic_death_gt_los_2h += 1
        # Strict ICU terminal time: ONLY ICU death or ICU discharge!
        if icu_death == 1 and np.isfinite(death_rel):
            icu_terminal = min(los_h, death_rel)
        else:
            icu_terminal = los_h

        evs = sorted(cam_by_stay.get(sid, []), key=lambda x: x[0])
        rs = rass_by_stay.get(sid, [])

        # Day-1 landmark status audit (unified [0, 24] baseline, (24, 168) follow-up)
        d1_negs = [h for h, sc, _, _ in evs if 0.0 <= h <= 24.0 and sc == "NEG"]
        last_neg_h = max(d1_negs) if d1_negs else np.nan
        if np.isfinite(last_neg_h):
            h_last_neg_gaps.append(24.0 - last_neg_h)
        deep_after_neg = any(val <= -4 for h, val in rs if np.isfinite(last_neg_h) and last_neg_h < h <= 24.0)
        uta_after_neg = any(sc == "UTA" for h, sc, _, _ in evs if np.isfinite(last_neg_h) and last_neg_h < h <= 24.0)
        if deep_after_neg:
            n_deep_after_last_neg_d1 += 1
        if deep_after_neg or uta_after_neg:
            n_uta_after_last_neg_d1 += 1

        # Post-24h strictly in-ICU CAM counts (STRICTLY h > 24.0 unified with L3 IIW & L4 Cox!)
        post_evs_full = [(h, sc, rh) for h, sc, _, rh in evs if 24.0 < h < min(168.0, icu_terminal)]
        n_att = len(post_evs_full)
        n_val = sum(1 for _, sc, _ in post_evs_full if sc in ("POS", "NEG"))
        n_uta = n_att - n_val
        for h, sc, rh in post_evs_full:
            if sc in ("POS", "NEG") and np.isfinite(rh):
                if rh > h + 1e-6:
                    n_post_rass_after_cam += 1
                if rh > icu_terminal + 1e-6:
                    n_post_rass_after_exit += 1
        n_post_cam_attempts_total += n_att
        n_post_cam_valid_total += n_val
        n_post_cam_uta_total += n_uta

        # Build Day 1..7 strict states (strictly h > 24.0 on Day 2 to match L3 & L4!):
        #   state_any_pos:        primary ("any valid CAM-positive during ICU day prior to exit/death")
        #   state_day_end:        exit-priority day-end occupancy (exit overrides same-day POS, any POS if full day)
        #   state_true_last_cam:  TRUE chronological end-of-day last assessable state
        #   state_prior_inicu_rass: strict sensitivity requiring paired RASS <= cam_h AND <= icu_terminal
        r3_states = {1: "NEG"}
        for d in range(2, 8):
            r3_states[d] = str(getattr(r, f"day{d}_state"))

        fe_states = {1: "NEG"}
        de_states = {1: "NEG"}
        lc_states = {1: "NEG"}
        pr_states = {1: "NEG"}
        had_r3_ward_death_flag = False

        for d in range(2, 8):
            lo = (d - 1) * 24.0
            lo_cmp = 24.0 + 1e-6 if d == 2 else lo
            hi = d * 24.0
            if r3_states[d] == "DEAD" and icu_death == 0:
                had_r3_ward_death_flag = True
                n_post_icu_ward_death_days_r3 += 1

            if icu_terminal <= lo:
                st_exit = "ICU_DEAD" if icu_death == 1 else "DISCHARGED_ALIVE"
                fe_states[d] = st_exit
                de_states[d] = st_exit
                lc_states[d] = st_exit
                pr_states[d] = st_exit
            else:
                hi_eff = min(hi, icu_terminal)
                ds_full = [(h, sc, rh) for h, sc, _, rh in evs if lo_cmp <= h < hi_eff]
                ds_t = [(h, sc) for h, sc, _ in ds_full]
                ds = [sc for _, sc in ds_t]
                valid_ds_t = [(h, sc) for h, sc in ds_t if sc in ("POS", "NEG")]
                # Prior-and-in-ICU RASS sensitivity
                ds_pr = [sc if (sc not in ("POS", "NEG") or (np.isfinite(rh) and rh <= h + 1e-6 and rh <= icu_terminal + 1e-6)) else "UTA"
                         for h, sc, rh in ds_full]
                deep_t = [(h, "UTA_COMA") for h, val in rs if lo_cmp <= h < hi_eff and val <= -4]
                deep_d = len(deep_t) > 0
                has_pos = ("POS" in ds)
                has_neg = ("NEG" in ds)
                has_uta = ("UTA" in ds)
                has_pos_pr = ("POS" in ds_pr)
                has_neg_pr = ("NEG" in ds_pr)
                has_uta_pr = ("UTA" in ds_pr)

                exited_today = (icu_terminal <= hi)
                if exited_today:
                    exit_lbl = "ICU_DEAD" if icu_death == 1 else "DISCHARGED_ALIVE"
                    if has_pos:
                        if icu_death == 1:
                            n_sameday_pos_before_icu_death += 1
                        else:
                            n_sameday_pos_before_disch += 1
                        fe_states[d] = "POS"
                        de_states[d] = exit_lbl
                        lc_states[d] = exit_lbl
                    else:
                        fe_states[d] = exit_lbl
                        de_states[d] = exit_lbl
                        lc_states[d] = exit_lbl
                    pr_states[d] = "POS" if has_pos_pr else exit_lbl
                else:
                    if has_pos:
                        st_any = "POS"
                        if valid_ds_t and valid_ds_t[-1][1] == "NEG":
                            n_full_day_pos_ending_neg += 1
                        if valid_ds_t and valid_ds_t[0][1] == "NEG":
                            n_full_day_pos_starting_neg += 1
                    elif deep_d or (has_uta and not has_neg):
                        st_any = "UTA_COMA"
                    elif has_neg:
                        st_any = "NEG"
                    else:
                        st_any = "UNASSESSED_ICU"
                    fe_states[d] = st_any
                    de_states[d] = st_any

                    if has_pos_pr:
                        pr_states[d] = "POS"
                    elif deep_d or (has_uta_pr and not has_neg_pr):
                        pr_states[d] = "UTA_COMA"
                    elif has_neg_pr:
                        pr_states[d] = "NEG"
                    else:
                        pr_states[d] = "UNASSESSED_ICU"

                    chrono = [(h, ("UTA_COMA" if sc == "UTA" else sc)) for h, sc in ds_t] + deep_t
                    if chrono:
                        chrono.sort(key=lambda x: x[0])
                        lc_states[d] = chrono[-1][1]
                    else:
                        lc_states[d] = "UNASSESSED_ICU"

        if had_r3_ward_death_flag:
            n_post_icu_ward_death_stays_r3 += 1

        for d in range(2, 8):
            prev_r3 = r3_states[d - 1]
            cur_r3 = r3_states[d]
            if prev_r3 in ("NEG", "POS"):
                n_trans_total_r3 += 1
                cur_r3_cmp = "ICU_DEAD" if cur_r3 == "DEAD" else cur_r3
                if fe_states[d] != cur_r3_cmp or fe_states[d - 1] != prev_r3:
                    n_trans_changed_first_event += 1
                if de_states[d] != cur_r3_cmp or de_states[d - 1] != prev_r3:
                    n_trans_changed_day_end += 1
                if prev_r3 == "NEG" and cur_r3 == "DEAD" and fe_states[d] != "ICU_DEAD":
                    if icu_death == 0:
                        n_r3_neg_to_dead_removed_non_icu += 1
                    else:
                        n_r3_neg_to_dead_removed_precedence += 1

        for d in range(1, 8):
            lo = (d - 1) * 24.0
            if d >= 2 and icu_terminal <= (d - 2) * 24.0:
                break
            in_icu_at_start = int(icu_terminal > lo)
            in_icu_full_day = int(icu_terminal > d * 24.0)
            # STRICTLY zero out labs on any row where patient was NOT alive in ICU through the full day!
            if in_icu_full_day == 1:
                labs = lab_lookup.get((sid, d), {c: np.nan for c in lab_cols})
            else:
                labs = {c: np.nan for c in lab_cols}
            # Time from last valid CAM on day d to end of day d (for time-since-last-assessment sensitivity!)
            hi_eff_d = min(d * 24.0, icu_terminal)
            valid_d = [h for h, sc, _, _ in evs if lo <= h < hi_eff_d and sc in ("POS", "NEG")]
            h_since_cam = round(d * 24.0 - max(valid_d), 3) if valid_d else np.nan
            row_out = {
                "stay_id": sid,
                "icu_day": d,
                "state_any_pos": fe_states[d],
                "state_day_end": de_states[d],
                "state_true_last_cam": lc_states[d],
                "state_prior_inicu_rass": pr_states[d],
                "state_r3_legacy": r3_states[d],
                "in_icu_at_day_start": in_icu_at_start,
                "in_icu_full_day": in_icu_full_day,
                "icu_terminal_h": round(icu_terminal, 3),
                "no_post_neg_sedation_d1": int(not (deep_after_neg or uta_after_neg)),
                "no_deep_sed_after_d1_neg": int(not deep_after_neg),
                "h_since_last_valid_cam": h_since_cam,
                **labs,
            }
            new_panel_rows.append(row_out)

        stay_audit_rows.append({
            "stay_id": sid,
            "icu_terminal_h": round(icu_terminal, 3),
            "strict_icu_death_le_los": int(icu_death == 1 and (not np.isfinite(death_rel) or death_rel <= los_h)),
            "h_last_neg_to_24h": round(24.0 - last_neg_h, 3) if np.isfinite(last_neg_h) else np.nan,
            "deep_sed_after_d1_neg": int(deep_after_neg),
            "uta_or_deep_after_d1_neg": int(deep_after_neg or uta_after_neg),
            "post24_cam_attempts": n_att,
            "post24_cam_valid": n_val,
            "post24_cam_uta": n_uta,
            "had_r3_post_icu_ward_death": int(had_r3_ward_death_flag),
        })

    dp_new = pd.DataFrame(new_panel_rows)
    dp_new.to_csv(V4_PRIV / f"{db_key}_daily_panel_v41.csv.gz", index=False, compression="gzip")
    sa_df = pd.DataFrame(stay_audit_rows)
    sa_df.to_csv(V4_PRIV / f"{db_key}_stay_audit_v41.csv", index=False)

    q25, q50, q75 = np.percentile(h_last_neg_gaps, [25, 50, 75])
    audit = {
        "database": db_label,
        "n_eligible_stays": n_stays,
        "last_d1_neg_to_24h_med_iqr_h": f"{q50:.2f} ({q25:.2f}-{q75:.2f})",
        "d1_deep_sed_after_last_neg_n": n_deep_after_last_neg_d1,
        "d1_deep_sed_after_last_neg_pct": round(100.0 * n_deep_after_last_neg_d1 / n_stays, 2),
        "d1_uta_or_deep_after_last_neg_n": n_uta_after_last_neg_d1,
        "d1_uta_or_deep_after_last_neg_pct": round(100.0 * n_uta_after_last_neg_d1 / n_stays, 2),
        "r3_post_icu_ward_deaths_coded_dead_stays": n_post_icu_ward_death_stays_r3,
        "r3_post_icu_ward_deaths_coded_dead_days": n_post_icu_ward_death_days_r3,
        "r3_neg_to_dead_removed_non_icu": n_r3_neg_to_dead_removed_non_icu,
        "r3_neg_to_dead_removed_precedence": n_r3_neg_to_dead_removed_precedence,
        "mimic_icu_death_within_2h_post_outtime_stays": n_mimic_death_gt_los_2h,
        "sameday_pos_before_icu_death_days": n_sameday_pos_before_icu_death,
        "sameday_pos_before_live_discharge_days": n_sameday_pos_before_disch,
        "full_day_any_pos_ending_neg_days": n_full_day_pos_ending_neg,
        "full_day_any_pos_starting_neg_days": n_full_day_pos_starting_neg,
        "post24_valid_cam_total": n_post_valid,
        "post24_cross_day_rass_n": n_post_cross_day_rass,
        "post24_cross_day_rass_pct": round(100.0 * n_post_cross_day_rass / max(n_post_valid, 1), 2),
        "exact_h24_cam_events": n_h24_exact,
        "exact_h24_cam_pos": n_h24_pos,
        "post24_in_icu_attempts": n_post_cam_attempts_total,
        "post24_in_icu_valid": n_post_cam_valid_total,
        "post24_in_icu_uta": n_post_cam_uta_total,
        "post24_rass_after_cam_n": n_post_rass_after_cam,
        "post24_rass_after_cam_pct": round(100.0 * n_post_rass_after_cam / max(n_post_cam_valid_total, 1), 2),
        "post24_rass_after_icu_exit_n": n_post_rass_after_exit,
        "legacy_r3_active_transitions_checked": n_trans_total_r3,
        "transitions_changed_any_pos_n": n_trans_changed_first_event,
        "transitions_changed_any_pos_pct": round(100.0 * n_trans_changed_first_event / max(n_trans_total_r3, 1), 2),
        "transitions_changed_day_end_n": n_trans_changed_day_end,
        "transitions_changed_day_end_pct": round(100.0 * n_trans_changed_day_end / max(n_trans_total_r3, 1), 2),
    }
    print(pd.Series(audit).to_string(), flush=True)
    return audit


if __name__ == "__main__":
    auds = [
        process_db("mimic", "MIMIC_IV"),
        process_db("eicu", "eICU_CRD"),
    ]
    out_df = pd.DataFrame(auds)
    out_df.to_csv(V4_RES / "V41_P02_DAILY_STATE_AUDIT.csv", index=False)
    print("\nSaved V41_P02_DAILY_STATE_AUDIT.csv successfully.")
