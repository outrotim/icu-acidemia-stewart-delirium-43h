"""Strict charted CAM events and landmark eligibility, derived from source ICU records."""
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import bisect
import csv
import gzip

ROOT = Path(__file__).resolve().parent
PRIV = ROOT / 'private'
AUDIT = ROOT / 'audit'
F = {'228300':1,'228337':1,'229326':1,'228301':2,'228336':2,'229325':2,'228302':3,'228334':3,'228303':4,'228335':4,'229324':4}
def sets():
    return defaultdict(set)

def score(v):
    if v in ('yes','positive','pos'): return 'POS'
    if v in ('no','negative','neg'): return 'NEG'
    if v in ('uta','n/a','unable to assess') or v.startswith('unable'): return 'UTA'
    return 'UNKNOWN'

def read_events(db,stays):
    cams=defaultdict(lambda: defaultdict(set))
    rass=defaultdict(sets)
    other_rass=defaultdict(set)
    flags=defaultdict(lambda:defaultdict(set))
    if db=='mimic':
        features=defaultdict(lambda:defaultdict(lambda:defaultdict(set)))
        for r in csv.reader(gzip.open(PRIV/'mimic_event_scan.csv.gz','rt',errors='replace')):
            if len(r)<9 or r[2] not in stays:continue
            sid=r[2]; item=r[6]
            if item not in F and item not in ('228332','228096','228688'):continue
            h=(datetime.fromisoformat(r[4])-stays[sid]['intime']).total_seconds()/3600
            if not -4<=h<=176:continue
            v=r[7].strip().lower()
            if item=='228096':
                try: val=float(r[8] or v.split()[0])
                except ValueError:continue
                if val.is_integer() and -5<=val<=4:rass[sid][h].add(int(val))
            elif item=='228332':
                cams[sid][h].add(score(v));flags[sid][h].add('nursing_summary_228332')
            elif item=='228688':
                flags[sid][h].add('excluded_MD_note_228688')
            else:
                v='YES' if v.startswith('yes') or v=='present' else ('NO' if v.startswith('no') or v=='absent' else 'UTA')
                features[sid][h][F[item]].add(v)
        for sid,ts in features.items():
            for h,fs in ts.items():
                flags[sid][h].add('any_CAM_feature')
                if any(len(v)>1 for v in fs.values()):
                    z='CONFLICT'
                else:
                    d={k:next(iter(v)) for k,v in fs.items()}
                    if d.get(1)=='NO' or d.get(2)=='NO' or (d.get(3)=='NO' and d.get(4)=='NO'):z='NEG'
                    elif d.get(1)=='YES' and d.get(2)=='YES' and 'YES' in (d.get(3),d.get(4)):z='POS'
                    elif 'UTA' in d.values(): z='UTA'
                    else: z='INCOMPLETE'
                if z!='INCOMPLETE':
                    if h in cams[sid]:
                        flags[sid][h].add('summary_with_scorable_features')
                        if z in ('NEG','POS') and cams[sid][h]=={z}:flags[sid][h].add('summary_feature_concordant_binary')
                    cams[sid][h].add(z)
    else:
        sed_scale=defaultdict(sets);sed_score=defaultdict(sets)
        cam_scale=defaultdict(sets);cam_score=defaultdict(sets)
        for r in csv.reader(gzip.open(PRIV/'eicu_event_scan.csv.gz','rt',errors='replace')):
            if len(r)<8 or r[1] not in stays:continue
            name=r[6].strip(); sid=r[1]
            if name not in ('Sedation Scale','Sedation Score','Delirium Scale','Delirium Score'):continue
            if (name.startswith('Sedation') and r[5]!='Sedation Scale/Score/Goal') or (name.startswith('Delirium') and r[5]!='Delirium Scale/Score'):continue
            off=int(r[2])
            if not -240<=off<=10560:continue
            v=r[7].strip().lower();h=off/60
            table={'Sedation Scale':sed_scale,'Sedation Score':sed_score,'Delirium Scale':cam_scale,'Delirium Score':cam_score}[name]
            table[sid][h].add(v)
        for sid,ts in cam_score.items():
            for h,vals in ts.items():
                if cam_scale[sid].get(h)=={'cam-icu'}:
                    for v in vals:cams[sid][h].add(score(v))
                else:flags[sid][h].add('delirium_scale_unconfirmed')
        for sid,ts in sed_score.items():
            for h,vals in ts.items():
                if sed_scale[sid].get(h)!={'rass'}:
                    other_rass[sid].add(h)
                    flags[sid][h].add('sedation_scale_unconfirmed');continue
                for v in vals:
                    try:val=float(v)
                    except ValueError:continue
                    if val.is_integer() and -5<=val<=4:rass[sid][h].add(int(val))
    return cams,rass,other_rass,flags

def nearest(times,t):
    i=bisect.bisect_left(times,t)
    choices=[(abs(v-t),v) for v in times[max(0,i-1):i+1] if abs(v-t)<=4+1e-10]
    return min(choices)[1] if choices else None

def write_csv(name,head,rows):
    with (AUDIT/name).open('w',newline='') as f:
        w=csv.writer(f);w.writerow(head);w.writerows(rows)

def run(db,stays):
    cams,rass,other,flags=read_events(db,stays)
    stats=Counter(); who=defaultdict(set);cross=Counter(); eligible=set()
    oldpath=Path('<LOCAL_DATA_ROOT>')/f'{db}_lm24_v21.csv'
    with oldpath.open() as f:old={v['stay_id']:v for v in csv.DictReader(f)}
    sr=Counter(); opportunities=Counter()
    snap=PRIV/f'{db}_strict_cam_events.csv.gz'
    with gzip.open(snap,'wt',newline='',compresslevel=1) as f:
        writer=csv.writer(f);writer.writerow(['stay_id','icu_h','raw_cam','strict_cam','rass_h','rass','reason'])
        for sid,st in stays.items():
            if st['los_h']<=24:continue
            los=(st['outtime']-st['intime']).total_seconds()/3600 if db=='mimic' else st['los_m']/60
            death=((st['death_rel_h']) if db=='mimic' else (los if st['icu_death'] else (st['hosp_disch_m']/60 if st['hosp_mort'] and st['hosp_disch_m'] is not None else None)))
            obs_end=min(los,death if death is not None else float('inf'))
            if obs_end<=24:continue
            def count(key,n=1):
                stats[key]+=n;who[key].add(sid)
            raw_r=rass.get(sid,{})
            rt=sorted(raw_r); valid_times=[t for t in rt if 0<=t<obs_end]
            pre=[t for t in valid_times if t<=24];post=[t for t in valid_times if 24<t<168]
            other_ts=sorted(other.get(sid,[]));outs=[];nconf0=0
            for h,ft in flags.get(sid,{}).items():
                for flag in ft:count(flag)
            for h,cs in sorted(cams.get(sid,{}).items()):
                if len(cs)>1 or 'CONFLICT' in cs:raw='CONFLICT'
                else:raw=next(iter(cs))
                if h<0 or h>=168:
                    count('CAM_outside_study_window');continue
                if h>=obs_end:
                    count('CAM_at_or_after_ICU_exit_or_death');continue
                when='pre' if h<=24 else 'post'
                allq=nearest(rt,h)
                if allq is not None and (allq<=24)!=(h<=24):count('unrestricted_pair_would_cross_landmark_'+when)
                if raw=='CONFLICT': reason='conflicting_CAM';state='UTA'
                elif raw not in ('POS','NEG'): reason='chart_UTA_or_unknown';state='UTA'
                else:reason='valid';state=raw
                q=nearest(pre if h<=24 else post,h)
                v=None
                if q is not None and len(raw_r[q])==1:v=next(iter(raw_r[q]))
                if raw in ('POS','NEG'):
                    if q is None:
                        reason='RASS_scale_unconfirmed_only' if nearest(other_ts,h) is not None else 'missing_paired_RASS'
                        state='UTA'
                    elif v is None:reason='conflicting_RASS';state='UTA'
                    elif v<=-4:reason='deep_sedation';state='UTA'
                if raw=='CONFLICT' and h<=24:nconf0+=1
                count(when+':'+reason)
                outs.append((h,state,raw))
                writer.writerow([sid,format(h,'.12g'),raw,state,format(q,'.12g') if q is not None else '',v,reason])
            e0=[s for h,s,_ in outs if h<=24]
            new=int('NEG' in e0 and 'POS' not in e0 and nconf0==0)
            cross[('eligibility',int(sid in old),new)]+=1
            if not new:continue
            eligible.add(sid); later=[(h,s,r) for h,s,r in outs if h>24]
            valid=[(h,s) for h,s,_ in later if s in ('NEG','POS')]
            pos=[h for h,s in valid if s=='POS'];rawpos=any(r=='POS' for h,s,r in later)
            r0=[next(iter(raw_r[t])) for t in pre if len(raw_r[t])==1]
            st.update({'rass_min_24h':min(r0) if r0 else None,'rass_mean_24h':round(sum(r0)/len(r0),3) if r0 else None,'has_rass_24h':int(bool(r0)),
              'n_cam_early':e0.count('NEG'),'n_cam_post':len(valid),'n_uta_post':len(later)-len(valid),'post24_valid_cam':int(bool(valid)),
              'recorded_delirium_all':int(bool(pos)),'raw_unpaired_delirium':int(rawpos),'evaluable_delirium':int(bool(pos)) if valid else None,
              'first_pos_icu_h':min(pos) if pos else None})
            if sid in old:
                cross['retest_common_eligible',int(old[sid]['post24_valid_cam']),int(bool(valid))]+=1
                cross['recorded_positive_common_eligible',int(old[sid]['recorded_delirium_all']),int(bool(pos))]+=1
            terminal=(min(los,death) if death is not None and st['icu_death'] else los)
            reasons=[(144,3,0)]
            if terminal<168: reasons.append((terminal-24,0,2 if st['icu_death'] else 3))
            if pos:reasons.append((min(pos)-24,1,1))
            event_time,_,event=min(reasons); st['event_type_7d']=event;st['time_7d_h']=event_time
            nobs=0;free=0;icu_days=0;unassessed=0
            for k in range(6):
                lo=24+24*k; hi=lo+24
                ds=[s for h,s,r in later if lo<=h<hi]
                deep=any(raw_r[t] and max(raw_r[t])<=-4 for t in post if lo<=t<hi)
                if terminal>lo:icu_days+=1
                if death is not None and death<=hi: status='DEAD'
                elif los<=lo: status='DISCHARGED_ALIVE'
                elif 'POS' in ds:status='POS'
                elif deep or 'UTA' in ds and 'NEG' not in ds:status='UTA_COMA'
                elif 'NEG' in ds:status='NEG'
                else:status='UNASSESSED_ICU'
                if status in ('POS','NEG','UTA_COMA'):nobs+=1
                if status=='UNASSESSED_ICU':unassessed+=1
                if status=='NEG':free+=1
                st[f'day{k+2}_state']=status
            st.update({'icu_days_d2_d7':icu_days,'assessed_icu_days_d2_d7':nobs,'dcfd_observed_free_days':free if nobs else None,
                       'dcfd_strict_assessed':free if nobs else None,'dcfd_d2_d7':None,'dcfd_observed_days':nobs,'no_assessment_icu_days':unassessed})
    write_csv(db+'_event_reclassification.csv',['phase_reason','events_or_timestamps','stays'],[(k,n,len(who[k])) for k,n in sorted(stats.items())])
    write_csv(db+'_eligibility_crosswalk.csv',['contrast','old_v21','new_r3','stays'],[(*k,v) for k,v in sorted(cross.items())])
    print(db,'old',len(old),'full strict eligible',len(eligible),'gained',len(eligible-set(old)),'lost',len(set(old)-eligible),flush=True)
    return eligible,{s:sorted((t,next(iter(v))) for t,v in ts.items() if len(v)==1) for s,ts in rass.items()}
