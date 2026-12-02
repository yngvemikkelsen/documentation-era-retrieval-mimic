#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""
Paper 21: the derived numbers the manuscript reports that are not read directly from a
result file: normalized shortfalls d/b, record exits and their reduction under pooled
training, recovery of the backward shortfall, the pooled-training thresholds and
deficits, D/2, the dose ladder within runs, the fused-system contrasts and the tie summary.

Input:  <results>/ (contrasts/, *_seeds_summary.json, expand_eval_v2.json,
        expand_eval_v3_merged.json from paper21c_merge_eval_v1.py)
Output: <results>/derived/rev_numbers.json; prints the values
Usage:  uv run paper21c_rev_numbers_v1.py ../results
"""
import json, math, statistics as st, sys
from pathlib import Path
R=Path(sys.argv[1]); (R/'derived').mkdir(exist_ok=True); C=R/'contrasts'; T5=2.571; SEEDS=[str(s) for s in range(42,48)]
J=lambda p: json.load(open(p)); E=J(R/'expand_eval_v3_merged.json'); E2=J(R/'expand_eval_v2.json')
def summ(xs):
    xs=[float(x) for x in xs]; m=st.mean(xs); h=T5*st.stdev(xs)/math.sqrt(len(xs)); return m,m-h,m+h,sum(x>0 for x in xs),sum(x<0 for x in xs)
f4=lambda s: f"{s[0]:.4f} [{s[1]:.4f}, {s[2]:.4f}] {s[3]}/{s[4]}"
out={}
# ---- item 3: adoption flux (unadapted -> current-era model on historical records), mpnet prim_own
fx=E['flux']['mpnet']['prim_own']
for k,v in fx.items():
    ps=v['per_seed']
    for q in ('before','after','exits','entries'):
        s=summ([p[q] for p in ps]); out[f'flux|{k}|{q}']=s
    pct=summ([100*p['exits']/p['before'] for p in ps]); out[f'flux|{k}|exitpct']=pct
    print('flux',k, {q:round(out[f'flux|{k}|{q}'][0],1) for q in ('before','after','exits','entries')}, 'exit%', f4(pct))
# ---- item 4: exit reduction pooled vs current-era replacement, per run
red=[]
for s in SEEDS:
    a=J(C/f'flux_seed{s}.json')
    red.append(1-a['mimic3|own -> mixed|10']['exits']/a['mimic3|own -> cross|10']['exits'])
out['exit_reduction']=summ(red); print('exit reduction pooled vs current', f4(summ(red)))
rec=[]; rec10=[]
for s in SEEDS:
    m=J(C/f'mix_seed{s}.json'); g=J(C/f'mpnet_seed{s}_margin.json')
    rec.append(m['mimic3|2500|save']['d']/g['mrr|mimic3|2500']['d']); rec10.append(m['mimic3|r10|save']['d']/g['d_r10|mimic3|2500'])
out['recovery_mrr']=summ(rec); out['recovery_r10']=summ(rec10); print('recovery share MRR', f4(summ(rec)), 'r10', f4(summ(rec10)))
# ---- item 6: pooled optimality over query mix w (share of historical-era queries)
def env(cE,sE,cL,sL):
    # pooled better than historical-only iff w < sL/(cE+sL); better than current-only iff w > cL/(sE+cL)
    t_hist = sL/(cE+sL) if (cE+sL)>0 and sL>0 else 0.0
    t_curr = cL/(sE+cL) if (sE+cL)>0 else 1.0
    return t_hist, t_curr, t_hist>t_curr
for met,km,kr in (('MRR','2500','r10'),('recall@10','r10','r10')):
    rows=[]
    for s in SEEDS:
        m=J(C/f'mix_seed{s}.json'); k=km
        cE=m[f'mimic3|{k}|cost']['d']; sE=m[f'mimic3|{k}|save']['d']; cL=m[f'mimic4|{k}|cost']['d']; sL=m[f'mimic4|{k}|save']['d']
        rows.append(env(cE,sE,cL,sL)+(cE,sE,cL,sL))
    # mean-based
    mE=[st.mean([r[3+i] for r in rows]) for i in range(4)]
    th,tc,opt=env(*mE)
    out[f'pooled_opt|{met}']={'mean_thresholds':[th,tc,opt],'runs_opt':sum(r[2] for r in rows),'per_run':[[round(r[0],3),round(r[1],3),r[2]] for r in rows]}
    print('pooled optimality', met, 'mean: pooled>hist iff w<%.3f; pooled>current iff w>%.3f; optimal somewhere: %s'%(th,tc,opt), '| runs where pooled optimal for some w:', sum(r[2] for r in rows), [ (round(r[0],3),round(r[1],3)) for r in rows])
    # largest margin of the best single-era encoder over pooled across w (mean values): min over w of max(hist,curr)-pooled
    import numpy as np
    w=np.linspace(0,1,1001); cE,sE,cL,sL=mE
    hist_minus_pooled = w*cE - (1-w)*sL; curr_minus_pooled = (1-w)*cL - w*sE
    best=np.maximum(hist_minus_pooled,curr_minus_pooled); i=int(best.argmin())
    out[f'pooled_gap|{met}']=[float(best.min()), float(w[i])]
    print('   min over w of (best single-era − pooled) = %.4f at w=%.3f'%(best.min(), w[i]))
# ---- item 7: normalised shortfall d/b per era, per condition
def ratio_rows(get):  # get(seed)->(dE,bE,dL,bL)
    vals=[get(s) for s in SEEDS]
    rE=[a/b for a,b,_,_ in vals]; rL=[c/d for _,_,c,d in vals]
    return summ(rE), summ(rL), summ([x-y for x,y in zip(rE,rL)])
FAM={'mpnet':('mimic3','mimic4'),'e5':('mimic3','mimic4'),'pubmed':('mimic3','mimic4'),'scrub':('mimic3','mimic4'),'m3split':('mimic3_carevue','mimic3_metavision'),'within':('mimic4_early','mimic4_late')}
for f,(e0,e1) in FAM.items():
    for met in ('MRR','r10'):
        def get(s,f=f,e0=e0,e1=e1,met=met):
            g=J(C/f'{f}_seed{s}_margin.json')
            if met=='MRR': return g[f'mrr|{e0}|2500']['d'], g[f'mrr|{e0}|2500']['b'], g[f'mrr|{e1}|2500']['d'], g[f'mrr|{e1}|2500']['b']
            dE=g[f'd_r10|{e0}|2500']; bE=dE+g[f'c_r10|{e0}|2500']; dL=g[f'd_r10|{e1}|2500']; bL=dL+g[f'c_r10|{e1}|2500']; return dE,bE,dL,bL
        a,b,c=ratio_rows(get); out[f'norm|{f}|{met}']=[a,b,c]
        print('d/b', f.ljust(8), met.ljust(4), 'earlier', f4(a), '| later', f4(b), '| difference', f4(c))
for sysn,cond in (('mpnet','prim_mixed'),('bm25','prim_own'),('hybrid_mpnet','prim_own'),('hybrid_e5','prim_own'),('mpnet','rad_own'),('e5','rad_own'),('bm25','rad_own')):
    for met in ('MRR','recall@10'):
        def get(s,sysn=sysn,cond=cond,met=met):
            v=E['per_seed'][sysn][cond][s][met]; return v['d_earlier'][0], v['b_earlier'], v['d_later'][0], v['b_later']
        a,b,c=ratio_rows(get); out[f'norm|{sysn}_{cond}|{met}']=[a,b,c]
        print('d/b', f'{sysn}_{cond}'.ljust(22), met.ljust(9), 'earlier', f4(a), '| later', f4(b), '| difference', f4(c))
# ---- item 13: monotonicity of backward shortfall and D per run
S=J(R/'mpnet_seeds_summary.json')['per_run']
for met in ('MRR','recall@10'):
    for q in ('d_earlier','D'):
        mono=sum(all(S[f'{met}|{a}'][s][q] < S[f'{met}|{b}'][s][q] for a,b in ((250,500),(500,1000),(1000,2500))) for s in SEEDS)
        print('monotone', met, q, f'{mono}/6')
        out[f'mono|{met}|{q}']=mono
# ---- item 2: D/2 as average advantage of historical-era training over equally weighted eras
for met in ('MRR','recall@10'):
    v=[E['per_seed']['mpnet']['prim_own'][s][met]['D'][0]/2 for s in SEEDS]; out[f'halfD|{met}']=summ(v); print('D/2', met, f4(summ(v)))
# ---- fused system (tie rule random): levels, contrasts, D, reduction of D by fusion
TL=E['ties']['levels']
def L3(sy,seed,tr,e,met): return TL[f'{sy}__{seed}__{tr}__prim_own__{e}'][met]['random']
for fam in ('mpnet','e5'):
    for e in ('mimic3','mimic4'):
        for met in ('MRR','recall@1','recall@5','recall@10'):
            hy=[L3('hybrid_'+fam,s,e,e,met) for s in SEEDS]; bt=[L3('bm25',s,e,e,met) for s in SEEDS]; dm=[L3(fam,s,e,e,met) for s in SEEDS]
            out[f'fused|{fam}|{e}|{met}|level']=st.mean(hy)
            out[f'fused|{fam}|{e}|{met}|minus_bm25']=summ([a-b for a,b in zip(hy,bt)])
            out[f'fused|{fam}|{e}|{met}|minus_dense']=summ([a-b for a,b in zip(hy,dm)])
    for met in ('MRR','recall@10'):
        Dh=E['summary']['hybrid_'+fam]['prim_own'][met]['D']; Dd=E['summary'][fam]['prim_own'][met]['D']
        out[f'fused|{fam}|D|{met}']=[Dh['mean'],Dh['t_lo'],Dh['t_hi'],Dh['n_pos'],Dh['n_neg']]
        out[f'fused|{fam}|Dreduction|{met}']=1-Dh['mean']/Dd['mean']
        print('fused',fam,met,'D %.4f [%.4f, %.4f] %d/%d'%tuple(out[f'fused|{fam}|D|{met}']),'reduction %.3f'%out[f'fused|{fam}|Dreduction|{met}'])
for k,v in out.items():
    if k.startswith('fused|') and ('minus' in k or 'level' in k) and ('MRR' in k or 'recall@10' in k): print(k, v if isinstance(v,float) else f4(v))
# ---- ties
T=E['ties']; byS=T['by_system']
for sy in byS:
    for c,v in byS[sy].items(): out[f'ties|{sy}|{c}']=v
mxD=0; mxL=0; mxL_all=0
for sy,d in T['D'].items():
    for c,o in d.items():
        for met in ('MRR','recall@10'):
            mxD=max(mxD,abs(o[f'{met}|optimistic']['mean']-o[f'{met}|random']['mean']))
for k,lv in T['levels'].items():
    for met,v in lv.items():
        mxL_all=max(mxL_all,v['optimistic']-v['random'])
        if met=='MRR': mxL=max(mxL,v['optimistic']-v['random'])
# also excl variants: compare v2 vs v3 summaries
mxD_sum=0
for sy in E2['summary']:
    for c in E2['summary'][sy]:
        for met in ('MRR','recall@10'):
            mxD_sum=max(mxD_sum,abs(E2['summary'][sy][c][met]['D']['mean']-E['summary'][sy][c][met]['D']['mean']))
out['ties|maxD_opt_minus_random']=mxD; out['ties|maxD_v2_minus_v3_all_conditions']=mxD_sum; out['ties|max_level_MRR_opt_minus_random']=mxL; out['ties|max_level_any_opt_minus_random']=mxL_all
print('ties: max |D opt-random| %.4f; all conditions incl. excl %.4f; max MRR level gain %.4f; any metric %.4f'%(mxD,mxD_sum,mxL,mxL_all))
json.dump(out, open(R/'derived'/'rev_numbers.json','w'), default=str, indent=0)
