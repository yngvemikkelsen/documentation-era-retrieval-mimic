#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""
Paper 21: every value in Tables 2-5 and Supplementary Tables S1-S6 of the manuscript,
with captions, as JSON.

Input:  <results>/ and <results>/derived/rev_numbers.json (run paper21c_rev_numbers_v1.py first)
Output: <results>/derived/tables.json
Usage:  uv run paper21c_tables_v1.py ../results
"""
import json, math, statistics as st, sys
from pathlib import Path
R=Path(sys.argv[1]); C=R/'contrasts'; OUT=R/'derived'/'tables.json'; T5=2.571; SEEDS=[str(x) for x in range(42,48)]
J=lambda p: json.load(open(p))
E=J(R/'expand_eval_v3_merged.json')
def summ(xs):
    xs=[float(x) for x in xs]; m=st.mean(xs); sd=st.stdev(xs); h=T5*sd/math.sqrt(len(xs))
    return (m,m-h,m+h,sum(x>0 for x in xs),sum(x<0 for x in xs))
def n4(x): return ('−' if x<0 else '')+f"{abs(x):.4f}"
def ci(lo,hi): return f"{n4(lo)} to {n4(hi)}"
def mci(s): return f"{n4(s[0])} ({ci(s[1],s[2])})"
def runs(s): return f"{s[3]}/{s[4]}"
def es(sysn,cond,met,q):
    v=E['summary'][sysn][cond][met][q]; return (v['mean'],v['t_lo'],v['t_hi'],v['n_pos'],v['n_neg'])
FAM={'mpnet':('mimic3','mimic4'),'e5':('mimic3','mimic4'),'pubmed':('mimic3','mimic4'),'scrub':('mimic3','mimic4'),
     'm3split':('mimic3_carevue','mimic3_metavision'),'within':('mimic4_early','mimic4_late')}
NAME={'mpnet':'Primary, all-mpnet-base-v2','e5':'e5-base-v2','pubmed':'pubmedbert-base-embeddings','scrub':'MIMIC-III placeholders removed (all-mpnet-base-v2)',
      'm3split':'Calendar periods within MIMIC-III','within':'Patient cohorts within MIMIC-IV'}
SS={f:J(R/f'{f}_seeds_summary.json') for f in FAM}
def sd(f,met,dose,q):
    v=SS[f]['summary'][f'{met}|{dose}'][q]; return (v['mean'],v['t_lo'],v['t_hi'],v['n_pos'],v['n_neg'])
def marg(f,key,q=None):
    return summ([ (J(C/f'{f}_seed{s}_margin.json')[key][q] if q else J(C/f'{f}_seed{s}_margin.json')[key]) for s in SEEDS])
tables={}
# ---------------- Table 2: lexical, dense and fused, all from levels_v1.json (one evaluation pipeline)
TL=E['ties']['levels']; MET3={'MRR@10':'MRR'}
def lv(sysn,seed,tr,e,met): return TL[f'{sysn}__{seed}__{tr}__prim_own__{e}'][MET3.get(met,met)]['random']
rows=[]
for e,lab in (('mimic3','Earlier'),('mimic4','Later')):
    oth={'mimic3':'mimic4','mimic4':'mimic3'}[e]
    for met,ml in (('MRR@10','MRR@10'),('recall@1','recall@1'),('recall@5','recall@5'),('recall@10','recall@10')):
        bu=lv('bm25','None','unadapted',e,met); bt=[lv('bm25',s_,e,e,met) for s_ in SEEDS]
        du=lv('mpnet','None','unadapted',e,met); dx=[lv('mpnet',s_,oth,e,met) for s_ in SEEDS]; dm=[lv('mpnet',s_,e,e,met) for s_ in SEEDS]
        hm=[lv('hybrid_mpnet',s_,e,e,met) for s_ in SEEDS]
        rows.append([f'{lab}, {ml}', f"{bu:.4f}", f"{st.mean(bt):.4f}", f"{du:.4f}", f"{st.mean(dx):.4f}", f"{st.mean(dm):.4f}", f"{st.mean(hm):.4f}",
                     mci(summ([a-b for a,b in zip(dm,bt)])), mci(summ([a-b for a,b in zip(hm,bt)]))])
tables['T2']={'caption':'Table 2. Lexical, dense and fused retrieval at 2,500 steps, on the same 1,000-document candidate sets per era, same-note-derived queries, all from one evaluation pipeline. Dense: all-mpnet-base-v2 unadapted, adapted on the other era (mismatched) and adapted on the era retrieved (matched). BM25: untuned, and tuned on the training sample of the era retrieved. Fused: reciprocal-rank fusion of the matched dense encoder with BM25 tuned on the same era. Values are means over six training runs; the last two columns are differences with 95% t intervals across runs. Tied scores are ordered by a fixed random order of the documents, independent of the target (Section 2.11).',
 'header':['Era and metric','BM25, untuned','BM25, tuned','Dense, unadapted','Dense, mismatched','Dense, matched','Fused, matched','Dense matched − tuned BM25 (95% CI)','Fused matched − tuned BM25 (95% CI)'],'rows':rows,'widths':[1500,1000,1000,1100,1150,1050,1050,2300,2300],'landscape':True}
# ---------------- Table 3: recall by training set
rows=[]
for e,lab in (('mimic3','Earlier'),('mimic4','Later')):
    oth={'mimic3':'mimic4','mimic4':'mimic3'}[e]
    for met in ('MRR@10','recall@1','recall@5','recall@10'):
        rows.append([f'{lab}, {met}', f"{lv('mpnet','None','unadapted',e,met):.4f}", f"{st.mean([lv('mpnet',s_,oth,e,met) for s_ in SEEDS]):.4f}",
                     f"{st.mean([lv('mpnet',s_,'mixed',e,met) for s_ in SEEDS]):.4f}", f"{st.mean([lv('mpnet',s_,e,e,met) for s_ in SEEDS]):.4f}"])
tables['T3']={'caption':'Table 3. MRR@10 and recall by training set at 2,500 steps, all-mpnet-base-v2, mean over six training runs. "Both eras" is the pooled training set of 9,000 notes from each era; the other adapted encoders trained on 18,000 notes from one era. The historical-era encoder is the one adapted on earlier-era notes, matched on earlier-era and mismatched on later-era records; the pooled-training thresholds in Section 3.5 follow from the MRR@10 and recall@10 rows.',
 'header':['Era of records retrieved','Unadapted','Mismatched','Both eras','Matched'],'rows':rows,'widths':[2600,1650,1650,1650,1650]}
# ---------------- Table 4: flux
def fl(key,q): return summ([J(C/f'flux_seed{s}.json')[key][q] for s in SEEDS])
spec=[('Historical records, matched to current-era encoder (replacement)','mimic3|own -> cross|10'),
      ('Historical records, matched to pooled encoder','mimic3|own -> mixed|10'),
      ('Current records, matched to historical-era encoder','mimic4|own -> cross|10'),
      ('Historical records, unadapted to historical-era encoder (first adoption on historical notes)','mimic3|unadapted -> own|10')]
rows=[]
for lab,k in spec:
    b,a,x,e,p=(fl(k,q) for q in ('from','to','exits','entries','exit_pct_of_from'))
    rows.append([lab, f"{b[0]:.1f}", f"{a[0]:.1f}", f"{x[0]:.1f}", f"{e[0]:.1f}", f"{p[0]:.1f}% ({p[1]:.1f} to {p[2]:.1f})"])
ps=E['flux']['mpnet']['prim_own']['unadapted_to_m4_on_earlier']['per_seed']
b,a,x,e=(summ([q[k] for q in ps]) for k in ('before','after','exits','entries')); p=summ([100*q['exits']/q['before'] for q in ps])
rows.append(['Historical records, unadapted to current-era encoder (first adoption on current notes)', f"{b[0]:.1f}", f"{a[0]:.1f}", f"{x[0]:.1f}", f"{e[0]:.1f}", f"{p[0]:.1f}% ({p[1]:.1f} to {p[2]:.1f})"])
tables['T4']={'caption':'Table 4. Records entering and leaving the top 10 at 2,500 steps, out of 1,000 queries per era, all-mpnet-base-v2, mean over six training runs. Exits and entries are counted per query and their difference is the change in recall@10. The final column gives exits as a percentage of the records retrieved before the change, with a 95% t interval across runs.',
 'header':['Change','Retrieved before','After','Exits','Entries','Exits, % of before (95% CI)'],'rows':rows,'widths':[3400,1050,900,900,900,1850]}
# ---------------- Table 5: D by condition
rows=[]
NORM=J(R/'derived'/'rev_numbers.json')
def pct(v): return ('−' if v<0 else '')+f"{abs(100*v):.1f}%"
def addrow(lab, bE,bL,dE,dL,DM,DR,nk=None):
    if nk and nk in NORM:
        nE,nL=NORM[nk][0][0],NORM[nk][1][0]; ne,nl=pct(nE),pct(nL)
    else: ne=nl='—'
    rows.append([lab, n4(bE), n4(bL), n4(dE), n4(dL), ne, nl, mci(DM), runs(DM), mci(DR), runs(DR)])
for f in ('mpnet','e5','pubmed','scrub'):
    e0,e1=FAM[f]
    addrow(NAME[f], marg(f,f'mrr|{e0}|2500','b')[0], marg(f,f'mrr|{e1}|2500','b')[0], sd(f,'MRR',2500,'d_earlier')[0], sd(f,'MRR',2500,'d_later')[0], sd(f,'MRR',2500,'D'), sd(f,'recall@10',2500,'D'), f'norm|{f}|MRR')
g=lambda s,c,m,q: es(s,c,m,q)
addrow('One index holding both eras (all-mpnet-base-v2)', g('mpnet','prim_mixed','MRR','b_earlier')[0], g('mpnet','prim_mixed','MRR','b_later')[0], g('mpnet','prim_mixed','MRR','d_earlier')[0], g('mpnet','prim_mixed','MRR','d_later')[0], g('mpnet','prim_mixed','MRR','D'), g('mpnet','prim_mixed','recall@10','D'), 'norm|mpnet_prim_mixed|MRR')
for f in ('m3split','within'):
    e0,e1=FAM[f]
    addrow(NAME[f], marg(f,f'mrr|{e0}|2500','b')[0], marg(f,f'mrr|{e1}|2500','b')[0], sd(f,'MRR',2500,'d_earlier')[0], sd(f,'MRR',2500,'d_later')[0], sd(f,'MRR',2500,'D'), sd(f,'recall@10',2500,'D'), f'norm|{f}|MRR')
for s_,lab,cond in (('bm25','BM25, tuned under the same protocol','prim_own'),('hybrid_mpnet','Fusion, all-mpnet-base-v2 with BM25','prim_own'),('hybrid_e5','Fusion, e5-base-v2 with BM25','prim_own'),
                    ('mpnet','Cross-note queries, all-mpnet-base-v2','rad_own'),('e5','Cross-note queries, e5-base-v2','rad_own'),('bm25','Cross-note queries, BM25 tuned','rad_own')):
    nk=f'norm|{s_}_{cond}|MRR' if s_.startswith('hybrid') else None
    addrow(lab, g(s_,cond,'MRR','b_earlier')[0], g(s_,cond,'MRR','b_later')[0], g(s_,cond,'MRR','d_earlier')[0], g(s_,cond,'MRR','d_later')[0], g(s_,cond,'MRR','D'), g(s_,cond,'recall@10','D'), nk)
tables['T5']={'caption':'Table 5. The matched-era benefit b, the shortfall d and the normalised shortfall d/b in MRR@10, and the asymmetry D = d(earlier) − d(later), across conditions. Dense and fused systems are scored at 2,500 training steps; BM25 has no training steps, and for BM25 b is the gain from tuning over the untuned index. Values are means over six training runs with 95% t intervals across runs; d/b is the mean of the per-run ratios; "Runs" gives the number of runs in which D was positive and negative. d/b is not given where b is close to zero (BM25 and cross-note rows), because the ratio is then unstable. For the two within-database splits, "earlier" and "later" denote the CareVue (2001–2008) and MetaVision (2008–2012) periods of MIMIC-III and the 2008–2016 and 2017–2019 anchor-band cohorts of MIMIC-IV. Cross-note rows score queries from radiology impressions against the admission\'s discharge summary with shared text removed; all other rows score same-note-derived queries.',
 'header':['Condition','b earlier','b later','d earlier','d later','d/b earlier','d/b later','D, MRR@10 (95% CI)','Runs','D, recall@10 (95% CI)','Runs'],'rows':rows,'widths':[2500,780,780,780,780,780,780,1900,560,1900,560],'landscape':True}
# ================= SUPPLEMENTARY
S={}
# S1 per-run
rows=[]
for f in ('mpnet','e5'):
    cl=SS[f]['clustered_D_top_dose']
    for s_ in map(str,SEEDS):
        m=cl[s_]['MRR']; r=cl[s_]['recall@10']
        rows.append([NAME[f], s_, f"{n4(m[0])} ({ci(m[1],m[2])})", f"{n4(r[0])} ({ci(r[1],r[2])})"])
for f in ('pubmed','scrub','m3split','within'):
    pr=SS[f]['per_run']
    for s_ in map(str,SEEDS):
        rows.append([NAME[f], s_, n4(pr['MRR|2500'][s_]['D']), n4(pr['recall@10|2500'][s_]['D'])])
S['S1']={'caption':'Supplementary Table S1. The asymmetry D at 2,500 steps in each training run. For the two encoders re-evaluated with stored patient attribution, the patient-clustered 95% interval of each run is given (2,000 resamples, each era resampled by patient separately). Runs differ in training seed and in the draw of training notes; the evaluation queries are identical in every run.',
 'header':['Condition','Run (seed)','D, MRR@10','D, recall@10'],'rows':rows,'widths':[3800,1100,2500,2500]}
# S2 every contrast
rows=[]
for f in FAM:
    e0,e1=FAM[f]
    for e,lab in ((e0,'earlier'),(e1,'later')):
        for q in ('b','c','d'):
            mrr=marg(f,f'mrr|{e}|2500',q)
            cells=[mci(mrr)]
            for k in (1,5,10):
                if q=='b':
                    xs=[J(C/f'{f}_seed{s}_margin.json')[f'c_r{k}|{e}|2500']+J(C/f'{f}_seed{s}_margin.json')[f'd_r{k}|{e}|2500'] for s in SEEDS]; cells.append(mci(summ(xs)))
                else:
                    cells.append(mci(marg(f,f'{q}_r{k}|{e}|2500')))
            rows.append([NAME[f], lab, q]+cells)
S['S2']={'caption':'Supplementary Table S2. Every contrast at 2,500 steps in the six conditions trained in the two-by-two design (the pooled-training arm, the single two-era index, the enlarged pools, BM25, the fused systems and the cross-note queries are reported in Tables 3–5 and Supplementary Tables S4–S5). On the records of each era: b = adapted on that era minus unadapted, c = adapted on the other era minus unadapted, d = adapted on that era minus adapted on the other era (b = c + d); same-note-derived queries, own-era pools of 1,000 documents. For the within-database splits, earlier and later are the CareVue and MetaVision periods of MIMIC-III and the 2008–2016 and 2017–2019 anchor-band cohorts of MIMIC-IV. Means over six training runs with 95% t intervals across runs; recall contrasts for b are computed per run as c + d.',
 'header':['Condition','Records','Contrast','MRR@10','recall@1','recall@5','recall@10'],'rows':rows,'widths':[2600,800,700,1800,1800,1800,1800],'landscape':True}
# S3 dose ladder
rows=[]
for f in FAM:
    for dose in (250,500,1000,2500):
        rows.append([NAME[f], f"{dose:,}", mci(sd(f,'MRR',dose,'d_earlier')), mci(sd(f,'MRR',dose,'d_later')), mci(sd(f,'MRR',dose,'D'))+' '+runs(sd(f,'MRR',dose,'D')), mci(sd(f,'recall@10',dose,'D'))+' '+runs(sd(f,'recall@10',dose,'D'))])
S['S3']={'caption':'Supplementary Table S3. The shortfalls and the asymmetry by training dose. Means over six training runs with 95% t intervals across runs; the last two columns also give the number of runs in which D was positive/negative.',
 'header':['Condition','Steps','d earlier, MRR@10','d later, MRR@10','D, MRR@10','D, recall@10'],'rows':rows,'widths':[2600,700,2100,2100,2400,2400],'landscape':True}
# S4 radiology
rows=[]
for s_,lab in (('mpnet','all-mpnet-base-v2'),('e5','e5-base-v2'),('bm25','BM25, tuned'),('hybrid_mpnet','Fusion, all-mpnet-base-v2 with BM25'),('hybrid_e5','Fusion, e5-base-v2 with BM25')):
    for cond,cl_ in (('rad_own','Own-era pool'),('rad_own_excl','Own-era pool, no shared text'),('rad_mixed','One index, both eras'),('rad_mixed_excl','One index, no shared text')):
        rows.append([lab, cl_, n4(g(s_,cond,'MRR','b_earlier')[0]), n4(g(s_,cond,'MRR','b_later')[0]), mci(g(s_,cond,'MRR','d_earlier')), mci(g(s_,cond,'MRR','d_later')), mci(g(s_,cond,'MRR','D'))+' '+runs(g(s_,cond,'MRR','D')), mci(g(s_,cond,'recall@10','D'))+' '+runs(g(s_,cond,'recall@10','D'))])
S['S4']={'caption':'Supplementary Table S4. Cross-note-derived queries from radiology impressions at 2,500 steps (BM25 untrained): the impression of the last radiology report of an admission scored against that admission\'s discharge summary with every shared five-word sequence removed. "No shared text" restricts to admissions whose impression shared no five-word sequence with the summary before removal (643 MIMIC-III and 488 MIMIC-IV queries). Means over six training runs with 95% t intervals across runs; b and d in MRR@10.',
 'header':['System','Condition','b earlier','b later','d earlier','d later','D, MRR@10','D, recall@10'],'rows':rows,'widths':[2000,1900,800,800,1900,1900,2200,2200],'landscape':True}
# S5 large pools
rows=[]
for s_,lab in (('mpnet','all-mpnet-base-v2'),('e5','e5-base-v2'),('bm25','BM25, tuned')):
    for n in ('2500','5000','5801'):
        Lg=E['large'][s_][n]
        m=Lg['MRR']; r=Lg['recall@10']; lv=m['levels']
        rows.append([lab, f"{int(n):,}", f"{n4(m['d_earlier'][0])} ({ci(m['d_earlier'][1],m['d_earlier'][2])})", f"{n4(m['d_later'][0])} ({ci(m['d_later'][1],m['d_later'][2])})", f"{n4(m['D'][0])} ({ci(m['D'][1],m['D'][2])})", f"{n4(r['D'][0])} ({ci(r['D'][1],r['D'][2])})", f"{lv['mimic3']['matched']:.4f} / {lv['mimic4']['matched']:.4f}"])
S['S5']={'caption':'Supplementary Table S5. Enlarged candidate pools, first training run (seed 42) only: the 1,000 targets of each era plus further evaluation-split notes of the same era as distractors, both eras in one index. Intervals are patient-clustered (2,000 resamples). The last column gives the matched-era MRR@10 on earlier/later records; for BM25, matched means tuned on the era retrieved.',
 'header':['System','Candidates per era','d earlier, MRR@10','d later, MRR@10','D, MRR@10','D, recall@10','Matched MRR@10, earlier/later'],'rows':rows,'widths':[1900,1100,2100,2100,2100,2100,1800],'landscape':True}
# S6 diag
Dg=J(R/'diag_v2.json')
FN={'target_words':'Target length (words)','query_words':'Query length (words)','overlap':'Query words found in target (share)','bm25_rank':'Untuned BM25 rank of target','other_era_oov':'Target vocabulary rare in the other era (share)'}
rows=[]
for met,ml in (('MRR','MRR@10'),('recall@10','recall@10')):
    raw=Dg['B_standardised_D'][met]['raw']
    rows.append([ml,'None (raw D)', f"{n4(raw['D'])} ({ci(raw['ci'][0],raw['ci'][1])})", '—'])
    for k,lab in FN.items():
        v=Dg['B_standardised_D'][met][k]
        rows.append([ml, lab, f"{n4(v['D_std'])} ({ci(v['ci'][0],v['ci'][1])})", n4(v['D_std_minus_D_raw'])])
S['S6']={'caption':'Supplementary Table S6. The asymmetry D, all-mpnet-base-v2 at 2,500 steps, directly standardised to a common distribution of each per-query feature. Per-query shortfalls were averaged over the six training runs; strata are tertiles of both eras pooled (three classes for the BM25 rank), weighted by the pooled share of queries. Intervals are patient-clustered (2,000 resamples, each era resampled separately). The first row of each metric is the unstandardised D of the run-averaged per-query contrasts.',
 'header':['Metric','Standardised on','D (95% CI)','Change from raw D'],'rows':rows,'widths':[1200,3900,2600,1800]}
json.dump({'main':tables,'supp':S}, open(OUT,'w'), ensure_ascii=False, indent=1)
for k,v in {**tables,**S}.items(): print(k, len(v['rows']), 'rows;', v['rows'][0])
