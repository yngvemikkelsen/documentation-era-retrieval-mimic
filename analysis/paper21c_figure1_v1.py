#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib==3.11.2", "pillow==12.3.0"]
# ///
"""
Paper 21: Figure 1 (the asymmetry D across conditions, and across training checkpoints)
and the values it plots.

Input:  <results>/ (seeds summaries, expand_eval_v3_merged.json)
Output: <outdir>/Figure1.png and Figure1.tif (300 dpi, RGB), <outdir>/figure1_values.json
Usage:  uv run paper21c_figure1_v1.py ../results ../results/derived
"""
import json, math, statistics as st, sys
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
R=Path(sys.argv[1]); OUT=Path(sys.argv[2]); T5=2.571; SEEDS=[str(s) for s in range(42,48)]
J=lambda p: json.load(open(p)); E=J(R/'expand_eval_v3_merged.json')
def summ(xs):
    m=st.mean(xs); h=T5*st.stdev(xs)/math.sqrt(len(xs)); return m,m-h,m+h
SS={f:J(R/f'{f}_seeds_summary.json') for f in ('mpnet','e5','pubmed','scrub','m3split','within')}
def fam(f,met,dose=2500): return [SS[f]['per_run'][f'{met}|{dose}'][s]['D'] for s in SEEDS]
def ev(sy,c,met): return [E['per_seed'][sy][c][s][met]['D'][0] for s in SEEDS]
conds=[('Primary, all-mpnet-base-v2', lambda m: fam('mpnet',m)),
 ('e5-base-v2', lambda m: fam('e5',m)),
 ('pubmedbert-base-embeddings', lambda m: fam('pubmed',m)),
 ('MIMIC-III placeholders removed', lambda m: fam('scrub',m)),
 ('One index, both eras', lambda m: ev('mpnet','prim_mixed',m)),
 ('Periods within MIMIC-III', lambda m: fam('m3split',m)),
 ('Cohorts within MIMIC-IV', lambda m: fam('within',m)),
 ('BM25, tuned', lambda m: ev('bm25','prim_own',m)),
 ('Fusion, all-mpnet-base-v2 + BM25', lambda m: ev('hybrid_mpnet','prim_own',m)),
 ('Fusion, e5-base-v2 + BM25', lambda m: ev('hybrid_e5','prim_own',m)),
 ('Cross-note, all-mpnet-base-v2', lambda m: ev('mpnet','rad_own',m)),
 ('Cross-note, e5-base-v2', lambda m: ev('e5','rad_own',m)),
 ('Cross-note, BM25 tuned', lambda m: ev('bm25','rad_own',m))]
BLUE,ORANGE,GREY,INK,INK2='#257de0','#f47230','#9a9a9a','#191919','#666666'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.edgecolor':INK2,'axes.labelcolor':INK,'xtick.color':INK2,'ytick.color':INK2})
fig=plt.figure(figsize=(180/25.4,150/25.4), dpi=300)
gs=fig.add_gridspec(1,2,width_ratios=[1.55,1],wspace=0.08)
axA=fig.add_subplot(gs[0,0]); axB=fig.add_subplot(gs[0,1])
dump={'A':{},'B':{}}
for i,(lab,fn) in enumerate(conds):
    y=len(conds)-1-i
    for met,col,mk,off in (('MRR',BLUE,'o',0.17),('recall@10',ORANGE,'s',-0.17)):
        xs=fn(met); m,lo,hi=summ(xs); dump['A'][f'{lab}|{met}']=[m,lo,hi]
        axA.scatter(xs,[y+off]*6,s=6,color=GREY,zorder=2,linewidths=0)
        axA.plot([lo,hi],[y+off,y+off],color=col,lw=1.5,zorder=3,solid_capstyle='round')
        axA.scatter([m],[y+off],s=26,marker=mk,color=col,edgecolors='white',linewidths=1.0,zorder=4)
axA.axvline(0,color=INK2,lw=0.8,zorder=1)
for y in range(len(conds)): 
    if y%2==0: axA.axhspan(y-0.5,y+0.5,color='#f4f4f4',zorder=0,lw=0)
axA.set_yticks(range(len(conds))); axA.set_yticklabels([c[0] for c in conds][::-1], fontsize=7)
axA.set_ylim(-0.6,len(conds)-0.4); axA.set_xlabel('Asymmetry D')
axA.set_title('A', loc='left', fontweight='bold', color=INK)
for s in ('top','right'): axA.spines[s].set_visible(False)
axA.grid(axis='x',color='#e6e6e6',lw=0.6,zorder=0)
doses=[250,500,1000,2500]
for met,col,mk,off in (('MRR',BLUE,'o',-0.06),('recall@10',ORANGE,'s',0.06)):
    ms=[];los=[];his=[]
    for j,d in enumerate(doses):
        xs=fam('mpnet',met,d); m,lo,hi=summ(xs); dump['B'][f'{met}|{d}']=[m,lo,hi]
        axB.scatter([j+off]*6,xs,s=6,color=GREY,zorder=2,linewidths=0)
        axB.plot([j+off,j+off],[lo,hi],color=col,lw=1.5,zorder=3,solid_capstyle='round')
        ms.append(m)
    axB.scatter([j+off for j in range(4)],ms,s=26,marker=mk,color=col,edgecolors='white',linewidths=1.0,zorder=4,label=met)
axB.axhline(0,color=INK2,lw=0.8,zorder=1)
axB.set_xticks(range(4)); axB.set_xticklabels([f'{d:,}' for d in doses]); axB.set_xlabel('Training steps (checkpoints, equally spaced)')
axB.set_ylabel('Asymmetry D, primary condition'); axB.yaxis.set_label_position('right'); axB.yaxis.tick_right()
axB.set_title('B', loc='left', fontweight='bold', color=INK)
for s in ('top','left'): axB.spines[s].set_visible(False)
axB.grid(axis='y',color='#e6e6e6',lw=0.6,zorder=0)
h=[plt.Line2D([],[],marker='o',color=BLUE,lw=1.5,markersize=5,markeredgecolor='white',label='MRR@10'),
   plt.Line2D([],[],marker='s',color=ORANGE,lw=1.5,markersize=5,markeredgecolor='white',label='Recall@10'),
   plt.Line2D([],[],marker='o',color=GREY,lw=0,markersize=3,label='Individual training runs')]
fig.legend(handles=h,loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(0.5,0.0))
fig.subplots_adjust(left=0.30,right=0.885,top=0.95,bottom=0.12)
fig.savefig(OUT/'Figure1.png',dpi=300); fig.savefig(OUT/'Figure1.tif',dpi=300,pil_kwargs={'compression':'tiff_lzw'})
im=Image.open(OUT/'Figure1.tif'); print(im.size, im.mode, im.info.get('dpi'))
if im.mode!='RGB': im.convert('RGB').save(OUT/'Figure1.tif',dpi=(300,300),compression='tiff_lzw'); print('converted to RGB')
json.dump(dump,open(OUT/'figure1_values.json','w'),indent=1)
