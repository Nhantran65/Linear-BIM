"""Exploratory isolated Wake event audit. No fit or use of second scorer."""
from pathlib import Path
import json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

here=Path(__file__).resolve().parent
base=here.parents[1]/'artifacts/frozen/sleep_ulw_isruc_s1/reports/isruc-s1-clean-2026-08-30'
file=base/'frozen_outputs.npz'
sha=hashlib.sha256(file.read_bytes()).hexdigest()
assert sha==json.loads((base/'report.json').read_text())['frozen_outputs_sha256']
z=np.load(file)
s,e,y=z['subjects'],z['epoch_indices'],z['labels']
assert np.all(np.lexsort((e,s))==np.arange(len(s))) and len(y)==86067
contiguous=(np.diff(s)==0)&(np.diff(e)==1)
eligible=np.r_[False,contiguous]&np.r_[contiguous,False]
def event(x):
    return eligible & (x==0) & (np.roll(x,1)!=0) & (np.roll(x,-1)!=0)

def matched(a,b,tolerance=1):
    # Earliest feasible one-to-one matching of sorted event centers in one segment.
    i=j=count=0
    while i<len(a) and j<len(b):
        if a[i]+tolerance < b[j]: i+=1
        elif b[j]+tolerance < a[i]: j+=1
        else: count+=1; i+=1; j+=1
    return count

assert matched([2,4],[3])==1 and matched([1,4],[2,3])==2
truth=event(y)
people=np.unique(s)
n=len(people)
assert n==100
def counts(mask):
    return np.bincount(np.searchsorted(people,s[mask]),minlength=n)
ref=counts(truth)
assert np.all(ref>0)
boot=np.random.default_rng(20261221).integers(n,size=(10000,n))

def ci(values):
    return [float(values.mean()),*np.quantile(values[boot].mean(1),[.025,.975]).tolist()]

segments=np.split(np.arange(len(y)),np.flatnonzero(~contiguous)+1)
u=z['u0_logits']
smooth=u.copy()
smooth[eligible]=(.25*np.roll(u,1,axis=0)+.5*u+.25*np.roll(u,-1,axis=0))[eligible]
arms={k:z[k+'_logits'].argmax(1) for k in ['u0','c0','t0','bfix','b0']}
arms['filter']=smooth.argmax(1)
from filters import select
arms['tuned'],settings=select(base,z)
metrics={}
out={'validation_filter_strength':settings,'npz_sha256':sha,'n_subjects':n,'eligible':int(eligible.sum()),'n_events':int(ref.sum()),
     'seed':20261221,'draws':len(boot),'models':{},'paired_b0_minus_comparator':{}}
for k,p in arms.items():
    pred=event(p)
    tp=counts(pred&truth)
    pc=counts(pred)
    miss=counts(truth&(p!=0))
    merged=counts(truth&(p==0)&~pred)
    assert np.all(miss+merged+tp==ref)
    loose=sum(matched(np.flatnonzero(truth[j]),np.flatnonzero(pred[j])) for j in segments)
    assert tp.sum()<=loose<=min(pc.sum(),ref.sum())
    metrics[k]={'f1_pp':200*tp/(pc+ref),'count_MAE':abs(pc-ref),
                'bias':pc-ref,'missed_center_pct':100*miss/ref,
                'exact_recall_pct':100*tp/ref,'false_events':pc-tp}
    out['models'][k]=dict(accuracy=float(np.mean(p==y)),predicted=int(pc.sum()),
        exact=int(tp.sum()),false=int(pc.sum()-tp.sum()),center_sleep=int(miss.sum()),
        center_wake_extended=int(merged.sum()),pooled_f1=float(2*tp.sum()/(pc+ref).sum()),
        tolerant_f1=float(2*loose/(pc+ref).sum()),by_person={a:ci(b) for a,b in metrics[k].items()})
for k,v in metrics.items():
    if k=='b0':continue
    out['paired_b0_minus_comparator'][k]={key:ci(metrics['b0'][key]-value) for key,value in v.items()}
    x,b=event(arms[k]),event(arms['b0'])
    out['paired_b0_minus_comparator'][k]['changes']={
        'new_hits':int(sum(~x&b&truth)),'lost_hits':int(sum(x&~b&truth)),
        'new_false':int(sum(~x&b&~truth)),'removed_false':int(sum(x&~b&~truth))}
(here/'pilot.json').write_text(json.dumps(out,indent=2)+'\n')
fig,(ax,bx)=plt.subplots(1,2,figsize=(11,4.3),gridspec_kw={'width_ratios':[1.2,1]})
fig.subplots_adjust(left=.12,right=.975,bottom=.22,top=.78,wspace=.32)
keys=['u0','filter','tuned','c0','t0','bfix','b0']
names=['Parent','Fixed filter','Tuned filter','Current only','BiGRU','Fixed poles','Linear-BIM']
ink,teal,rust='#1b354d','#087968','#ac4524'
fig.text(.03,.91,'Do isolated Wake labels survive temporal refinement?',weight='bold',color=ink,fontsize=16)
for axx in [ax,bx]:
    axx.spines[['top','right','left']].set_visible(False)
    axx.tick_params(axis='y',length=0)
    axx.set_ylim(-.55,6.55)
ax.set(yticks=range(6,-1,-1),yticklabels=names,xlabel='Reference events (%)',xlim=(0,100))
bx.set(yticks=[],xlabel='Predicted single-epoch Wake events',xlim=(0,2110))
ax.set_title('A    Fate of 1,599 reference events',loc='left',weight='bold',fontsize=11)
bx.set_title('B    Correct timing versus false events',loc='left',weight='bold',fontsize=11)
for j,key in enumerate(keys):
    r=out['models'][key]
    left=0
    for field,color in [('exact',teal),('center_wake_extended',ink),('center_sleep',rust)]:
        val=100*r[field]/ref.sum()
        ax.barh(6-j,val,left=left,color=color,height=.68)
        ax.text(left+val/2,6-j,f'{val:.1f}',color='white',ha='center',va='center',fontsize=9)
        left+=val
    bx.barh(6-j,r['exact'],color=teal,height=.68)
    bx.barh(6-j,r['false'],left=r['exact'],color=rust,height=.68)
    for val,x in [(r['exact'],r['exact']/2),(r['false'],r['exact']+r['false']/2)]:
        bx.text(x,6-j,str(val),color='white',ha='center',va='center',fontsize=9)
    bx.text(r['predicted']+20,6-j,str(r['predicted']),va='center',fontsize=9)
fig.text(.03,.065,'A     Exact',color=teal,weight='bold')
fig.text(.13,.065,'Wake extended',color=ink,weight='bold')
fig.text(.26,.065,'Center scored asleep',color=rust,weight='bold')
fig.text(.59,.065,'B     Exact',color=teal,weight='bold')
fig.text(.72,.065,'Unmatched prediction',color=rust,weight='bold')
for ext in ['pdf','png']:
    fig.savefig(here/f'wake_events.{ext}',dpi=180)
