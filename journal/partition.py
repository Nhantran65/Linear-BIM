"""Partition log-score improvement by supported stages and allocation within that set."""
from pathlib import Path
import json
import numpy as np
from scipy.special import logsumexp

here = Path(__file__).resolve().parent
path = here.parent/'artifacts/frozen/sleep_ulw_isruc_s1/reports/isruc-s1-clean-2026-08-30'
z = np.load(path/'bim-explain/attributions.npz')
raw = np.load(path/'frozen_outputs.npz')
m = z['scorer2_available'] & ~z['agreement']
assert np.array_equal(m, (raw['labels2']>=0)&(raw['labels']!=raw['labels2']))
i = np.where(m)[0]
t = np.stack([z['labels'][m],z['labels2'][m]],axis=1)
s = z['subjects'][m]
assert np.all(t[:,0]!=t[:,1])
g = z['pure_contribution_logits'][m]
p,h = g[:,1:4].sum(1),g[:,4:7].sum(1)
b = z['b0_logits'][m].astype(float)
local = b-p-h
ids = np.unique(s)
boot = np.random.default_rng(20261221).integers(len(ids),size=(10000,len(ids)))


def metrics(logits):
    pair = np.take_along_axis(logits,t,axis=1)
    joint = logsumexp(pair,axis=1)
    support = logsumexp(logits,axis=1)-joint
    balance = joint-pair.mean(1)
    total = logsumexp(logits,axis=1)-pair.mean(1)
    assert np.allclose(total,support+balance)
    return np.stack([total,support,balance],axis=1)


def report(effect):
    means = np.array([effect[s==sid].mean(0) for sid in ids])
    low,high=np.quantile(means[boot].mean(1),[.025,.975],axis=0)
    return {k:dict(pooled=float(effect[:,j].mean()),mean=float(means[:,j].mean()),
                   ci=[float(low[j]),float(high[j])],positive=int((means[:,j]>0).sum()))
            for j,k in enumerate(['total','support','balance'])}


full,empty,left,right = map(metrics,[b,local,local+p,local+h])
out = {k:report(metrics(raw[k+'_logits'][m].astype(float))-full) for k in ('u0','c0','t0','bfix')}
past = .5*((empty-left)+(right-full))
future = .5*((empty-right)+(left-full))
assert np.allclose(empty-full,past+future)
out.update(no_history=report(empty-full),past=report(past),future=report(future))
out['by_pair']={}
for a in range(5):
    for c in range(a+1,5):
        subset = (t.min(1)==a)&(t.max(1)==c)
        diff = metrics(raw['u0_logits'][i].astype(float))-full
        out['by_pair'][f'{a}-{c}'] = dict(n=int(subset.sum()),subjects=len(np.unique(s[subset])),
                                          pooled=diff[subset].mean(0).tolist() if subset.any() else [])
(here/'partition.json').write_text(json.dumps(out,indent=2)+'\n')
