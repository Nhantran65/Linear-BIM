"""Secondary, exploratory model comparisons, conditional on the saved S1 folds."""
import json
from pathlib import Path
import numpy as np
from scipy.special import softmax
from scipy.stats import rankdata

here = Path(__file__).resolve().parent
base = here.parent/'artifacts/frozen/sleep_ulw_isruc_s1/reports/isruc-s1-clean-2026-08-30'
a = np.load(base/'frozen_outputs.npz')
v = a['scorer2_available']
y,t,s = [a[k][v] for k in ('labels','labels2','subjects')]
d = y!=t
vote = (np.eye(5)[y]+np.eye(5)[t])/2
idx = [np.where(s==i)[0] for i in np.unique(s)]
boot = np.random.default_rng(20261221).integers(len(idx),size=(10000,len(idx)))


def summarize(values):
    x = np.array(values)
    return [float(x.mean()),*np.quantile(x[boot].mean(1),[.025,.975]).tolist()]


def auc(scores,mask):
    r = rankdata(scores)
    m = mask.sum()
    assert 0 < m < len(mask)
    return (r[mask].sum()-m*(m+1)/2)/(m*(len(mask)-m))


res = {}
loss = {}
scores = {}
for k in ('u0','c0','t0','bfix','b0','z0'):
    p = softmax(a[k+'_logits'][v].astype(float),axis=1)
    scores[k+'_entropy'] = -(p*np.log(p)).sum(1)
    loss[k] = -(vote*np.log(p)).sum(1)
    res[k] = dict(disputed_pooled_nll=float(loss[k][d].mean()),
                  paired_pooled_nll=float(loss[k].mean()),
                  disputed_r2=float((p[d].argmax(1)==t[d]).mean()))
for k in loss:
    for key,mask in [('disputed',d),('all',np.ones_like(d))]:
        delta = loss[k]-loss['b0']
        res[k][key+'_nll_minus_b0_subject_mean_ci'] = summarize(
            [delta[i][mask[i]].mean() for i in idx])
z = np.load(base/'bim-explain/attributions.npz')
assert np.array_equal(z['subjects'],a['subjects']) and np.array_equal(z['epoch_indices'],a['epoch_indices'])
g = z['pure_contribution_logits'][v]
past,future = g[:,1:4].sum(1),g[:,4:7].sum(1)


def size(x):
    return np.linalg.norm(x-x.mean(1,keepdims=True),axis=1)


scores['opposition'] = (size(past)+size(future)-size(past+future))/2
scores['relative_opposition'] = 2*scores['opposition']/(size(past)+size(future)+1e-12)
res['within_subject_disagreement_auc'] = {
    k:summarize([auc(x[i],d[i]) for i in idx]) for k,x in scores.items()}
(here/'controls.json').write_text(json.dumps(res,indent=2)+'\n')
