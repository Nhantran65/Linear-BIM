"""Sensitivity check: temperature on scorer-1 validation only, no test tuning."""
from pathlib import Path
import sys
import json
import hashlib
import torch
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'src'))
from linear_bim.models.bim import BIM, CurrentOnly

torch.set_num_threads(1)
base = here.parent/'artifacts/frozen/sleep_ulw_isruc_s1/reports/isruc-s1-clean-2026-08-30'
z = np.load(base/'frozen_outputs.npz')
s,y,t,e,f = [z[k] for k in ('subjects','labels','labels2','epoch_indices','folds')]
assert np.array_equal(np.lexsort((e,s)),np.arange(len(s)))
valid = t>=0
dispute = valid & (y!=t)
arms = ['u0','c0','bfix','t0','b0','smooth']
out = {k:dict(temperature=[],max_replay=0.) for k in arms}
pred = {k:np.full((len(s),5),np.nan) for k in arms}


def segments(mask):
    return np.split(np.arange(mask.sum()),np.where((np.diff(s[mask])!=0)|(np.diff(e[mask])!=1))[0]+1)


@torch.inference_mode()
def run(arm,weights,emb,u,mask):
    if arm=='u0':
        return u
    chunks = segments(mask)
    if arm=='smooth':
        return np.concatenate([.5*u[j]+.25*(u[j[np.maximum(np.arange(len(j))-1,0)]]+
                                         u[j[np.minimum(np.arange(len(j))+1,len(j)-1)]]) for j in chunks])
    batch = torch.nn.utils.rnn.pad_sequence([torch.as_tensor(emb[j]) for j in chunks],batch_first=True)
    lengths = torch.tensor(list(map(len,chunks)))
    if arm=='t0':
        net = torch.nn.GRU(224,16,batch_first=True,bidirectional=True)
        net.load_state_dict({k[4:]:v for k,v in weights.items() if k.startswith('gru.')})
        packed = torch.nn.utils.rnn.pack_padded_sequence(batch,lengths,batch_first=True,enforce_sorted=False)
        hidden,_ = torch.nn.utils.rnn.pad_packed_sequence(net(packed)[0],batch_first=True)
        residual = torch.nn.functional.linear(hidden,weights['residual.weight'],weights['residual.bias'])
    else:
        net = CurrentOnly(224) if arm=='c0' else BIM(224)
        net.load_state_dict(weights)
        residual = net(batch,lengths)
    return u + torch.cat([r[:n] for r,n in zip(residual,lengths)]).numpy()


for fold in json.loads((base/'report.json').read_text())['folds']:
    k = fold['fold']
    test = f==k
    if not (test & valid).any():
        continue
    meta = fold['training']
    val = np.isin(s,meta['validation_subjects'])
    assert not (test&val).any()
    folder = base/f'fold-{k}'
    path = folder/'embedding-cache/train-validation.npz'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==meta['embedding_cache_sha256']
    cache = np.load(path)
    ve,vu = cache['validation_embeddings'],cache['validation_u0_logits']
    te,tu = z['embeddings'][test],z['u0_logits'][test]
    assert len(vu)==val.sum()
    for arm in arms:
        weights = None
        if arm not in ['smooth','u0']:
            path = folder/f'{arm}-best-validation.pt'
            assert hashlib.sha256(path.read_bytes()).hexdigest()==meta[arm.upper()]['checkpoint_sha256']
            weights = torch.load(path,weights_only=True,map_location='cpu')
        a = run(arm,weights,ve,vu,val).astype(float)
        b = run(arm,weights,te,tu,test).astype(float)
        if arm!='smooth':
            err = float(abs(b-z[arm+'_logits'][test]).max())
            assert np.array_equal(b.argmax(1), z[arm+'_logits'][test].argmax(1))
            out[arm]['max_replay'] = max(out[arm]['max_replay'],err)
            b = z[arm+'_logits'][test].astype(float)
            expected = meta[arm.upper()]['validation_metrics']['accuracy']
            assert abs(np.mean(a.argmax(1)==y[val])-expected)<.0002
        def objective(temp):
            return (logsumexp(a/temp,axis=1)-a[np.arange(len(a)),y[val]]/temp).mean()
        fit = minimize_scalar(objective,method='bounded',bounds=(.1,10))
        assert fit.success
        out[arm]['temperature'].append(float(fit.x))
        pred[arm][test] = b/fit.x

idx = np.where(dispute)[0]
subjects = np.unique(s[idx])
bootstrap = np.random.default_rng(20261221).integers(len(subjects),size=(10000,len(subjects)))


def score(a):
    pair = np.column_stack([a[idx,y[idx]],a[idx,t[idx]]])
    whole = logsumexp(a[idx],axis=1)
    inside = logsumexp(pair,axis=1)
    return np.column_stack([whole-pair.mean(1),whole-inside,inside-pair.mean(1)])


for arm in arms:
    x = score(pred[arm])
    diff = x-score(pred['b0'])
    avg = np.array([diff[s[idx]==sid].mean(0) for sid in subjects])
    lo,hi = np.quantile(avg[bootstrap].mean(1),[.025,.975],axis=0)
    out[arm]['pooled_disputed_nll'] = float(x[:,0].mean())
    out[arm]['minus_b0_mean_lo_hi'] = dict(zip(['total','support','balance'],np.column_stack(
        [avg.mean(0),lo,hi]).tolist()))
(here/'calibrated.json').write_text(json.dumps(out,indent=2)+'\n')
