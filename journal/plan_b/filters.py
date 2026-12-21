"""Choose the strength of a symmetric logit filter using only each fold's validation labels."""
import hashlib
import json
import numpy as np


def filter_logits(score, valid, strength):
    out=score.copy()
    out[valid]=(1-strength)*score[valid]+(.5*strength)*(np.roll(score,1,axis=0)[valid]+np.roll(score,-1,axis=0)[valid])
    return out.argmax(1)


def select(base,z):
    s,e,y,f=[z[k] for k in ('subjects','epoch_indices','labels','folds')]
    assert np.array_equal(np.lexsort((e,s)),np.arange(len(s)))
    u=z['u0_logits']
    pred=np.full(len(s),-1)
    settings=[]
    for row in json.loads((base/'report.json').read_text())['folds']:
        fold=row['fold']
        meta=row['training']
        test=f==fold
        val=np.isin(s,meta['validation_subjects'])
        assert not (val&test).any() and len(np.unique(s[val]))==10
        path=base/f'fold-{fold}/embedding-cache/train-validation.npz'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==meta['embedding_cache_sha256']
        logits=np.load(path)['validation_u0_logits']
        assert abs(np.mean(logits.argmax(1)==y[val])-meta['U0']['validation_metrics']['accuracy'])<.0002

        def eligible(m):
            c=(np.diff(s[m])==0)&(np.diff(e[m])==1)
            return np.r_[False,c]&np.r_[c,False]

        keep=eligible(val)
        def singleton(p):
            return keep&(p==0)&(np.roll(p,1)!=0)&(np.roll(p,-1)!=0)
        truth=singleton(y[val])
        groups=[s[val]==pid for pid in np.unique(s[val])]
        def score(alpha):
            p=singleton(filter_logits(logits,keep,alpha))
            return np.mean([2*(p&truth&m).sum()/max(1,(p&m).sum()+(truth&m).sum()) for m in groups])
        grid=np.linspace(0,.5,21)
        alpha=float(max(grid,key=score))
        pred[test]=filter_logits(u[test],eligible(test),alpha)
        settings.append(alpha)
    assert np.all(pred>=0)
    return pred,settings
