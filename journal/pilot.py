"""Exploratory analysis only. Needs local frozen artifacts and Sleep-EDF cache."""
from pathlib import Path
import json
import hashlib
import numpy as np
import torch
from scipy.special import softmax
from scipy.stats import rankdata
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FROZEN = ROOT / 'artifacts/frozen'
out = {'seed': 20261221, 'draws': 10000, 'versions': [np.__version__, torch.__version__]}
rng = np.random.default_rng(out['seed'])


def summary(values):
    v = np.asarray(values)
    assert np.isfinite(v).all()
    draws = rng.choice(v, (out['draws'], len(v))).mean(1)
    return dict(mean=float(v.mean()), ci=np.quantile(draws, [.025, .975]).tolist(),
                subjects=len(v), positive=int((v > 0).sum()))


def load(dataset):
    s1 = dataset == 's1'
    folder = FROZEN / ('sleep_ulw_isruc_s1/reports/isruc-s1-clean-2026-08-30' if s1 else 's78')
    report = json.loads((folder / 'report.json').read_text())
    z = np.load(folder / 'bim-explain/attributions.npz')
    with np.load(folder / 'frozen_outputs.npz') as raw:
        for k in ['labels','subjects','folds','epoch_indices','u0_logits','b0_logits'] + (['labels2'] if s1 else []):
            assert np.array_equal(z[k], raw[k]), k
    return z, folder, report


def scorer_pilot():
    a, _, _ = load('s1')
    y, t, s = a['labels'], a['labels2'], a['subjects']
    valid = t >= 0
    assert np.array_equal(valid, a['scorer2_available'])
    assert np.array_equal(valid & (t == y), a['agreement'])
    assert np.unique(s[valid]).size == 42
    u = a['u0_logits'].argmax(1)
    b = a['b0_logits'].argmax(1)
    res = out['s1'] = {'available':int(valid.sum()),'missing':int((~valid).sum()),
                      'folds':np.unique(a['folds'][valid]).tolist()}
    for group,mask in [('paired',valid),('concordant',valid & (t==y)),('disputed',valid & (t!=y))]:
        ix = [np.where(mask & (s==i))[0] for i in np.unique(s[mask])]
        r = res[group] = dict(n=int(mask.sum()))
        for key,target in [('r1',y),('r2',t),('either',None)]:
            def hit(pred):
                return ((pred==target) if target is not None else (pred==y)|(pred==t)).astype(float)
            x,w = hit(u),hit(b)
            r[key] = dict(parent=float(x[mask].mean()),bim=float(w[mask].mean()),
                          delta_pp=summary([100*(w[j]-x[j]).mean() for j in ix]))
        # uncalibrated scores against the empirical distribution of two votes
        vote = (np.eye(5)[y[mask]] + np.eye(5)[t[mask]])/2
        for model in ['u0','b0']:
            p = softmax(a[model+'_logits'][mask].astype(float),axis=1)
            r[model+'_brier'] = float(((p-vote)**2).sum(1).mean())
            r[model+'_nll'] = float(-(vote*np.log(p)).sum(1).mean())
        def code(v):
            return np.where(v==y, 0, np.where(v==t,1,2))
        if group == 'disputed':
            r['flow_parent_rows_bim_columns_r1_r2_neither'] = np.bincount(
                3*code(u)[mask] + code(b)[mask],minlength=9).reshape(3,3).tolist()
    return res


def eeg_pilot():
    a,folder,report = load('s78')
    flat = ROOT/'data/s78/cache/flat'
    for k in ['subjects','labels','recordings','entry_indices','epoch_indices']:
        assert np.array_equal(np.load(flat/(k+'.npy')), a[k])
    s,y,e,f = (a[k] for k in ['subjects','labels','entry_indices','folds'])
    q = a['q'].astype(float)
    # Reverse epoch order, preserving orientation of samples within every epoch.
    # The tied scans exchange states exactly, so no reversed EEG is required.
    rev = q[:,np.r_[0:16,64:112,16:64,160:208,112:160]]
    odd = np.zeros(len(y))
    max_error = 0.
    saved_residual = a['residual_logits']
    for row in report['folds']:
        k = row['fold']
        path = folder/f'fold-{k}/b0-best-heldout.pt'
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row['B0']['checkpoint_sha256']
        ck = torch.load(path, map_location='cpu', weights_only=True)
        w = ck['residual.weight'].double().numpy()
        b = ck['residual.bias'].double().numpy()
        m = f==k
        pred = q[m] @ w.T + b
        max_error = max(max_error,float(np.abs(pred-saved_residual[m]).max()))
        odd[m] = .5 * ((q[m]-rev[m]) @ (w[3]-w[2]))
    assert max_error < 1e-4
    # Both neighbors must be N2 as well. Index positions are retained cache order.
    i = np.where((y==2)&(np.roll(y,1)==2)&(np.roll(y,-1)==2)&
                 (np.roll(e,1)==e)&(np.roll(e,-1)==e))[0]
    x = np.load(flat/'x.npy',mmap_mode='r')
    assert x.shape == (len(y),4,3000)
    # Log delta-to-higher-frequency ratio of 10 s Hann-windowed segments
    freq = np.fft.rfftfreq(1000, .01)
    def ratio(idx):
        v = x[idx,:2,:].astype(float).reshape(-1,2,3,1000)
        v -= v.mean(-1,keepdims=True)
        ps = abs(np.fft.rfft(v*np.hanning(1000)))**2
        low = ps[..., (freq>=.5)&(freq<4)].sum(-1)
        high = ps[..., (freq>=4)&(freq<30)].sum(-1)
        return np.log((low+1e-12)/(high+1e-12))
    spec = np.concatenate([ratio(chunk) for chunk in np.array_split(i,100)])
    gradient = spec[:,:,2]-spec[:,:,0]
    base = a['u0_logits'][:,3]-a['u0_logits'][:,2]
    neighbor = base[i+1]-base[i-1]
    dist = np.zeros(len(y))
    for entry in np.unique(e):
        ind = np.where(e==entry)[0]
        dist[ind] = np.linspace(0,1,len(ind))
    res = out['s78'] = dict(n=int(len(i)), subjects=int(len(np.unique(s[i]))),
                            max_replay_error=max_error)
    records=[]
    for ch in range(2):
        vals=[]
        for sid in np.unique(s[i]):
            m = s[i]==sid
            if m.sum()<30:
                continue
            ids = i[m]
            # rank within subject, remove recording intercept, elapsed time,
            # epoch-average spectral level and current parent margin.
            cov = np.column_stack([np.ones(len(ids)),e[ids],dist[ids],spec[m,ch].mean(1),base[ids]])
            mat = rankdata(np.column_stack([odd[ids],neighbor[m],gradient[m,ch]]),axis=0)
            def corr(x,controls):
                c = rankdata(controls,axis=0)
                r = x-c@np.linalg.lstsq(c,x,rcond=None)[0]
                return np.corrcoef(r.T)
            adj = corr(mat,cov)
            plus = corr(mat[:,[0,2]],np.column_stack([cov,neighbor[m]]))[0,1]
            vals.append([np.corrcoef(mat.T)[0,2],adj[0,2],adj[1,2],plus])
        records.append(np.array(vals))
        res[['Fpz-Cz','Pz-Oz'][ch]] = {name:summary(col) for name,col in zip(
            ['rho','adjusted','neighbor_adjusted','adjusted_plus_neighbor'],np.array(vals).T)}
    return records


def plot(r,records):
    fig,axes=plt.subplots(1,2,figsize=(10,3.9),layout='constrained')
    ax,ax2=axes
    for k,(name,color) in enumerate([('parent','#64748b'),('bim','#087f77')]):
        h = [100*r['disputed'][a][name] for a in ['r1','r2','either']]
        ax.bar_label(ax.bar(np.arange(3)+.34*(k-.5),h,width=.33,color=color,
                            label=['Parent','Linear-BIM'][k]),fmt='%.1f',padding=2,fontsize=9)
    ax.set(xticks=range(3),xticklabels=['Rater 1','Rater 2','Either'],ylim=(0,108),
           ylabel='Agreement on disputed epochs (%)')
    ax.legend(frameon=False,loc='upper left')
    ax.set_title('A   ISRUC-S1  ·  6,337 disputed epochs',loc='left',weight='bold',fontsize=11)
    ax2.axvline(0,color='#8796a7',lw=1)
    for j,channel in enumerate(['Fpz-Cz','Pz-Oz']):
        for k,key in enumerate(['adjusted','neighbor_adjusted','adjusted_plus_neighbor']):
            d=out['s78'][channel][key]
            lo,hi=d['ci']
            ax2.errorbar(d['mean'],2-k+.085*(1-2*j),xerr=[[d['mean']-lo],[hi-d['mean']]],
                        fmt='o',capsize=3,c=['#087f77','#a44a1e'][j],label=channel if not k else None)
    ax2.set(yticks=[0,1,2], yticklabels=['Odd | neighbor','Neighbor','Odd'],ylim=(-.75,2.35),
            xlabel='Mean partial rank correlation (95% CI)')
    ax2.legend(frameon=False,ncol=2,loc='lower right',fontsize=9)
    ax2.set_title('B   Sleep-EDF  ·  N2 interior',loc='left',weight='bold',fontsize=11)
    for a in axes:
        a.spines[['top','right']].set_visible(False)
    for ext in ['pdf','png']:
        fig.savefig(HERE/f'pilot.{ext}',dpi=180,bbox_inches='tight')


if __name__ == '__main__':
    r = scorer_pilot()
    records = eeg_pilot()
    plot(r,records)
    (HERE/'pilot.json').write_text(json.dumps(out,indent=2)+'\n')
