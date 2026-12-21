"""Count isolated 30 s W labels in a deterministic development subset. No PSG download."""
from pathlib import Path
import concurrent.futures as cf
import hashlib
import json
import re
import tempfile
import urllib.request
import time
import wfdb

BASE='https://physionet.org/files/challenge-2018/1.0.0/training/'
def read(url):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url,timeout=25) as response:
                return response.read()
        except OSError:
            if attempt==2: raise
            time.sleep(2)

def audit(name):
    with tempfile.TemporaryDirectory() as tmp:
        prefix=BASE+name+'/'+name
        head=read(prefix+'.hea').decode().splitlines()
        fs=int(head[0].split()[2])
        assert fs==200
        channels={line.split()[-1] for line in head[1:] if line.strip()}
        body=read(prefix+'.arousal')
        path=Path(tmp)/name
        path.with_suffix('.arousal').write_bytes(body)
        ann=wfdb.rdann(str(path),'arousal')
        states={'W','N1','N2','N3','R','?','UNDEFINED'}
        other={x for x in ann.aux_note if '(' not in x and ')' not in x}-states
        assert not other,other
        changes=[(int(t),x) for t,x in zip(ann.sample,ann.aux_note) if x in states]
        # Require explicit preceding and following sleep segments, each at least 30 s.
        sleep={'N1','N2','N3','R'}
        n=sum(a in sleep and b=='W' and c in sleep and
              y-x>=30*fs and z-y==30*fs and w-z>=30*fs
              for (x,a),(y,b),(z,c),(w,_) in zip(changes,changes[1:],changes[2:],changes[3:]))
        return int(n),int({'ECG','E1-M2','C3-M2','Chin1-Chin2','AIRFLOW'}<=channels)
ids=sorted(set(re.findall(r'href="(tr[0-9]+-[0-9]+)/"',read(BASE).decode())))
assert len(ids)>=990
pick=sorted(ids,key=lambda i: hashlib.sha256(('bim-b-01/'+i).encode()).hexdigest())[:24]
with cf.ThreadPoolExecutor(max_workers=3) as pool:
    rows=list(pool.map(audit,pick))
out={'source':BASE,'listed':len(ids),'wfdb':wfdb.__version__,'development_only':pick,
     'all_five_channels':sum(r[1] for r in rows),'records_with_isolated_w':sum(r[0]>0 for r in rows),
     'isolated_w':sum(r[0] for r in rows)}
Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
