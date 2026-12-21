"""Count annotation coverage only, without fitting models or inspecting model performance."""
import json
import sys
from pathlib import Path
from collections import Counter
from subprocess import check_output

repo = Path(sys.argv[1])
out = {'commit':check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()}
for name in ['dodh','dodo']:
    scorers = sorted((repo/'scorers'/name).glob('scorer_*'))
    assert len(scorers)==5
    ids = [{p.name for p in s.glob('*.json')} for s in scorers]
    files = set.intersection(*ids)
    counts = Counter()
    for f in sorted(files):
        votes = [json.loads((s/f).read_text()) for s in scorers]
        for v in zip(*votes,strict=True):
            assert set(v) <= {-1,0,1,2,3,4}
            counts[sum(t>=0 for t in v)] += 1
    out[name] = dict(records_any=len(set.union(*ids)), records_all=len(files),
                     epoch_positions=sum(counts.values()), by_valid_raters=dict(sorted(counts.items())))
Path(__file__).with_name('dod_inventory.json').write_text(json.dumps(out,indent=2)+'\n')
