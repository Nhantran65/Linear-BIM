"""Optional local export. Run from repository root with frozen files available."""
import hashlib
import json
from pathlib import Path

import numpy as np

root = Path('artifacts/frozen')
bundle = json.loads(Path('review_evidence/paper_v1.json').read_text())
extra = {'sources': {}, 'fixed': {}, 'events': {}}


def record(path):
    with path.open('rb') as stream:
        extra['sources'][str(path)] = hashlib.sha256(stream.read()).hexdigest()
    return path


base = root / 'sleep_ulw_isruc_s1/reports/isruc-s1-clean-2026-08-30'
report = json.loads(record(base / 'report.json').read_text())
z = np.load(record(base / 'frozen_outputs.npz'))
assert extra['sources'][str(base / 'frozen_outputs.npz')] == report['frozen_outputs_sha256']
y, subjects = z['labels'], z['subjects']
assert len(y) == 86067 and len(np.unique(subjects)) == 100
for fold in report['folds']:
    t = fold['training']
    train, val, test = [set(t[k]) for k in ('train_subjects', 'validation_subjects', 'reserved_test_subjects')]
    assert (len(train), len(val), len(test), len(train | val | test)) == (80, 10, 10, 100)
    assert test == set(subjects[z['folds'] == fold['fold']])
audit = json.loads(record(base / 'bim-explain/report.json').read_text())
extra['s1_audit'] = {k: audit[k] for k in ('counts', 'mechanism', 'fidelity')}
extra['s1_audit']['no_history'] = audit['pure_counterfactuals']['all_true_history']['metrics']['accuracy']
extra['s1_audit']['n1_bootstrap'] = {k: v for k, v in audit['bootstrap']['corrected_n1_true_history_share'].items() if k != 'subject_ids'}
extra['s1'] = {}
for arm, stats in report['pooled'].items():
    pred = z[arm.lower() + '_logits'].argmax(1)
    cm = np.bincount(5*y.astype(int)+pred, minlength=25).reshape(5, 5).tolist()
    assert cm == stats['confusion_matrix_true_rows']
    extra['s1'][arm] = cm
correct = [z[k + '_logits'].argmax(1) == y for k in ('u0', 'b0')]
extra['paired_counts'] = [[int(z['folds'][m][0]), int(m.sum()), *[int(a[m].sum()) for a in correct]]
                          for m in (subjects == i for i in np.unique(subjects))]
for name, key in [('s20', 'BIM_SELECTED'), ('s78', 'B0'), ('s3', 'B0')]:
    d = json.loads(record(root / name / 'report.json').read_text())
    rows = []
    for f, counts in zip(d['folds'], bundle['datasets'][name]['folds'], strict=True):
        last = f[key]['history'][-1]
        n = f['n_heldout_epochs']
        assert last['update'] == 200 and n == counts['n_epochs'] and f['fold'] == counts['fold']
        rows.append([f[key]['selected_update'], round(n * last['heldout_accuracy'])])
    extra['fixed'][name] = rows
    if name == 's3':
        continue
    extra['events'][name] = stats = {}
    a = np.load(record(Path(bundle['sources']['attrib_'+name]['path'])))
    g = a['pure_contribution_logits']
    stats['max_error'] = float(abs(g.sum(1)-a['residual_logits']).max())
    y = a['labels']
    u = a['u0_logits'].argmax(1)
    b = a['bim_logits' if name == 's20' else 'b0_logits'].argmax(1)
    for label, first, second, mask in [('correction', y, u, (u != y) & (b == y)),
                                       ('harm', b, y, (u == y) & (b != y))]:
        i = np.where(mask)[0]
        positive = np.maximum(g[i, :, first[i]] - g[i, :, second[i]], 0)
        assert np.all(positive.sum(1) > 0)
        stats[label] = float(np.median(positive[:, 1:7].sum(1)/positive.sum(1)))
        assert len(i) == bundle['analyses'][name]['counts'][label]
Path(__file__).with_name('supplement.json').write_text(json.dumps(extra, indent=2)+'\n')
