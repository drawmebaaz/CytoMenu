"""Results of the published model on every data set, with 95% intervals from 2,000 resamples of photographs (SIPaKMeD), filename groups (APCData) or patients (RIVA)."""
import sys as _s, faulthandler as _f
_f.enable()                                                  # a crash of a library is reported with the line where it happened
for _m in ('pyarrow', 'bottleneck', 'numexpr'):              # optional compiled helpers of pandas, which can crash Python if their versions do not fit. Nothing here needs them
    if _m not in _s.modules: _s.modules[_m] = None
import pandas as _p                                          # pandas looks for them only while it is loaded. After that they are visible again for other libraries
for _m in ('pyarrow', 'bottleneck', 'numexpr'):
    if _s.modules.get(_m, 0) is None: del _s.modules[_m]
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
sys.path.insert(0, str(Path(__file__).resolve().parent)); import recipe
cfg = json.loads(Path(sys.argv[1]).read_text()); OUT = Path(cfg['out']); rows, parts = [], []
for d, name in (('riva', 'RIVA, patients apart'), ('apc', 'APCData, filename groups apart'), ('rivarandom', 'RIVA, cells split at random'), ('sip', 'SIPaKMeD, photographs apart')):
    f = [OUT / d / f'paper_{recipe.KEY}_{k}.npz' for k in range(3)]; c = OUT / d / ('cohort.csv' if d == 'sip' else 'mixed_cohort.csv')
    if not c.exists() or not all(x.exists() for x in f): print(name, 'is not finished'); continue
    t = pd.read_csv(c); t = t[t.fold >= 0].set_index(t[t.fold >= 0].key.astype(str)); y, p, g, a = [], [], [], []
    for x in f: q = np.load(x); u = t.loc[q['keys'].astype(str)]; assert u.fold.nunique() == 1; y.append(u.y.to_numpy()); p.append(q['label']); g.append(u.patient.to_numpy() if 'patient' in u else u.group.to_numpy()); a.append(100 * (u.y.to_numpy() == q['label']).mean())
    y, p, g = map(np.concatenate, (y, p, g)); names = ['Dyskeratotic', 'Koilocytotic', 'Metaplastic', 'Parabasal', 'Superficial-Intermediate'] if d == 'sip' else list(t.drop_duplicates('y').sort_values('y').label); normal = [i for i, n in enumerate(names) if n.startswith('Negative') or n in ('NILM', 'ENDO')]; h = p == y; u = pd.factorize(g)[0]; m = u.max() + 1; W = np.random.default_rng(0).multinomial(m, np.full(m, 1 / m), size=2000); b = 100 * (W @ np.bincount(u, h, m)) / np.maximum(W @ np.bincount(u, minlength=m), 1)
    rows.append(dict(data=name, cells=len(y), accuracy=100 * h.mean(), low=np.percentile(b, 2.5), high=np.percentile(b, 97.5), macro_F1=100 * f1_score(y, p, average='macro'), mean_recall=100 * np.mean([h[y == c].mean() for c in range(len(names))]), one_vs_rest_accuracy=100 - 2 * (100 - 100 * h.mean()) / len(names), abnormal_called_normal=int((~np.isin(y, normal) & np.isin(p, normal)).sum()) if normal else None, folds=' '.join(f'{v:.2f}' for v in a)))
    for c, n in enumerate(names): parts.append(dict(data=name, kind=n, cells=int((y == c).sum()), recall=100 * h[y == c].mean(), precision=100 * h[p == c].mean() if (p == c).any() else np.nan))
R = pd.DataFrame(rows).round(2); R.to_csv(OUT / 'results.csv', index=False); pd.DataFrame(parts).round(2).to_csv(OUT / 'results_by_class.csv', index=False); print(recipe.NAME); print(R.to_string(index=False)); print(pd.DataFrame(parts).round(1).to_string(index=False))
