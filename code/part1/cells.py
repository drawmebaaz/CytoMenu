"""Turns the released RIVA labels into one label per cell and fixed folds. Everything is recomputed here and then compared with the fixed list."""
import sys as _s, faulthandler as _f
_f.enable()                                                  # a crash of a library is reported with the line where it happened
for _m in ('pyarrow', 'bottleneck', 'numexpr'):              # optional compiled helpers of pandas, which can crash Python if their versions do not fit. Nothing here needs them
    if _m not in _s.modules: _s.modules[_m] = None
import pandas as _p                                          # pandas looks for them only while it is loaded. After that they are visible again for other libraries
for _m in ('pyarrow', 'bottleneck', 'numexpr'):
    if _s.modules.get(_m, 0) is None: del _s.modules[_m]
from pathlib import Path
import numpy as np, pandas as pd
def divide(y, group, seed, n=3):
    """Folds with whole groups and similar classes. The method of StratifiedGroupKFold in scikit-learn, written out with whole numbers, because its versions give different folds."""
    y, g = pd.factorize(np.asarray(y).astype(str), sort=True)[0], pd.factorize(np.asarray(group).astype(str), sort=True)[0]; K, G = y.max() + 1, g.max() + 1; C = np.zeros((G, K), np.int64); np.add.at(C, (g, y), 1); total = C.sum(0); order = np.random.RandomState(seed).permutation(G); C_ = C[order]; order = order[np.argsort(-(K * (C_ ** 2).sum(1) - C_.sum(1) ** 2), kind='stable')]; have = np.zeros((n, K), np.int64); fold = np.zeros(G, int)
    for u in order:
        s = []
        for i in range(n): h = have.copy(); h[i] += C[u]; s.append((round(float((h / total).std(0).mean()), 10), int(have[i].sum()), i))
        fold[u] = min(s)[2]; have[fold[u]] += C[u]
    return fold[g]
def riva_cells(here):
    """riva_labels.csv holds every mark of every expert, with the authors' own grouping of marks that belong to one cell (RIVA repository on GitHub)."""
    a = pd.read_csv(Path(here) / 'riva_labels.csv'); a['label'] = a.label.replace({'INFL': 'NILM'}); s, j = a[a.joint == 0], a[a.joint == 1].drop_duplicates(['photo', 'cell', 'expert'])      # inflammation belongs to NILM in the Bethesda system
    rows = [(p, x * 10.24, y * 10.24, l, 1, 1.) for p, x, y, l in zip(s.photo, s.x, s.y, s.label)]; ties = 0
    for (p, _), g in j.groupby(['photo', 'cell']):
        v = g.label.value_counts(); tie = (v == v.iloc[0]).sum() > 1; ties += tie                     # one vote per expert; cells without a single most frequent label are left out
        if not tie: rows.append((p, g.x.mean() * 10.24, g.y.mean() * 10.24, v.index[0], len(g), v.iloc[0] / len(g)))
    t = pd.DataFrame(rows, columns=['photo', 'x', 'y', 'label', 'experts', 'agree']); t['patient'] = t.photo.str.replace(r'_\d+\.png$', '', regex=True)
    q = pd.read_csv(Path(here) / 'riva_cells.csv', dtype={'photo': str}); assert len(q) == len(t) and (q.photo == t.photo).all() and (q.label == t.label).all() and np.abs(q[['x', 'y']].to_numpy() - t[['x', 'y']].to_numpy()).max() < .06, 'RIVA cells or labels differ from earlier runs'
    t['fold'] = q.fold.to_numpy(); assert t.groupby('patient').fold.nunique().max() == 1 and set(t.fold) == {0, 1, 2}, 'a patient is in two folds'      # the folds are a fixed list, as for SIPaKMeD
    return t, j, ties
def nucleus(im, x, y, zoom):
    """Width of the dark nucleus at a point, in pixels of the zoomed picture. None if no clear nucleus is found there."""
    import cv2
    h = max(12, int(round(50 / zoom))); g = cv2.copyMakeBorder(cv2.cvtColor(np.ascontiguousarray(im), cv2.COLOR_RGB2GRAY), h, h, h, h, cv2.BORDER_REFLECT_101); x, y = int(round(min(max(x, 0), im.shape[1] - 1))), int(round(min(max(y, 0), im.shape[0] - 1))); g = cv2.GaussianBlur(cv2.resize(g[y:y + 2 * h, x:x + 2 * h], (100, 100), interpolation=cv2.INTER_AREA if h > 50 else cv2.INTER_CUBIC), (0, 0), 1.5)
    yy, xx = np.mgrid[:100, :100]; disk = np.hypot(yy - 50, xx - 50) < 40; t, _ = cv2.threshold(g[disk].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU); m = (g <= t).astype(np.uint8); n, lab, st, ce = cv2.connectedComponentsWithStats(m, connectivity=4); near = np.where((np.hypot(yy - 50, xx - 50) < 6) & (lab > 0), lab, 0); near = near[near > 0]
    if not len(near): return None
    j = np.bincount(near).argmax(); a = st[j, cv2.CC_STAT_AREA]; return None if a > 2500 or a < 12 or np.hypot(*(ce[j] - 50)) > 10 else 2 * np.sqrt(a / np.pi)
def read_points(f):
    """One csv file of APCData: (picture, file, class, x, y) for every cell. Read with plain Python: any separator, any usual encoding."""
    import csv, io
    raw = Path(f).read_bytes(); text = raw.decode('utf-16') if raw[:2] in (b'\xff\xfe', b'\xfe\xff') else None
    if text is None:
        try: text = raw.decode('utf-8-sig')
        except UnicodeDecodeError: text = raw.decode('latin-1')
    first = text.lstrip().split('\n', 1)[0]; sep = max(',;\t|', key=first.count); rows = [r for r in csv.reader(io.StringIO(text.lstrip(), newline=''), delimiter=sep) if any(c.strip() for c in r)]
    if not rows: return []
    head = [c.strip().strip('"').lower() for c in rows[0]]; need = ('bethesda_system', 'nucleus_x', 'nucleus_y')
    if not set(need) <= set(head): print('APCData: file without the expected columns, not used:', Path(f).name, head[:12]); return []
    at = {c: head.index(c) for c in (*need, 'image_filename') if c in head}; get = lambda r, c: r[at[c]].strip() if c in at and at[c] < len(r) else ''; out = []
    for r in rows[1:]:
        c, x, y = (get(r, k) for k in need)
        try: x, y = float(x.replace(',', '.')), float(y.replace(',', '.'))
        except ValueError: continue
        if c and np.isfinite([x, y]).all(): out.append((get(r, 'image_filename'), Path(f).stem, c, x, y))
    return out
def on_picture(root, q):
    """The release does not say how csv files and pictures belong together. Its second label set, boxes for YOLO with the same numbers, allows a test: do the points of a file lie in the boxes of that number, and not in those of another one?"""
    import re
    B = {}
    for f in Path(root).parent.rglob('APCData_YOLO/labels/*.txt'):
        m = re.match(r'\s*(\d+)', f.name); v = [l.split()[1:5] for l in f.read_text(errors='replace').splitlines() if len(l.split()) >= 5]
        if m and v: B[int(m[1])] = np.array(v, float)
    P = [(int(m[1]), g[['nucleus_x', 'nucleus_y']].to_numpy(float) / [2048, 1532]) for p, g in q[q.path.notna()].groupby('path') if (m := re.match(r'\s*(\d+)', Path(p).name)) and int(m[1]) in B]
    if len(P) < 20: print('APCData: no second label set to compare with. The match of points and pictures was not tested'); return
    inside = lambda x, b: (np.abs(x[:, None] - b[None, :, :2]) <= b[None, :, 2:] / 2 + .002).all(-1).any(1); own = np.concatenate([inside(x, B[n]) for n, x in P]).mean(); other = np.concatenate([inside(x, B[P[(i + 1) % len(P)][0]]) for i, (n, x) in enumerate(P)]).mean()
    print(f'APCData: {100 * own:.1f}% of the points lie in a box of the second label set with the same number, {100 * other:.1f}% in the boxes of another picture ({len(P)} pictures compared)')
    if not own > max(.5, 2 * other): raise RuntimeError('APCData: points and pictures do not fit together')
def apc_cells(root, names):
    """APCData_points holds one csv per photograph. 0001.csv belongs to the picture whose name starts with 0001, for example "0001 ASC US 1170 19 (1).jpg".
    The column image_filename names files that are not in the release. The picture names hold the number and year of the Pap test (1170 19, C314 19)."""
    import re
    ims = {p.name: str(p) for p in Path(root).rglob('*') if p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.tif', '.bmp')}; plain = lambda s: re.sub(r'[^a-z0-9]', '', Path(str(s)).stem.lower()); alt = {plain(n): p for n, p in ims.items()}; T = []
    for f in sorted(Path(root).rglob('*.csv')): T += read_points(f)
    if not T: raise RuntimeError('APCData: no cells found in the csv files')
    short = {re.sub('[^A-Z]', '', n.upper()): n for n in names}; short.update(NILM=names[4], NEGATIVE=names[4], ASCUS='ASC-US', ASCH='ASC-H'); kind = lambda s: short.get(s) or (names[4] if s.startswith('NEG') else 'SCC' if 'CARCINOMA' in s else None)
    q = pd.DataFrame(T, columns=['image_filename', 'file', 'bethesda_system', 'nucleus_x', 'nucleus_y']); num = {}
    for n, p in ims.items():
        if m := re.match(r'\s*(\d+)', n): num.setdefault(int(m[1]), []).append(p)
    double = [k for k, v in num.items() if len(v) > 1]; by = lambda b: num[int(b)][0] if re.fullmatch(r'\d+', b.strip()) and len(num.get(int(b), [])) == 1 else None
    q['path'] = [ims.get(a) or alt.get(plain(a)) or alt.get(plain(b)) or by(b) for a, b in zip(q.image_filename, q.file)]; print('APCData:', len(ims), 'pictures,', q.file.nunique(), 'csv files with cells,', q.path.nunique(), 'pictures matched', f'| numbers used by more than one picture: {double[:5]}' if double else '')
    if q.path.isna().any(): print('APCData: examples of picture names', sorted(ims)[:4], '| examples of csv files without a picture', [f'{b} ({a})' for a, b in zip(q.image_filename[q.path.isna()][:300:75], q.file[q.path.isna()][:300:75])])
    q['label'] = [kind(re.sub('[^A-Z]', '', s.upper())) for s in q.bethesda_system]
    n = len(q); q = q.drop_duplicates(['path', 'nucleus_x', 'nucleus_y', 'label']).reset_index(drop=True); print('APCData: cells listed twice and used once:', n - len(q))
    print('APCData: rows', len(q), 'without a picture', int(q.path.isna().sum()), 'without one of the six classes', int(q.label.isna().sum()), sorted(set(q.bethesda_system.astype(str)))[:12]); assert q.path.notna().mean() > .95 and q.label.notna().mean() > .95, 'APCData could not be read'; on_picture(root, q)
    q = q[q.path.notna() & q.label.notna()].sort_values(['path', 'nucleus_x', 'nucleus_y'], kind='stable').reset_index(drop=True); t = pd.DataFrame(dict(path=q.path, x=q.nucleus_x.astype(float), y=q.nucleus_y.astype(float), label=q.label, group=q.path.map(lambda p: Path(p).stem)))
    def pap(s):
        """The number of the Pap test in a picture name: 1170 in "0001 ASC US 1170 19 (1)", 867 in "0074 L SIL C867 (19)". Letters and the year are left out, because they are sometimes missing.
        Two tests with the same number are then kept together, which is harmless. One test in two folds would not be."""
        s = re.sub(r'\(\d+\)\s*$', '', re.sub(r'^\s*\d+(?=\s*\D)', '', s)); n = re.findall(r'\d+', s); n = [x for x in n if len(x) >= 3] or n
        return None if re.search('image|img|foto|photo', s, re.I) or not n else n[0].lstrip('0')
    test = t.group.map(pap); odd = sorted(set(t.group[test.isna()])); print('APCData: picture names without a test number, kept together in one fold:', len(odd), odd)
    test = test.fillna('no number')
    u = test.nunique(); good = len(odd) <= .1 * t.group.nunique() and 40 <= u <= 120; t['patient'] = test if good else t.group; print('APCData: pictures per test number:', dict(t.drop_duplicates('group').assign(n=test).n.value_counts().sort_index())); print('APCData: Pap test numbers found in the file names:', u, '(the authors describe 73).', 'Pap tests are kept apart' if good else 'Not used. Photographs are kept apart', '| examples', list(t.group.unique()[:3]))
    for unit in ('patient', 'group'):
        for r in range(50):
            t['fold'] = divide(t.label, t[unit], r)
            if t.groupby('fold').label.nunique().min() == t.label.nunique(): break
        else: continue
        break
    else: raise RuntimeError('APCData cannot be divided into three folds')
    if unit == 'group': t['patient'] = t.group
    print('APCData folds, seed', r, 'kept apart:', 'Pap tests' if unit == 'patient' and good else 'photographs'); return t
def toy_apc():
    r = np.random.default_rng(3); im = {f'toy{i}': r.integers(0, 255, (300, 400, 3), np.uint8) for i in range(18)}; t = pd.DataFrame([dict(path=p, x=r.uniform(0, 400), y=r.uniform(0, 300), y_=int(r.integers(3)) if j > 2 else j, group=p, patient='s' + str(i // 2), fold=(i // 2) % 3) for i, p in enumerate(im) for j in range(7)]); return t.rename(columns={'y_': 'cls'}), im
