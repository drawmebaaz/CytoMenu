"""Prepares the photos, trains the reader and stores its answers. The reader is the network of CytoIO (cytoio_worker.py, unchanged)."""
import sys as _s, faulthandler as _f
_f.enable()                                                  # a crash of a library is reported with the line where it happened
for _m in ('pyarrow', 'bottleneck', 'numexpr'):              # optional compiled helpers of pandas, which can crash Python if their versions do not fit. Nothing here needs them
    if _m not in _s.modules: _s.modules[_m] = None
import pandas as _p                                          # pandas looks for them only while it is loaded. After that they are visible again for other libraries
for _m in ('pyarrow', 'bottleneck', 'numexpr'):
    if _s.modules.get(_m, 0) is None: del _s.modules[_m]
import sys, os, json, time, gc, zipfile, hashlib
from pathlib import Path
sys.path[:0] = [str(Path(sys.argv[1]).parent), str(Path(__file__).resolve().parent)]; BASE = json.loads(Path(sys.argv[1]).read_text())
import numpy as np, pandas as pd
import cells, apc_guard
SIDE, SIZE = BASE.get('side', 180), BASE.get('size', 224)      # width of the crop in original pixels, and in pixels of the stored picture

def on(data):
    """The worker keeps one mixed-photo data set per folder. RIVA and APCData each get a folder of their own."""
    d = Path(BASE['out']) / data; d.mkdir(parents=True, exist_ok=True); f = Path(sys.argv[1]).with_name(f'run_{data}_{os.getpid()}.json'); f.write_text(json.dumps({**BASE, 'out': str(d), 'meta': str(Path(BASE['here']) / 'sip_cells.csv')})); old = sys.argv[1]; sys.argv[1] = str(f)
    import cytoio_worker as w; sys.argv[1] = old; assert Path(w.OUT) == d, 'one data set per process'
    if data == 'known': w.EPOCHS['mixed'] = 1 if w.SMOKE else 6; w.setup = lambda k: vars(w).update(IMG=w.tensor(np.array(w.RGB)).permute(0, 3, 1, 2), MAP=w.tensor(np.load(d / 'known_map.npy')))      # cells drawn by the computer come with exact outlines
    if data == 'all': w.setup = lambda k: vars(w).update(IMG=Ram(w), MAP=w.tensor(w.rings())[None].expand(len(w.Y), -1, -1))      # too many pictures for the graphics card
    if 'nest' in data:                                       # rivanestK: fold K is never seen. The two other folds answer each other
        o = [q for q in range(3) if q != int(data[-1])]; w.split = lambda j: (w.dev[w.fold[w.dev] == o[1 - j % 2]], w.dev[w.fold[w.dev] == o[j % 2]])
    return w, d

REF = 32.0      # median width of a clear nucleus on RIVA in original pixels, measured on 452 of 1,500 random cells. Used only if RIVA is not prepared yet
RIVA_MD5 = '89329be851bac81c7b13bde413ae6a6f'; APC_URL = 'https://data.mendeley.com/public-api/zip/ytd568rh3p/download/1'
class Ram:
    """Keeps the pictures in ordinary memory and hands over one batch at a time."""
    def __init__(s, w): s.w, s.x = w, np.array(w.RGB)
    def __getitem__(s, i): return s.w.tensor(s.x[i.cpu().numpy() if w_torch(i) else i]).permute(0, 3, 1, 2)
def w_torch(i): return hasattr(i, 'cpu')
def same_riva(got):
    """Compares name, size and checksum (CRC-32) of all 959 photographs with the original file of the authors."""
    q = pd.read_csv(Path(BASE['here']) / 'riva_files.csv'); return all(got.get(p) == (s, c) for p, s, c in zip(q.photo, q['size'], q.crc))
def pack_riva(dst):
    """Kaggle unpacks a zip that is added as a dataset. This finds the unpacked photographs, checks them, and packs them again."""
    import zlib
    q = pd.read_csv(Path(BASE['here']) / 'riva_files.csv'); names = set(q.photo)
    for home in {p.parent for p in Path(BASE['input']).rglob(q.photo[0])}:
        have = {p.name: p for p in home.iterdir() if p.name in names}; got = {n: (p.stat().st_size, zlib.crc32(p.read_bytes())) for n, p in have.items()}; ok = same_riva(got)
        print(f'RIVA folder found: {len(have)} of {len(names)} photographs,', 'all identical to the original' if ok else 'but some are missing or changed. Not used', flush=True)
        if ok:
            part = dst.with_suffix('.part')
            with zipfile.ZipFile(part, 'w', zipfile.ZIP_STORED) as z:
                for n in q.photo: z.write(have[n], 'images/' + n)
            part.replace(dst); return dst
def good_riva(p):
    if not zipfile.is_zipfile(p): return False
    return same_riva({i.filename.split('/')[-1]: (i.file_size, i.CRC) for i in zipfile.ZipFile(p).infolist()})
def fetch(url, dst, md5=None, tries=6, name='RIVA', help='Download riva_1.0.zip from https://zenodo.org/records/17288879 in your browser, make a private Kaggle dataset from it, add that dataset as an input and run again.'):
    import urllib.request
    part = dst.with_suffix('.part'); good = lambda p: p.is_file() and (good_riva(p) if name == 'RIVA' else hashlib.file_digest(p.open('rb'), 'md5').hexdigest() == md5 if md5 else zipfile.is_zipfile(p))
    for p in [dst, *Path(BASE['input']).rglob(dst.name)]:
        if good(p): return p
    if name == 'RIVA' and pack_riva(dst): return dst
    refused = 0
    for a in range(tries):
        try:
            have = part.stat().st_size if part.exists() else 0; q = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0', **({'Range': f'bytes={have}-'} if have else {})})
            with urllib.request.urlopen(q, timeout=60) as r, part.open('ab' if r.status == 206 else 'wb') as f:
                t = time.time(); n = f.tell(); total = n + int(r.headers.get('Content-Length', 0))
                while b := r.read(1 << 20):
                    f.write(b); n += len(b)
                    if time.time() - t > 30: print(f'{name} {n / 1e6:.0f} of {total / 1e6:.0f} MB', flush=True); t = time.time()
            if good(part): part.replace(dst); return dst
            print(name, 'file incomplete or damaged, starting it again', flush=True); part.unlink()
        except Exception as e:
            refused += getattr(e, 'code', None) == 403
            if refused == 2: print(f'{name}: the server refuses downloads from this machine ({e}). Not asking again', flush=True); break
            print(f'{name} download stopped: {e}. Trying again in {15 * (a + 1)} s', flush=True); time.sleep(15 * (a + 1))
    raise RuntimeError(f'{name} could not be downloaded. {help}')

def prep_riva():
    w, d = on('riva'); cv2 = w.cv2; t, _, ties = cells.riva_cells(BASE['here']); print('RIVA labels merged:', len(t), 'cells,', ties, 'ties left out. Same cells and folds as in the fixed list'); C = size(w); h = SIDE // 2
    if w.SMOKE: t = t.groupby(['fold', 'label']).head(8).reset_index(drop=True)
    X = np.lib.format.open_memmap(d / 'mixed_rgb.npy', mode='w+', dtype=np.uint8, shape=(len(t), C, C, 3)); src = None if w.SMOKE else zipfile.ZipFile(fetch('https://zenodo.org/records/17288879/files/riva_1.0.zip?download=1', Path(BASE['tmp']) / 'riva_1.0.zip', RIVA_MD5)); names = {} if w.SMOKE else {Path(n).name: n for n in src.namelist()}
    for n, (p, q) in enumerate(t.groupby('photo')):
        if w.SMOKE: im = np.random.default_rng(n).integers(0, 255, (1024, 1024, 3), np.uint8)
        else: im = cv2.cvtColor(cv2.imdecode(np.frombuffer(src.read(names[p]), np.uint8), 1), cv2.COLOR_BGR2RGB); assert im.shape == (1024, 1024, 3), p
        im = cv2.copyMakeBorder(im, h, h, h, h, cv2.BORDER_REFLECT_101)
        for j, x, y in zip(q.index, q.x, q.y): x, y = (min(max(int(round(v)), 0), 1023) for v in (x, y)); X[j] = cv2.resize(im[y:y + 2 * h, x:x + 2 * h], (C, C), interpolation=cv2.INTER_CUBIC if 2 * h < C else cv2.INTER_AREA)
    S = np.zeros((len(t), 128, 128, 3), np.uint8)          # smaller crops (160 pixels) for the small reader
    for p, q in t.groupby('photo'):
        im = np.random.default_rng(0).integers(0, 255, (1024, 1024, 3), np.uint8) if w.SMOKE else cv2.cvtColor(cv2.imdecode(np.frombuffer(src.read(names[p]), np.uint8), 1), cv2.COLOR_BGR2RGB); im = np.pad(im, ((80, 80), (80, 80), (0, 0)), mode='reflect')
        for j, x, y in zip(q.index, q.x, q.y): x, y = (min(max(int(round(v)), 0), 1023) for v in (x, y)); S[j] = cv2.resize(im[y:y + 160, x:x + 160], (128, 128), interpolation=cv2.INTER_AREA)
    np.save(d / 'small_rgb.npy', S)
    names = sorted(t.label.unique()); k = pd.DataFrame(dict(key=[f'r{j:05d}' for j in range(len(t))], group=t.photo.map(lambda s: 'p_' + Path(s).stem), label=t.label, y=t.label.map({n: i for i, n in enumerate(names)}), fold=t.fold, patient=t.patient))
    assert k.groupby('patient').fold.nunique().max() == 1; X.flush(); k.to_csv(d / 'mixed_cohort.csv', index=False); print('RIVA', len(k), 'cells', k.group.nunique(), 'photos', k.patient.nunique(), 'patients. No patient is in two folds.')

def prep_rivarandom():
    """The same RIVA crops with cells split at random, as many papers do. Only to show how much that split inflates a score."""
    from sklearn.model_selection import StratifiedKFold
    a = Path(BASE['out']) / 'riva'; d = Path(BASE['out']) / 'rivarandom'; d.mkdir(exist_ok=True); t = pd.read_csv(a / 'mixed_cohort.csv'); t['group'] = t['patient'] = t.key
    for k, (_, te) in enumerate(StratifiedKFold(3, shuffle=True, random_state=42).split(t, t.y)): t.loc[te, 'fold'] = k
    t.to_csv(d / 'mixed_cohort.csv', index=False); q = d / 'mixed_rgb.npy'; q.unlink(missing_ok=True); os.link(a / 'mixed_rgb.npy', q)

def crops(w, im, x, y, side):
    """Square pictures around the nucleus points, side original pixels wide."""
    h = side // 2; b = w.cv2.copyMakeBorder(im, h, h, h, h, w.cv2.BORDER_REFLECT_101); c = lambda v, m: min(max(int(round(v)), 0), m - 1); return [w.cv2.resize(b[c(q, im.shape[0]):c(q, im.shape[0]) + 2 * h, c(p, im.shape[1]):c(p, im.shape[1]) + 2 * h], (size(w),) * 2, interpolation=w.cv2.INTER_CUBIC if 2 * h < size(w) else w.cv2.INTER_AREA) for p, q in zip(x, y)]
def size(w): return w.CANVAS if w.SMOKE else SIZE

def unpack_apc(z, q):
    zipfile.ZipFile(z).extractall(q)
    for x in list(q.rglob('*.zip')): zipfile.ZipFile(x).extractall(x.with_suffix(''))
    r = [p.parent for p in q.rglob('*') if p.is_dir() and p.name == 'APCData_points']; print('APCData file:', sum(p.is_file() for p in q.rglob('*')), 'files. Folders:', sorted({str(p.relative_to(q)) for p in q.rglob('*') if p.is_dir()})[:12], flush=True)
    if not r: raise RuntimeError('The folder APCData_points is missing in the APCData file')
    return r[0]
def prep_apc():
    """APCData: liquid-based slides with six Bethesda classes. The crop is as wide as on RIVA when both are measured in nuclei."""
    w, d = on('apc'); cv2 = w.cv2; names = ['ASC-H', 'ASC-US', 'HSIL', 'LSIL', 'Negative for intraepithelial lesion', 'SCC']
    if w.SMOKE: t, im = cells.toy_apc(); names = ['HSIL', 'LSIL', 'Negative']; t['label'] = t.cls.map(dict(enumerate(names))); load = lambda p: im[p]; ratio = 1.
    else:
        root = next((p.parent for p in Path(BASE['input']).rglob('APCData_points') if p.is_dir()), None)
        if root is None:
            z = fetch(APC_URL, Path(BASE['tmp']) / 'apcdata.zip', None, 4, 'APCData', 'Download it from https://data.mendeley.com/datasets/ytd568rh3p/1, attach it as an input and run again.'); root = unpack_apc(z, Path(BASE['tmp']) / 'apc')
        t = apc_guard.apply(cells.apc_cells(root / 'APCData_points', names), BASE['input']); load = lambda p: cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB); rg = np.random.default_rng(0); f = Path(BASE['out']) / 'riva' / 'mixed_rgb.npy'; ref = REF
        if f.exists(): X = np.load(f, mmap_mode='r'); v = [v for i in np.sort(rg.choice(len(X), 1500, replace=False)) if (v := cells.nucleus(X[i], X.shape[1] // 2, X.shape[1] // 2, SIDE / X.shape[1])) is not None]; ref = float(np.median(v)) if len(v) >= 100 else ref
        ratio = 1.; use = t.groupby('path').head(4)
        for _ in range(3): v = [cells.nucleus(load(p), r.x, r.y, 1 / ratio) for p, g in use.groupby('path') for r in g.itertuples()]; v = [x for x in v if x is not None]; ratio *= np.median(v) / ref if len(v) >= 30 else 1
        ratio = float(np.clip(ratio, .5, 3)); print(f'APCData: the median nucleus is {ratio:.2f} times as wide as on RIVA ({ref:.1f} pixels there, {len(v)} nuclei measured). Crop width {SIDE * ratio:.0f} pixels')
    side = int(round(SIDE * ratio)); X = np.zeros((len(t), size(w), size(w), 3), np.uint8)
    for p, g in t.groupby('path'): X[g.index] = crops(w, load(p), g.x, g.y, side)
    k = pd.DataFrame(dict(key=[f'a{j:05d}' for j in range(len(t))], group=t.group, label=t.label, y=t.label.map({n: i for i, n in enumerate(names)}), fold=t.fold, patient=t.patient)); np.save(d / 'mixed_rgb.npy', X); k.to_csv(d / 'mixed_cohort.csv', index=False); (d / 'crop.json').write_text(json.dumps(dict(ratio=ratio, side=side))); print('APCData', len(k), 'cells', k.group.nunique(), 'photos', k.patient.nunique(), 'filename groups kept apart', dict(k.label.value_counts()))

COMMON = {'Negative for intraepithelial lesion': 'NILM', 'Negative': 'NILM', 'ASCH': 'ASC-H', 'ASCUS': 'ASC-US', 'CA': 'SCC'}
def prep_all():
    """RIVA and APCData in one pool, with their own folds, to see whether more data helps."""
    w, d = on('all'); P = [Path(BASE['out']) / n for n in ('riva', 'apc')]; T = [pd.read_csv(p / 'mixed_cohort.csv')[['key', 'group', 'label', 'fold']].assign(data=p.name) for p in P]; t = pd.concat(T, ignore_index=True); t['label'] = t.label.replace(COMMON); t['group'] = t.data + '_' + t.group.astype(str); names = sorted(t.label.unique()); t['y'] = t.label.map({n: i for i, n in enumerate(names)})
    X = np.lib.format.open_memmap(d / 'mixed_rgb.npy', mode='w+', dtype=np.uint8, shape=(len(t), w.CANVAS, w.CANVAS, 3)); a = 0
    for p, q in zip(P, T): X[a:a + len(q)] = np.load(p / 'mixed_rgb.npy', mmap_mode='r'); a += len(q)
    X.flush(); t.to_csv(d / 'mixed_cohort.csv', index=False); print('Pool of', len(t), 'cells', dict(t.data.value_counts()))

def prep_known():
    """Cells drawn by the computer. The sign of the class sits in one known place: nucleus, ring around it, or outer cell. Two more classes differ in size only."""
    w, d = on('known'); n = 12 if w.SMOKE else 540; X, M, r = [], [], []
    for j in range(5 * n): im, lab = w.synth_cell(j % 5, np.random.default_rng(10000 + j)); a, b = w.to_inputs(im, lab); X.append(a); M.append(b); r.append((f'k{j:05d}', f'k{j:05d}', ['0 nucleus', '1 ring', '2 outer cell', '3 small', '4 large'][j % 5], j % 5, (j // 5) % 3))
    np.save(d / 'mixed_rgb.npy', np.stack(X)); np.save(d / 'known_map.npy', np.stack(M)); pd.DataFrame(r, columns=['key', 'group', 'label', 'y', 'fold']).to_csv(d / 'mixed_cohort.csv', index=False); print('Drawn cells', len(X))

def prep_sip():
    w, d = on('sip'); w.prepare()

def read(data, k, s, arm='inside', part='full'):
    """Answers of a trained reader for the cells of fold k. full: the complete crop. cell: only the pixels inside the cell. parts: for the explanations."""
    w, d = on(data); sip = data == 'sip'; f = d / {('inside', 'full'): f'reader_{k}_{s}.npz', ('plain', 'full'): f'plain_{k}_{s}.npz', ('inside', 'cell'): f'cell_{k}_{s}.npz', ('inside', 'parts'): f'parts_{k}_{s}.npz', ('inside', 'shift'): f'shift_{k}_{s}.npz'}[arm, part]
    if f.exists(): return
    ds = 'sip' if sip else 'mixed'; w.use(ds); _, te = w.split(k); w.setup(k); net = w.reload_net(ds, arm, k, s); F = w.F; T = w.torch
    if part == 'parts':
        """16 pictures of every cell in which only some of the four parts are visible, then 4 full pictures in which one part is smoothed until no detail is left."""
        if data == 'riva' and not w.SMOKE: g = np.unique(w.G); te = te[np.isin(w.G[te], np.random.default_rng(0).permutation(g)[:int(.4 * len(g))])]      # a fixed random 40% of the photographs
        V, A = [], []; q = w.CANVAS // 4 | 1; flat = lambda x: F.avg_pool2d(F.pad(x, [q // 2] * 4, mode='reflect'), q, 1)
        with T.no_grad(), T.autocast(w.DEV.type, enabled=w.AMP):
            for i in w.chunks(te, w.STEP):
                raw = w.IMG[i]; x = w.normalize(raw); m = w.MAP[i].long(); u = w.normalize(flat(flat(raw.float()))); a = [net(x, m, w.tensor(w.ALL16[c]).expand(len(i), -1)) for c in range(16)] + [net(T.where((m == 3 - r)[:, None], u, x), m) for r in range(4)]; V.append(T.stack(a, 1).float().softmax(-1).cpu().numpy()); A.append(T.stack([(m == 3 - r).float().mean((1, 2)) for r in range(4)], 1).cpu().numpy())
        V = np.concatenate(V); assert np.isfinite(V).all(); more = {}
        if sip: L = np.asarray(w.LAB[te]); more = dict(true_share=(L == 2).sum((1, 2)) / np.maximum((L > 0).sum((1, 2)), 1))
        return w.save(f, keys=w.KEY[te], v=V.astype(np.float16), area=np.concatenate(A), **more)
    z = []; turns = range(8 if sip and not w.SMOKE else 4)
    if part == 'shift':                                      # the nucleus point is wrong by up to 10 or 20 original pixels in a random direction
        rg = np.random.default_rng(0); Z = {}
        with T.no_grad(), T.autocast(w.DEV.type, enabled=w.AMP):
            for px in (10, 20):
                z = []
                for i in w.chunks(te, w.STEP):
                    a, r = rg.uniform(0, 2 * np.pi, len(i)), px * np.sqrt(rg.random(len(i))); g = T.zeros(len(i), 2, 3, device=w.DEV); g[:, 0, 0] = g[:, 1, 1] = 1; g[:, :, 2] = w.tensor(np.stack([np.cos(a) * r, np.sin(a) * r], 1) * 2 / SIDE, T.float32); x = F.grid_sample(w.IMG[i].float(), F.affine_grid(g, w.IMG[i].shape, align_corners=False), padding_mode='reflection', align_corners=False); x = w.normalize(x); m = w.MAP[i].long(); z.append(sum(net(w.orient(x, v), w.orient(m, v)) for v in turns).float().cpu().numpy() / len(turns))
                Z[f'z{px}'] = np.concatenate(z)
        return w.save(f, keys=w.KEY[te], **Z)
    with T.no_grad(), T.autocast(w.DEV.type, enabled=w.AMP):
        for i in w.chunks(te, w.STEP): x = w.normalize(w.IMG[i]); m = w.MAP[i].long(); vis = None if part == 'full' else w.tensor(w.ALL16[7]).expand(len(i), -1); z.append(sum(net(w.orient(x, v), w.orient(m, v), vis) for v in turns).float().cpu().numpy() / len(turns))
    z = np.concatenate(z); assert np.isfinite(z).all(); w.save(f, keys=w.KEY[te], z=z)

def outside(k, s):
    """A reader trained on RIVA reads all cells of APCData. It has never seen a slide of this kind."""
    w, d = on('apc'); f = d / f'from_riva_{k}_{s}.npz'
    if f.exists(): return
    w.use('mixed'); w.setup(0); c = Path(BASE['out']) / 'riva'; q = pd.read_csv(c / 'mixed_cohort.csv'); names = sorted(q.label.unique()); keep = w.NC; w.NC = len(names); net = w.PartsNet(); w.NC = keep; net.load_state_dict(w.state(c / f'mixed_inside_{k}_{s}.pt'), strict=False); net.eval().to(w.DEV); z = []
    with w.torch.no_grad(), w.torch.autocast(w.DEV.type, enabled=w.AMP):
        for i in w.chunks(np.arange(len(w.Y)), w.STEP): x = w.normalize(w.IMG[i]); m = w.MAP[i].long(); z.append(sum(net(w.orient(x, v), w.orient(m, v)) for v in range(4)).float().cpu().numpy() / 4)
    w.save(f, keys=w.KEY, z=np.concatenate(z), names=np.array(names))

def prep_nest(data):
    a = Path(BASE['out']) / data
    for k in range(3):
        d = Path(BASE['out']) / f'{data}nest{k}'; d.mkdir(exist_ok=True); (d / 'mixed_rgb.npy').unlink(missing_ok=True); os.link(a / 'mixed_rgb.npy', d / 'mixed_rgb.npy'); (d / 'mixed_cohort.csv').write_bytes((a / 'mixed_cohort.csv').read_bytes())

def probe(data):
    """The frozen encoder with logistic regression: what the encoder gives without our training. The penalty is chosen on whole photographs inside the training folds."""
    from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler; from sklearn.linear_model import LogisticRegression
    w, d = on(data); w.use('sip' if data == 'sip' else 'mixed'); enc = w.encoder().to(w.DEV); T = w.torch; X = []; w.IMG = w.tensor(np.array(w.RGB)).permute(0, 3, 1, 2)
    with T.no_grad(), T.autocast(w.DEV.type, enabled=w.AMP):
        for i in w.chunks(np.arange(len(w.dev)), w.STEP): x = w.normalize(w.IMG[i]); X.append(sum(enc.forward_features(w.orient(x, v))[:, 0].float() for v in range(4)).cpu().numpy() / 4)
    X = np.concatenate(X); w.IMG = None
    for k in range(3):
        tr, te = w.split(k)
        if data=='apc':
            a,b=apc_guard.inner(w,tr,k);v=np.isin(tr,b)
        else:
            u=np.random.default_rng(k).permutation(np.unique(w.G[tr]));v=np.isin(w.G[tr],u[:max(1,len(u)//5)])
        m = lambda C: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=300, tol=1e-3)); s = {C: (m(C).fit(X[tr[~v]], w.Y[tr[~v]]).predict(X[tr[v]]) == w.Y[tr[v]]).mean() for C in (.0003, .001, .003, .01)}; C = max(s, key=s.get); q = m(C).fit(X[tr], w.Y[tr]); p = np.full((len(te), w.NC), 1e-9); p[:, q[-1].classes_] = q.predict_proba(X[te]); w.save(d / f'probe_{k}.npz', keys=w.KEY[te], z=np.log(p + 1e-9), C=C); print(f'Frozen encoder, {data}, fold {k + 1}: accuracy {100 * (p.argmax(1) == w.Y[te]).mean():.2f}, penalty {C}', flush=True)

def speed():
    """Time and size of the reader on this machine."""
    w, d = on('riva'); w.use('mixed'); w.setup(0); net = w.PartsNet().to(w.DEV).eval(); T = w.torch; i = np.arange(min(64, len(w.Y))); f = lambda: net(w.normalize(w.IMG[i]), w.MAP[i].long())
    with T.no_grad(), T.autocast(w.DEV.type, enabled=w.AMP):
        for _ in range(3): f()
        w.AMP and T.cuda.synchronize(); t = time.time()
        for _ in range(10): f()
        w.AMP and T.cuda.synchronize(); t = (time.time() - t) / 10 / len(i)
    r = dict(ms_per_picture=1000 * t, device=T.cuda.get_device_name(0) if w.AMP else 'cpu', parameters=sum(p.numel() for p in net.parameters()), trained=sum(p.numel() for p in net.parameters() if p.requires_grad)); (Path(BASE['out']) / 'speed.json').write_text(json.dumps(r)); print(r)

def task(name):
    """fit-DATA-ARM-FOLD-SEED, read-DATA-ARM-PART-FOLD-SEED, outside-FOLD-SEED, mask-FOLD-PART, small-ARM-FOLD, paper-DATA-MODEL-FOLD"""
    a = name.split('-')
    if a[0] == 'prep' and a[1].endswith('nest'): return prep_nest(a[1][:-4])
    if a[0] == 'prep': return {'riva': prep_riva, 'rivarandom': prep_rivarandom, 'sip': prep_sip, 'apc': prep_apc, 'all': prep_all, 'known': prep_known}[a[1]]()
    if a[0] == 'cache': w, d = on('sip'); w.use('sip'); return w.cache()
    if a[0] == 'mask': w, d = on('sip'); w.use('sip'); return w.maskfit(*list(w.plans(int(a[1])))[int(a[2])])
    if a[0] == 'fit': w, d = on(a[1]); return w.train('sip' if a[1] == 'sip' else 'mixed', a[2], int(a[3]), int(a[4]))
    if a[0] == 'read': return read(a[1], int(a[4]), int(a[5]), a[2], a[3])
    if a[0] == 'probe': return probe(a[1])
    if a[0] == 'speed': return speed()
    if a[0] == 'outside': return outside(int(a[1]), int(a[2]))
    if a[0] == 'small': import small; return small.run(Path(BASE['out']) / 'riva', a[1], a[2], 0, BASE['mode'] == 'smoke')
    if a[0] == 'paper': import published; w, d = on(a[1]); return published.run(w, a[1], int(a[3]), d / f'paper_{a[2]}_{a[3]}.npz')
    raise KeyError(name)

def folder(name): a = name.split('-'); return {'outside': 'apc', 'mask': 'sip', 'cache': 'sip', 'speed': 'riva', 'small': None}.get(a[0], a[1] if len(a) > 1 else None)
if __name__ == '__main__':
    lock = Path(sys.argv[2]); out = Path(BASE['out']); home, later = None, False
    for name in sys.argv[3:]:
        flag = out / (name + '.ok')
        if flag.exists() or (lock / name).exists(): continue
        if home and folder(name) and folder(name) != home: later = True; continue      # one process works on one folder. The others follow in a fresh process
        if time.time() >= BASE['deadline']: print('Time is up. Stopping cleanly.'); later = False; break
        try: os.close(os.open(lock / name, os.O_CREAT | os.O_EXCL))
        except FileExistsError: continue
        home = home or folder(name); t = time.time(); print('Start', name, flush=True); task(name); flag.write_text('ok'); gc.collect(); print(f'Done {name} in {(time.time() - t) / 60:.1f} min', flush=True)
    if later: os.execv(sys.executable, [sys.executable, '-u', os.path.abspath(__file__), *sys.argv[1:]])
