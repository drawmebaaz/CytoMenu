"""Every number, table and figure of the paper, and a ledger that says where each one comes from.
usage: evidence.py run.json      reads the readers' stored answers, writes OUT/paper and OUT/results_ledger.csv"""
import sys as _s, faulthandler as _f
_f.enable()                                                  # a crash of a library is reported with the line where it happened
for _m in ('pyarrow', 'bottleneck', 'numexpr'):              # optional compiled helpers of pandas, which can crash Python if their versions do not fit. Nothing here needs them
    if _m not in _s.modules: _s.modules[_m] = None
import pandas as _p                                          # pandas looks for them only while it is loaded. After that they are visible again for other libraries
for _m in ('pyarrow', 'bottleneck', 'numexpr'):
    if _s.modules.get(_m, 0) is None: del _s.modules[_m]
import sys, json, warnings, inspect
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from scipy.special import softmax
from sklearn.metrics import f1_score, roc_auc_score
from cytomenu import CytoMenu, Menu, fit_attention, use_attention
warnings.filterwarnings('ignore'); cfg = json.loads(Path(sys.argv[1]).read_text()); OUT = Path(cfg['out']); HERE = Path(cfg['here']); SMOKE = cfg['mode'] == 'smoke'; B = 300 if SMOKE else 5000; SEEDS = (42, 137, 2026); PAPER = OUT / 'paper'; PAPER.mkdir(parents=True, exist_ok=True)
import cells as cells_, explain, stability; RIVA = cells_.riva_cells(HERE); MAIN = ('riva', 'apc'); TITLE = dict(riva='RIVA', apc='APCData', small='RIVA (small reader)', sip='SIPaKMeD')
SIP = ['Dyskeratotic', 'Koilocytotic', 'Metaplastic', 'Parabasal', 'Superficial-Intermediate']

EXPERIMENTS = {  # id: (question, data, split and runs, what it reads)
 'E0': ('Could a test cell have been known before?', 'all', 'training lists of all networks; look-alike cells across folds', 'cohort files, *.json, pictures'),
 'E1': ('Which cells are used?', 'RIVA, APCData, SIPaKMeD', 'fixed folds', 'the released labels, read in this run'),
 'E2': ('How good is the reader alone?', 'RIVA, APCData', '3 folds; patients apart (RIVA), filename groups apart (APCData); runs 42, 137, 2026', 'riva/, apc/reader_*.npz'),
 'E3': ('Do cells of one photograph share errors?', 'RIVA, APCData', 'same answers as E2', 'same as E2'),
 'E4': ('Do blinded experts share errors too?', 'RIVA, cells labeled by three or more experts', 'no model', 'riva_labels.csv: every mark of every expert'),
 'E5': ('What do wrong answers get wrong?', 'RIVA, APCData', 'same answers as E2', 'same as E2'),
 'E6': ('What does the two-question rule change?', 'RIVA, APCData', 'same answers as E2; everything learned on the other two folds', 'same as E2'),
 'E7': ('Where does the gain come from? Controls and settings', 'RIVA, APCData', 'same answers as E2', 'same as E2'),
 'E8': ('How does CytoIO do on the same cells?', 'RIVA', 'run 42, same folds', 'riva/reader_*_42.npz, riva/cell_*_42.npz, riva/plain_*_42.npz'),
 'E9': ('How well are the five SIPaKMeD cell types told apart, and can this data test a photograph rule?', 'SIPaKMeD development cells', '3 folds, photographs apart, runs 42, 137, 2026', 'sip/reader_*.npz'),
 'E10': ('What does a random split do to the score?', 'RIVA', '3 folds, cells split at random, run 42', 'rivarandom/reader_*.npz'),
 'E11': ('Does the rule depend on a strong reader?', 'RIVA, small reader (EfficientNet-Lite0)', '3 folds, patients apart, 1 run', 'riva/small_photo_*.npz'),
 'E12': ('Can training remove shared errors?', 'RIVA, small reader', 'fold 1 only, 1 run', 'riva/small_photo_0.npz, small_share_0.npz, small_twin_0.npz'),
 'E13': ('How do published models do on exactly our folds?', 'RIVA, APCData', 'same folds and cells as E2; recipe of each paper', 'paper_*.npz in riva/, apc/, sip/, from the notebooks of the published models'),
 'E14': ('Does CytoMenu help other networks?', 'RIVA, APCData', 'same answers as E13; everything learned on the other two folds', 'same as E13'),
 'E15': ('What does each answer rest on?', 'RIVA, APCData, SIPaKMeD', 'same readers as E2 and E9; exact shares', 'parts_*.npz, reader_*.npz'),
 'E16': ('Are the explanations right?', 'the same, and cells drawn by the computer', 'smoothing one part, removing helpful cells, comparing three runs, known answers', 'parts_*.npz, known/parts_0_42.npz'),
 'E17': ('Does it work on another kind of slide without retraining?', 'trained on RIVA, tested on APCData', 'nine readers and CytoMenu fitted on RIVA only; ENDO counts as NILM, because APCData has no ENDO', 'apc/from_riva_*.npz'),
 'E18': ('Does training on all data together help?', 'RIVA, APCData', 'one reader for all, same folds, run 42', 'all/reader_*_42.npz'),
 'E19': ('What if cells are found imperfectly?', 'RIVA, APCData', 'moved points (RIVA, run 42); part of the other cells missing', 'riva/shift_*_42.npz, reader_*.npz'),
 'E20': ('Does the order of learning matter?', 'RIVA, APCData', 'second stage learned from readers that never saw the test fold, and the simple way', '*nest*/reader_*_42.npz'),
 'E21': ('How does it compare with human experts?', 'RIVA, cells labeled by three or more experts', 'each expert and the model against the majority of the other experts', 'riva_labels.csv, riva/reader_*.npz'),
 'E22': ('What does each part of the reader add?', 'RIVA, APCData, SIPaKMeD', 'same folds', 'probe_*.npz, plain_*.npz, reader_*.npz'),
 'E23': ('Are the probabilities honest, and when does the photograph help?', 'RIVA, APCData', 'same answers as E2', 'same as E2'),
 'E24': ('How fast is it?', 'RIVA', 'this machine', 'speed.json'),
 'E25': ('Can one kind of abnormality still outvote another? What does a second guarantee cost?', 'RIVA, APCData', 'same answers as E6', 'same as E2'),
 'E26': ('Is a change less reliable when the old and the new kind are both present?', 'RIVA, APCData', 'same answers as E6', 'same as E2'),
 'E27': ('How many other cells would have to be missing before the answer changes?', 'RIVA, APCData', 'same answers as E6; every way to miss one or two cells; proven limits for the menu', 'same as E2')}
LEDGER, MACRO, SRC = [], {}, ['counted from the released labels']
HERE_ = 'trained in this run'
def where(): 
    for f in inspect.stack()[2:]:
        if f.function not in ('note', 'say', 'saygain', 'cells', 'c', '<module>', '<listcomp>', '<genexpr>', '<lambda>'): return f'evidence.py: {f.function}'
    return 'evidence.py: main part'
def note(exp, what, value, shown, place): LEDGER.append(dict(id=f'R{len(LEDGER) + 1:04d}', experiment=exp, what=what, value=value, shown=shown, place=place, code=where(), origin=SRC[0] if value is not None else 'waiting')); return shown
def say(name, exp, what, value, fmt='{:.2f}'):
    """A number for the text: becomes the LaTeX command \\name."""
    t = fmt.format(value) if value is not None else r'\pending'; t = t.replace('-', '$-$') if t.startswith('-') else t; MACRO[name] = note(exp, what, value, t, 'text: \\' + name); return t
def ci(x): return '%s to %s' % tuple((('$-$' if v < -0.004 else '') + f'{abs(v):.2f}') for v in x[1:])
def saygain(name, exp, what, x):
    if x is None: MACRO[name] = MACRO[name + 'CI'] = r'\pending'; return
    say(name, exp, what, x[0]); MACRO[name + 'CI'] = note(exp, what + ', 95% interval', f'{x[1]:.4f} to {x[2]:.4f}', ci(x), 'text: \\' + name + 'CI')
def big(v): return f'{int(v):,}'

class Data:
    def __init__(s, name):
        s.name = name; s.src = HERE_; s.d = d = OUT / ('riva' if name == 'small' else name); f = d / ('cohort.csv' if name == 'sip' else 'mixed_cohort.csv'); t = None
        if f.exists(): t = pd.read_csv(f, dtype={'group': str}); t = t[t.fold >= 0].reset_index(drop=True)
        elif name in ('riva', 'small'): t = RIVA[0]; n = sorted(t.label.unique()); t = pd.DataFrame(dict(key=[f'r{j:05d}' for j in range(len(t))], group=t.photo, label=t.label, y=t.label.map({x: i for i, x in enumerate(n)}), fold=t.fold, patient=t.patient))
        if name == 'sip' and t is not None: t['label'] = [SIP[i] for i in t.y]
        s.t = t
        if t is None: s.P = {}; return
        s.y = t.y.to_numpy(int); s.fold = t.fold.to_numpy(int); s.photo = pd.factorize(t.group)[0]; s.unit = pd.factorize(t.patient if 'patient' in t else t.group)[0]
        s.names = [{'Negative for intraepithelial lesion': 'NILM', 'ASCH': 'ASC-H', 'ASCUS': 'ASC-US', 'CA': 'SCC'}.get(x, x) for x in t.drop_duplicates('y').sort_values('y').label]; s.K = len(s.names); s.normal = [i for i, n in enumerate(s.names) if n in ('NILM', 'ENDO', 'Negative', *SIP[2:])]
        n = np.zeros((s.photo.max() + 1, s.K)); np.add.at(n, (s.photo, s.y), 1); s.count = n; o = n[s.photo] - np.eye(s.K)[s.y]; h = o.sum(1) > 0; s.differ = h & (o.argmax(1) != s.y); s.agree = h & ~s.differ; s.strict = (o.sum(1) >= 5) & (o.max(1) > o.sum(1) / 2) & s.differ; s.mixed = (n > 0).sum(1)[s.photo] > 1; s.sick = ~np.isin(s.y, s.normal); s.P = {}
        for q in SEEDS:
            z = s.answers('small_photo_{}' if name == 'small' else 'reader_{}_' + str(q)) if name != 'small' or q == 42 else None
            if z is not None: s.P[q] = softmax(z, 1)
        s.inner = None                                   # answers for the training folds from readers that never saw the test fold
        if name in MAIN or name == 'small':
            I = {}
            for k in range(3):
                q = np.full((len(t), s.K), np.nan); o = [x for x in range(3) if x != k]
                for j, a in enumerate(o):
                    f = d / f'small_photo_{k}{a}.npz' if name == 'small' else OUT / f'{name}nest{k}' / f'reader_{j}_42.npz'
                    if f.exists(): x = np.load(f); i = np.flatnonzero(s.fold == a); assert (x['keys'] == t.key.to_numpy()[i].astype(str)).all(), f; q[i] = softmax(x['z'].astype(float), 1)
                if np.isfinite(q[s.fold != k]).all(): I[k] = q
            s.inner = I if len(I) == 3 else None
        u = s.unit.max() + 1; s.W = np.concatenate([np.ones((1, u)), np.random.default_rng(0).multinomial(u, np.full(u, 1 / u), size=B)])
    def answers(s, name, what='z'):
        """Puts the three folds of one run together, checked against the cell IDs. None if a fold is missing."""
        f = [s.d / (name.format(k) + '.npz') for k in range(3)]; out = None
        if not all(x.exists() for x in f): return None
        for k, x in enumerate(f): a = np.load(x); i = np.flatnonzero(s.fold == k); assert (a['keys'] == s.t.key.to_numpy()[i].astype(str)).all(), x; out = np.full((len(s.t), *a[what].shape[1:]), np.nan) if out is None else out; out[i] = a[what]
        assert np.isfinite(out).all(); return out
    def some(s, name):
        """Part-by-part answers. Large collections have them for a fixed random 40% of the photographs."""
        f = [s.d / (name.format(k) + '.npz') for k in range(3)]
        if not all(x.exists() for x in f): return None
        a = [np.load(x) for x in f]; p = pd.Series(range(len(s.t)), index=s.t.key.astype(str)); i = np.concatenate([p.loc[x['keys'].astype(str)].to_numpy() for x in a]); o = np.argsort(i); s.seen = i[o]; s.area = np.concatenate([x['area'] for x in a])[o]; s.true = np.concatenate([x['true_share'] for x in a])[o] if 'true_share' in a[0] else None; return np.concatenate([x['v'] for x in a])[o].astype(float)
    def boot(s, v, m=None):
        m = np.ones(len(v), bool) if m is None else m; u = s.unit.max() + 1; a, b = np.bincount(s.unit[m], v[m], minlength=u), np.bincount(s.unit[m], minlength=u); r = 100 * (s.W @ a) / np.maximum(s.W @ b, 1); return r[0], *np.percentile(r[1:], [2.5, 97.5])
    def f1gain(s, a, b):
        u = s.unit.max() + 1
        def f(p): return np.mean([2 * (s.W @ np.bincount(s.unit, (p == c) & (s.y == c), minlength=u)) / np.maximum(s.W @ (np.bincount(s.unit, p == c, minlength=u) + np.bincount(s.unit, s.y == c, minlength=u)), 1) for c in range(s.K)], 0)
        d = 100 * (f(a) - f(b)); return d[0], *np.percentile(d[1:], [2.5, 97.5])

# ---------------------------------------------------------------- methods. Whatever is learned is learned on the other two folds.
def trained_on(d, P, k):
    """Reader answers from which the second stage of fold k may learn. They come from readers that never saw fold k."""
    if d.inner is None or P.shape != d.inner[k].shape: return P
    return np.where(np.isfinite(d.inner[k]), d.inner[k], P)
NETS = {}
def second(d, P, k):
    """The complete second stage for fold k, as the class CytoMenu."""
    A = trained_on(d, P, k); tr = d.fold != k; key = (d.name, k, A[tr].tobytes())
    if key not in NETS:
        print(f'Fitting second stage {d.name} fold {k+1}, model set {len(NETS)+1}', flush=True)
        NETS[key] = CytoMenu(d.normal, d.K, *((3, 1) if SMOKE else (40, 3))).fit(A[tr], d.y[tr], d.photo[tr])
    return NETS[key]
def cross(d, make):
    Q = np.zeros((len(d.y), d.K))
    for k in range(3): te = np.flatnonzero(d.fold == k); Q[te] = make(np.flatnonzero(d.fold != k), te)
    return Q
def rule(d, P, Q): return Menu(d.normal, d.K).split(P, Q)
def menu(d, P, two=False, donor=None, **k):
    """The menu alone, with the settings that the model chose on the training folds. k replaces a setting by hand, for the controls."""
    return cross(d, lambda tr, te: Menu(d.normal, d.K, **{**second(d, P, d.fold[te[0]]).menu.set, **k}).fit(d.y[tr], d.photo[tr]).predict(P[te], d.photo[te], one_question=not two, donor=donor))
def mean_others(d, P): S = np.zeros((d.photo.max() + 1, d.K)); np.add.at(S, d.photo, P); n = np.bincount(d.photo)[d.photo][:, None]; return (S[d.photo] - P) / np.maximum(n - 1, 1), n - 1
def tuned(d, P, f, grid):
    """Chooses the setting on the training folds only, and applies it to the test fold."""
    Q = np.zeros_like(P)
    for k in range(3): te, tr = d.fold == k, np.flatnonzero(d.fold != k); A = trained_on(d, P, k); R = [(f(A, x, tr)[tr].argmax(1) == d.y[tr]).mean() for x in grid]; Q[te] = f(P, grid[int(np.argmax(R))], tr)[te]
    return Q
def vote(d, P):
    def f(P, w, tr): m, n = mean_others(d, P); return np.where(n > 0, (1 - w) * P + w * m, P)
    return tuned(d, P, f, np.arange(0, .95, .1))
def shares(d, P):
    def f(P, x, tr): m, n = mean_others(d, P); cap, b, st = x; e = n * cap / (n + cap); q0 = np.bincount(d.y[tr], minlength=d.K) / len(tr); q = P * ((q0 + e * m) / (1 + e)) ** b / q0 ** (b * st); return q / q.sum(1, keepdims=True)
    return tuned(d, P, f, [(c, b, st) for st in (0, .25, .5, 1.) for c in (1, 3, 10) for b in (0, .1, .25, .5, .75, 1.)])
def attention(d, P): return cross(d, lambda tr, te: use_attention(second(d, P, d.fold[te[0]]).nets, P[te], d.photo[te]))
ENGINES = {'Average vote': vote, 'Class shares': shares, 'Learned attention': attention, 'Menu': menu, 'Menu and attention': lambda d, P: (menu(d, P) + attention(d, P)) / 2}
def cytomenu(d, P): return rule(d, P, ENGINES['Menu and attention'](d, P))
def score(d, P, Q):
    p, b = Q.argmax(1), P.argmax(1); h, r = p == d.y, b == d.y; v = h * 1. - r; N = np.isin(p, d.normal)
    return dict(acc=100 * h.mean(), f1=100 * f1_score(d.y, p, average='macro'), bal=100 * np.mean([h[d.y == c].mean() for c in range(d.K)]), differ=100 * h[d.differ].mean(), strict=100 * h[d.strict].mean(), missed=int((d.sick & N).sum()), false=int((~d.sick & ~N).sum()), gain=d.boot(v), gf1=d.f1gain(p, b), gdiffer=d.boot(v, d.differ), gstrict=d.boot(v, d.strict), gmixed=d.boot(v, d.mixed), gsingle=d.boot(v, ~d.mixed), fixed=int((h & ~r).sum()), broken=int((~h & r).sum()), hit=h)

# ---------------------------------------------------------------- experiments
def e1_cohorts(D):
    for n, d in D.items():
        if n == 'small': continue
        if d.t is None: [say(n.capitalize() + x, 'E1', x, None) for x in ('Cells', 'Photos', 'Mixed', 'Differ', 'Strict', 'Sick', 'Nilm', 'SccCells', 'SccPhotos')]; continue
        T = n.capitalize(); say(T + 'Cells', 'E1', f'{n}: cells', len(d.y), '{:,}'); say(T + 'Photos', 'E1', f'{n}: photographs', d.photo.max() + 1, '{:,}'); say(T + 'Mixed', 'E1', f'{n}: photographs with more than one class', int(((d.count > 0).sum(1) > 1).sum()), '{:,}'); say(T + 'Differ', 'E1', f'{n}: cells whose class is not the most frequent among the other cells', int(d.differ.sum()), '{:,}'); say(T + 'Strict', 'E1', f'{n}: cells that differ from a strict majority of at least five others', int(d.strict.sum()), '{:,}'); say(T + 'Sick', 'E1', f'{n}: abnormal cells', int(d.sick.sum()), '{:,}')
        say(T + 'Nilm', 'E1', f'{n}: share of NILM among the cells, percent', 100 * (d.y == next((i for i, x in enumerate(d.names) if x in ('NILM', 'Negative')), 0)).mean(), '{:.0f}')
        if 'SCC' in d.names: c = d.names.index('SCC'); say(T + 'SccCells', 'E1', f'{n}: cells of class SCC', int((d.y == c).sum()), '{:,}'); say(T + 'SccPhotos', 'E1', f'{n}: photographs with SCC, percent', 100 * (d.count[:, c] > 0).mean(), '{:.0f}')
        if n == 'apc': say('ApcTests', 'E1', 'apcdata: filename groups kept apart', d.unit.max() + 1, '{:,}')
        if n == 'riva': say('RivaPatients', 'E1', 'riva: patients with labels', d.unit.max() + 1, '{:,}')
def shared(R, g): n = np.bincount(g); S = np.stack([np.bincount(g, R[:, c]) for c in range(R.shape[1])], 1); return float(((S ** 2).sum() - (R ** 2).sum()) / (n * (n - 1)).sum() / ((R ** 2).sum() / len(R)))
def e3_shared_errors(D):
    for n, d in D.items():
        SRC[0] = D[n].src
        T = n.capitalize()
        if not d.P: say(T + 'Icc', 'E3', f'{n}: shared error of the reader', None); continue
        P = mean(d); r = P - np.eye(d.K)[d.y]; r -= r.mean(0); i = shared(r, d.photo); say(T + 'Icc', 'E3' if n != 'small' else 'E11', f'{n}: intraclass correlation of the signed errors of the reader', i); s = shared(r, np.random.default_rng(0).permutation(d.photo)); say(T + 'IccNull', 'E3' if n != 'small' else 'E11', f'{n}: the same with cells shuffled among photographs', abs(s))
        if n == 'riva': m = np.bincount(d.photo); say('RivaWorth', 'E3', 'riva: independent cells that carry as much information (design effect)', (m / (1 + (m - 1) * i)).sum(), '{:,.0f}'); say('RivaThirty', 'E3', 'riva: independent witnesses among 30 neighbors', 30 / (1 + 29 * i), '{:.1f}'); FIG['net'] = i, abs(s)
def e4_experts():
    SRC[0] = 'computed from the released expert labels'
    j = RIVA[1]; nm = sorted(RIVA[0].label.unique()); ph, ce, who, cl = pd.factorize(j.photo)[0], j.cell.to_numpy(int), pd.factorize(j.expert, sort=True)[0], j.label.map({n: i for i, n in enumerate(nm)}).to_numpy(int); t = pd.DataFrame(dict(p=ph, c=ce, w=who, y=cl)).pivot(index=['p', 'c'], columns='w', values='y'); t = t[t.notna().sum(1) >= 3]; g = pd.factorize(t.index.get_level_values(0))[0]; H = np.stack([(t == c).values for c in range(7)], 2).astype(float); seen = t.notna().values; rg = np.random.default_rng(0); out = []
    say('ExpertCells', 'E4', 'cells labeled by three or more experts', len(t), '{:,}'); say('ExpertPhotos', 'E4', 'photographs with such cells', g.max() + 1, '{:,}')
    u = pd.DataFrame(dict(p=ph, c=ce, y=cl)).groupby(['p', 'c', 'y']).size(); m = u.groupby(level=[0, 1]).max(); say('ExpertTies', 'E1', 'riva: cells without a single most frequent expert label, left out', int((u.eq(m.reindex(u.index.droplevel(2)).to_numpy()).groupby(level=[0, 1]).sum() > 1).sum()), '{:,}')
    for e in range(t.shape[1]):
        o = [k for k in range(t.shape[1]) if k != e]; m = seen[:, e] & (seen[:, o].sum(1) >= 2); q = H[:, o].sum(1) / np.maximum(seen[:, o].sum(1), 1)[:, None]; R = (H[:, e] - q)[m]; R = R - R.mean(0); gg = pd.factorize(g[m])[0]; a = shared(R, gg), abs(np.mean([shared(R, rg.permutation(gg)) for _ in range(20)])); out.append(a); note('E4', f'expert {e + 1}: shared deviation from the other experts, cells {m.sum()}', a[0], f'{a[0]:.2f}', 'Fig. 2')
    
    Q = []                                               # the same after the mean deviation of each class is taken out
    for e in range(t.shape[1]): o = [k for k in range(t.shape[1]) if k != e]; m = seen[:, e] & (seen[:, o].sum(1) >= 2); q = H[:, o].sum(1) / np.maximum(seen[:, o].sum(1), 1)[:, None]; R = (H[:, e] - q)[m]; c = q[m].argmax(1); Q.append(shared(R - pd.DataFrame(R).groupby(c).transform('mean').to_numpy(), pd.factorize(g[m])[0]))
    say('ExpertClassLow', 'E4', 'lowest shared deviation of the experts after the mean deviation of each class is taken out', min(Q)); say('ExpertClassHigh', 'E4', 'highest of these', max(Q))
    say('ExpertLow', 'E4', 'lowest shared deviation of the experts', min(x[0] for x in out)); say('ExpertHigh', 'E4', 'highest shared deviation of the experts', max(x[0] for x in out)); say('ExpertNull', 'E4', 'largest value after shuffling cells among photographs (mean of 20 shuffles)', max(x[1] for x in out)); FIG['experts'] = out
def e5_errors(D):
    for n, d in D.items():
        SRC[0] = D[n].src
        T, E = n.capitalize(), 'E11' if n == 'small' else 'E5'
        if not d.P: continue
        P = mean(d); bad = P.argmax(1) != d.y; say(T + 'Errors', E, f'{n}: wrong answers of the reader', int(bad.sum()), '{:,}'); say(T + 'Absent', E, f'{n}: wrong answers that name a class absent from the photograph, percent', 100 * (d.count[d.photo[bad], P.argmax(1)[bad]] == 0).mean(), '{:.1f}'); L = np.log(P + 1e-6); ix = [np.flatnonzero(d.photo == u) for u in range(d.photo.max() + 1)]; A = np.concatenate([i[np.triu_indices(len(i), 1)[0]] for i in ix]); C = np.concatenate([i[np.triu_indices(len(i), 1)[1]] for i in ix]); k = d.y[A] != d.y[C]; A, C = A[k], C[k]
        if n != 'riva' or not len(A): continue
        rg = np.random.default_rng(0); a, b = rg.integers(len(d.y), size=(2, 6000000 if not SMOKE else 20000)); k = (d.photo[a] != d.photo[b]) & (d.fold[a] == d.fold[b]) & (d.y[a] != d.y[b]); a, b = a[k], b[k]; ok = lambda i, j: (L[i, d.y[i]] - L[i, d.y[j]]) > (L[j, d.y[i]] - L[j, d.y[j]]); key = lambda i, j: np.minimum(d.y[i], d.y[j]) * 10 + np.maximum(d.y[i], d.y[j]); w = np.bincount(d.photo)[d.photo[A]] / np.bincount(d.photo[A], minlength=len(ix))[d.photo[A]]
        s = pd.DataFrame(dict(p=key(A, C), h=ok(A, C), w=w)).groupby('p').apply(lambda t: pd.Series(dict(h=np.average(t.h, weights=t.w), n=len(t), w=t.w.sum()))); o = pd.DataFrame(dict(p=key(a, b), h=ok(a, b))).groupby('p').h.mean().rename('o'); s = s.join(o).query('n>=30')
        if not len(s): continue
        say('PairSame', 'E5', 'riva: two cells of different classes from one photograph told apart, percent', 100 * np.average(s.h, weights=s.w), '{:.1f}'); say('PairOther', 'E5', 'riva: the same class pairs from two photographs, percent', 100 * np.average(s.o, weights=s.w), '{:.1f}')
        hi = [i for i, x in enumerate(d.names) if x in ('ASC-H', 'HSIL', 'SCC')]; q = [p for p in s.index if p // 10 in hi and p % 10 in hi]
        if q: say('PairHighSame', 'E5', 'riva: pairs among ASC-H, HSIL and SCC in one photograph, percent', 100 * np.average(s.h[q], weights=s.w[q]), '{:.1f}'); say('PairHighOther', 'E5', 'riva: the same pairs from two photographs, percent', 100 * np.average(s.o[q], weights=s.w[q]), '{:.1f}')
def mean(d): return np.mean(list(d.P.values()), 0)
def sg(x): return ('$-$' if x < -0.004 else '+') + f'{abs(x):.2f}'
def e6_rule(D):
    """The central table: five ways to use the other cells, each without and with the two-question rule."""
    body = []; FIG['rule'] = {}
    for n in (*MAIN, 'small'):
        SRC[0] = D[n].src; d = D[n]; T = n.capitalize(); E = 'E11' if n == 'small' else 'E6'; tab = 'rule table'; lines = []
        if not d.P:
            for k in ENGINES: lines.append(f'{k} & ' + ' & '.join([r'\pending'] * 8) + r'\\')
            (PAPER / f'tab_recall_{n}.tex').write_text(r'\pending & & & & &\\' + '\n'); (PAPER / f'tab_rule_{n}.tex').write_text('Reader alone & ' + ' & '.join([r'\pending'] * 8) + '\\\\\n\\midrule\n' + '\n'.join(lines) + '\n')
            for x in ('Reader', 'ReaderF', 'ReaderBal', 'FinalBal', 'Final', 'FinalF', 'FinalDiffer', 'Runs'): say(T + x, E, f'{n}: {x}', None)
            for x in ('Gain', 'GainF', 'GainDiffer', 'GainStrict', 'GainMixed', 'GainSingle', 'RuleLow', 'RuleHigh', 'CostLow', 'CostHigh', 'Kind'): saygain(T + x, E, x, None)
            for x in ('Missed', 'False', 'Fixed', 'Broken', 'KindBefore', 'KindAfter', 'KindN', 'FreeMissedLow', 'FreeMissedHigh'): say(T + x, E, x, None)
            continue
        P = mean(d); base = score(d, P, P); R = {k: (score(d, P, Q := f(d, P)), score(d, P, rule(d, P, Q))) for k, f in ENGINES.items()}; c = lambda what, v, s, col: note(E, f'{n}, {what}', v, s, f'{tab}, {col}')
        def cells(k, s, w): return [c(f'{k}, {w}: accuracy', s['acc'], f"{s['acc']:.2f}", w + ' acc.'), c(f'{k}, {w}: macro-F1', s['f1'], f"{s['f1']:.2f}", w + ' F1'), c(f'{k}, {w}: change for cells that differ', s['gdiffer'][0], sg(s['gdiffer'][0]) if k != 'Reader alone' else '0.00', w + ' differ'), c(f'{k}, {w}: missed abnormal cells', s['missed'], big(s['missed']), w + ' missed')]
        lines = ['Reader alone & ' + ' & '.join(cells('Reader alone', base, 'without')) + r' & \multicolumn{4}{c}{same as without the rule}\\', r'\midrule']
        for k, (a, b) in R.items(): x = f'{k} & ' + ' & '.join(cells(k, a, 'without') + cells(k, b, 'with')) + r'\\'; lines.append(x.replace('Menu and attention &', r'Menu and attention$^{*}$ &'))
        (PAPER / f'tab_rule_{n}.tex').write_text('\n'.join(lines) + '\n'); F = R['Menu and attention'][1]; h = F['hit']; r = base['hit']; FIG['rule'][n] = {k: (a['gain'], a['gdiffer'], b['gain'], b['gdiffer']) for k, (a, b) in R.items()}
        say(T + 'Runs', E, f'{n}: training runs averaged', len(d.P), '{:d}'); say(T + 'Reader', E, f'{n}: accuracy of the reader alone', base['acc']); say(T + 'ReaderF', E, f'{n}: macro-F1 of the reader alone', base['f1']); say(T + 'ReaderBal', E, f'{n}: mean recall of the reader alone', base['bal']); say(T + 'FinalBal', E, f'{n}: mean recall of CytoMenu', F['bal']); say(T + 'Final', E, f'{n}: accuracy of CytoMenu', F['acc']); say(T + 'FinalF', E, f'{n}: macro-F1 of CytoMenu', F['f1']); say(T + 'FinalDiffer', E, f'{n}: accuracy of CytoMenu for cells that differ', F['differ'])
        for x, k in (('Gain', 'gain'), ('GainF', 'gf1'), ('GainDiffer', 'gdiffer'), ('GainStrict', 'gstrict'), ('GainMixed', 'gmixed'), ('GainSingle', 'gsingle')): saygain(T + x, E, f'{n}: CytoMenu minus reader, {k}', F[k])
        eff = {k: d.boot(b['hit'] * 1. - a['hit'], d.differ) for k, (a, b) in R.items()}; cost = {k: d.boot(b['hit'] * 1. - a['hit']) for k, (a, b) in R.items()}
        for k in eff: note(E, f'{n}, {k}: effect of the rule for cells that differ', eff[k][0], f'{eff[k][0]:+.2f} [{eff[k][1]:.2f}, {eff[k][2]:.2f}]', 'Fig. 3'); note(E, f'{n}, {k}: effect of the rule for all cells', cost[k][0], f'{cost[k][0]:+.2f} [{cost[k][1]:.2f}, {cost[k][2]:.2f}]', 'Fig. 3')
        for x, q, f in (('RuleLow', eff, min), ('RuleHigh', eff, max), ('CostLow', cost, min), ('CostHigh', cost, max)): k = f(q, key=lambda a: q[a][0]); saygain(T + x, E, f'{n}: {"smallest" if f is min else "largest"} effect of the rule, {"cells that differ" if q is eff else "all cells"} ({k})', q[k])
        say(T + 'RuleSure', E, f'{n}: of five methods, how many have an interval above zero for the effect of the rule on cells that differ', sum(v[1] > 0 for v in eff.values()), '{:d}')
        say(T + 'Missed', E, f'{n}: abnormal cells called normal by the reader and by CytoMenu', F['missed'], '{:,}'); assert F['missed'] == base['missed'] and F['false'] == base['false']; say(T + 'False', E, f'{n}: normal cells called abnormal by the reader and by CytoMenu', F['false'], '{:,}'); say(T + 'FreeMissedLow', E, f'{n}: fewest missed abnormal cells of the five methods without the rule', min(a['missed'] for a, _ in R.values()), '{:,}'); say(T + 'FreeMissedHigh', E, f'{n}: most missed abnormal cells of the five methods without the rule', max(a['missed'] for a, _ in R.values()), '{:,}'); say(T + 'Fixed', E, f'{n}: errors corrected by CytoMenu', F['fixed'], '{:,}'); say(T + 'Broken', E, f'{n}: correct answers lost by CytoMenu', F['broken'], '{:,}')
        saygain(T + 'MenuGain', E, f'{n}: menu alone with the rule minus reader', R['Menu'][1]['gain']); [say(T + x + 'Abs', E, f'{n}: overall cost of the rule, absolute, {x}', abs(f(v[0] for v in cost.values()))) for x, f in (('CostLow', min), ('CostHigh', max))]
        for x, q in (('Reader', P), ('Menu', menu(d, P))): a = 1 - q[:, d.normal].sum(1); say(T + 'Side' + x, E, f'{n}: area under the curve, abnormal against normal, {x}', roc_auc_score(d.sick, a), '{:.3f}'); w = d.differ; say(T + 'Side' + x + 'Differ', E, f'{n}: the same for cells that differ, {x}', roc_auc_score(d.sick[w], a[w]) if len(set(d.sick[w])) > 1 else None, '{:.3f}')
        q = d.sick & ~np.isin(P.argmax(1), d.normal); say(T + 'KindN', E, f'{n}: abnormal cells that the reader calls abnormal', int(q.sum()), '{:,}'); say(T + 'KindBefore', E, f'{n}: their kind named correctly by the reader, percent', 100 * r[q].mean()); say(T + 'KindAfter', E, f'{n}: their kind named correctly by CytoMenu, percent', 100 * h[q].mean()); saygain(T + 'Kind', E, f'{n}: kind of abnormality, CytoMenu minus reader', d.boot(h * 1. - r, q)); ANSWERS[n] = P, rule(d, P, ENGINES['Menu and attention'](d, P))
        rec = []
        for c_, m in enumerate(d.names):
            p0, p1 = P.argmax(1), ANSWERS[n][1].argmax(1); i = d.y == c_; f = lambda p: (100 * (p[i] == c_).mean(), 100 * (d.y[p == c_] == c_).mean() if (p == c_).any() else np.nan); a, b = f(p0), f(p1); v = [a[0], b[0], a[1], b[1]]; rec.append(f'{m} & {big(i.sum())} & ' + ' & '.join(note(E, f'{n}, {m}: {w}', x, f'{x:.1f}' if x == x else '--', 'class table') for x, w in zip(v, ('recall, reader', 'recall, CytoMenu', 'precision, reader', 'precision, CytoMenu'))) + r'\\')
        (PAPER / f'tab_recall_{n}.tex').write_text('\n'.join(rec) + '\n')
        run = []
        if len(d.P) > 1:
            for s_, p in d.P.items(): x = score(d, p, cytomenu(d, p)); run.append((s_, 100 * (p.argmax(1) == d.y).mean(), x)); note(E, f'{n}, run {s_}: reader', run[-1][1], f'{run[-1][1]:.2f}', 'text'); note(E, f'{n}, run {s_}: gain of CytoMenu', x['gain'][0], f"{x['gain'][0]:+.2f} [{x['gain'][1]:.2f}, {x['gain'][2]:.2f}]", 'text'); note(E, f'{n}, run {s_}: gain for cells that differ', x['gdiffer'][0], f"{x['gdiffer'][0]:+.2f} [{x['gdiffer'][1]:.2f}, {x['gdiffer'][2]:.2f}]", 'text')
            say(T + 'RunLow', E, f'{n}: smallest gain of a single run', min(x['gain'][0] for *_, x in run)); say(T + 'RunHigh', E, f'{n}: largest gain of a single run', max(x['gain'][0] for *_, x in run))
        else: say(T + 'RunLow', E, 'single runs', None); say(T + 'RunHigh', E, 'single runs', None)
        VERDICT.append(f"{TITLE[n]}: gain {F['gain'][0]:+.2f} [{F['gain'][1]:+.2f}, {F['gain'][2]:+.2f}], cells that differ {F['gdiffer'][0]:+.2f} [{F['gdiffer'][1]:+.2f}, {F['gdiffer'][2]:+.2f}]. {'PASSED' if F['gain'][1] > 0 and F['gdiffer'][0] > -2 else 'NOT PASSED'}")
def e7_controls(D):
    lines = {}
    names = ['No other cell', 'Cells counted as independent', 'Menu of another photograph', 'True menu known']
    for n in (*MAIN, 'small'):
        SRC[0] = D[n].src; d = D[n]; T = n.capitalize(); E = 'E11' if n == 'small' else 'E7'
        if not d.P: lines[n] = {k: [r'\pending'] * 2 for k in names + ['Menu, rule applied']}; continue
        P = mean(d); base = score(d, P, P); f = {'Menu, rule applied': lambda: rule(d, P, menu(d, P)), names[0]: lambda: rule(d, P, menu(d, P, shared=1e9)), names[1]: lambda: rule(d, P, menu(d, P, shared=0.)), names[3]: lambda: rule(d, P, np.where(d.count[d.photo] > 0, P, 0) + 1e-12 * P)}; lines[n] = {}
        for k, g in f.items(): s = score(d, P, g()); lines[n][k] = [note(E, f'{n}, control "{k}": accuracy', s['acc'], f"{s['acc']:.2f}", 'controls table'), note(E, f'{n}, control "{k}": change for cells that differ', s['gdiffer'][0], sg(s['gdiffer'][0]), 'controls table')]; (say(T + 'True', E, f'{n}: accuracy if the true menu were known', s['acc']) if k == names[3] else None)
        dn = [score(d, P, rule(d, P, menu(d, P, donor=x))) for x in range(3 if SMOKE else 20)]; a, b = np.mean([x['acc'] for x in dn]), np.mean([x['gdiffer'][0] for x in dn]); lines[n][names[2]] = [note(E, f'{n}, control "menu of another photograph", mean of {len(dn)} draws: accuracy', a, f'{a:.2f}', 'controls table'), note(E, f'{n}, the same: change for cells that differ', b, sg(b), 'controls table')]; say(T + 'Donor', E, f'{n}: accuracy with the menu of another photograph', a)
        A = attention(d, P); g = {(st, sh): 100 * (rule(d, P, (menu(d, P, start=st, shared=sh) + A) / 2).argmax(1) == d.y).mean() for st in (0, .25, .5) for sh in (0., .05, .1, .2, .4)}; [note(E, f'{n}, setting start={a}, shared={b}: accuracy of CytoMenu', v, f'{v:.2f}', 'text') for (a, b), v in g.items()]; say(T + 'GridLow', E, f'{n}: lowest accuracy over 15 settings', min(g.values())); say(T + 'GridHigh', E, f'{n}: highest accuracy over 15 settings', max(g.values())); say(T + 'GridAbove', E, f'{n}: settings of 15 with accuracy above the reader', sum(v > base['acc'] for v in g.values()), '{:d}'); took = [second(d, P, k).menu.set for k in range(3)]; note(E, f'{n}: settings that the model chose by itself on the training photographs of each fold (start, shared)', 0, '; '.join(f"{x['start']:g}, {x['shared']:g}" for x in took), 'text')
        mem = np.zeros((d.photo.max() + 1, d.K))
        for k in range(3): te = np.flatnonzero(d.fold == k); _, on, u = second(d, P, k).menu.predict(P[te], d.photo[te], True); mem[u] = on
        auc = {m: roc_auc_score(d.count[:, c] > 0, mem[:, c]) for c, m in enumerate(d.names) if 0 < (d.count[:, c] > 0).sum() < len(mem)}; [note(E, f'{n}: is {m} on the menu? area under the curve', v, f'{v:.2f}', 'text') for m, v in auc.items()]
        if auc: lo, hi = min(auc, key=auc.get), max(auc, key=auc.get); say(T + 'AucLow', E, f'{n}: lowest area under the curve for class presence ({lo})', auc[lo]); say(T + 'AucHigh', E, f'{n}: highest area under the curve for class presence ({hi})', auc[hi])
    order = ['Menu, rule applied'] + names; (PAPER / 'tab_controls.tex').write_text('\n'.join(f'{k} & ' + ' & '.join(sum((lines[n][k] for n in (*MAIN, 'small')), [])) + r'\\' for k in order) + '\n')
def bounded(own, V, Q, cap=.75, gain=3.):
    a = own.argmax(1); w = np.ptp(Q, 1); s = np.where(w > 1e-12, (Q[np.arange(len(own)), a] - Q.min(1)) / np.maximum(w, 1e-12), 0); return own + np.ptp(own, 1, keepdims=True) * np.minimum(cap, gain * s)[:, None] * (softmax(V, 1) - 1 / own.shape[1])
def others(L, g): return np.stack([np.bincount(g, L[:, c]) for c in range(L.shape[1])], 1)[g] - L
def e8_cytoio(D):
    d = D['riva']; Z = {k: d.answers(v) if d.t is not None else None for k, v in (('full', 'reader_{}_42'), ('cell', 'cell_{}_42'), ('plain', 'plain_{}_42'))}; SRC[0] = HERE_
    if any(z is None for z in Z.values()): [say(x, 'E8', x, None) for x in ('IoReaderMissed', 'IoReader', 'IoAcc', 'IoF', 'IoMissed', 'IoRuled')]; [saygain(x, 'E8', x, None) for x in ('IoGain', 'IoStrict', 'IoDiffer', 'IoRuledStrict')]; return
    f = lambda k: np.log(softmax(Z[k], 1) + 1e-3); P = softmax(Z['full'], 1); Q = bounded(f('cell'), others(f('plain'), d.photo), others(f('cell'), d.photo)); s = score(d, P, softmax(Q, 1)); r0 = score(d, P, P); say('IoReaderMissed', 'E8', 'riva: abnormal cells called normal by the reader alone, run 42', r0['missed'], '{:,}'); say('IoReader', 'E8', 'riva: accuracy of the reader alone, run 42', r0['acc']); say('IoAcc', 'E8', 'riva: accuracy of CytoIO, run 42', s['acc']); say('IoF', 'E8', 'riva: macro-F1 of CytoIO', s['f1']); say('IoMissed', 'E8', 'riva: abnormal cells called normal by CytoIO', s['missed'], '{:,}'); saygain('IoGain', 'E8', 'riva: CytoIO minus reader', s['gain']); saygain('IoStrict', 'E8', 'riva: CytoIO minus reader, cells that differ from a strict majority', s['gstrict']); saygain('IoDiffer', 'E8', 'riva: CytoIO minus reader, cells that differ', s['gdiffer']); t = score(d, P, rule(d, P, softmax(Q, 1))); say('IoRuled', 'E8', 'riva: accuracy of CytoIO with the two-question rule', t['acc']); saygain('IoRuledStrict', 'E8', 'riva: CytoIO with the rule minus reader, cells that differ from a strict majority', t['gstrict'])
def e9_types(d):
    """The five SIPaKMeD cell types. Every photograph holds one class only, so no photograph rule is used for the result."""
    SRC[0] = HERE_; W = ('SipReader', 'SipF', 'SipBal', 'SipSum', 'SipShuffled', 'SipLow', 'SipHigh', 'SipRunLow', 'SipRunHigh', 'SipKoil')
    if not d.P: [say(x, 'E9', x, None) for x in (*W, 'SipCells', 'SipPhotos', 'SipMixed')]; (PAPER / 'tab_types.tex').write_text('\n'.join(f'{n} & ' + ' & '.join([r'\pending'] * 4) + r'\\' for n in SIP) + '\n'); return
    P, y, g = mean(d), d.y, d.photo; p = P.argmax(1); h = p == y; L = np.log(P + 1e-3); acc = lambda Z: 100 * (Z.argmax(1) == y).mean(); a = d.boot(h * 1.); run = [acc(q) for q in d.P.values()]
    say('SipCells', 'E9', 'sipakmed: development cells', len(y), '{:,}'); say('SipPhotos', 'E9', 'sipakmed: their photographs', g.max() + 1, '{:,}'); say('SipMixed', 'E9', 'sipakmed: photographs with more than one class', int(((d.count > 0).sum(1) > 1).sum()), '{:d}'); say('SipReader', 'E9', 'sipakmed: accuracy of our reader, five cell types', a[0]); say('SipLow', 'E9', 'sipakmed: its interval, low end', a[1]); say('SipHigh', 'E9', 'sipakmed: its interval, high end', a[2]); say('SipF', 'E9', 'sipakmed: macro-F1', 100 * f1_score(y, p, average='macro')); say('SipBal', 'E9', 'sipakmed: mean recall', 100 * np.mean([h[y == c].mean() for c in range(5)])); say('SipRunLow', 'E9', 'sipakmed: lowest accuracy of a single run', min(run)); say('SipRunHigh', 'E9', 'sipakmed: highest accuracy of a single run', max(run)); say('SipKoil', 'E9', 'sipakmed: recall of koilocytotic cells', 100 * h[y == 1].mean())
    rec = []
    for c, n in enumerate(SIP): v = [int((y == c).sum()), 100 * h[y == c].mean(), 100 * h[p == c].mean() if (p == c).any() else 0., 100 * f1_score(y == c, p == c)]; rec.append(f'{n} & ' + ' & '.join(note('E9', f'sipakmed, {n}: {w}', x, big(x) if w == 'cells' else f'{x:.1f}', 'cell-type table') for w, x in zip(('cells', 'recall', 'precision', 'F1'), v)) + r'\\')
    (PAPER / 'tab_types.tex').write_text('\n'.join(rec) + '\n'); say('SipSum', 'E9', 'sipakmed: accuracy when all cells of a photograph get one label', acc(others(L, g) + L)); say('SipShuffled', 'E9', 'sipakmed: the same rule after shuffling cells among photographs, mean of 20', np.mean([acc((lambda q: others(L, q) + L)(np.random.default_rng(s).permutation(g))) for s in range(20)]))
def e10_random():
    SRC[0] = HERE_
    f = OUT / 'rivarandom' / 'mixed_cohort.csv'; z = [OUT / 'rivarandom' / f'reader_{k}_42.npz' for k in range(3)]; ok = f.exists() and all(q.exists() for q in z)
    if not ok: [say(x, 'E10', 'random split', None) for x in ('RandomAcc', 'RandomF', 'RandomShare', 'RandomGap')]; return
    t = pd.read_csv(f); p = np.zeros(len(t), int); c = pd.read_csv(OUT / 'riva' / 'mixed_cohort.csv'); assert (c.key == t.key).all(); g = c.group.to_numpy(); h = np.zeros(len(t), int)
    for k, q in enumerate(z): p[np.flatnonzero(t.fold == k)] = np.load(q)['z'].argmax(1)
    a = 100 * (p == t.y).mean(); d = DATA['riva']; b = 100 * (d.P[42].argmax(1) == d.y).mean() if 42 in d.P else None; say('RandomAcc', 'E10', 'riva: accuracy of the same reader when cells are split at random', a); say('RandomF', 'E10', 'riva: its macro-F1', 100 * f1_score(t.y, p, average='macro')); say('RandomShare', 'E10', 'riva: test cells with a cell of the same photograph in training, percent', 100 * np.mean([np.isin(g[t.fold == k], g[t.fold != k]).mean() for k in range(3)]), '{:.1f}'); say('RandomGap', 'E10', 'riva: random split minus patient split, run 42, points', a - b if b else None)
def e12_trials(D):
    d = D['small']
    for x in ('Share', 'Twin'): saygain('Trial' + x + 'Gain', 'E12', x, None)
    for x in ('Plain', 'Share', 'Twin'): MACRO['Trial' + x] = MACRO['Trial' + x + 'Icc'] = r'\pending'
    if not d.P: return
    i = np.flatnonzero(d.fold == 0); f = [OUT / 'riva' / f'small_{x}_0.npz' for x in ('photo', 'share', 'twin')]; r = []; SRC[0] = HERE_
    if not all(x.exists() for x in f): return
    Z = [np.load(x)['z'].astype(float) for x in f]
    for z in Z: P = softmax(z, 1); e = P - np.eye(d.K)[d.y[i]]; e -= e.mean(0); r.append((100 * (P.argmax(1) == d.y[i]).mean(), shared(e, pd.factorize(d.photo[i])[0]), P.argmax(1) == d.y[i]))
    for x, k in (('Plain', 0), ('Share', 1), ('Twin', 2)): say('Trial' + x, 'E12', f'riva fold 1, training variant {x}: accuracy', r[k][0]); say('Trial' + x + 'Icc', 'E12', f'riva fold 1, training variant {x}: shared error', r[k][1])
    m = np.zeros(len(d.y), bool); m[i] = True
    for x, k in (('Share', 1), ('Twin', 2)): v = np.zeros(len(d.y)); v[i] = r[k][2] * 1. - r[0][2]; saygain('Trial' + x + 'Gain', 'E12', f'riva fold 1: {x} minus ordinary training', d.boot(v, m))
def names_right(h, l):
    """Share of cells where the part with the highest importance h is the part with the highest loss l. A tie in h counts as a guess. Cells without a loss in any part are left out."""
    top = h == h.max(1, keepdims=True); i = np.ptp(l, 1) > 1e-6; return 100 * (top[np.arange(len(l)), l.argmax(1)] / top.sum(1))[i].mean() if i.any() else np.nan
MODELS = {'cervex': 'CERVEX', 'evidential': 'Multiscale evidential', 'pvt': 'Pyramid transformer', 'swin': 'Swin transformer'}
def e13_published(D):
    """Published models on our folds (E13), and the same models with CytoMenu on top (E14). Their answers come from the notebooks of these models."""
    SRC[0] = 'trained in the notebook of that model'; L14 = {m: [] for m in MODELS}
    for n in (*MAIN, 'sip'):
        d = TYPES if n == 'sip' else D[n]; T = n.capitalize(); S, rows = {}, []; ours = None
        for m, name in MODELS.items():
            q, lab = (d.answers(f'paper_{m}_{{}}', w) if d.t is not None else None for w in ('prob', 'label'))
            if q is not None: S[m] = q, lab.astype(int), score(d, q, np.eye(d.K)[lab.astype(int)])
        def line(name, s, gap): return f'{name} & ' + ' & '.join([note('E13', f'{n}, {name}: {w}', s[k], big(s[k]) if k == 'missed' else f'{s[k]:.2f}', 'comparison table') for w, k in (('accuracy', 'acc'), ('macro-F1', 'f1'), ('mean recall', 'bal'), ('abnormal cells called normal', 'missed'))] + [note('E13', f'{n}, {name}: our model minus this one, points', gap[0], f'{sg(gap[0])} ({ci(gap)})', 'comparison table') if gap else '---']) + r'\\'
        if d.P: P = mean(d); ours = score(d, P, ANSWERS[n][1] if n in ANSWERS else P)
        for m, name in MODELS.items(): rows.append(line(name, S[m][2], d.boot(ours['hit'] * 1. - S[m][2]['hit']) if ours else None) if m in S else f'{name} & ' + ' & '.join([r'\pending'] * 5) + r'\\')
        rows.append(r'\midrule'); SRC[0] = HERE_; b = score(d, P, P) if ours else None; rows.append(line('Our reader', b, d.boot(ours['hit'] * 1. - b['hit']) if n != 'sip' else None) if ours else 'Our reader & ' + ' & '.join([r'\pending'] * 5) + r'\\')
        if n != 'sip': rows.append(line(r'\textbf{CytoMenu}', ours, None) if ours else r'\textbf{CytoMenu} & ' + ' & '.join([r'\pending'] * 5) + r'\\')
        (PAPER / f'tab_direct_{n}.tex').write_text('\n'.join(rows) + '\n'); SRC[0] = 'trained in the notebook of that model'
        if not S or not ours: [say(T + x, 'E13', x, None) for x in ('PubBest', 'PubN', 'PubSure')]; saygain(T + 'PubGap', 'E13', 'gap', None); MACRO[T + 'PubBestName'] = r'\pending'
        else: gaps = {m: d.boot(ours['hit'] * 1. - v[2]['hit']) for m, v in S.items()}; b = max(S, key=lambda m: S[m][2]['acc']); MACRO[T + 'PubBestName'] = note('E13', f'{n}: best published model on our folds', MODELS[b], MODELS[b], 'text: \\' + T + 'PubBestName'); say(T + 'PubBest', 'E13', f'{n}: its accuracy', S[b][2]['acc']); saygain(T + 'PubGap', 'E13', f'{n}: our model minus the best published model', gaps[b]); say(T + 'PubN', 'E13', f'{n}: published models trained', len(S), '{:d}'); say(T + 'PubSure', 'E13', f'{n}: published models below ours with an interval above zero', sum(g[1] > 0 for g in gaps.values()), '{:d}')
        # the published models are trained once, ours three times. The same comparison with only our first run is the one on equal terms
        if not S or not ours or 42 not in d.P: say(T + 'PubOne', 'E13', n, None); say(T + 'PubOneSure', 'E13', n, None); saygain(T + 'PubOneGap', 'E13', 'gap', None)
        else: SRC[0] = HERE_; p1 = d.P[42]; o1 = score(d, p1, p1 if n == 'sip' else cytomenu(d, p1)); g1 = {m: d.boot(o1['hit'] * 1. - v[2]['hit']) for m, v in S.items()}; say(T + 'PubOne', 'E13', f'{n}: accuracy of our model from its first run alone (42)', o1['acc']); saygain(T + 'PubOneGap', 'E13', f'{n}: our first run alone minus the best published model', g1[b]); say(T + 'PubOneSure', 'E13', f'{n}: published models below our first run alone with an interval above zero', sum(g[1] > 0 for g in g1.values()), '{:d}')
        if n == 'sip': continue
        G = {}
        for m, name in MODELS.items():
            if m not in S: L14[m] += [r'\pending'] * 3; continue
            q = S[m][0]; b, c = score(d, q, q), score(d, q, cytomenu(d, q)); G[m] = c; L14[m] += [note('E14', f'{n}, {name}: accuracy of its probabilities', b['acc'], f"{b['acc']:.2f}", 'add-on table'), note('E14', f'{n}, {name}: gain from CytoMenu, points', c['gain'][0], f"{sg(c['gain'][0])} ({ci(c['gain'])})", 'add-on table'), note('E14', f'{n}, {name}: gain for cells that differ, points', c['gdiffer'][0], sg(c['gdiffer'][0]), 'add-on table')]
        for x, f, w, h in (('GenN', lambda: len(G), 'networks tested with CytoMenu on top', '{:d}'), ('GenSure', lambda: sum(c['gain'][1] > 0 for c in G.values()), 'networks with a gain whose interval lies above zero', '{:d}'), ('GenLow', lambda: min(c['gain'][0] for c in G.values()), 'smallest gain', '{:.2f}'), ('GenHigh', lambda: max(c['gain'][0] for c in G.values()), 'largest gain', '{:.2f}')): say(T + x, 'E14', f'{n}: {w}', f() if G else None, h)
    H = []                                               # whose explanation names the right part?
    for m, name in [('ours', 'Our reader'), *MODELS.items()]:
        v = []
        for n in (*MAIN, 'sip'):
            d = TYPES if n == 'sip' else D[n]
            if m == 'evidential': v.append('---'); continue      # it names a view, not a part
            if m == 'ours': v.append(('@' + n)); continue
            h, l = (d.answers(f'paper_{m}_{{}}', w) if d.t is not None else None for w in ('heat', 'loss'))
            if h is None: v.append(r'\pending'); continue
            q = max(names_right(h[:, :, j], l) for j in (0, 1)); v.append(note('E16', f'{n}, {name}: its heat map names the part whose smoothing costs most, percent (chance 25; better of two ways to read the map)', q, f'{q:.1f}', 'explanation comparison'))
        H.append(f'{name} & ' + ' & '.join(v) + r'\\')
    FIG['named'] = H
    for n in (*MAIN, 'sip'):
        d = TYPES if n == 'sip' else D[n]; h = d.answers('paper_evidential_{}', 'doubt') if d.t is not None else None; SRC[0] = 'trained in the notebook of that model'
        if h is not None: p = d.answers('paper_evidential_{}', 'label') == d.y; note('E13', f'{n}, Multiscale evidential: doubt of wrong answers divided by doubt of right answers', h[~p].mean() / max(h[p].mean(), 1e-9), f'{h[~p].mean() / max(h[p].mean(), 1e-9):.2f}', 'ledger only')
    (PAPER / 'tab_general.tex').write_text('\n'.join(f'{MODELS[m]} & ' + ' & '.join(v) + r'\\' for m, v in L14.items()) + '\n')

def e17_outside(D):
    """Readers and CytoMenu learned on RIVA only, tested on APCData. Nothing is learned from APCData."""
    a, c = D['apc'], D['riva']; f = sorted((OUT / 'apc').glob('from_riva_*.npz')); SRC[0] = HERE_; W = ('Reader', 'ReaderF', 'Final', 'FinalF', 'Missed', 'Nets', 'SideAuc')
    if a.t is None or not c.P or len(f) < 3: [say('Out' + x, 'E17', x, None) for x in W]; [saygain('Out' + x, 'E17', x, None) for x in ('Gain', 'GainDiffer')]; return
    P = []
    for x in f: q = np.load(x); assert (q['keys'] == a.t.key.to_numpy().astype(str)).all(); P.append(softmax(q['z'].astype(float), 1))
    assert len(q['names']) == c.K; low = {'Negative': 'NILM', 'ENDO': 'NILM'}; an, cn = ([low.get(x, x) for x in d.names] for d in (a, c)); J = np.array([[x == y for y in an] for x in cn], float)      # RIVA classes x APCData classes. ENDO is a normal cell, so it joins NILM
    join = lambda p: (p @ J + 1e-9) / (p @ J + 1e-9).sum(1, keepdims=True); P = join(np.mean(P, 0)); k = J[c.y].sum(1) > 0; assert SMOKE or k.all(); C, y = join(mean(c))[k], J[c.y].argmax(1)[k]; m = CytoMenu(a.normal, a.K, *((3, 1) if SMOKE else (40, 3))).fit(C, y, pd.factorize(c.photo[k])[0]); F = m.predict(P, a.photo); r, s = score(a, P, P), score(a, P, F)
    say('OutNets', 'E17', 'riva to apcdata: readers averaged', len(f), '{:d}'); say('OutReader', 'E17', 'riva to apcdata: accuracy of the reader', r['acc']); say('OutReaderF', 'E17', 'riva to apcdata: macro-F1 of the reader', r['f1']); say('OutFinal', 'E17', 'riva to apcdata: accuracy of CytoMenu', s['acc']); say('OutFinalF', 'E17', 'riva to apcdata: macro-F1 of CytoMenu', s['f1']); saygain('OutGain', 'E17', 'riva to apcdata: CytoMenu minus reader', s['gain']); saygain('OutGainDiffer', 'E17', 'riva to apcdata: the same for cells that differ', s['gdiffer']); say('OutMissed', 'E17', 'riva to apcdata: abnormal cells called normal', s['missed'], '{:,}'); say('OutSideAuc', 'E17', 'riva to apcdata: area under the curve, abnormal against normal', roc_auc_score(a.sick, 1 - P[:, a.normal].sum(1)), '{:.3f}')
    np.savez_compressed(OUT / 'final_riva_to_apc.npz', y=a.y, photo=a.photo, unit=a.unit, reader=P, cytomenu=F); print(f"Trained on RIVA, tested on APCData: reader {r['acc']:.2f}, CytoMenu {s['acc']:.2f}", flush=True)

def e18_together(D):
    """One reader trained on all data together, against readers trained on each collection alone. Same folds, run 42. An answer that a collection does not have (ENDO) is not allowed there."""
    f = OUT / 'all' / 'mixed_cohort.csv'; z = [OUT / 'all' / f'reader_{k}_42.npz' for k in range(3)]; SRC[0] = HERE_; ok = f.exists() and all(x.exists() for x in z); A = {}
    if ok:
        t = pd.read_csv(f); names = list(t.drop_duplicates('y').sort_values('y').label); q = {k: v for x in z for k, v in zip(np.load(x)['keys'].astype(str), softmax(np.load(x)['z'].astype(float), 1))}; low = {'Negative': 'NILM'}
        for n in MAIN:
            d = D[n]
            if d.t is None or 42 not in d.P or not all(low.get(x, x) in names for x in d.names): continue
            p = np.stack([q[k] for k in d.t.key.astype(str)])[:, [names.index(low.get(x, x)) for x in d.names]]; p = (p + 1e-9) / (p + 1e-9).sum(1, keepdims=True); A[n] = score(d, d.P[42], d.P[42]), score(d, d.P[42], p), score(d, p, cytomenu(d, p)), score(d, d.P[42], cytomenu(d, d.P[42]))
    rows = []
    for n in MAIN:
        T = 'Pool' + n.capitalize()
        if n not in A: [say(T + x, 'E18', x, None) for x in ('Alone', 'Joint', 'AloneMenu', 'JointMenu')]; saygain(T + 'Gain', 'E18', 'gain', None); rows.append(f'{TITLE[n]} & ' + ' & '.join([r'\pending'] * 5) + r'\\'); continue
        a, b, c, e = A[n]; g = b['gain']; v = [say(T + 'Alone', 'E18', f'{n}: reader trained on this collection, run 42, accuracy', a['acc']), say(T + 'Joint', 'E18', f'{n}: reader trained on all collections, run 42, accuracy', b['acc'])]; saygain(T + 'Gain', 'E18', f'{n}: all collections minus one collection', g); rows.append(f'{TITLE[n]} & ' + ' & '.join([*v, f'{sg(g[0])} ({ci(g)})', say(T + 'AloneMenu', 'E18', f'{n}: CytoMenu on the reader of this collection', e['acc']), say(T + 'JointMenu', 'E18', f'{n}: CytoMenu on the reader of all collections', c['acc'])]) + r'\\')
    (PAPER / 'tab_together.tex').write_text('\n'.join(rows) + '\n')

def e0_leakage(D):
    """Looks for every way in which a test cell could have been known before. Uses the training lists that the networks really had, not the plan."""
    import hashlib; rows = []; say_ = lambda a, b, ok: rows.append(dict(check=a, found=b, result='PASS' if ok else 'LOOK HERE')); SRC[0] = HERE_; h = lambda k: hashlib.sha256('|'.join(k).encode()).hexdigest(); nets = bad = 0
    for n in (*MAIN, 'sip'):
        d = TYPES if n == 'sip' else D[n]
        if d.t is None: continue
        w = 'patients' if n == 'riva' else 'filename groups' if n == 'apc' else 'photographs'; both = sum(len(set(d.unit[d.fold == k]) & set(d.unit[d.fold != k])) for k in range(3)); say_(f'{TITLE[n]}: {w} in both training and test', both, both == 0); both = sum(len(set(d.photo[d.fold == k]) & set(d.photo[d.fold != k])) for k in range(3)); say_(f'{TITLE[n]}: photographs in both training and test', both, both == 0); key = d.t.key.astype(str).to_numpy(); a = 'sip' if n == 'sip' else 'mixed'
        for folder, plan in ((d.d, {k: d.fold != k for k in range(3)}), *(((OUT / f'{n}nest{k}'), {j % 2: d.fold == [q for q in range(3) if q != k][1 - j] for j in (0, 1)}) for k in range(3) if n != 'sip')):
            for f in folder.glob(f'{a}_*_*_*.json'):
                k = int(f.stem.split('_')[2]); nets += 1; same = json.loads(f.read_text())['keys'] == h(key[plan[k]]); bad += not same
        for m in MODELS:
            for k in range(3):
                f = d.d / f'paper_{m}_{k}.npz'
                if f.exists(): nets += 1; bad += str(np.load(f)['trained_on']) != h(key[d.fold != k])
        X = d.d / ('rgb.npy' if n == 'sip' else 'mixed_rgb.npy'); g = OUT / 'explain' / f'look_alikes_{n}.csv'; g.parent.mkdir(exist_ok=True)
        if not g.exists() and X.exists():                # the same cell can appear in two overlapping photographs
            X = np.load(X, mmap_mode='r'); c = X.shape[1]; a_, b_ = int(c * .25), int(c * .75); Z = []
            for i in np.array_split(np.arange(len(d.y)), max(1, len(d.y) // 512)): q = np.asarray(X[i][:, a_:b_, a_:b_]).mean(3).astype(np.float32); s = q.shape[1] // 24; q = q[:, :24 * s, :24 * s].reshape(len(i), 24, s, 24, s).mean((2, 4)).reshape(len(i), -1); q -= q.mean(1, keepdims=True); Z.append(q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-6))
            Z = np.concatenate(Z); P_ = []
            for i in np.array_split(np.arange(len(Z)), max(1, len(Z) // 1024)): r = Z[i] @ Z.T; u, v = np.nonzero(r > .97); m = (i[u] < v) & (d.photo[i[u]] != d.photo[v]); P_ += [(i[x], y, r[x, y]) for x, y in zip(u[m], v[m])]
            pd.DataFrame(P_, columns=['a', 'b', 'likeness']).assign(cell_a=lambda t: key[t.a.astype(int)], cell_b=lambda t: key[t.b.astype(int)]).to_csv(g, index=False)
        if g.exists():
            q = pd.read_csv(g); q = q[d.fold[q.a.astype(int)] != d.fold[q.b.astype(int)]]; twin = np.unique(np.r_[q.a.astype(int), q.b.astype(int)]); T = n.capitalize(); say(T + 'Twins', 'E0', f'{n}: cells that look the same as a cell of another photograph in another fold', len(twin), '{:,}'); rows.append(dict(check=f'{TITLE[n]}: cells with a look-alike in another fold', found=len(twin), result='PASS' if not len(twin) else 'SEE THE RESULT WITHOUT THEM'))
            if n in ANSWERS and len(twin): m = np.ones(len(d.y), bool); m[twin] = False; P, F = ANSWERS[n]; v = (F.argmax(1) == d.y) * 1. - (P.argmax(1) == d.y); note('E0', f'{n}: accuracy of CytoMenu without cells that have a look-alike', 100 * (F.argmax(1) == d.y)[m].mean(), f'{100 * (F.argmax(1) == d.y)[m].mean():.2f}', 'text'); b = d.boot(v, m); note('E0', f'{n}: gain without these cells', b[0], f'{b[0]:+.2f} [{b[1]:.2f}, {b[2]:.2f}]', 'text')
        else: say(n.capitalize() + 'Twins', 'E0', 'look-alikes', None)
        if n in ANSWERS: ok = d.inner is not None; say_(f'{TITLE[n]}: second stage learned only from networks that never saw the test fold', 'yes' if ok else 'no', ok)
    say_('Networks whose real training list was compared with the plan', nets, nets > 0); say_('Networks with a different training list', bad, bad == 0); say('LeakNets', 'E0', 'networks whose training list was checked', nets, '{:d}'); R = pd.DataFrame(rows); R.to_csv(OUT / 'leakage_check.csv', index=False); print('\nLEAKAGE CHECK\n' + R.to_string(index=False), flush=True)

def e19_position(D):
    """Real software finds cells with errors. The nucleus point is moved, or part of the other cells is missing."""
    d = D['riva']; SRC[0] = HERE_; z = {q: d.answers('shift_{}_42', f'z{q}') if d.P else None for q in (10, 20)}
    for q, w in ((10, 'Ten'), (20, 'Twenty')):
        if z[q] is None or 42 not in d.P: [say(f'Shift{w}{x}', 'E19', x, None) for x in ('Reader', 'Final')]; saygain(f'Shift{w}Gain', 'E19', 'gain', None); continue
        p = softmax(z[q], 1); s = score(d, p, cytomenu(d, p)); say(f'Shift{w}Reader', 'E19', f'riva, run 42: reader when the point is wrong by up to {q} pixels', 100 * (p.argmax(1) == d.y).mean()); say(f'Shift{w}Final', 'E19', f'riva, run 42: CytoMenu in that case', s['acc']); saygain(f'Shift{w}Gain', 'E19', f'riva, run 42: gain of CytoMenu in that case', s['gain'])
    for n in MAIN:
        d = D[n]; T = n.capitalize()
        for part, w in ((.5, 'Half'), (.2, 'Fifth')):
            if not d.P: saygain(f'{T}Keep{w}', 'E19', 'gain', None); continue
            P = mean(d); G = []
            for s in range(1 if SMOKE else 3):           # only some of the other cells were found
                rg = np.random.default_rng(s); Q = np.zeros_like(P)
                for k in range(3):
                    te = np.flatnonzero(d.fold == k); M = second(d, P, k); half = rg.random(len(te)) < part
                    for side in (half, ~half) if part == .5 else [np.arange(len(te)) % 5 == c for c in rg.permutation(5)]: Q[te[side]] = M.predict(P[te[side]], d.photo[te[side]])
                G.append((Q.argmax(1) == d.y) * 1. - (P.argmax(1) == d.y))
            saygain(f'{T}Keep{w}', 'E19', f'{n}: gain of CytoMenu when only {part:.0%} of the other cells are found', d.boot(np.mean(G, 0)))

def e20_order(D):
    """The main result learns the second stage only from readers that never saw the test fold. Here: the simpler way, for comparison."""
    for n in MAIN:
        d = D[n]; T = n.capitalize(); SRC[0] = HERE_
        if not d.P or d.inner is None: saygain(T + 'Simple', 'E20', 'simple', None); saygain(T + 'Nested', 'E20', 'nested', None); continue
        P, F = ANSWERS[n]; keep, d.inner = d.inner, None; q = cytomenu(d, P); d.inner = keep; saygain(T + 'Simple', 'E20', f'{n}: gain if the second stage learns from the ordinary readers', score(d, P, q)['gain']); saygain(T + 'Nested', 'E20', f'{n}: gain in the main result, fully separated', score(d, P, F)['gain'])

def e21_experts(D):
    """The model against human experts on the same cells. Each expert, and the model, is compared with the majority of the OTHER experts."""
    d = D['riva']; SRC[0] = HERE_; j = RIVA[1]; W = ('HumanCells', 'HumanLow', 'HumanHigh', 'HumanMean', 'HumanReader', 'HumanModel', 'AgreeAll', 'AgreeSplit', 'AgreeAllN', 'AgreeSplitN')
    if not d.P or len(d.t) != len(RIVA[0]): [say(x, 'E21', x, None) for x in W]; saygain('HumanGap', 'E21', 'gap', None); return
    P, F = ANSWERS['riva']; t = RIVA[0]; pos = {(p, round(x, 3), round(y, 3)): i for i, (p, x, y) in enumerate(zip(t.photo, t.x, t.y))}; rows = []
    for (p, _), g in j.groupby(['photo', 'cell']):
        i = pos.get((p, round(g.x.mean() * 10.24, 3), round(g.y.mean() * 10.24, 3)))
        if i is None or len(g) < 3: continue
        for e, l in zip(g.expert, g.label):
            o = g.label[g.expert != e].value_counts()
            if len(o) == 1 or o.iloc[0] > o.iloc[1]: rows.append((i, str(e), l, o.index[0]))
    r = pd.DataFrame(rows, columns=['i', 'e', 'own', 'rest']); ix = {m: k for k, m in enumerate(sorted(t.label.unique()))}; y = r.rest.map(ix).to_numpy(); r['h'] = r.own == r.rest; r['m'] = F[r.i].argmax(1) == y; r['b'] = P[r.i].argmax(1) == y; e = r.groupby('e').h.mean() * 100
    say('HumanCells', 'E21', 'riva: comparisons of one expert with the majority of the others', len(r), '{:,}'); say('HumanLow', 'E21', 'riva: lowest agreement of an expert with the others, percent', e.min(), '{:.1f}'); say('HumanHigh', 'E21', 'riva: highest agreement of an expert', e.max(), '{:.1f}'); say('HumanMean', 'E21', 'riva: experts together', 100 * r.h.mean(), '{:.1f}'); say('HumanReader', 'E21', 'riva: agreement of the reader on the same comparisons', 100 * r.b.mean(), '{:.1f}'); say('HumanModel', 'E21', 'riva: agreement of CytoMenu on the same comparisons', 100 * r.m.mean(), '{:.1f}'); u = d.unit[r.i]; m = d.unit.max() + 1; a, b = np.bincount(u, r.m * 1. - r.h, m), np.bincount(u, minlength=m); q = 100 * (d.W @ a) / np.maximum(d.W @ b, 1); saygain('HumanGap', 'E21', 'riva: CytoMenu minus experts, points', (q[0], *np.percentile(q[1:], [2.5, 97.5])))
    h = F.argmax(1) == d.y; many = t.experts.to_numpy() >= 3
    for x, k, w in (('AgreeAll', many & (t.agree.to_numpy() == 1), 'all experts agreed'), ('AgreeSplit', many & (t.agree.to_numpy() < 1), 'experts disagreed')): say(x, 'E21', f'riva: accuracy of CytoMenu where {w}', 100 * h[k].mean(), '{:.1f}'); say(x + 'N', 'E21', f'riva: cells where {w}', int(k.sum()), '{:,}')

def e22_reader(D):
    """What each part of the reader adds: the frozen encoder, our training without hidden parts, the full reader."""
    rows = []
    for n in (*MAIN, 'sip'):
        d = TYPES if n == 'sip' else D[n]; T = n.capitalize(); SRC[0] = HERE_; v = []
        for w, z in (('Frozen', d.answers('probe_{}') if d.t is not None else None), ('Plain', d.answers('plain_{}_42') if n == 'riva' and d.t is not None else None), ('One', None if not d.P or 42 not in d.P else np.log(d.P[42] + 1e-12)), ('Mean', np.log(mean(d) + 1e-12) if d.P else None)):
            if w == 'Plain' and n != 'riva': v += ['---']; continue
            v.append(say(f'Step{T}{w}', 'E22', f'{n}: ' + {'Frozen': 'frozen encoder with a linear classifier', 'Plain': 'our training without hidden parts, run 42', 'One': 'our reader, run 42', 'Mean': 'our reader, mean of the runs'}[w], 100 * (z.argmax(1) == d.y).mean() if z is not None else None))
        rows.append(f'{TITLE[n]} & ' + ' & '.join([*v, r'---' if n == 'sip' else MACRO.get(T + 'Final', r'\pending')]) + r'\\')
    (PAPER / 'tab_steps.tex').write_text('\n'.join(rows) + '\n')

def e23_trust(D):
    """Are the probabilities honest, and for which photographs does the method help?"""
    ece = lambda p, y: sum(abs((p.max(1)[b] - (p.argmax(1) == y)[b]).sum()) for b in [np.digitize(p.max(1), np.arange(.1, 1, .1)) == k for k in range(10)]) / len(y); nll = lambda p, y: -np.log(p[np.arange(len(y)), y] + 1e-6).mean()
    for n in MAIN:
        d = D[n]; T = n.capitalize(); SRC[0] = HERE_
        if not d.P: [say(T + x, 'E23', x, None) for x in ('EceReader', 'EceFinal', 'NllReader', 'NllFinal', 'Sens', 'Spec', 'SensHigh')]; [saygain(T + x, 'E23', x, None) for x in ('FewCells', 'ManyCells')]; continue
        P, F = ANSWERS[n]; [say(T + a, 'E23', f'{n}: {w}', 100 * f(q, d.y) if 'Ece' in a else f(q, d.y)) for a, w, f, q in (('EceReader', 'calibration error of the reader, points', ece, P), ('EceFinal', 'calibration error of CytoMenu, points', ece, F), ('NllReader', 'log loss of the reader', nll, P), ('NllFinal', 'log loss of CytoMenu', nll, F))]
        ab = ~np.isin(F.argmax(1), d.normal); hi = np.isin(d.y, [i for i, x in enumerate(d.names) if x in ('HSIL', 'SCC')]); say(T + 'Sens', 'E23', f'{n}: abnormal cells found, percent', 100 * ab[d.sick].mean(), '{:.1f}'); say(T + 'Spec', 'E23', f'{n}: normal cells called normal, percent', 100 * (~ab[~d.sick]).mean(), '{:.1f}'); say(T + 'SensHigh', 'E23', f'{n}: HSIL and SCC cells called abnormal, percent', 100 * ab[hi].mean() if hi.any() else None, '{:.1f}'); m = np.bincount(d.photo)[d.photo]; v = (F.argmax(1) == d.y) * 1. - (P.argmax(1) == d.y); [saygain(T + a, 'E23', f'{n}: gain in photographs with {w} cells', d.boot(v, k)) for a, w, k in (('FewCells', 'at most 10', m <= 10), ('ManyCells', 'more than 10', m > 10))]
    f = OUT / 'speed.json'; r = json.loads(f.read_text()) if f.exists() else None; SRC[0] = HERE_; say('SpeedReader', 'E24', 'reader: milliseconds per picture' + (f" on {r['device']}" if r else ''), r['ms_per_picture'] if r else None, '{:.1f}'); say('SizeAll', 'E24', 'reader: parameters, millions', r['parameters'] / 1e6 if r else None, '{:.1f}'); say('SizeTrained', 'E24', 'reader: trained parameters, millions', r['trained'] / 1e6 if r else None, '{:.2f}')
    n = next((n for n in MAIN if D[n].P), None)
    if n: import time; d = D[n]; P = mean(d); M = second(d, P, 0); te = np.flatnonzero(d.fold == 0); t = time.time(); M.predict(P[te], d.photo[te]); say('SpeedMenu', 'E24', 'second stage on a processor: milliseconds per photograph', 1000 * (time.time() - t) / len(set(d.photo[te])), '{:.1f}')
    else: say('SpeedMenu', 'E24', 'second stage', None)

def anchored(d, P, F):
    """A second guarantee: for every class that the reader names somewhere in a photograph, its most certain cell keeps its answer. So no kind that the reader found can vanish from a photograph."""
    b = P.argmax(1); c = P[np.arange(len(b)), b]; t = pd.DataFrame(dict(p=d.photo, b=b, c=c)); keep = (t.c == t.groupby(['p', 'b']).c.transform('max')).to_numpy(); Q = F.copy(); Q[keep] = P[keep]; return Q
def e25_second_majority(D):
    """The rule stops a normal majority from hiding abnormal cells. Can one kind of abnormality still outvote another? And what does the second guarantee cost?"""
    rows = []
    for n in MAIN:
        d = D[n]; T = n.capitalize(); SRC[0] = HERE_
        if not d.P: [say(T + x, 'E25', x, None) for x in ('RareN', 'CrowdN', 'Finds', 'FindsLost', 'FindsLostAnchor', 'AnchorAcc', 'AnchorF', 'ClassFinds')]; [saygain(T + x, 'E25', x, None) for x in ('Rare', 'RareAnchor', 'Crowd', 'AnchorGain', 'AnchorCost')]; rows.append(f'{TITLE[n]} & ' + ' & '.join([r'\pending'] * 7) + r'\\'); continue
        P, F = ANSWERS[n]; A = anchored(d, P, F); N = np.isin(np.arange(d.K), d.normal); o = d.count[d.photo] - np.eye(d.K)[d.y]; ab = np.where(~N, o, -1); own = o[np.arange(len(d.y)), d.y]; rare = d.sick & (ab.max(1) > own) & (ab.argmax(1) != d.y); crowd = d.sick & (o[:, N].sum(1) > o[:, ~N].sum(1)); hit = lambda Q: Q.argmax(1) == d.y; gain = lambda Q, m=None: d.boot(hit(Q) * 1. - hit(P), m); finds = lambda Q: set(zip(d.photo[hit(Q) & d.sick], d.y[hit(Q) & d.sick])); R = finds(P); s = score(d, P, A)
        assert s['missed'] == score(d, P, P)['missed'] and all(set(P[d.photo == u].argmax(1)) <= set(A[d.photo == u].argmax(1)) for u in range(d.photo.max() + 1)), 'the second guarantee is broken'
        say(T + 'RareN', 'E25', f'{n}: abnormal cells outnumbered by another abnormal kind in their photograph', int(rare.sum()), '{:,}'); say(T + 'CrowdN', 'E25', f'{n}: abnormal cells among a normal majority', int(crowd.sum()), '{:,}'); saygain(T + 'Rare', 'E25', f'{n}: CytoMenu minus reader, abnormal cells outnumbered by another abnormal kind', gain(F, rare)); saygain(T + 'RareAnchor', 'E25', f'{n}: the same with the second guarantee', gain(A, rare)); saygain(T + 'Crowd', 'E25', f'{n}: CytoMenu minus reader, abnormal cells among a normal majority', gain(F, crowd))
        say(T + 'Finds', 'E25', f'{n}: photograph and abnormal kind pairs with at least one right answer of the reader', len(R), '{:,}'); say(T + 'FindsLost', 'E25', f'{n}: of these, pairs that CytoMenu loses completely', len(R - finds(F)), '{:,}'); say(T + 'FindsLostAnchor', 'E25', f'{n}: of these, pairs lost with the second guarantee', len(R - finds(A)), '{:,}'); say(T + 'AnchorAcc', 'E25', f'{n}: accuracy of CytoMenu with the second guarantee', s['acc']); say(T + 'AnchorF', 'E25', f'{n}: its macro-F1', s['f1']); saygain(T + 'AnchorGain', 'E25', f'{n}: CytoMenu with the second guarantee minus reader', s['gain']); saygain(T + 'AnchorCost', 'E25', f'{n}: CytoMenu with the second guarantee minus CytoMenu', d.boot(hit(A) * 1. - hit(F)))
        g = lambda k: f'{MACRO[T + k]} ({MACRO[T + k + "CI"]})'; rows.append(f'{TITLE[n]} & {MACRO[T + "RareN"]} & {g("Rare")} & {g("RareAnchor")} & {MACRO[T + "Finds"]} & {MACRO[T + "FindsLost"]} / {MACRO[T + "FindsLostAnchor"]} & {MACRO[T + "AnchorAcc"]} & {g("AnchorCost")}' + r'\\')
    (PAPER / 'tab_second.tex').write_text('\n'.join(rows) + '\n')
def e26_coexistence(D):
    """Is a change of the answer less reliable when the old and the new kind are both really in the photograph? And does it help to change an answer only if the old kind is probably absent?"""
    rows = []
    for n in MAIN:
        d = D[n]; T = n.capitalize(); SRC[0] = HERE_; W = ('BothRight', 'BothBroken', 'NewRight', 'NewBroken')
        if not d.P: [say(T + x, 'E26', x, None) for x in (*W, 'BothShare', 'NewShare')]; rows.append(f'{TITLE[n]} & ' + ' & '.join([r'\pending'] * 4) + r'\\'); continue
        P, F = ANSWERS[n]; b, a = P.argmax(1), F.argmax(1); i = np.arange(len(b)); o = d.count[d.photo] - np.eye(d.K)[d.y]; ch = a != b; both = ch & (o[i, b] > 0) & (o[i, a] > 0); new = ch & ~both; v = {}
        for x, m, w in (('Both', both, 'old and new kind both present among the other cells'), ('New', new, 'at least one of the two absent')): v[x] = int((a == d.y)[m].sum()), int((b == d.y)[m].sum()); say(T + x + 'Right', 'E26', f'{n}: changes that correct an error, {w}', v[x][0], '{:,}'); say(T + x + 'Broken', 'E26', f'{n}: changes that break a right answer, {w}', v[x][1], '{:,}'); say(T + x + 'Share', 'E26', f'{n}: corrected / (corrected + broken), {w}, percent', 100 * v[x][0] / max(sum(v[x]), 1), '{:.0f}')
        rows.append(f'{TITLE[n]} & {v["Both"][0]} / {v["Both"][1]} & {MACRO[T + "BothShare"]} & {v["New"][0]} / {v["New"][1]} & {MACRO[T + "NewShare"]}' + r'\\'); on = np.zeros_like(P)
        for k in range(3): te = np.flatnonzero(d.fold == k); M = second(d, P, k).menu; on[te] = M.menu(P[te], d.photo[te])[0] @ M.M
        for th in (.3, .5, .7): Q = np.where((on[i, b] < th)[:, None], F, P); s = score(d, P, Q); note('E26', f'{n}, change only if the old kind is present with less than {th:.0%} probability: accuracy', s['acc'], f"{s['acc']:.2f}", 'text'); note('E26', f'{n}, the same: errors corrected and right answers broken', s['fixed'] - s['broken'], f"{s['fixed']} and {s['broken']}", 'text'); note('E26', f'{n}, the same: gain, points', s['gain'][0], f"{s['gain'][0]:+.2f} [{s['gain'][1]:.2f}, {s['gain'][2]:.2f}]", 'text')
    (PAPER / 'tab_coexist.tex').write_text('\n'.join(rows) + '\n')
def e27_missing(D):
    """The worst case, not the average: which cells could be answered differently if one or two of the other cells had not been found? And does this say more about errors than the confidence?"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    SRC[0] = 'made-up photographs, stability.py'; t = stability.self_test(60 if SMOKE else 1500)
    for x, v, w in zip(('LimitTests', 'LimitWrong', 'LimitEqual'), t, ('made-up photographs in which every set of missing cells was tried', 'of these, tests in which a proven limit of the menu was wrong', 'of these, tests in which both limits were equal')): say(x, 'E27', w, v, '{:,}')
    assert t[1] == 0, 'a proven limit was wrong'
    rows = []; ONE = ('MissOne', 'MissTwo', 'MissSideFree', 'MissNever', 'MissExact', 'MissHit', 'MissHitStable', 'MissAuc', 'MissAucWith'); INT = ('MissSure', 'MissSureFlip')
    for n in MAIN:
        d = D[n]; T = n.capitalize(); SRC[0] = HERE_
        if n not in ANSWERS: [say(T + x, 'E27', x, None) for x in (*ONE, *INT)]; saygain(T + 'MissAucGain', 'E27', 'gain', None); rows.append(f'{TITLE[n]} & ' + ' & '.join([r'\pending'] * 5) + r'\\'); continue
        P, F = ANSWERS[n]; m = len(P); kind, side, found, low, high, others = (np.zeros(m, int) for _ in range(6)); i = np.arange(m)
        for k in range(3):
            print(f'Stability {n}, fold {k+1} of 3',flush=True)
            te = np.flatnonzero(d.fold == k); M = second(d, P, k); kind[te], side[te], found[te] = stability.exhaustive(M, P[te], d.photo[te]); low[te], high[te], others[te] = stability.menu_limits(M.menu, P[te], d.photo[te])
        p = np.flatnonzero(d.fold == 0); q = d.photo[p]; a = np.flatnonzero(q == q[np.bincount(q)[q] > 2][0]); M = second(d, P, 0); keep = np.ones((1, len(a))); keep[0, :2] = 0      # a missing cell and a deleted row must give the same answers
        assert np.allclose(M.menu.split(P[p[a[2:]]], stability.with_missing(M, P[p[a]], keep)[0, 2:]), M.predict(P[p[a[2:]]], q[a[2:]]), atol=1e-5), 'missing cells are not handled like deleted cells'
        f = F.argmax(1); hit = f == d.y; ab = ~np.isin(f, d.normal) & (others > 0); c = F[i, f]; S = np.where(np.isin(np.arange(d.K), d.normal)[None] == np.isin(f, d.normal)[:, None], F, 0); S = np.sort(S / S.sum(1, keepdims=True), 1); share, lead = S[:, -1], S[:, -1] - S[:, -2]; sure = ab & (c >= .9); h = others > 0
        say(T + 'MissOne', 'E27', f'{n}: abnormal calls whose kind can change if one other cell is missing, percent', 100 * (kind[ab] == 1).mean()); say(T + 'MissTwo', 'E27', f'{n}: abnormal calls whose kind can change if one or two other cells are missing, percent', 100 * (kind[ab] <= 2).mean())
        say(T + 'MissSideFree', 'E27', f'{n}: cells that can change between normal and abnormal if one or two others are missing, when the first answer is not locked, percent', 100 * (side[h] <= 2).mean()); say(T + 'MissNever', 'E27', f'{n}: abnormal calls whose kind no set of missing cells can change, proven for the menu, percent', 100 * (low[ab] > others[ab]).mean()); say(T + 'MissExact', 'E27', f'{n}: cells for which the proven lower limit and the upper limit of the menu are equal, percent', 100 * (low[h] == high[h]).mean())
        say(T + 'MissSure', 'E27', f'{n}: abnormal calls with at least 90% confidence', int(sure.sum()), '{:,}'); say(T + 'MissSureFlip', 'E27', f'{n}: of these, calls whose kind can change if one or two other cells are missing', int((kind[sure] <= 2).sum()), '{:,}')
        say(T + 'MissHit', 'E27', f'{n}: accuracy of abnormal calls whose kind can change if one or two others are missing', 100 * hit[ab & (kind <= 2)].mean() if (ab & (kind <= 2)).any() else None); say(T + 'MissHitStable', 'E27', f'{n}: accuracy of the other abnormal calls', 100 * hit[ab & (kind > 2)].mean() if (ab & (kind > 2)).any() else None)
        lg = lambda v: np.log((v + 1e-6) / (1 - v + 1e-6)); base = np.column_stack([lg(c), lg(share), lead, np.log1p(others), f != P.argmax(1)]) * 1.; r = np.where(found == 0, others + 1, found); more = np.column_stack([base, np.log1p(r), r / (others + 1), found == 0, kind == 1, kind <= 2]) * 1.; g = {}
        try:
            for w, X in (('Auc', base), ('AucWith', more)):
                g[w] = np.zeros(m)
                for k in range(3): tr, te = ab & (d.fold != k), ab & (d.fold == k); g[w][te] = make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=3000)).fit(X[tr], hit[tr]).predict_proba(X[te])[:, 1]
            u = [np.flatnonzero(ab & (d.unit == x)) for x in np.unique(d.unit[ab])]; rg = np.random.default_rng(0); v = [roc_auc_score(hit[ab], g['AucWith'][ab]) - roc_auc_score(hit[ab], g['Auc'][ab])]
            for _ in range(B):
                j = np.concatenate([u[x] for x in rg.integers(0, len(u), len(u))])
                if 0 < hit[j].mean() < 1: v.append(roc_auc_score(hit[j], g['AucWith'][j]) - roc_auc_score(hit[j], g['Auc'][j]))
            a3 = lambda x: f'{x:.3f}'.replace('-', '$-$'); lo, hi = np.percentile(v[1:], [2.5, 97.5])
            for w, t in (('Auc', 'confidence'), ('AucWith', 'confidence and the number of missing cells')): say(T + 'Miss' + w, 'E27', f'{n}: area under the curve for right against wrong abnormal calls, from {t}', roc_auc_score(hit[ab], g[w][ab]), '{:.3f}')
            say(T + 'MissAucGain', 'E27', f'{n}: difference of the two areas under the curve', v[0], '{:.3f}'); MACRO[T + 'MissAucGainCI'] = note('E27', f'{n}: difference of the two areas under the curve, 95% interval', f'{lo:.4f} to {hi:.4f}', f'{a3(lo)} to {a3(hi)}', 'text: \\' + T + 'MissAucGainCI')
        except ValueError as e: print('E27', n, 'area under the curve not possible:', e); [say(T + x, 'E27', x, None) for x in ('MissAuc', 'MissAucWith')]; saygain(T + 'MissAucGain', 'E27', 'gain', None)
        rows.append(f'{TITLE[n]} & ' + ' & '.join(MACRO[T + x] for x in ('MissOne', 'MissTwo', 'MissSideFree', 'MissNever', 'MissExact')) + r'\\'); np.savez_compressed(OUT / f'missing_{n}.npz', kind=kind, side=side, found=found, menu_low=low, menu_high=high, others=others)
        note('E27', f'{n}: cells whose upper limit of the menu lies below the proven lower limit (must be 0)', int((high < low).sum()), str(int((high < low).sum())), 'check')
    (PAPER / 'tab_missing.tex').write_text('\n'.join(rows) + '\n')
def e3_class_mix(D):
    """How much of the shared error comes only from the classes of a photograph? Cells of one class make similar errors, and one photograph holds similar classes."""
    for n in MAIN:
        d = D[n]; T = n.capitalize(); SRC[0] = HERE_
        if not d.P: [say(T + x, 'E3', x, None) for x in ('IccSame', 'IccClass', 'IccClassNull', 'ThirtyClass')]; continue
        r = mean(d) - np.eye(d.K)[d.y]; key = d.y * 3 + d.fold; g = pd.DataFrame(r).groupby(key).transform('mean').to_numpy(); rg = np.random.default_rng(0); idx = [np.flatnonzero(key == u) for u in np.unique(key)]
        def mix(R): Q = R.copy(); [Q.__setitem__(i, R[rg.permutation(i)]) for i in idx]; return Q
        a = r - r.mean(0); b = r - g; i = shared(b, d.photo); say(T + 'IccSame', 'E3', f'{n}: shared error after exchanging cells only with cells of the same class from other photographs, mean of 20', np.mean([shared(mix(a), d.photo) for _ in range(20)])); say(T + 'IccClass', 'E3', f'{n}: shared error that remains after the mean error of each class (and fold) is taken out', i); say(T + 'IccClassNull', 'E3', f'{n}: the same after exchanging cells within classes, absolute', abs(np.mean([shared(mix(b), d.photo) for _ in range(20)]))); say(T + 'ThirtyClass', 'E3', f'{n}: independent witnesses among 30 neighbors, by this stricter measure', 30 / (1 + 29 * i), '{:.1f}')

# ---------------------------------------------------------------- explanations
PARTS = explain.PART; SHOW = {}
def e15_explanations(D):
    """Exact shares for every cell, the tests of these shares, and cards for a few cells chosen by a fixed rule."""
    (OUT / 'explain').mkdir(exist_ok=True); rows, body = [], {}
    for n in (*MAIN, 'sip'):
        d = TYPES if n == 'sip' else D[n]; T = n.capitalize(); Vs = [d.some('parts_{}_' + str(q)) for q in d.P] if d.P else []; Vs = [v for v in Vs if v is not None]; SRC[0] = HERE_
        W = [f'{T}{a}{q}' for q in ('One', 'Two') for a in ('Top', 'Random', 'Least', 'TopChange', 'RandomChange', 'Same', 'Chance')] + [T + 'NamedRight', T + 'NamedTwo']
        if not Vs or len(Vs) != len(d.P):
            [say(x, 'E16', x, None) for x in (*W, *([T + x for x in ('Helper', 'HelperRandom', 'HelperFlip', 'HelperFlipRandom', 'HelperClass', 'HelperBase')] if n != 'sip' else []))]; [saygain(f'{T}Gap{q}', 'E16', q, None) for q in ('One', 'Two')]; n != 'sip' and saygain(T + 'HelperGap', 'E16', 'helper', None); rows += [f'{TITLE[n]}, {w} & ' + ' & '.join([r'\pending'] * 5) + r'\\' for w in ('question 1', 'question 2')]; continue
        P = mean(d); V = np.mean(Vs, 0); nb = on = size = None; z = d.seen; m = np.zeros(len(d.y), bool); m[z] = True
        def boot(v, m=m, z=z): q = np.zeros(len(d.y)); q[z] = v; return d.boot(q, m)
        if n == 'sip': e = explain.shares(V, P[z], d.normal); size = d.area[:, 0] / np.maximum(d.area[:, :3].sum(1), 1e-6)
        else:
            Fm, Fa = menu(d, P), attention(d, P); F = (Fm + Fa) / 2; e = explain.shares(V, P[z], d.normal, Fm[z], Fa[z], F[z]); M = [second(d, P, k) for k in range(3)]; nb = explain.neighbors(M, P, F, d.photo, d.fold, d.normal); on = np.zeros_like(P)
            for k in range(3): te = np.flatnonzero(d.fold == k); cell, whole, R, pi, u, g = M[k].menu.menu(P[te], d.photo[te]); on[te] = cell @ M[k].menu.M
            half = tuple(x[z] for x in nb[:2]); on = on[z]
        assert (e['answer'] == (P if n == 'sip' else ANSWERS[n][1])[z].argmax(1)).all(), 'the explained answer is not the answer of the model'
        t = explain.table(e, d.names, d.y[z], d.t.key.astype(str).to_numpy(), d.t.group.to_numpy()[z], P[z], d.normal, on, half if n != 'sip' else None, size, z); t.to_csv(OUT / 'explain' / f'every_cell_{n}.csv', index=False); note('E15', f'{n}: cells with an explanation that adds up exactly', len(t), big(len(t)), 'text')
        gap = np.abs(np.concatenate((e['turns1'], e['turns2']))); note('E15', f'{n}: mean share of the other quarter turns, points', 100 * gap.mean(), f'{100 * gap.mean():.2f}', 'text'); r = explain.tests(e, boot); st = explain.stability(Vs, [v[z] for v in d.P.values()], d.normal, e['answer'])
        for q, w in (('1', 'One'), ('2', 'Two')):
            x = r[q]; s = [say(f'{T}{a}{w}', 'E16', f'{n}, question {q}: loss of probability after smoothing the {b} part, points', x['drop'][k][0]) for a, b, k in (('Top', 'most important', 'top'), ('Random', 'random', 'random'), ('Least', 'least important', 'least'))]; saygain(f'{T}Gap{w}', 'E16', f'{n}, question {q}: most important minus random part, points', x['gap']); a = say(f'{T}TopChange{w}', 'E16', f'{n}, question {q}: answers changed after smoothing the most important part, percent', x['change']['top'][0], '{:.1f}'); b = say(f'{T}RandomChange{w}', 'E16', f'{n}, question {q}: answers changed after smoothing a random part, percent', x['change']['random'][0], '{:.1f}'); say(f'{T}Same{w}', 'E16', f'{n}, question {q}: two runs name the same most important part, percent', 100 * st[int(q) - 1][0].mean() if st else None, '{:.1f}'); say(f'{T}Chance{w}', 'E16', f'{n}, question {q}: the same with cells paired at random, percent', 100 * st[int(q) - 1][1] if st else None, '{:.1f}')
            rows.append(f'{TITLE[n]}, question {q} & {s[0]} & {s[1]} & {s[2]} & {sg(x["gap"][0])} ({ci(x["gap"])}) & {a} / {b}' + r'\\')
        A = np.array([[[*e['q1'][i].mean(0), *e['q2'][i].mean(0), *e['photo'][i].mean(0)] for i in [e['answer'] == c]][0] if (e['answer'] == c).any() else [np.nan] * 10 for c in range(d.K)]); SHOW[n] = 100 * A
        for c, m in enumerate(d.names): [note('E15', f'{n}, answer {m}: mean share of {s}, question {q}, points', 100 * A[c, j], f'{100 * A[c, j]:+.1f}', 'explanation figure') for j, (s, q) in enumerate([(p, 1) for p in PARTS] + [(p, 2) for p in explain.SOURCE])]
        v3 = V[np.arange(len(z)), :, e['answer']]; s3 = explain.shapley(v3[:, :16]); loss = v3[:, 15:16] - v3[:, 16:]; say(T + 'NamedRight', 'E16', f'{n}: the part named most important is the part whose smoothing costs most, percent (chance 25)', names_right(s3, loss), '{:.1f}'); say(T + 'NamedTwo', 'E16', f'{n}: loss of probability of the answer after smoothing the named part minus a random part, points', 100 * (loss[np.arange(len(z)), s3.argmax(1)] - loss.mean(1)).mean())
        if n == 'sip': a, b = size, d.true; say('SipShareError', 'E16', 'sipakmed: nucleus share of the cell, automatic against drawn outlines, mean absolute difference, points', 100 * np.abs(a - b).mean(), '{:.1f}'); say('SipShareCorr', 'E16', 'sipakmed: the same, correlation', np.corrcoef(a, b)[0, 1])
        else:
            best, gain, te, fl = nb; m = np.isfinite(te[:, 0]); x = [100 * np.nanmean(te[:, j]) for j in range(3)] if m.any() else [None] * 3; say(T + 'Helper', 'E16', f'{n}: loss of probability of the kind after removing the three most helpful cells, points', x[0]); say(T + 'HelperRandom', 'E16', f'{n}: the same for three random cells', x[1]); saygain(T + 'HelperGap', 'E16', f'{n}: helpful minus random, points', d.boot(np.nan_to_num(te[:, 0] - te[:, 1]), m) if m.any() else None); say(T + 'HelperFlip', 'E16', f'{n}: answers changed after removing the three most helpful cells, percent', 100 * np.nanmean(fl[:, 0]) if m.any() else None, '{:.1f}'); say(T + 'HelperFlipRandom', 'E16', f'{n}: the same for three random cells', 100 * np.nanmean(fl[:, 1]) if m.any() else None, '{:.1f}')
            answer = ANSWERS[n][1].argmax(1); h = (best[:, 0] >= 0) & (gain[:, 0] > .005); say(T + 'HelperClass', 'E16', f'{n}: most helpful cell carries the same true class as the answer, percent', 100 * (d.y[best[h, 0]] == answer[h]).mean() if h.any() else None, '{:.1f}'); say(T + 'HelperBase', 'E16', f'{n}: share of that class among all other cells of the same photographs, percent', 100 * np.mean((d.count[d.photo[h], answer[h]] - (d.y[h] == answer[h])) / np.maximum(d.count[d.photo[h]].sum(1) - 1, 1)) if h.any() else None, '{:.1f}')
        cards(n, d, e, P[z], None if n == 'sip' else half, t, z); print(TITLE[n], 'explained,', len(t), 'cells', flush=True)
    (PAPER / 'tab_explain.tex').write_text('\n'.join(rows) + '\n'); named = '\n'.join(FIG['named'])
    for n in (*MAIN, 'sip'): named = named.replace('@' + n, MACRO.get(n.capitalize() + 'NamedRight', r'\pending'))
    (PAPER / 'tab_named.tex').write_text(named + '\n')
    if SHOW: heat()
def e16_known():
    """Drawn cells: the sign of each class sits in one known part. Does the explanation find it?"""
    f = OUT / 'known' / 'parts_0_42.npz'; c = OUT / 'known' / 'mixed_cohort.csv'; SRC[0] = HERE_
    if not f.exists() or not c.exists(): [say(x, 'E16', x, None) for x in ('KnownHit', 'KnownAcc', 'KnownCells', 'KnownNucleus', 'KnownRing', 'KnownOuter')]; return
    a = np.load(f); t = pd.read_csv(c).set_index('key').loc[a['keys'].astype(str)]; y = t.y.to_numpy(); V = a['v'].astype(float); p = V[:, 15].argmax(1); ok = (p == y) & (y < 3); i = np.arange(len(y)); s = explain.shapley(V[i, :, p][:, :16]).argmax(1) == y; say('KnownAcc', 'E16', 'drawn cells: accuracy of the reader', 100 * (p == y).mean(), '{:.1f}'); say('KnownCells', 'E16', 'drawn cells: correct answers with one known place', int(ok.sum()), '{:,}'); say('KnownHit', 'E16', 'drawn cells: most important part is the known place, percent (chance 25)', 100 * s[ok].mean() if ok.any() else None, '{:.1f}')
    for q, w in enumerate(('Nucleus', 'Ring', 'Outer')): k = ok & (y == q); say('Known' + w, 'E16', f'drawn cells: the same when the sign is in the {w.lower()} part', 100 * s[k].mean() if k.any() else None, '{:.1f}')

def heat():
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams.update({'font.size': 8, 'pdf.fonttype': 42, 'font.family': 'sans-serif'})
    for n, A in SHOW.items():
        d = TYPES if n == 'sip' else D[n]; k = 8 if n == 'sip' else 10; A = A[:, :k]; w = ['nucleus', 'ring', 'outer\ncell', 'surround-\nings'] + ['nucleus', 'ring', 'outer\ncell', 'surround-\nings', 'menu', 'attention'][:k - 4]; fig, ax = plt.subplots(figsize=(7.16, .7 + .27 * len(A)), layout='constrained'); m = np.nanmax(np.abs(A)); ax.imshow(np.insert(A, 4, np.nan, 1), cmap='PuOr_r', vmin=-m, vmax=m, aspect='auto')
        for i in range(len(A)):
            for j in range(k):
                if np.isfinite(A[i, j]): ax.text(j + (j > 3), i, '0' if abs(A[i, j]) < .5 else f'{A[i, j]:+.0f}'.replace('-', '\N{MINUS SIGN}'), ha='center', va='center', fontsize=7.5, color='white' if abs(A[i, j]) > .62 * m else 'black')
        ax.set(yticks=range(len(A)), yticklabels=d.names, xticks=[j + (j > 3) for j in range(k)], xticklabels=w); ax.tick_params(length=0); [v.set_visible(False) for v in ax.spines.values()]; ax.xaxis.tick_top(); ax.text(1.5, len(A) - .1, 'Question 1: normal or abnormal?', ha='center', va='top', fontsize=8, weight='bold'); ax.text(4.5 + (k - 4) / 2, len(A) - .1, 'Question 2: which kind?', ha='center', va='top', fontsize=8, weight='bold'); fig.savefig(OUT / 'explain' / f'shares_{n}.png', dpi=300); fig.savefig(PAPER / f'fig_shares_{n}.pdf'); plt.close(fig)

def cards(n, d, e, P, nb, t, z):
    """Four cells per collection. The rule is fixed: the first cell of each kind in one random order. Nobody picks nice ones."""
    f = d.d / ('rgb.npy' if n == 'sip' else 'mixed_rgb.npy')
    if not f.exists(): return print('No pictures left for the cards of', TITLE[n])
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from textwrap import fill; plt.rcParams.update({'font.size': 8, 'pdf.fonttype': 42, 'font.family': 'sans-serif', 'axes.spines.top': False, 'axes.spines.right': False}); X = np.load(f, mmap_mode='r'); a, r, y = e['answer'], P.argmax(1), d.y[z]; o = np.random.default_rng(0).permutation(len(y)); sick = d.sick[z]
    kinds = [('Right', (a == y) & sick), ('Right', (a == y) & ~sick), ('Right', (a == y) & (y == 1)), ('Wrong', a != y)] if n == 'sip' else [('Corrected by the photo', (a == y) & (r != y)), ('Right, abnormal', (a == y) & (r == y) & sick), ('Right, normal', (a == y) & (r == y) & ~sick), ('Made wrong by the photo', (a != y) & (r == y))]; pick = []
    for w, m in kinds:
        c = [i for i in o if m[i] and i not in [q for _, q in pick]]
        if c: pick.append((w, c[0]))
    if not pick: return
    three = n != 'sip'; short = {'Superficial-Intermediate': 'Superf.-interm.'}; nm = [short.get(m, m) for m in d.names]; C = X.shape[1]; L = np.load(d.d / 'lab.npy', mmap_mode='r') if n == 'sip' and json.loads((d.d / 'visual_audit.json').read_text())['show_contours'] else None; sg0 = lambda v: '0' if abs(v) < .5 else f'{v:+.0f}'.replace('-', '\N{MINUS SIGN}')
    lim = max(.05, max(np.abs(np.r_[e['q1'][i], e['q2'][i], e['photo'][i]]).max() for _, i in pick)) * 1.5; HT = 5.75 if three else 4.55; fig = plt.figure(figsize=(7.16, HT)); y_ = lambda inch: 1 - inch / HT; x0, wd, step = .125, .195, .222      # sizes from the top in inches
    for c, (w, i) in enumerate(pick):
        X0 = x0 + c * step; x = fig.add_axes([X0, y_(1.62), wd * .78, 1.12 / HT]); x.imshow(X[z[i]]); x.set_axis_off(); x.set_anchor('W'); fig.text(X0, y_(.45), f'{w}\nLabel: {nm[y[i]]}\nAnswer: {nm[a[i]]}', fontsize=7.2, va='bottom', linespacing=1.15)
        if n == 'sip' and L is None: x.text(.5,.02,'Contours omitted',ha='center',va='bottom',transform=x.transAxes,fontsize=6,bbox=dict(facecolor='white',alpha=.8,edgecolor='none'))
        elif n == 'sip': x.contour(L[z[i]] > 0, [.5], colors='white', linewidths=.9); x.contour(L[z[i]] == 2, [.5], colors='#ffd23f', linewidths=.9)
        else: [x.add_patch(plt.Circle((C / 2 - .5, C / 2 - .5), q * C / 180, fill=False, ec='white', lw=.8, ls=(0, (3, 2)))) for q in (14, 28, 50)]
        for top, v, lab, col, ti in ((1.92, e['q1'][i], PARTS, ['#6b747c'] * 4, f"1. {'Normal' if e['own'][i] else 'Abnormal'}: {e['end1'][i]:.0%}"), (2.82, np.r_[e['q2'][i], e['photo'][i]][:6 if three else 4], explain.SOURCE[:6 if three else 4], ['#1b6ca8'] * 4 + ['#c4561d'] * 2, f'2. {nm[a[i]]}: {e["end2"][i]:.0%}')):
            h = .155 * len(v); x = fig.add_axes([X0, y_(top + h), wd, h / HT]); q = np.arange(len(v))[::-1]; x.barh(q, 100 * v, color=col[:len(v)], height=.68); x.axvline(0, color='#333', lw=.7); x.set(xlim=(-55 * lim, 100 * lim), ylim=(-.6, len(v) - .4), yticks=q if c == 0 else [], xticks=[]); c == 0 and x.set_yticklabels([s.replace(' around the nucleus', '') for s in lab], fontsize=7.2); [u.set_visible(False) for u in x.spines.values()]; x.tick_params(length=0); fig.text(X0, y_(top - .06), ti, fontsize=7.5, weight='bold')
            for u, s in zip(q, v): x.text(100 * s + (2 if s >= 0 else -2) * lim, u, sg0(100 * s), va='center', ha='left' if s >= 0 else 'right', fontsize=6.8)
        if three:
            for q, r_ in enumerate([r_ for r_ in nb[0][i] if r_ >= 0]): x = fig.add_axes([X0 + q * .066, y_(4.42), .06, .42 / HT]); x.imshow(X[r_]); x.set_axis_off(); fig.text(X0 + q * .066 + .03, y_(3.98), sg0(100 * nb[1][i, q]), fontsize=6.8, ha='center')
        s = t.sentence[i].split(' The other cell that helps')[0]; fig.text(X0, y_(4.55 if three else 3.62), fill(s, 29), va='top', fontsize=6.6, linespacing=1.2)
    if three: fig.text(.118, y_(4.24), 'helpful\ncells', fontsize=7.2, ha='right', va='center')
    fig.savefig(OUT / 'explain' / f'cards_{n}.png', dpi=250); fig.savefig(PAPER / f'fig_cards_{n}.pdf', dpi=250); plt.close(fig); pd.DataFrame([dict(kind=w, cell=t.cell[i], sentence=t.sentence[i]) for w, i in pick]).to_csv(OUT / 'explain' / f'cards_{n}.csv', index=False)
def figures(D):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'font.family': 'sans-serif', 'axes.linewidth': .7}); BL, GR, OR = '#1b6ca8', '#6b747c', '#c4561d'
    fig, ax = plt.subplots(figsize=(3.45, 1.95), layout='constrained'); v = [('Network', *FIG['net'], BL)] + [(f'Expert {i + 1}', a, b, OR) for i, (a, b) in enumerate(FIG['experts'])] if 'net' in FIG else []
    for i, (n, a, b, c) in enumerate(v[::-1]): ax.plot([b, a], [i, i], color='#cfd5da', lw=1.5, zorder=1); ax.plot(b, i, 'o', mfc='w', mec=GR, ms=5, zorder=2, clip_on=False); ax.plot(a, i, 'D' if 'Net' in n else 's', color=c, ms=5, zorder=3); ax.text(a + .015, i, f'{a:.2f}', va='center', fontsize=7.5)
    if v: ax.set(yticks=range(len(v)), yticklabels=[x[0] for x in v[::-1]], xlim=(-.02, .56), ylim=(-.6, len(v) - .4), xlabel='errors shared within a photograph (ICC)'); ax.text(.02, len(v) - 1.28, 'shuffled', fontsize=7, color=GR)
    fig.savefig(PAPER / 'fig_shared.pdf'); fig.savefig(PAPER / 'fig_shared.png', dpi=300); plt.close(fig)
    show = [n for n in (*MAIN, 'small') if n in FIG['rule']]; show = [n for n in show if n != 'small' or 'riva' not in FIG['rule']]; T = TITLE; fig, ax = plt.subplots(1, 2 * len(show), figsize=(7.16, 2.5), layout='constrained', sharey=True, squeeze=False)
    for i, n in enumerate(show):
        for j, (tt, a, b) in enumerate((('all cells', 0, 2), ('cells that differ', 1, 3))):
            x = ax[0][2 * i + j]; x.axvline(0, color='#333', lw=.8); K = list(FIG['rule'][n])[::-1]
            for q, k in enumerate(K):
                for u, c, o, m, f in ((a, GR, .16, 'o', 'w'), (b, BL, -.16, 'D', BL)): e = FIG['rule'][n][k][u]; x.plot(e[1:], [q + o] * 2, color=c, lw=1.6, solid_capstyle='butt'); x.plot(e[0], q + o, m, mfc=f, mec=c, ms=4.6, mew=1.1)
            x.set(yticks=range(len(K)), yticklabels=K, title=f'{T[n]}\n{tt}', xlabel='change (points)', ylim=(-.6, len(K) - .4)); x.title.set_fontsize(8); x.grid(axis='x', color='#e4e8ec', lw=.6); x.set_axisbelow(True)
    h = [plt.Line2D([], [], color=GR, marker='o', mfc='w', lw=1.6, ms=4.6, label='without the rule'), plt.Line2D([], [], color=BL, marker='D', lw=1.6, ms=4.6, label='with the two-question rule')]; fig.legend(handles=h, loc='outside lower center', ncols=2, frameon=False, fontsize=8); fig.savefig(PAPER / 'fig_rule.pdf'); fig.savefig(PAPER / 'fig_rule.png', dpi=300); plt.close(fig)

HOW = [  # how a kind of number is calculated. The first line that fits is used. Everything runs on the saved answers of this run
 ('95% interval|, 95%', 'the patients, filename groups are drawn again with replacement 5,000 times; the difference is computed each time; 2.5th and 97.5th percentile'),
 ('intraclass correlation|shared error|shared deviation|the same with cells shuffled|shuffling cells among', 'errors r = probability minus label, centered per class; mean product r_i x r_j over all pairs of cells of one photograph, summed over classes, divided by the mean of r x r'),
 ('independent cells that carry|design effect', 'sum over photographs of n / (1 + (n - 1) x shared error), n = cells of the photograph (Kish 1965)'),
 ('independent witnesses', '30 / (1 + 29 x shared error) (Kish 1965)'),
 ('name a class absent', 'wrong answers whose named class has no cell in that photograph / all wrong answers x 100'),
 ('told apart|class pairs|pairs among|same pairs', 'for two cells of classes A and B: is log p(A) - log p(B) larger for the cell labeled A? share of such pairs x 100, each photograph with equal weight'),
 ('macro-F1', 'per class 2 x correct / (named as the class + labeled as the class); mean over the classes x 100'),
 ('mean recall', 'per class correct / cells of the class; mean over the classes x 100'),
 ('calibration error', 'cells in ten groups by confidence; |mean confidence - accuracy| weighted by group size'), ('log loss', 'mean of -log(probability of the true class)'),
 ('area under the curve', 'probability that a random positive gets a higher score than a random negative'),
 ('abnormal cells called normal|missed abnormal|missed', 'count of cells with an abnormal label and a normal answer'), ('normal cells called abnormal', 'count of cells with a normal label and an abnormal answer'),
 ('mean share of|share of the other quarter', 'exact Shapley value: mean change of the probability when the part is added, over all orders of the parts; then the mean over cells'),
 ('smoothing', 'probability of the answer before minus after one part of the picture is smoothed; mean over cells'), ('removing the|random cells|helpful minus', 'probability of the kind with all cells minus after taking three other cells out; mean over cells'),
 ('difference of the two areas', 'the second area under the curve minus the first'),
 ('^(?!.*accuracy).*missing', 'every set of one or two other cells is taken out in turn and the complete second stage is computed again; proven limits of the menu: stability.py'),
 ('gain|minus|change for cells|effect of the rule', 'for every cell: 1 if the new answer is right, else 0, minus the same for the old answer; mean over the cells concerned x 100'),
 ('accuracy|recall|precision|percent|agreement|abnormal cells found', 'cells that fulfil the condition / cells concerned x 100'), ('', 'count or direct measurement')]
def how(what):
    import re
    return next(h for p, h in HOW if re.search(p, what))
def worked(D):
    """The numbers of the text, step by step, with the raw counts."""
    o = ['WORKED CALCULATIONS. Every value below was computed in this run from the saved answers of the networks.', '']; f = lambda x: f'{int(x):,}'
    for n in MAIN:
        d = D[n]
        if n not in ANSWERS: continue
        P, F = ANSWERS[n]; p, q = P.argmax(1), F.argmax(1); a, b = int((p == d.y).sum()), int((q == d.y).sum()); N = len(d.y); r = P - np.eye(d.K)[d.y]; r = r - r.mean(0); m = np.bincount(d.photo); S = np.stack([np.bincount(d.photo, r[:, c]) for c in range(d.K)], 1); pair = (S ** 2).sum() - (r ** 2).sum(); np_ = (m * (m - 1)).sum(); own = (r ** 2).sum() / N; i = pair / np_ / own; k = d.boot((q == d.y) * 1. - (p == d.y)); fx, br = int(((q == d.y) & (p != d.y)).sum()), int(((q != d.y) & (p == d.y)).sum()); bad = p != d.y; ab = d.count[d.photo[bad], p[bad]] == 0; T = np.where(d.count[d.photo] > 0, P, 0) + 1e-12 * P; t = int((rule(d, P, T).argmax(1) == d.y).sum()); df = d.differ
        o += [f'===== {TITLE[n]}: {f(N)} cells in {f(len(m))} photographs', '1. Accuracy', f'   Reader alone: {f(a)} right of {f(N)} = {100 * a / N:.2f}%', f'   CytoMenu:     {f(b)} right of {f(N)} = {100 * b / N:.2f}%', f'   Gain: {f(fx)} errors corrected - {f(br)} right answers lost = {fx - br:+,} cells; {fx - br:+,} / {f(N)} = {100 * (fx - br) / N:+.2f} points; 95% interval {k[1]:+.2f} to {k[2]:+.2f} from {B:,} redraws of {f(d.unit.max() + 1)} ' + ('patients' if n == 'riva' else 'filename groups' if n == 'apc' else 'photographs'), f'   Cells that differ from their photograph: {f(df.sum())}. Reader right on {f(((p == d.y) & df).sum())}, CytoMenu on {f(((q == d.y) & df).sum())}: {100 * (((q == d.y) & df).sum() - ((p == d.y) & df).sum()) / df.sum():+.2f} points',
              f'   Abnormal cells called normal: reader {f((d.sick & np.isin(p, d.normal)).sum())}, CytoMenu {f((d.sick & np.isin(q, d.normal)).sum())} of {f(d.sick.sum())}', '2. How strongly are errors shared within a photograph?', f'   Error of a cell = its class probabilities minus its label, centered per class', f'   Pairs of cells in the same photograph: {f(np_)} (each pair counted in both orders)', f'   Mean product of the errors of such a pair: {pair:,.1f} / {f(np_)} = {pair / np_:.4f}', f'   Mean squared error of one cell: {(r ** 2).sum():,.1f} / {f(N)} = {own:.4f}', f'   Shared error = {pair / np_:.4f} / {own:.4f} = {i:.2f}', '3. What are the other cells worth? (design effect, Kish 1965: n / (1 + (n - 1) x shared error))', f'   30 neighbors: 30 / (1 + 29 x {i:.3f}) = 30 / {1 + 29 * i:.2f} = {30 / (1 + 29 * i):.1f} independent cells', f'   Whole collection: this formula for each of the {f(len(m))} photographs, summed = {f((m / (1 + (m - 1) * i)).sum())} independent cells',
              f'   Stricter: part of this comes only from the classes, because cells of one class make similar errors. After the mean error of each class is taken out: {MACRO[n.capitalize() + "IccClass"]}, so 30 neighbors are worth {MACRO[n.capitalize() + "ThirtyClass"]}', '4. Wrong answers that name an absent class', f'   {f(ab.sum())} of {f(bad.sum())} wrong answers = {100 * ab.mean():.1f}%', '5. If the classes of each photograph were known', f'   {f(t)} right of {f(N)} = {100 * t / N:.2f}%', '']
    if FIG.get('experts'): o += ['===== Experts on RIVA', '   The same formula. Error of an expert = the own label minus the mean label of the other experts on the same cell', *[f'   Expert {j + 1}: shared error {a:.2f}; after shuffling the cells among photographs {b:.2f}' for j, (a, b) in enumerate(FIG['experts'])], '']
    o += ['For every other number see results_ledger.csv: column how says the formula, column code the function, column input_files the data.']; (OUT / 'worked_calculations.txt').write_text('\n'.join(o)); print('\n'.join(o), flush=True)

FIG, ANSWERS, VERDICT = {}, {}, []; DATA = {n: Data(n) for n in (*MAIN, 'small')}; TYPES = Data('sip'); D = {n: d for n, d in DATA.items()}
for n, d in D.items(): print(n, 'cells', len(d.y) if d.t is not None else 0, 'complete runs', list(d.P), flush=True)
def checkpoint(label):
    print('Completed',label,'|',len(LEDGER),'ledger rows',flush=True)
    pd.DataFrame(LEDGER).to_csv(OUT/'ledger_in_progress.csv',index=False)
    for name,(P,F) in ANSWERS.items():
        d=D[name]
        np.savez_compressed(OUT/f'final_{name}.npz',y=d.y,photo=d.photo,unit=d.unit,fold=d.fold,reader=P,cytomenu=F)
e1_cohorts(D); e3_shared_errors(D); e4_experts(); e5_errors(D); e6_rule(D)
checkpoint('main models')
e7_controls(D); e8_cytoio(D); e9_types(TYPES); e10_random(); e12_trials(D); e13_published(D)
checkpoint('all comparisons')
e17_outside(D); e18_together(D); e19_position(D); e20_order(D); e25_second_majority(D); e26_coexistence(D); e3_class_mix(D)
checkpoint('transfer, combined reader and controls')
e27_missing(D); e21_experts(D); e22_reader(D); e23_trust(D)
checkpoint('stability and reader analysis')
figures(D); print('Rendering explanations',flush=True); e15_explanations(D); e16_known(); e0_leakage(D); worked(D)

n = next((n for n in MAIN if n in ANSWERS), None)
if n: d = D[n]; P, F = ANSWERS[n]; k = d.fold == 0; assert np.allclose(second(d, P, 0).predict(P[k], d.photo[k]), F[k], atol=1e-6); print('The CytoMenu class gives the same answers as the tables')
L = pd.DataFrame(LEDGER); L.insert(5, 'how', L.what.map(how)); X = pd.DataFrame([dict(experiment=k, question=q, data=a, split_and_runs=s, input_files=f) for k, (q, a, s, f) in EXPERIMENTS.items()]); L.merge(X, on='experiment', how='left').to_csv(OUT / 'results_ledger.csv', index=False); X.to_csv(OUT / 'experiments.csv', index=False)
(PAPER / 'numbers.tex').write_text('% Written by evidence.py. Every command is one row of results_ledger.csv. Do not edit by hand.\n' + '\n'.join(f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in sorted(MACRO.items())) + '\n')
for n, (P, F) in ANSWERS.items(): d = D[n]; np.savez_compressed(OUT / f'final_{n}.npz', y=d.y, photo=d.photo, unit=d.unit, fold=d.fold, reader=P, cytomenu=F)
(OUT / 'verdict.txt').write_text('Rule fixed before the run: the interval of the gain lies above 0 and cells that differ lose less than 2 points.\n' + '\n'.join(VERDICT)); print((OUT / 'verdict.txt').read_text()); print(L.origin.value_counts().to_string()); print(len(L), 'results in the ledger,', len(MACRO), 'numbers for the text,', sum(v == r'\pending' for v in MACRO.values()), 'still waiting for a run')
(OUT/'ledger_in_progress.csv').unlink(missing_ok=True)
