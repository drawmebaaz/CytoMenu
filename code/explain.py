"""Explains every answer and tests the explanations.
Question 1 (normal or abnormal): how much each part of the picture adds to the probability of the chosen side. The photograph adds nothing, by construction.
Question 2 (which kind): how much each part of the picture, the menu and the attention add to the probability of the answer among the kinds of that side.
All shares are exact Shapley values, so they add up to the model's own probability for every single cell."""
import sys as _s, faulthandler as _f
_f.enable()                                                  # a crash of a library is reported with the line where it happened
for _m in ('pyarrow', 'bottleneck', 'numexpr'):              # optional compiled helpers of pandas, which can crash Python if their versions do not fit. Nothing here needs them
    if _m not in _s.modules: _s.modules[_m] = None
import pandas as _p                                          # pandas looks for them only while it is loaded. After that they are visible again for other libraries
for _m in ('pyarrow', 'bottleneck', 'numexpr'):
    if _s.modules.get(_m, 0) is None: del _s.modules[_m]
import itertools, math
import numpy as np, pandas as pd
from cytomenu import CytoMenu, use_attention
PART = ['nucleus', 'ring around the nucleus', 'outer cell', 'surroundings']; SOURCE = PART + ['menu', 'attention']
ALL16 = np.array([[(c >> r) & 1 for r in range(4)] for c in range(16)], bool)

def shapley(v):
    """v: cells x 16, the value when only the parts in ALL16[c] are visible. Returns cells x 4. Exact, no sampling."""
    f = math.factorial; out = np.zeros((len(v), 4))
    for r in range(4):
        for c in range(16):
            if not ALL16[c, r]: s = int(ALL16[c].sum()); out[:, r] += f(s) * f(3 - s) / f(4) * (v[:, c | 1 << r] - v[:, c])
    return out
def sides(K, normal): N = np.zeros(K, bool); N[list(normal)] = True; return N
def kind(P, a, own, N):
    """Probability of answer a among the kinds of its side. P: ... x classes."""
    m = np.where(own[:, None], N, ~N); i = np.arange(len(a)); m = m[:, None] if P.ndim == 3 else m; s = (P * m).sum(-1); q = P[i, ..., a]; n = m.sum(-1); return np.where(s > 1e-9, q / np.maximum(s, 1e-9), 1 / n)

def shares(V, P, normal, menu=None, att=None, final=None):
    # menu, att, final: what the photograph says about all classes, before question 1 limits it to one side. final is their mean.
    """V: cells x 20 x classes. 16 pictures with some parts visible, then 4 pictures with one part smoothed. P: the reader's probabilities (all turns)."""
    K = P.shape[1]; N = sides(K, normal); i = np.arange(len(P)); own = N[P.argmax(1)]; F = P if final is None else final; a = np.where(np.where(own[:, None], N, ~N), F, -1).argmax(1); q1 = lambda Q: np.where(own[:, None] if Q.ndim == 3 else own, Q[..., N].sum(-1), Q[..., ~N].sum(-1)); q2 = lambda Q: kind(Q, a, own, N)
    A, B = q1(V), q2(V); e = dict(answer=a, own=own, q1=shapley(A[:, :16]), q2=shapley(B[:, :16]), start1=A[:, 0], start2=B[:, 0], turns1=q1(P) - A[:, 15], turns2=q2(P) - B[:, 15], end1=q1(P), end2=q2(F), smooth1=A[:, 16:], smooth2=B[:, 16:], up1=A[:, 15], up2=B[:, 15]); e['photo'] = np.zeros((len(P), 2))
    if final is not None: r, m, t, b = q2(P), q2(menu), q2(att), q2(F); e['photo'] = np.stack([(m - r + b - t) / 2, (t - r + b - m) / 2], 1)       # two players: menu and attention
    gap1 = e['start1'] + e['q1'].sum(1) + e['turns1'] - e['end1']; gap2 = e['start2'] + e['q2'].sum(1) + e['turns2'] + e['photo'].sum(1) - e['end2']; assert np.abs(gap1).max() < 1e-6 and np.abs(gap2).max() < 1e-6, 'shares do not add up'
    e['side_up'] = N[V[:, 15].argmax(1)]; e['side_smooth'] = N[V[:, 16:].argmax(2)]; m = np.where(own[:, None], N, ~N)[:, None]; e['kind_up'], e['kind_smooth'] = np.where(m, V[:, 15:16], -1).argmax(2)[:, 0], np.where(m, V[:, 16:], -1).argmax(2); return e

# ------------------------------------------------ which other cells mattered
def says(model, P, photo): return (model.menu.predict(P, photo, one_question=True) + use_attention(model.nets, P, photo)) / 2      # what the photograph says, as in CytoMenu.predict
def without(model, P, keep):
    """What one photograph says when only the cells in keep are present. keep: list of index arrays. Runs all of them together."""
    ids = np.concatenate([np.full(len(k), j) for j, k in enumerate(keep)]); return np.split(says(model, P[np.concatenate(keep)], ids), np.cumsum([len(k) for k in keep])[:-1])
def neighbors(models, P, F, photo, fold, normal, top=3, seed=0):
    """Influence of cell j on cell i: probability of the final kind with all cells minus without cell j. Then a separate test: remove the three most helpful cells together."""
    N = sides(P.shape[1], normal); own = N[P.argmax(1)]; mask = np.where(own[:, None], N, ~N); a = np.where(mask, F, -1).argmax(1); n = len(P); best = np.full((n, top), -1); gain = np.zeros((n, top)); test = np.full((n, 3), np.nan); flip = np.full((n, 3), np.nan); rg = np.random.default_rng(seed)
    for u in range(photo.max() + 1):
        g = np.flatnonzero(photo == u); m = len(g)
        if m < 2: continue
        M = models[fold[g[0]]]; base = kind(F[g], a[g], own[g], N); I = np.zeros((m, m)); full = np.arange(m)
        for j, Q in enumerate(without(M, P[g], [np.delete(full, j) for j in full])): k = np.delete(full, j); I[k, j] = base[k] - kind(Q, a[g][k], own[g][k], N)
        I[full, full] = -np.inf; o = np.argsort(-I, 1, kind='stable'); t = min(top, m - 1); best[g, :t] = g[o[:, :t]]; gain[g, :t] = np.take_along_axis(I, o, 1)[:, :t]
        if m - 1 < 2 * top + 2: continue
        sets = [o[:, :top], np.stack([rg.permutation(np.delete(full, i))[:top] for i in full]), o[:, m - 1 - top:m - 1]]; keep = [np.setdiff1d(full, S[i]) for S in sets for i in full]
        for j, Q in enumerate(without(M, P[g], keep)): s, i = divmod(j, m); r = Q[np.searchsorted(keep[j], i)]; test[g[i], s] = base[i] - kind(r[None], a[g][i:i + 1], own[g][i:i + 1], N)[0]; flip[g[i], s] = np.where(mask[g[i]], r, -1).argmax() != a[g][i]
    return best, gain, test, flip

def sentence(e, i, names, normal, P, on=None, best=None, gain=None, size=None, keys=None):
    """One plain sentence pair per cell. Every number in it is a number of the model."""
    a, b = e['answer'][i], P[i].argmax(); o = np.argsort(-e['q1'][i]); s = f"{'Normal' if e['own'][i] else 'Abnormal'} ({e['end1'][i]:.0%}), mostly because of the {PART[o[0]]}" + (f" and the {PART[o[1]]}" if e['q1'][i][o[1]] > .02 else '') + '.' if e['q1'][i][o[0]] > .02 else f"{'Normal' if e['own'][i] else 'Abnormal'} ({e['end1'][i]:.0%}). No single part of the picture stands out."
    s += f" Kind: {names[a]} ({e['end2'][i]:.0%})."; w = np.concatenate((e['q2'][i], e['photo'][i])); k = int(w.argmax())
    if w[k] > .02: s += f" The {SOURCE[k]} adds most ({100 * w[k]:+.0f} points)."
    if on is not None: s += f" {names[a]} is present on this photograph with {on[i, a]:.0%} probability." + (f" The cell alone looked like {names[b]}." if a != b else '')
    if best is not None and best[i, 0] >= 0 and gain[i, 0] > .005: s += f" The other cell that helps most is {best[i, 0] if keys is None else keys[best[i, 0]]}."
    if size is not None: s += f" The nucleus fills {size[i]:.0%} of the cell."
    return s

def table(e, d_names, y, keys, photo, P, normal, on=None, nb=None, size=None, rows=None):
    """keys: IDs of all cells of the collection. rows: which of them are explained here."""
    rows = np.arange(len(y)) if rows is None else rows; n = lambda x: np.array(d_names)[x]; t = pd.DataFrame(dict(cell=np.asarray(keys)[rows], photo=photo, label=n(y), answer=n(e['answer']), cell_alone=n(P.argmax(1)), side=np.where(e['own'], 'normal', 'abnormal'), side_probability=e['end1'], kind_probability=e['end2']))
    for q in ('1', '2'):
        t[f'q{q}_start'] = e['start' + q]
        for r, p in enumerate(PART): t[f'q{q}_{p.replace(" ", "_")}'] = e['q' + q][:, r]
        t[f'q{q}_other_turns'] = e['turns' + q]
    t['q2_menu'], t['q2_attention'] = e['photo'].T
    if nb is not None: best, gain = nb[:2]; k = np.append(np.asarray(keys, object), ''); [t.insert(len(t.columns), f'helper_{j + 1}', k[best[:, j]]) for j in range(best.shape[1])]; [t.insert(len(t.columns), f'helper_{j + 1}_adds', gain[:, j]) for j in range(best.shape[1])]
    if size is not None: t['nucleus_share_of_cell'] = size
    t['sentence'] = [sentence(e, i, d_names, normal, P, on, None if nb is None else nb[0], None if nb is None else nb[1], size, keys) for i in range(len(y))]; return t.round(4)

def tests(e, boot, seed=0):
    """Smooth one part of the picture until no detail is left. This is a different operation from the one that made the shares. If the shares are right, the most important part costs most."""
    n = len(e['answer']); i = np.arange(n); rnd = np.random.default_rng(seed).integers(0, 4, n); out = {}
    for q in ('1', '2'):
        o = e['q' + q]; pick = dict(top=o.argmax(1), random=rnd, least=o.argmin(1)); drop = {k: e['up' + q] - e['smooth' + q][i, v] for k, v in pick.items()}; new, old = (e['side_smooth'], e['side_up']) if q == '1' else (e['kind_smooth'], e['kind_up']); ch = {k: (new[i, v] != old) * 1. for k, v in pick.items()}
        out[q] = dict(drop={k: boot(v) for k, v in drop.items()}, change={k: boot(v) for k, v in ch.items()}, gap=boot(drop['top'] - drop['random']), cgap=boot(ch['top'] - ch['random']))
    return out
def stability(Vs, Ps, normal, final, seed=0):
    """Do independently trained readers point to the same part? Compared with cells paired at random."""
    T = []
    for V, P in zip(Vs, Ps): e = shares_fixed(V, final, normal); T.append((e[0].argmax(1), e[1].argmax(1)))
    rg = np.random.default_rng(seed); pairs = list(itertools.combinations(range(len(T)), 2)); return [(np.mean([T[a][q] == T[b][q] for a, b in pairs], 0) * 1., np.mean([T[a][q] == T[b][q][rg.permutation(len(final))] for a, b in pairs])) for q in (0, 1)] if pairs else None
def shares_fixed(V, a, normal): N = sides(V.shape[2], normal); own = N[a]; A = np.where(own[:, None], V[..., N].sum(-1), V[..., ~N].sum(-1)); return shapley(A[:, :16]), shapley(kind(V, a, own, N)[:, :16])
