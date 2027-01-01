"""Contextual stability: how many of the other cells would have to be missing before the kind of a cell changes?
R = the smallest number of removals that changes the answer. Question 1 (normal or abnormal) can never change: R is infinite by construction.
menu_bounds   lower and upper limit of R for the menu, for any number of classes, without trying all subsets.
exhaustive    exact answer for the complete model (menu and attention): tries every way to remove 1, 2, ... cells."""
import itertools
import numpy as np

def _lse(a, axis=-1): m = a.max(axis, keepdims=True); return (m + np.log(np.exp(a - m).sum(axis, keepdims=True))).squeeze(axis)

class MenuCell:
    """One cell and the others of its photograph. r: its evidence. E: log fit of every other cell to every menu (others x menus). kinds: classes on its locked side."""
    def __init__(s, r, E, prior, M, shared, kinds):
        s.lr, s.E, s.lp, s.M, s.g, s.kinds, s.n = np.log(r + 1e-300), E, np.log(prior) - np.log(M.sum(1)), M, shared, np.asarray(kinds), len(E)
        s.a = s.answer(np.ones(s.n, bool))
    def scores(s, keep):
        k = keep.sum(); u = s.lp + s.E[keep].sum(0) / (1 + k * s.g); return np.array([s.lr[c] + _lse(u[s.M[:, c]]) for c in s.kinds])
    def answer(s, keep): return s.kinds[s.scores(keep).argmax()]
    def split(s, b):
        """r_a*A - r_b*B written as positive part minus negative part, menu by menu."""
        a, M = s.a, s.M; d = np.exp(s.lr[a]) * M[:, a] - np.exp(s.lr[b]) * M[:, b]; p, q = d > 0, d < 0; return p, np.log(d[p]) + s.lp[p], q, np.log(-d[q]) + s.lp[q]
    def bound(s, b, rounds=3):
        """For every number k of kept cells: an upper limit of log(negative/positive) over all choices of k cells. Below zero = b cannot win.
        For any weights q over the positive menus, log sum exp(x) >= sum q*x + entropy(q). What remains is linear in the kept cells, so sorting finds its largest value."""
        p, cp, q, cq = s.split(b); n = s.n; k = np.arange(n + 1); w = 1 / (1 + k * s.g); best = np.full(n + 1, np.inf); tries = []
        if not q.any(): return np.full(n + 1, -np.inf), []
        Ep, Eq = s.E[:, p], s.E[:, q]; full = Ep.sum(0) * w[-1]; Q = [np.exp(cp + full - _lse(cp + full))]; Q.append(np.exp(cp - _lse(cp)))
        for t in range(rounds + 2):
            if t >= len(Q): break
            v = Q[t]; H = -(v * np.log(v + 1e-300)).sum(); D = Eq - (Ep @ v)[:, None]; o = np.argsort(-D, 0, kind='stable'); C = np.vstack([np.zeros(D.shape[1]), np.cumsum(np.take_along_axis(D, o, 0), 0)]) * w[:, None]
            L = cq - (cp @ v) - H + C; best = np.minimum(best, _lse(L, 1)); top = L.argmax(1)
            for m in np.unique(top): tries.append(o[:, m])
            if t < rounds:                                     # new weights: the positive menus as they look for the worst set found so far
                h = int(np.argmax(np.where(k < n, best, -np.inf))) if n else 0; T = o[:h, top[h]]; x = cp + Ep[T].sum(0) * w[h]; Q.append(np.exp(x - _lse(x)))
        return best, tries
    def limits(s):
        """(low, high): low <= R <= high. n + 1 means: no removal at all can change the answer."""
        n = s.n; low = n + 1; tries = []
        for b in s.kinds:
            if b == s.a: continue
            u, t = s.bound(b); tries += t; bad = np.flatnonzero(u[:n] >= -1e-9)          # k kept cells = n-k removed
            if len(bad): low = min(low, n - bad.max())
        if low == n + 1: return low, low
        high = n + 1; seen = set()
        for o in tries:                                          # the sets that the bound points to: do they really change the answer?
            for r in range(low, high):
                key = tuple(sorted(o[:n - r]))
                if key in seen: continue
                seen.add(key); keep = np.zeros(n, bool); keep[o[:n - r]] = True
                if s.answer(keep) != s.a: high = r; break
        return low, high
    def brute(s, most=None):
        for r in range(1, (s.n if most is None else min(most, s.n)) + 1):
            for D in itertools.combinations(range(s.n), r):
                keep = np.ones(s.n, bool); keep[list(D)] = False
                if s.answer(keep) != s.a: return r
        return s.n + 1 if most is None or most >= s.n else None

def menu_limits(M, P, photo):
    """M: a fitted Menu. For every cell the lower and upper limit of R for the menu alone, and the number of other cells."""
    K = P.shape[1]; N = np.isin(np.arange(K), M.normal); b = M.freq ** M.set['start']; R = P / (b / b.sum()); E = np.log(R @ (M.M / M.M.sum(1, keepdims=True)).T + 1e-12); L = np.zeros((len(P), 3), int)
    for p in np.unique(photo):
        I = np.flatnonzero(photo == p)
        for i in I: L[i] = *MenuCell(R[i], E[I[I != i]], M.prior, M.M, M.set['shared'], np.flatnonzero(N == N[P[i].argmax()])).limits(), len(I) - 1
    return L.T

def with_missing(model, P, keep):
    """The complete second stage (menu and attention, before the side is locked) for all cells of ONE photograph, under many sets of kept cells at once.
    keep: sets x cells, 1 = found. The answer of a cell that is itself missing has no meaning."""
    import torch
    M = model.menu; b = M.freq ** M.set['start']; R = P / (b / b.sum()); pi = M.M / M.M.sum(1, keepdims=True); E = np.log(R @ pi.T + 1e-12); w = 1 / (1 + (keep.sum(1) - 1) * M.set['shared'])
    u = np.log(M.prior) + w[:, None, None] * ((keep @ E)[:, None] - E[None]); u = np.exp(u - u.max(-1, keepdims=True)); g = (u @ pi) * R[None]; g /= g.sum(-1, keepdims=True); X = torch.tensor(np.log(P + 1e-6), dtype=torch.float32)[None].expand(len(keep), -1, -1); q = 0
    with torch.no_grad():
        for net in model.nets: q = q + net(X, torch.tensor(keep < .5)).softmax(-1).numpy().astype(float) / len(model.nets)
    return (g + q / q.sum(-1, keepdims=True)) / 2

def exhaustive(model, P, photo, block=512):
    """The complete model. Tries every way in which one or two other cells can be missing. Exact, no bound.
    kind:  1 or 2 = so many missing cells can change the kind; 3 = no two can.     side: the same for normal or abnormal if the first answer were NOT locked.
    found: the number of removals that changed the kind when cells were taken out in the order of their single effect (an upper limit of R); 0 = the kind never changed."""
    K = P.shape[1]; N = np.isin(np.arange(K), model.normal); own = N[P.argmax(1)]; kind, side, found = np.full(len(P), 3), np.full(len(P), 3), np.zeros(len(P), int)
    photos=np.unique(photo)
    for index,p in enumerate(photos):
        if index%75==0: print(f'  Testing removals in photo {index+1}/{len(photos)}',flush=True)
        I = np.flatnonzero(photo == p); n = len(I)
        if n == 1: continue
        Q, lock = P[I], (N[None] == own[I][:, None])[None]; two = lambda A: (np.where(lock, A, -1).argmax(-1), N[A.argmax(-1)])
        k0, s0 = (x[0] for x in two(with_missing(model, Q, np.ones((1, n))))); one = np.ones((n, n)) - np.eye(n); A = with_missing(model, Q, one)
        def mark(keep, A, r):
            k, s = two(A)
            for a, z in ((kind, (k != k0) & (keep > 0)), (side, (s != s0) & (keep > 0))): j = I[z.any(0)]; a[j] = np.minimum(a[j], r)
        mark(one, A, 1); pair = np.array(list(itertools.combinations(range(n), 2))) if n > 2 else np.zeros((0, 2), int)
        for t in range(0, len(pair), block): q = pair[t:t + block]; keep = np.ones((len(q), n)); keep[np.arange(len(q))[:, None], q] = 0; mark(keep, with_missing(model, Q, keep), 2)
        Z = np.where(lock, A, -1); top = Z[:, np.arange(n), k0].copy(); Z[:, np.arange(n), k0] = -1; lead = top - Z.max(-1); np.fill_diagonal(lead, np.inf); o = np.argsort(lead, 0, kind='stable')[:n - 1]      # o[:, i]: the others, most supportive first
        keep = np.ones((n, n - 1, n))
        for i in range(n):
            for r in range(n - 1): keep[i, r:, o[r, i]] = 0
        keep = keep.reshape(-1, n); k = np.concatenate([two(with_missing(model, Q, keep[t:t + block]))[0] for t in range(0, len(keep), block)]).reshape(n, n - 1, n)
        for i in range(n): c = np.flatnonzero(k[i, :, i] != k0[i]); found[I[i]] = c[0] + 1 if len(c) else 0
    return kind, side, found

def self_test(count=1500, seed=1):
    """Made-up photographs with two to six classes and one to nine other cells. All subsets are tried. Returns (tests, limits that were wrong, tests with equal limits)."""
    from cytomenu import menus
    g = np.random.default_rng(seed); wrong = equal = 0
    for _ in range(count):
        K, n = int(g.integers(2, 7)), int(g.integers(1, 10)); M = menus(K); R = g.dirichlet(np.full(K, g.choice([.2, .5, 1.])), n + 1) + 1e-9; E = np.log(R @ (M / M.sum(1, keepdims=True)).T + 1e-12)
        c = MenuCell(R[0], E[1:], g.dirichlet(np.full(len(M), .5)) + 1e-6, M, g.choice([0, .05, .1, .2, .4]), np.arange(K) if K == 2 else np.arange(1, K)); lo, hi = c.limits(); b = c.brute(); wrong += not lo <= b <= hi; equal += lo == hi
    return count, wrong, equal
