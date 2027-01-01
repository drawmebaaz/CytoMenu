"""CytoMenu. Two questions for every cell, answered in order.
1. Normal or abnormal?  The cell's own picture decides alone. No other cell can change this answer.
2. Which kind?          The photo helps, in two ways that are averaged with equal weight:
                        the menu (which kinds does this photo hold?) and learned attention (which other cells matter for this one?).
The model adapts to a new data set by itself. From the training photos it learns how common the classes are, how much
to correct for this, how much the cells of one photo can be trusted together, and which cells matter for which.
Nothing is ever chosen on the photos under test. To use it on other data, give it the class names and which of them are normal."""
import itertools
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from scipy.special import logsumexp
GRID = [(a, b) for a in (0., .25, .5) for b in (0., .05, .1, .2, .4)]      # start: how strongly the frequency of a class is taken out of the answers; shared: part of the error that cells of one photo have in common

def menus(K): return np.array(list(itertools.product((0, 1), repeat=K))[1:], bool)

class Menu:
    def __init__(self, normal, K, **k): self.normal = np.asarray(normal); self.K = K; self.set = {'start': 0., 'shared': 0., **k}; self.M = menus(K)
    def fit(self, y, photo):
        """Learns only two things, from the labels of the training photos: how common each class is, and how common each menu is."""
        u, g = np.unique(photo, return_inverse=True); n = np.zeros((len(u), self.K)); np.add.at(n, (g, y), 1); has = n > 0; self.freq = np.maximum(n.sum(0), 1) / n.sum()
        p = (has.sum(0) + 1) / (len(u) + 2); ind = np.prod(np.where(self.M, p, 1 - p), 1); ind /= ind.sum(); code = {tuple(m): i for i, m in enumerate(self.M)}; c = np.bincount([code[tuple(h)] for h in has], minlength=len(self.M))
        self.prior = (c + 5 * ind) / (c.sum() + 5); return self
    def menu(self, P, photo):
        """P: the reader's class probabilities. Returns, for each cell, menu probabilities from the OTHER cells, the menu of the whole photo, and the cell's evidence."""
        u, g = np.unique(photo, return_inverse=True); b = self.freq ** self.set['start']; R = P / (b / b.sum()); pi = self.M / self.M.sum(1, keepdims=True)
        E = np.log(R @ pi.T + 1e-12); S = np.zeros((len(u), len(self.M))); np.add.at(S, g, E); n = np.bincount(g)[:, None]; w = 1 / (1 + (n - 1) * self.set['shared'])      # n cells count as n/(1+(n-1)*shared) independent ones
        cell = np.log(self.prior) + w[g] * (S[g] - E); whole = np.log(self.prior) + w * S; f = lambda a: np.exp(a - logsumexp(a, 1, keepdims=True)); return f(cell), f(whole), R, pi, u, g
    def predict(self, P, photo, full=False, one_question=False, donor=None):
        cell, whole, R, pi, u, g = self.menu(P, photo)
        if donor is not None: cell = whole[np.random.default_rng(donor).permutation(len(u))][g]      # control: the menu of another photo
        Q = (cell @ pi) * R; Q /= Q.sum(1, keepdims=True)
        if not one_question: Q = self.split(P, Q)
        return (Q, whole @ self.M, u) if full else Q
    def split(self, P, Q):
        """Keeps the cell's own answer to question 1 and its probability; the menu only shares it out among the kinds of the same side."""
        N = np.zeros(self.K, bool); N[self.normal] = True; own = N[P.argmax(1)]; out = np.zeros_like(P)
        for side, m in ((True, N), (False, ~N)): out[:, m] = Q[:, m] / (Q[:, m].sum(1, keepdims=True) + 1e-300) * P[:, m].sum(1, keepdims=True)
        a = out.argmax(1); bad = N[a] != own                                    # numbers may tie across sides: the own answer always wins
        if bad.any(): k = np.where(own[bad][:, None], N, ~N); out[bad] = np.where(k, out[bad] + 1, out[bad]); out[bad] /= out[bad].sum(1, keepdims=True)
        return out
    def explain(self, P, photo, i, names, final=None):
        Q, on, u = self.predict(P, photo, True); Q = Q if final is None else final; a, b = P[i].argmax(), Q[i].argmax(); p = np.flatnonzero(u == photo[i])[0]
        return f"Own picture: {'normal' if a in self.normal else 'abnormal'}, most like {names[a]} ({P[i, a]:.0%}). On this photo: " + ', '.join(f'{names[c]} {on[p, c]:.0%}' for c in np.argsort(-on[p])[:3]) + f". Final answer: {names[b]}{'' if a == b else ' (changed by the photo)'}."

class Attention(nn.Module):
    def __init__(s, K, h=32): super().__init__(); s.i = nn.Linear(K, h); s.a = nn.MultiheadAttention(h, 4, dropout=.1, batch_first=True); s.o = nn.Sequential(nn.LayerNorm(2 * h), nn.Linear(2 * h, h), nn.GELU(), nn.Dropout(.2), nn.Linear(h, K)); nn.init.zeros_(s.o[-1].weight); nn.init.zeros_(s.o[-1].bias)
    def forward(s, L, pad):
        t = s.i(L); n = L.shape[1]; m = torch.eye(n, dtype=torch.bool); m = m[None] | pad[:, None]; none = m.all(-1); m = m & ~none[..., None]; c, _ = s.a(t, t, t, attn_mask=m.repeat_interleave(4, 0), need_weights=False); return L + s.o(torch.cat((t, c * (~none)[..., None]), -1))

def fit_attention(P, y, photo, epochs=40, nets=3):
    """Learns, on the training photos, which other cells of a photo matter for a cell. Input: the reader's answers only."""
    X, Y = torch.tensor(np.log(P + 1e-6), dtype=torch.float32), torch.tensor(y); A = pack(photo); out = []
    for s in range(nets):
        torch.manual_seed(s); net = Attention(P.shape[1]); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=.05); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        for _ in range(epochs):
            net.train()
            for b in torch.randperm(len(A)).split(32): I = A[b]; I = I[:, :int((I >= 0).sum(1).max())]; pad = I < 0; z = net(X[I.clamp_min(0)], pad); loss = F.cross_entropy(z[~pad], Y[I[~pad]]); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
            sch.step()
        out.append(net.eval())
    return out
def pack(photo):
    u = [np.flatnonzero(photo == p) for p in np.unique(photo)]; I = np.full((len(u), max(map(len, u))), -1)
    for a, b in enumerate(u): I[a, :len(b)] = b
    return torch.tensor(I)
@torch.no_grad()
def use_attention(nets, P, photo):
    X = torch.tensor(np.log(P + 1e-6), dtype=torch.float32); T = pack(photo); pad = T < 0; q = np.zeros_like(P, dtype=float)
    for net in nets: q[T[~pad].numpy()] += net(X[T.clamp_min(0)], pad)[~pad].softmax(-1).numpy() / len(nets)
    return q / q.sum(1, keepdims=True)

def choose(P, y, photo, normal, K, groups=3):
    """Chooses the two settings of the menu on the training photos. The photos are divided into three groups; each group is answered with a menu learned from the two others."""
    u, c = np.unique(photo, return_inverse=True); g = (np.random.default_rng(0).permutation(len(u)) % groups)[c]; s = np.zeros(len(GRID))
    for j, (a, b) in enumerate(GRID):
        for q in range(groups):
            tr, te = g != q, g == q
            if tr.any() and te.any(): Q = Menu(normal, K, start=a, shared=b).fit(y[tr], photo[tr]).predict(P[te], photo[te]); s[j] += (Q.argmax(1) == y[te]).sum()
    return dict(zip(('start', 'shared'), GRID[int(s.argmax())]))

class CytoMenu:
    """The complete model behind the reader. P: the reader's class probabilities, one row per cell. photo: the photo of each cell."""
    def __init__(self, normal, K, epochs=40, nets=3): self.normal, self.K, self.e, self.n = normal, K, epochs, nets
    def fit(self, P, y, photo): self.menu = Menu(self.normal, self.K, **choose(P, y, photo, self.normal, self.K)).fit(y, photo); self.nets = fit_attention(P, y, photo, self.e, self.n); return self
    def predict(self, P, photo): return self.menu.split(P, (self.menu.predict(P, photo, one_question=True) + use_attention(self.nets, P, photo)) / 2)
