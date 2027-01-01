"""Parts that all notebooks of published models share: cutting the window, training, reading at four quarter turns, the test of the explanation, saving.
The recipe of the paper itself is in recipe.py. Folds, cells and labels are those of the CytoMenu notebook. Settings are chosen only inside the training photographs."""
import sys as _s, faulthandler as _f
_f.enable()                                                  # a crash of a library is reported with the line where it happened
for _m in ('pyarrow', 'bottleneck', 'numexpr'):              # optional compiled helpers of pandas, which can crash Python if their versions do not fit. Nothing here needs them
    if _m not in _s.modules: _s.modules[_m] = None
import pandas as _p                                          # pandas looks for them only while it is loaded. After that they are visible again for other libraries
for _m in ('pyarrow', 'bottleneck', 'numexpr'):
    if _s.modules.get(_m, 0) is None: del _s.modules[_m]
import math, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
OUTPUT = 224

class Pictures:
    """Reads the pictures of a batch from disk when they are needed."""
    def __init__(s, w): s.w = w
    def __getitem__(s, i): i = i.cpu().numpy() if torch.is_tensor(i) else np.asarray(i); o = np.argsort(i); q = np.empty_like(o); q[o] = np.arange(len(o)); return s.w.tensor(np.asarray(s.w.RGB[i[o]])[q]).permute(0, 3, 1, 2)
def side(w, px): return px / w.FULL                                          # share of the stored crop that the window covers
def crop(w, i, px, mode=None, turn=0, raw=None):
    """Cuts a window of px original pixels around the cell and resizes it to 224. mode: training variation."""
    x = (w.IMG[i] if raw is None else raw).float() / 255; B = len(x); s = side(w, px); d = w.DEV; r = lambda a, b, *n: a + (b - a) * torch.rand(B, *n, device=d); one = torch.ones(B, device=d); k = torch.full((B,), turn, device=d); f = one; sx = sy = one * s; tx = ty = 0 * one
    if mode: k = torch.randint(4, (B,), device=d); f = 1. - 2 * torch.randint(2, (B,), device=d)
    if mode == 'resized': a = r(.5, 1.).sqrt(); q = torch.exp(r(math.log(3 / 4), math.log(4 / 3)) / 2); sx, sy = s * (a * q).clamp(max=1), s * (a / q).clamp(max=1); tx, ty = (s - sx) * r(-1, 1), (s - sy) * r(-1, 1)
    c, n = torch.tensor([1., 0., -1., 0.], device=d)[k], torch.tensor([0., 1., 0., -1.], device=d)[k]; A = torch.stack([torch.stack([c * f * sx, -n * sy, tx], 1), torch.stack([n * f * sx, c * sy, ty], 1)], 1); z = w.CANVAS if w.SMOKE else OUTPUT
    if mode == 'rotate': t = r(-math.pi, math.pi); c, n = t.cos(), t.sin(); A = torch.stack([torch.stack([c * f * s, -n * s, 0 * t], 1), torch.stack([n * f * s, c * s, 0 * t], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(A, (B, 3, z, z), align_corners=False), mode='bilinear', padding_mode='reflection', align_corners=False)
    return (x.clamp(0, 1) - w.MU) / w.SD
def network(w, name, classes, **k):
    import timm
    if w.SMOKE: return timm.create_model('resnet10t', pretrained=False, num_classes=classes).to(w.DEV)
    return timm.create_model(name, pretrained=True, num_classes=classes, **k).to(w.DEV)
def softmax(z): z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)
def predict(w, net, ids, px, turns=4):
    net.eval(); out = []
    with torch.no_grad(), torch.autocast(w.DEV.type, enabled=w.AMP):
        for i in w.chunks(ids, w.STEP): q = w.IMG[i]; out.append(sum(net(crop(w, i, px, turn=v, raw=q)) for v in range(turns)).float().cpu().numpy() / turns)
    return np.concatenate(out)
def fit(w, net, tr, px, mode, opt, epochs, bs, rng, weights=None, sched=None, smooth=0.):
    """Trains with cross-entropy and keeps the last epoch."""
    sc = torch.amp.GradScaler(enabled=w.AMP); epochs = 1 if w.SMOKE else epochs
    for ep in range(epochs):
        net.train(); q = rng.permutation(tr)
        for a in range(0, len(q) - 1, bs):
            i = q[a:a + bs]
            if len(i) < 2: continue
            opt.zero_grad(set_to_none=True)
            with torch.autocast(w.DEV.type, enabled=w.AMP): z = net(crop(w, i, px, mode))
            loss = F.cross_entropy(z.float(), w.YT[i], weight=weights, label_smoothing=smooth)
            if not torch.isfinite(loss): raise FloatingPointError('loss')
            sc.scale(loss).backward(); sc.step(opt); sc.update()
        if sched: sched.step()
    return net
def inner(w, tr, seed):
    """One split inside the training folds that keeps photographs whole. For early stopping and settings."""
    if w.OUT.name=='apc':
        import apc_guard
        return apc_guard.inner(w,tr,seed)
    g = np.random.default_rng(seed).permutation(np.unique(w.G[tr])); v = np.isin(w.G[tr], g[:max(1, len(g) // 5)]); return tr[~v], tr[v]
def balanced(w, tr): c = np.bincount(w.Y[tr], minlength=w.NC).clip(1); return w.tensor(len(tr) / w.NC / c, torch.float32)

def parts_of(w, i, px):
    """The same four parts as in the CytoMenu notebook, seen through this window. 3 nucleus, 2 ring around it, 1 outer cell, 0 surroundings."""
    z = w.CANVAS if w.SMOKE else OUTPUT
    if w.DS == 'sip': m = np.stack([sum(c * v for c, v in zip((3, 2, 1), [q.astype(np.uint8) for q in w.compartments(np.asarray(w.LAB[j]))])) for j in i]); return F.interpolate(w.tensor(m)[:, None].float(), (z, z), mode='nearest')[:, 0].long()      # drawn outlines
    y, x = torch.meshgrid(*[torch.arange(z, device=w.DEV)] * 2, indexing='ij'); d = torch.hypot(y - z / 2 + .5, x - z / 2 + .5) * px / z; return (3 * (d <= 14) + 2 * ((d > 14) & (d <= 28)) + ((d > 28) & (d <= 50)))[None].expand(len(i), -1, -1).long()
def grad_cam(net, x, features=None, head=None):
    """Grad-CAM on the last feature map (Selvaraju et al. 2017). Returns class scores and one heat map per cell, for the class that the model names."""
    features, head = features or net.forward_features, head or net.forward_head
    with torch.enable_grad(), torch.autocast(x.device.type, enabled=False):
        f = features(x.float()).float().detach().requires_grad_(True); z = head(f).float(); g, = torch.autograd.grad(z.gather(1, z.argmax(1, keepdim=True)).sum(), f)
    if f.shape[-1] == f.shape[1] or f.shape[1] < f.shape[-1]: f, g = f.permute(0, 3, 1, 2), g.permute(0, 3, 1, 2)      # some networks keep the channels last
    return z.detach(), F.relu((g.mean((2, 3), keepdim=True) * f).sum(1)).detach()
def explanation_test(w, ids, px, score, heat):
    """Which part does the model's own explanation name, and does smoothing this part really cost most? Same parts and same smoothing as for our reader."""
    H, L = [], []; q = OUTPUT // 4 | 1 if not w.SMOKE else w.CANVAS // 4 | 1; flat = lambda x: F.avg_pool2d(F.pad(x, [q // 2] * 4, mode='reflect'), q, 1)
    for i in w.chunks(ids, w.STEP):
        x = crop(w, i, px); m = parts_of(w, i, px); z, h = heat(x); h = F.interpolate(h[:, None].float(), x.shape[-2:], mode='bilinear', align_corners=False)[:, 0]; a = z.argmax(1); u = flat(flat(x)); H.append(torch.stack([torch.stack(((h * (m == 3 - r)).sum((1, 2)), (h * (m == 3 - r)).sum((1, 2)) / (m == 3 - r).sum((1, 2)).clamp_min(1)), 1) for r in range(4)], 1).cpu().numpy())
        with torch.no_grad(), torch.autocast(w.DEV.type, enabled=w.AMP): p = [score(x).float().softmax(1).gather(1, a[:, None])[:, 0]] + [score(torch.where((m == 3 - r)[:, None], u, x)).float().softmax(1).gather(1, a[:, None])[:, 0] for r in range(4)]
        L.append(torch.stack([p[0] - v for v in p[1:]], 1).cpu().numpy())
    return dict(heat=np.concatenate(H), loss=np.concatenate(L))      # heat: cells x parts x (sum, mean per pixel); loss: cells x parts

def run(w, data, k, file):
    """Trains on two folds, answers the third, writes class probabilities, labels and the test of the explanation."""
    import recipe
    if file.exists(): return
    w.use('sip' if data == 'sip' else 'mixed'); tr, te = w.split(k); w.groupsafe(tr, te); w.IMG = Pictures(w); w.FULL = 180 if data == 'sip' else recipe.SIDE; w.seed_all(700 + k); rng = np.random.default_rng(700 + k); px = 180 if data == 'sip' else recipe.WINDOW; t0 = time.time()      # SIPaKMeD pictures already show one cell, so they are used whole
    p, lab, extra = recipe.recipe(w, tr, te, k, px, rng); assert np.isfinite(p).all() and np.allclose(p.sum(1), 1, atol=1e-3) and len(lab) == len(te); w.save(file, keys=w.KEY[te], prob=p, label=lab, trained_on=np.array(__import__('hashlib').sha256('|'.join(w.KEY[tr]).encode()).hexdigest()), **{q: np.array(v) for q, v in extra.items()}); print(f'{recipe.NAME}, {data}, fold {k + 1}: accuracy {100 * (lab == w.Y[te]).mean():.2f}, {(time.time() - t0) / 60:.1f} min', flush=True)
