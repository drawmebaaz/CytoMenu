"""The small, weak reader of RIVA (EfficientNet-Lite0) and two training ideas against shared errors.
photo: ordinary training.  share: errors that point the same way within a photograph cost extra.  A fold with two digits, such as 01, answers fold 1 without ever seeing fold 0.
twin: only differences between two cells of one photograph count extra."""
import sys as _s, faulthandler as _f
_f.enable()                                                  # a crash of a library is reported with the line where it happened
for _m in ('pyarrow', 'bottleneck', 'numexpr'):              # optional compiled helpers of pandas, which can crash Python if their versions do not fit. Nothing here needs them
    if _m not in _s.modules: _s.modules[_m] = None
import pandas as _p                                          # pandas looks for them only while it is loaded. After that they are visible again for other libraries
for _m in ('pyarrow', 'bottleneck', 'numexpr'):
    if _s.modules.get(_m, 0) is None: del _s.modules[_m]
import time, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
def run(folder, arm, fold, seed, smoke, epochs=4, S=112, LAM=2.):
    file = folder / f'small_{arm}_{fold}.npz'
    if file.exists(): return
    dev = torch.device('cuda:0' if torch.cuda.is_available() and not smoke else 'cpu'); amp = dev.type == 'cuda'; X = torch.from_numpy(np.load(folder / 'small_rgb.npy')).to(dev).permute(0, 3, 1, 2); a = pd.read_csv(folder / 'mixed_cohort.csv'); Y = a.y.to_numpy(); G = pd.factorize(a.group)[0]; K = Y.max() + 1; f, g_ = (int(fold), None) if len(str(fold)) == 1 else (int(str(fold)[1]), int(str(fold)[0])); tr, te = np.flatnonzero(a.fold != f if g_ is None else (a.fold != f) & (a.fold != g_)), np.flatnonzero(a.fold == f); fold = f + 10 * ((g_ or 0) + (g_ is not None)); assert not set(a.patient[tr]) & set(a.patient[te]); torch.manual_seed(seed * 100 + fold); rng = np.random.default_rng(seed * 100 + fold)
    import timm; body = timm.create_model('resnet10t' if smoke else 'tf_efficientnet_lite0.in1k', pretrained=not smoke, num_classes=0).to(dev); dim = body.num_features; head = nn.Linear(dim, K).to(dev); nn.init.zeros_(head.weight); nn.init.zeros_(head.bias); MU = SD = torch.full((1, 3, 1, 1), .5, device=dev); epochs = 1 if smoke else epochs
    order = np.argsort(G, kind='stable'); MEM = {G[i[0]]: i for i in np.split(order, np.flatnonzero(np.diff(G[order])) + 1)}; tg = np.unique(G[tr])
    def view(i, train):
        x = X[torch.from_numpy(i).to(dev)].float() / 255; B = len(i)
        if not train: d = (128 - S) // 2; return (x[..., d:d + S, d:d + S] - MU) / SD
        r, c = rng.integers(0, 128 - S + 1, 2); x = x[..., r:r + S, c:c + S]; x = x.flip(-1) if rng.random() < .5 else x; x = torch.rot90(x, int(rng.integers(4)), (-2, -1)); x = x * (1 + .1 * (2 * torch.rand(B, 3, 1, 1, device=dev) - 1)) * (1 + .15 * (2 * torch.rand(B, 1, 1, 1, device=dev) - 1)); return (x.clamp(0, 1) - MU) / SD
    def batches():                                        # whole photographs; long ones are cut into random pieces of about 16 cells
        pieces = []
        for g in tg: p = rng.permutation(MEM[g]); pieces += np.array_split(p, max(1, round(len(p) / 16)))
        out, cur = [], []
        for k in rng.permutation(len(pieces)):
            cur.append(pieces[k])
            if sum(map(len, cur)) >= 56: out.append(np.concatenate(cur)); cur = []
        return out or [np.concatenate(cur)]
    n = np.bincount(Y[tr], minlength=K).astype(float).clip(1); cw = n ** -.5; cw = torch.tensor(cw / (cw * n).sum() * n.sum(), dtype=torch.float32, device=dev); par = [*body.parameters(), *head.parameters()]; opt = torch.optim.AdamW([dict(params=body.parameters(), lr=4e-4), dict(params=head.parameters(), lr=3e-3)], weight_decay=.01); per = len(batches()); steps = max(30, epochs * (per + 6)); sch = torch.optim.lr_scheduler.OneCycleLR(opt, [4e-4, 3e-3], total_steps=steps, pct_start=.15); k = 0; t0 = time.time(); sc = torch.amp.GradScaler(enabled=amp)
    for ep in range(epochs):
        body.train(); [m.eval() for m in body.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
        for i in batches():
            if k >= steps - 1: break
            y, g = torch.from_numpy(Y[i]).to(dev), torch.from_numpy(G[i]).to(dev)
            with torch.autocast(dev.type, enabled=amp): f = body(view(i, True))
            z = head(F.dropout(f.float(), .2, True)); loss = F.cross_entropy(z, y, weight=cw); u, inv = g.unique(return_inverse=True); add = lambda t, *s: torch.zeros(len(u), *s, device=dev).index_add_(0, inv, t); m = add(torch.ones(len(i), device=dev))
            if arm == 'share': r = z.softmax(1) - F.one_hot(y, K); pair = ((add(r, K) ** 2).sum(1) - add((r ** 2).sum(1))) / (m * (m - 1)).clamp_min(1); loss = loss + LAM * (pair.clamp_min(0) * m).sum() / m.sum()
            if arm == 'twin':
                ii, jj = torch.triu((g[:, None] == g[None]) & (y[:, None] != y[None]), 1).nonzero(as_tuple=True)
                if len(ii): A, C = y[ii], y[jj]; e = F.softplus(-((z[ii, A] - z[ii, C]) - (z[jj, A] - z[jj, C]))); q = inv[ii]; c = torch.zeros(len(u), device=dev).index_add_(0, q, torch.ones(len(ii), device=dev)); v = torch.zeros(len(u), device=dev).index_add_(0, q, e) / c.clamp_min(1); loss = loss + (v * m).sum() / m.sum()
            opt.zero_grad(set_to_none=True); sc.scale(loss).backward(); sc.unscale_(opt); nn.utils.clip_grad_norm_(par, 1.); sc.step(opt); sc.update(); sch.step(); k += 1
    body.eval(); Z = []
    with torch.no_grad(), torch.autocast(dev.type, enabled=amp):
        for i in np.array_split(te, max(1, len(te) // 128)): x = view(i, False); Z.append(np.mean([head(body(v).float()).float().cpu().numpy() for v in (x, x.flip(-1), torch.rot90(x, 1, (-2, -1)), torch.rot90(x, 2, (-2, -1)))], 0))
    Z = np.concatenate(Z); assert np.isfinite(Z).all(); np.savez_compressed(file, keys=a.key.to_numpy()[te].astype(str), z=Z); print(f'Small reader, {arm}, fold {fold + 1}: accuracy {100 * (Z.argmax(1) == Y[te]).mean():.2f}, {(time.time() - t0) / 60:.1f} min', flush=True)
