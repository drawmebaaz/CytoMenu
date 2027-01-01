"""Multiscale evidential network. Singh et al., "Learning to Reason Like a Cytopathologist", arXiv 2610.29665, 2026.
Explainable by design: three views of the cell (nucleus, cell, neighborhood) each give evidence and doubt, and the evidence is joined.
From the paper: crops of 100, 200 and 400 original pixels, a frozen encoder, one small network per view, trained separately with AdamW 1e-3, weight decay 1e-4, cosine schedule, 20 epochs.
Different here: the paper predicts one number on a scale from benign to malignant. Our task needs the class, so each view gives evidence for every class, joined by the rule of Dempster and Shafer.
Our choice, because we could not find the values: the encoder (UniCAS, as in our reader), 256 hidden units, batch 128, class weights."""
from published import *
NAME, KEY, WINDOW, SIDE, SIZE = 'Multiscale evidential', 'evidential', 400, 400, 400
def recipe(w, tr, te, k, px, rng):
    K = w.NC; enc = w.encoder().to(w.DEV); scales = (1., .5, .25); d = enc.embed_dim if hasattr(enc, 'embed_dim') else enc.num_features; file = (w.OUT.parent / 'riva' if w.OUT.name == 'rivarandom' else w.OUT) / 'evidential_features.npy'
    ids = np.arange(len(w.dev))
    if not file.exists():                                    # the encoder is frozen and sees no label, so its features are computed once for all folds
        X = np.zeros((len(ids), 3, 4, d), np.float16)
        with torch.no_grad(), torch.autocast(w.DEV.type, enabled=w.AMP):
            for i in w.chunks(ids, w.STEP):
                raw = w.IMG[i]
                for s, f in enumerate(scales):
                    for v in range(4): X[i, s, v] = enc.forward_features(crop(w, i, px * f, turn=v, raw=raw))[:, 0].float().cpu().numpy()
        t = file.with_suffix(f'.part{k}.npy'); np.save(t, X); t.replace(file)
    X = np.load(file); mu, sd = X[tr].astype(np.float32).mean((0, 2)), X[tr].astype(np.float32).std((0, 2)) + 1e-4; T = lambda i, s: w.tensor((X[i, s].astype(np.float32) - mu[s]) / sd[s]); cw = balanced(w, tr); E, epochs = [], 2 if w.SMOKE else 20
    for s in range(3):                                       # one network per view
        net = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Dropout(.2), nn.Linear(256, K)).to(w.DEV); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs); A, y = T(tr, s), w.YT[tr]
        for ep in range(epochs):
            net.train()
            for q in torch.randperm(len(tr), device=w.DEV).split(128):
                e = F.softplus(net(A[q, torch.randint(4, (len(q),), device=w.DEV)])); a = e + 1; S = a.sum(1, keepdim=True); hot = F.one_hot(y[q], K).float(); fit_ = (hot * (torch.digamma(S) - torch.digamma(a))).sum(1); b = hot + (1 - hot) * a; Sb = b.sum(1, keepdim=True); kl = torch.lgamma(Sb)[:, 0] - math.lgamma(K) - torch.lgamma(b).sum(1) + ((b - 1) * (torch.digamma(b) - torch.digamma(Sb))).sum(1)
                loss = ((fit_ + min(1, ep / 10) * .1 * kl) * cw[y[q]]).mean(); opt.zero_grad(); loss.backward(); opt.step()      # evidential loss of Sensoy et al. 2018
            sch.step()
        net.eval()
        with torch.no_grad(): E.append(F.softplus(net(T(te, s))).mean(1).cpu().numpy())
    b, u = None, None; share = []
    for e in E:                                              # belief b and doubt u of each view, joined by the reduced rule of Dempster
        S = e.sum(1, keepdims=True) + K; bb, uu = e / S, K / S; share.append(1 - uu[:, 0])
        if b is None: b, u = bb, uu
        else: c = b.sum(1, keepdims=True) * bb.sum(1, keepdims=True) - (b * bb).sum(1, keepdims=True); b, u = (b * bb + b * uu + bb * u) / (1 - c), u * uu / (1 - c)
    p = b + u / K; p /= p.sum(1, keepdims=True); return p, p.argmax(1), dict(doubt=u[:, 0], views=np.stack(share, 1))
