"""Pyramid vision transformer with Grad-CAM. "Explainable artificial intelligence with pyramid vision transformer model for multi-class malignant cell classification on cytology slides",
Scientific Reports 2026, doi 10.1038/s41598-026-47157-7. The paper reports 98.16% on SIPaKMeD, with cells and not photographs divided at random.
From the paper: a pyramid vision transformer learns the features of the cell, Grad-CAM explains the answer.
Our choice, because we could not read all settings: PVTv2-B2 with ImageNet weights and its own linear classifier, AdamW 1e-4, cosine schedule, batch 32, 20 epochs, resized crops, turns and flips, window of 100 original pixels."""
from published import *
NAME, KEY, WINDOW, SIDE, SIZE = 'Pyramid transformer + Grad-CAM', 'pvt', 100, 180, 224
def recipe(w, tr, te, k, px, rng):
    net = network(w, 'pvt_v2_b2.in1k', w.NC); opt = torch.optim.AdamW(net.parameters(), 1e-4, weight_decay=.05); fit(w, net, tr, px, 'resized', opt, 20, 32, rng, sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt, 20)); p = softmax(predict(w, net, te, px)); net.eval(); return p, p.argmax(1), explanation_test(w, te, px, net, lambda x: grad_cam(net, x))
