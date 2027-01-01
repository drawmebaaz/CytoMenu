"""Swin transformer with Grad-CAM. Swin transformers explained with Grad-CAM are among the best published models on SIPaKMeD
(98.82%, Journal of Medical and Health Studies 2026). The training recipe is that of Ghosh et al., arXiv 2611.05145, 2026, who tested twelve networks on SIPaKMeD and another collection with photographs kept apart.
From Ghosh et al.: AdamW 1e-4, batch 64, 20 epochs, resized crops and flips, windows of 100 original pixels, last epoch. Our choice: the tiny version of the network."""
from published import *
NAME, KEY, WINDOW, SIDE, SIZE = 'Swin transformer + Grad-CAM', 'swin', 100, 180, 224
def recipe(w, tr, te, k, px, rng):
    net = network(w, 'swin_tiny_patch4_window7_224', w.NC); fit(w, net, tr, px, 'resized', torch.optim.AdamW(net.parameters(), 1e-4), 20, 64, rng); p = softmax(predict(w, net, te, px)); net.eval(); return p, p.argmax(1), explanation_test(w, te, px, net, lambda x: grad_cam(net, x))
