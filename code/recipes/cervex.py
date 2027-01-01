"""CERVEX. medRxiv 2026.09.03.26362210. Explainable by design: every class score is the mean of a map of evidence plus a constant.
From the paper: crop of 224 original pixels, ResNet-50 (ImageNet) with dilated last stages and a 28 x 28 grid, one 1 x 1 convolution without bias as readout,
first the readout alone, then the last two stages at a lower rate, rotations and flips, larger loss weights for rare classes, checkpoint with the lowest validation loss.
Our choice, because the paper gives no value: AdamW, rates 1e-3 (readout) and 1e-4 (stages), batch 32, 3 + 12 epochs, weights 1 / square root of the class frequency.
The paper joins ASC-H, HSIL and SCC in one class. Here all classes of each collection are kept."""
import copy
from published import *
NAME, KEY, WINDOW, SIDE, SIZE = 'CERVEX', 'cervex', 224, 224, 224
class Cervex(nn.Module):
    def __init__(s, w):
        super().__init__(); import timm
        s.body = timm.create_model('resnet10t', pretrained=False, num_classes=0) if w.SMOKE else timm.create_model('resnet50.tv_in1k', pretrained=True, num_classes=0, output_stride=8); s.map = nn.Conv2d(s.body.num_features, w.NC, 1, bias=False); s.bias = nn.Parameter(torch.zeros(w.NC)); nn.init.zeros_(s.map.weight)
    def maps(s, x): return s.map(s.body.forward_features(x))
    def forward(s, x): return s.maps(x).float().mean((2, 3)) + s.bias
    def train(s, on=True): super().train(on); [m.eval() for m in s.modules() if isinstance(m, nn.BatchNorm2d)]; return s
def recipe(w, tr, te, k, px, rng):
    a, b = inner(w, tr, k); net = Cervex(w).to(w.DEV); c = np.bincount(w.Y[a], minlength=w.NC).clip(1) ** -.5; cw = w.tensor(c / c.mean(), torch.float32); net.body.requires_grad_(False); best, keep, log = 1e9, None, []
    def check():
        nonlocal best, keep
        l = float(F.cross_entropy(torch.from_numpy(predict(w, net, b, px, 1)), torch.from_numpy(w.Y[b]), weight=cw.cpu())); log.append(l)
        if l < best: best, keep = l, copy.deepcopy(net.state_dict())
    head = [*net.map.parameters(), net.bias]; opt = torch.optim.AdamW(head, 1e-3)
    for _ in range(3 if not w.SMOKE else 1): fit(w, net, a, px, 'rotate', opt, 1, 32, rng, cw); check()
    late = [p for n, p in net.body.named_parameters() if 'layer3' in n or 'layer4' in n]; [p.requires_grad_(True) for p in late]; opt = torch.optim.AdamW([dict(params=head, lr=1e-3), dict(params=late, lr=1e-4)])
    for _ in range(12 if not w.SMOKE else 1): fit(w, net, a, px, 'rotate', opt, 1, 32, rng, cw); check()
    net.load_state_dict(keep); p = softmax(predict(w, net, te, px)); net.eval()
    def heat(x):                                             # its own evidence for the named class. Negative evidence speaks against it and is not counted as support
        with torch.no_grad(): m = net.maps(x).float(); z = m.mean((2, 3)) + net.bias; return z, F.relu(m[torch.arange(len(x)), z.argmax(1)])
    return p, p.argmax(1), dict(validation=log, **explanation_test(w, te, px, net, heat))
