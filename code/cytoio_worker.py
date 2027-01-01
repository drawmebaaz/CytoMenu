import sys as _s, faulthandler as _f
_f.enable()                                                  # a crash of a library is reported with the line where it happened
for _m in ('pyarrow', 'bottleneck', 'numexpr'):              # optional compiled helpers of pandas, which can crash Python if their versions do not fit. Nothing here needs them
    if _m not in _s.modules: _s.modules[_m] = None
import pandas as _p                                          # pandas looks for them only while it is loaded. After that they are visible again for other libraries
for _m in ('pyarrow', 'bottleneck', 'numexpr'):
    if _s.modules.get(_m, 0) is None: del _s.modules[_m]
import os,sys,math,time,hashlib,json,base64,functools,copy,gc,itertools,traceback
from pathlib import Path
import cv2,numpy as np,pandas as pd,torch,torch.nn as nn,torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import confusion_matrix,f1_score,matthews_corrcoef
from scipy.special import softmax
cv2.setNumThreads(0)
torch.set_num_threads(int(os.getenv('CP_THREADS','2')))
cfg=json.loads(Path(sys.argv[1]).read_text())
ROOT=OUT=Path(cfg['out'])
SMOKE=cfg['mode']=='smoke'
AMP=torch.cuda.is_available() and not SMOKE
DEV=torch.device('cuda:0' if AMP else 'cpu')
SEEDS=[42,137,2026]
MAIN=['plain','parts','inside']            # inside = CytoParts with more practice on the cell alone
ABL=['label','match','noS']
NETS=cfg['baselines']                      # ordinary networks for comparison
SIP_CLASSES=['Dyskeratotic','Koilocytotic','Metaplastic','Parabasal','Superficial-Intermediate']
CLASSES=SIP_CLASSES;NC=5;DS='sip'
CANVAS,PATCH=(64 if SMOKE else 224),16
BS=8 if SMOKE else 16
EPOCHS={'sip':1 if SMOKE else 8,'mixed':1 if SMOKE else 4}
STEP=cfg['batch']
REG=['N','P','C','S']
RHO,MIN_COVER=1.,.2
ALL16=np.array([[(c>>r)&1 for r in range(4)] for c in range(16)],bool)
SLOT=torch.tensor([3,2,1,0],device=DEV)
MU,SD=[torch.tensor(v,device=DEV)[None,:,None,None] for v in ([.485,.456,.406],[.229,.224,.225])]
def normalize(x):return (x.float()/255-MU)/SD
def tensor(x,dtype=None):return torch.as_tensor(np.ascontiguousarray(x),device=DEV,dtype=dtype)
def seed_all(s):
    torch.manual_seed(int(s));np.random.seed(int(s))
def chunks(a,n):
    for j in range(0,len(a),n):yield a[j:j+n]
def expired():return time.time()>=cfg['deadline']
def load(p):
    with np.load(p,allow_pickle=False) as a:return dict(a)
def save(p,**data):
    t=p.with_suffix('.part')
    with t.open('wb') as f:np.savez_compressed(f,**data)
    t.replace(p)
def save_pt(p,data):
    t=p.with_suffix('.part');torch.save(data,t);t.replace(p)
def state(p):return torch.load(p,map_location='cpu',weights_only=True)
def digest(p,alg='sha256'):
    h=hashlib.new(alg)
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
@functools.lru_cache(None)
def weights():
    """The public UniCAS file. Two processes start at the same time, so one downloads and the other waits for it."""
    import urllib.request,fcntl
    expected='778e8da742d8b2775e70d934be9ac19536c6287d755ecdb429c097a78ee419e5'
    dst=Path(cfg['tmp'])/'UniCAS.pth'
    with (Path(cfg['tmp'])/'UniCAS.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)                      # released by itself when this process leaves or dies
        for p in ([Path(cfg['unicas'])] if cfg['unicas'] else [dst,*Path(cfg['input']).rglob('UniCAS.pth')]):
            if p.is_file() and digest(p)==expected:return p
        if cfg['unicas']:raise ValueError('Wrong UniCAS file or checksum')
        t=dst.with_suffix(f'.download{os.getpid()}');why=''
        for a in range(5):
            try:
                urllib.request.urlretrieve(cfg.get('unicas_url') or 'https://huggingface.co/jianght/UniCAS/resolve/main/UniCAS.pth',t)
                if digest(t)==expected:t.replace(dst);print('UniCAS downloaded and checked',flush=True);return dst
                why='the file has another checksum'
            except Exception as e:why=f'{type(e).__name__}: {e}'
            print(f'UniCAS download, try {a+1} of 5: {why}',flush=True);t.unlink(missing_ok=True);time.sleep(cfg.get('wait',20)*(a+1))
        raise RuntimeError('UniCAS could not be downloaded: '+why)
@functools.lru_cache(None)
def encoder():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        net=build_vit(tiny=SMOKE)
    if not SMOKE:
        sd=state(weights())
        net.load_state_dict({k.removeprefix('module.'):v for k,v in sd.get('state_dict',sd).items()},strict=True)
    return net.requires_grad_(False).eval()
def read_poly(files, shape):
    m = np.zeros(shape[:2], np.uint8)
    for f in str(files).split(";"):
        if not f or not os.path.exists(f): continue
        pts = []
        for line in open(f, errors="ignore"):
            q = line.replace(",", " ").split()
            if len(q) >= 2:
                try: pts.append([int(float(q[0])), int(float(q[1]))])
                except ValueError: pass
        if len(pts) >= 3: cv2.fillPoly(m, [np.int32(pts)], 1)
    return m
def synth_cell(c, rng, plant=True):
    """Synthetic cell with the class cue planted in ONE known place:
    0 nucleus texture | 1 bright perinuclear zone | 2 dense outer cytoplasm | 3 small | 4 large."""
    big = rng.uniform(95, 120) if c == 4 else rng.uniform(34, 44) if c == 3 else rng.uniform(55, 85)
    H = W = int(2 * big * 1.25); yy, xx = np.mgrid[:H, :W].astype(np.float32)
    cy, cx = H / 2 + rng.normal(0, 2), W / 2 + rng.normal(0, 2)
    ang = np.arctan2(yy - cy, xx - cx); k = rng.integers(2, 5); wob = 1 + rng.uniform(.03, .10) * np.cos(k * ang + rng.uniform(0, 6))
    r = np.hypot(yy - cy, xx - cx); cell = r < big * wob
    rn = big * rng.uniform(.22, .32); ny, nx = cy + rng.normal(0, big * .07), cx + rng.normal(0, big * .07)
    dn = np.hypot((yy - ny) * rng.uniform(.88, 1.12), xx - nx); nuc = dn < rn
    img = np.ones((H, W, 3), np.float32) * np.float32([.90, .90, .92])
    img[cell] = np.float32([.62, .70, .78]) + rng.normal(0, .04, 3).astype(np.float32)
    peri = cell & ~nuc & (dn < 2 * rn); outer = cell & ~nuc & ~peri
    img[nuc] = np.float32([.36, .30, .48]) + rng.normal(0, .03, 3).astype(np.float32)
    if plant and c == 0: img[nuc] += (.13 * np.sign(np.sin(xx * 6.3 / (rn * .55)) * np.sin(yy * 6.3 / (rn * .55))))[nuc][:, None]
    if plant and c == 1: img[peri] += .13
    if plant and c == 2: img[outer] -= .11
    img += cv2.GaussianBlur(rng.normal(0, .10, (H, W, 1)).astype(np.float32), (0, 0), 1.2)[..., None]
    img = np.clip(img * rng.uniform(.90, 1.08), 0, 1)
    lab = np.zeros((H, W), np.uint8); lab[cell] = 1; lab[nuc & cell] = 2
    return (img * 255).astype(np.uint8), lab
def compartments(lab):
    nuc = (lab == 2).astype(np.uint8); cell = lab > 0
    if nuc.sum() == 0: return nuc.astype(bool), np.zeros_like(cell), cell
    n, _, st, _ = cv2.connectedComponentsWithStats(nuc, connectivity=8)
    r = math.sqrt(st[1:, cv2.CC_STAT_AREA].max() / math.pi)
    d = cv2.distanceTransform(1 - nuc, cv2.DIST_L2, 5)
    peri = cell & (nuc == 0) & (d <= RHO * r)
    return nuc.astype(bool), peri, cell & (nuc == 0) & ~peri
class SegLite(nn.Module):
    def __init__(s, d, w=24):
        super().__init__(); cb = lambda i, o, st=1: nn.Sequential(nn.Conv2d(i, o, 3, st, 1, bias=False), nn.BatchNorm2d(o), nn.GELU())
        s.e1, s.e2, s.e3, s.e4 = cb(3, w), nn.Sequential(cb(w, 2 * w, 2), cb(2 * w, 2 * w)), nn.Sequential(cb(2 * w, 4 * w, 2), cb(4 * w, 4 * w)), nn.Sequential(cb(4 * w, 6 * w, 2), cb(6 * w, 6 * w))
        s.t = nn.Sequential(nn.Conv2d(d, 8 * w, 1), nn.BatchNorm2d(8 * w), nn.GELU())
        s.d4, s.d3, s.d2, s.d1 = cb(14 * w, 6 * w), cb(10 * w, 4 * w), cb(6 * w, 2 * w), cb(3 * w, w); s.o = nn.Conv2d(w, 3, 1)
    def forward(s, x, t):
        a = s.e1(x); b = s.e2(a); c = s.e3(b); d = s.e4(c); u = lambda q, r: F.interpolate(q, size=r.shape[-2:], mode="bilinear", align_corners=False)
        q = s.d4(torch.cat([u(s.t(t), d), d], 1)); q = s.d3(torch.cat([u(q, c), c], 1)); q = s.d2(torch.cat([u(q, b), b], 1)); return s.o(s.d1(torch.cat([u(q, a), a], 1)))
def clean(lab):
    cell = (lab > 0).astype(np.uint8); n, l, st, _ = cv2.connectedComponentsWithStats(cell, connectivity=8)
    if n > 1: cell = (l == 1 + st[1:, cv2.CC_STAT_AREA].argmax()).astype(np.uint8)
    cs, _ = cv2.findContours(cell, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); fill = np.zeros_like(cell); cv2.drawContours(fill, cs, -1, 1, -1)
    out = fill.copy(); nuc = ((lab == 2) & (fill > 0)).astype(np.uint8); n, l, st, _ = cv2.connectedComponentsWithStats(nuc, connectivity=8)
    if n > 1:
        big = st[1:, cv2.CC_STAT_AREA].max()
        for j in range(1, n):
            if st[j, cv2.CC_STAT_AREA] >= .15 * big: out[l == j] = 2
    return out
def to_inputs(img, lab):
    n, p, c = compartments(lab); m = np.zeros(lab.shape, np.uint8); m[c] = 1; m[p] = 2; m[n] = 3
    return cv2.resize(img, (CANVAS, CANVAS), interpolation=cv2.INTER_CUBIC if min(img.shape[:2]) < CANVAS else cv2.INTER_AREA), cv2.resize(m, (CANVAS, CANVAS), interpolation=cv2.INTER_NEAREST)
class LoRA(nn.Module):
    def __init__(s, base, r):
        super().__init__(); s.base = base
        s.A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features)); s.B = nn.Parameter(torch.zeros(base.out_features, r))
    def forward(s, x): return s.base(x) + (x @ s.A.T) @ s.B.T
def build_vit(tiny=False):
    import timm
    if tiny:
        return timm.models.VisionTransformer(img_size=CANVAS, patch_size=PATCH, embed_dim=32, depth=2, num_heads=2, num_classes=0)
    m = timm.models.VisionTransformer(patch_size=16, embed_dim=1024, depth=24, num_heads=16, init_values=1e-5, mlp_ratio=2.671875 * 2,
        mlp_layer=functools.partial(timm.layers.mlp.GluMlp, gate_last=False), act_layer=nn.SiLU, no_embed_class=False, img_size=224, num_classes=0, in_chans=3,weight_init="skip")
    return m
def _block(b, x, mask):
        a = b.attn; B, T, _ = x.shape; h = b.norm1(x)
        q, k, v = a.qkv(h).reshape(B, T, 3, a.num_heads, -1).permute(2, 0, 3, 1, 4).unbind(0); q, k = a.q_norm(q), a.k_norm(k)
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(B, T, -1)
        if hasattr(a, "norm"): h = a.norm(h)
        x = x + b.ls1(a.proj(h)); return x + b.ls2(b.mlp(b.norm2(x)))
def wmean(tok, w): return (tok * w[..., None]).sum(1) / w.sum(1, keepdim=True).clamp_min(1e-6)
class Probe(nn.Module):
    """Black-box comparator on one concatenated feature vector."""
    def __init__(s, d, hid=256, p=0.2): super().__init__(); s.net = nn.Sequential(nn.LayerNorm(d), nn.Dropout(p), nn.Linear(d, hid), nn.GELU(), nn.Dropout(p), nn.Linear(hid, NC))
    def forward(s, x): return s.net(x)
def shapley(V):
    """V: combinations x cells x classes. Returns {region: cells x classes} and the starting score. Exact, no sampling."""
    f = math.factorial; out = {}
    for r, k in enumerate(REG): out[k] = sum(f(int(ALL16[c].sum())) * f(3 - int(ALL16[c].sum())) / f(4) * (V[c | (1 << r)] - V[c]) for c in range(16) if not ALL16[c][r])
    return out, V[0]
def set_meta(t):
    global table,Y,YT,KEY,G,fold,dev,hist
    table=t.reset_index(drop=True)
    Y=table.y.to_numpy(int);YT=tensor(Y,torch.long)
    KEY=table.key.to_numpy().astype(str);G=table.group.to_numpy().astype(str)
    fold=table.fold.to_numpy(int);dev=np.where(fold>=0)[0];hist=np.where(fold<0)[0]
    assert len(set(KEY))==len(KEY) and table.groupby('group').fold.nunique().max()==1
    np.testing.assert_array_equal(dev,np.arange(len(dev)))
    if len(hist):groupsafe(dev,hist)
    for k in range(3):
        a,b=split(k);groupsafe(a,b);assert set(Y[a])==set(range(NC))
def use(ds):
    """Switch between SIPaKMeD (outlines, 5 classes) and photographs with several classes (rings around the nucleus point)."""
    global DS,RGB,LAB,CLASSES,NC
    DS=ds
    if ds=='sip':
        CLASSES=SIP_CLASSES;NC=5;set_meta(pd.read_csv(OUT/'cohort.csv'))
        RGB=np.load(OUT/'rgb.npy',mmap_mode='r');LAB=np.load(OUT/'lab.npy',mmap_mode='r')
    else:
        t=pd.read_csv(OUT/'mixed_cohort.csv');CLASSES=sorted(t.label.unique());NC=len(CLASSES);set_meta(t)
        RGB=np.load(OUT/'mixed_rgb.npy',mmap_mode='r');LAB=None
def rings():
    """These collections give one point per nucleus and no outline. Regions are rings in original pixels (crop side 180)."""
    yy,xx=np.mgrid[:CANVAS,:CANVAS];d=np.hypot(yy-CANVAS/2+.5,xx-CANVAS/2+.5)*180/CANVAS
    return np.select([d<=14,d<=28,d<=50],[3,2,1],0).astype(np.uint8)
def groupsafe(a,b):
    assert len(a) and len(b) and not np.intersect1d(G[a],G[b]).size
def split(k):
    if k==3:return dev,hist
    return dev[fold[dev]!=k],dev[fold[dev]==k]
def prepare():
    if SMOKE:
        t=pd.DataFrame([dict(key=f'{k}_{c}_{j}',group=f'p{k}_{c}_{j//3}',y=c,fold=k)
                        for k in [0,1,2,-1] for c in range(5) for j in range(12)])
    else:t=pd.read_csv(cfg['meta'])
    set_meta(t)
    if not SMOKE:
        assert (len(dev),len(hist),len(set(G[dev])),len(set(G[hist])))==(3652,372,869,97)
        found={}
        for root,dirs,files in os.walk(cfg['sip'] or cfg['input']):
            d=Path(root)
            if d.name.lower()!='cropped':continue
            cl=next((x for x in reversed(d.parts) if x in ['im_'+c for c in CLASSES]),None)
            if cl:
                for f in files:
                    if f.lower().endswith('.bmp'):found[cl+'/'+f]=d/f
        missing=set(KEY)-set(found)
        if missing:raise FileNotFoundError(f'Attach SIPaKMeD with BMP and DAT in CROPPED folders. Missing {len(missing)}, e.g. {sorted(missing)[:2]}')
    dims=[];ann=hashlib.sha256()
    shape=(len(Y),CANVAS,CANVAS)
    def buf(name,s):return np.lib.format.open_memmap(OUT/name,mode='w+',dtype=np.uint8,shape=s)
    rgb=buf('rgb.npy',shape+(3,));lab=buf('lab.npy',shape)
    for j,r in enumerate(t.itertuples()):
        if SMOKE:im,m=synth_cell(r.y,np.random.default_rng(j))
        else:
            p=found[r.key]
            if digest(p,'md5')!=r.image_md5:raise ValueError(r.key)
            im=cv2.cvtColor(cv2.imread(str(p)),cv2.COLOR_BGR2RGB)
            m=np.zeros(im.shape[:2],np.uint8)
            for code,tag in [(1,'cyt'),(2,'nuc')]:
                fs=sorted(p.parent.glob(p.stem+'*'+tag+'*.dat'))
                for f in fs:ann.update(f.read_bytes())
                mask=read_poly(';'.join(map(str,fs)),im.shape)
                if not mask.any():raise ValueError('Missing or empty outline '+r.key+' '+tag)
                m[mask>0]=code
        dims.append(im.shape[:2])
        rgb[j]=cv2.resize(im,(CANVAS,CANVAS),interpolation=cv2.INTER_CUBIC if min(im.shape[:2])<CANVAS else cv2.INTER_AREA)
        lab[j]=cv2.resize(m,(CANVAS,CANVAS),interpolation=cv2.INTER_NEAREST)
    rgb.flush();lab.flush()
    t['h'],t['w']=np.array(dims).T;t.to_csv(OUT/'cohort.csv',index=False)
    s=dict(annotation_sha=ann.hexdigest(),data_sha=digest(OUT/'rgb.npy'),labels_sha=digest(OUT/'lab.npy'),keys_sha=digest(OUT/'cohort.csv'))
    p=OUT/'data_identity.json'
    if p.exists() and json.loads(p.read_text())!=s:raise ValueError('Input mismatch on resume')
    p.write_text(json.dumps(s))
    print('Verified cohort',len(dev),len(hist),s)
    if not SMOKE:weights()
def plans(k):
    a,b=split(k);groupsafe(a,b)
    if k==3:
        yield 'all',a,b
        return
    inner=StratifiedGroupKFold(3,shuffle=True,random_state=913+k)
    for j,(i,h) in enumerate(inner.split(a,Y[a],G[a])):
        groupsafe(a[i],a[h]);groupsafe(a[i],b)
        yield f'{k}i{j}',a[i],a[h]
    yield f'{k}o',a,b
def convert(ids,pred):
    out=[]
    for j,p in zip(ids,pred):
        row=table.iloc[j]
        m=clean(cv2.resize(p,(int(row.w),int(row.h)),interpolation=cv2.INTER_NEAREST))
        n,r,c=compartments(m)
        out.append(cv2.resize((n*3+r*2+c).astype('uint8'),(CANVAS,CANVAS),interpolation=cv2.INTER_NEAREST))
    return np.stack(out)
@torch.no_grad()
def cache():
    v=encoder().to(DEV);h=CANVAS//PATCH
    t=np.lib.format.open_memmap(OUT/'tokens.npy',mode='w+',dtype=np.float16,shape=(len(Y),v.embed_dim,h,h))
    with torch.autocast(DEV.type,enabled=AMP):
        for i in chunks(np.arange(len(Y)),BS):
            a=v.forward_features(normalize(tensor(RGB[i]).permute(0,3,1,2)))[:,1:]
            t[i]=a.transpose(1,2).reshape(len(i),-1,h,h).half().cpu().numpy()
            assert np.isfinite(t[i]).all()
    t.flush()
def maskfit(tag,tr,te):
    f=OUT/f'mask_{tag}.npz'
    if f.exists():return
    seed_all(3101+int(hashlib.sha256(tag.encode()).hexdigest()[:6],16))
    T=np.load(OUT/'tokens.npy',mmap_mode='r')
    net=SegLite(T.shape[1],w=4 if SMOKE else 24).to(DEV)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=1e-4)
    epochs=1 if SMOKE else 15
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,.002,total_steps=max(10,epochs*math.ceil(len(tr)/BS)))
    sc=torch.amp.GradScaler(enabled=AMP)
    def get(i):return normalize(tensor(RGB[i]).permute(0,3,1,2)),tensor(T[i],torch.float32)
    for ep in range(epochs):
        for i in chunks(np.random.permutation(tr),BS):
            x,t=get(i);y=tensor(LAB[i],torch.long)
            flip,rot=np.random.randint(2),int(np.random.randint(4))
            x,t,y=[torch.rot90(z.flip(-1) if flip else z,rot,(-2,-1)) for z in (x,t,y)]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(DEV.type,enabled=AMP):z=net(x,t)
            z=z.float();prob=z.softmax(1);hot=F.one_hot(y,3).permute(0,3,1,2).float();axes=(0,2,3)
            loss=F.cross_entropy(z,y,weight=z.new_tensor([1.,1.,3.]))+(1-(2*(prob*hot).sum(axes)+1)/((prob+hot).sum(axes)+1))[1:].mean()
            if not torch.isfinite(loss):raise FloatingPointError('Decoder loss')
            sc.scale(loss).backward();sc.step(opt);sc.update();sch.step()
    net.eval();save_pt(f.with_suffix('.pt'),net.state_dict())
    with torch.no_grad():pred=np.concatenate([net(*get(i)).argmax(1).byte().cpu().numpy() for i in chunks(te,BS)])
    maps=convert(te,LAB[te] if SMOKE else pred)
    save(f,tr=tr,te=te,maps=maps,pred=pred,keys=KEY[te],training_keys=KEY[tr])
    print('Mask fit',tag,len(tr),len(te))
def maps_for(k):
    files=list(plans(k))
    if k==3:files+=[list(plans(j))[-1] for j in range(3)]
    m=np.zeros_like(LAB);counts=np.zeros(len(Y),int)
    for name,a,b in files:
        d=load(OUT/f'mask_{name}.npz')
        for key,expected in [('tr',a),('te',b),('keys',KEY[b]),('training_keys',KEY[a])]:
            np.testing.assert_array_equal(d[key],expected)
        m[b]=d['maps'];counts[b]+=1
    assert (counts[np.concatenate(split(k))]==1).all()
    return m
class PartsNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.vit=v=copy.deepcopy(encoder()).requires_grad_(False)
        self.start=len(v.blocks)-(1 if SMOKE else 12)
        for b in v.blocks[self.start:]:
            b.attn.qkv=LoRA(b.attn.qkv,4 if SMOKE else 16)
            b.attn.proj=LoRA(b.attn.proj,4 if SMOKE else 16)
        self.head=Probe(4*v.embed_dim,hid=32 if SMOKE else 256)
    def forward(self,x,m,vis=None):
        return self.finish(self.prefix(x,m,vis))
    def prefix(self,x,m,vis=None):
        v=self.vit;B=len(x)
        q=torch.ones_like(m,dtype=torch.bool) if vis is None else vis.gather(1,SLOT[m].flatten(1)).view_as(m)
        h=v.patch_embed(x*q[:,None])+v.pos_embed[:,1:]
        weights=F.avg_pool2d(torch.stack([q & (m==a) for a in [0,1,2,3]],1).float(),PATCH).flatten(2)
        mask=None
        if vis is not None:
            cov=weights.sum(1);keep=cov>=MIN_COVER;best=cov.amax(1,keepdim=True)
            keep=keep | ((~keep.any(1,keepdim=True)) & (cov==best) & (best>0))
            L=int(keep.sum(1).max())
            idx=keep.int().argsort(1,descending=True)[:,:L].sort(1).values
            valid=keep.gather(1,idx)
            weights=weights.gather(2,idx[:,None].expand(-1,4,-1))*valid[:,None]
            h=h.gather(1,idx[...,None].expand(-1,-1,h.shape[-1]))
            mask=F.pad(valid,(1,0),value=True)[:,None,None,:]
        h=v.norm_pre(torch.cat([(v.cls_token+v.pos_embed[:,:1]).expand(B,-1,-1),h],1))
        for b in v.blocks[:self.start]:h=_block(b,h,mask)
        return h,mask,weights
    def finish(self,payload):
        v=self.vit;h,mask,weights=payload
        for b in v.blocks[self.start:]:h=_block(b,h,mask)
        h=v.norm(h).float()
        s,c,p,n=weights.unbind(1)
        mean=lambda w:wmean(h[:,1:],w)
        return self.head(torch.cat((h[:,0],mean(s),mean(c+p),mean(n)),1)).float()
@torch.no_grad()
def unit_checks():
    seed_all(42)
    net=PartsNet().eval().to(DEV)
    x=normalize(tensor(np.array(RGB[:2])).permute(0,3,1,2))
    # Stripe masks ensure that every region occurs, including in the synthetic check.
    m=(torch.arange(CANVAS,device=DEV)//(CANVAS//4))[None,None,:].expand(2,CANVAS,CANVAS)
    vals=[]
    for j in range(16):
        vis=tensor(ALL16[j]).expand(len(x),-1)
        ok=vis.gather(1,SLOT[m].flatten(1)).view_as(m)
        z=net(x,m,vis)
        hidden=net(torch.where(ok[:,None],x,torch.randn_like(x)),m,vis)
        assert torch.allclose(z,hidden,atol=1e-4,rtol=1e-5)
        if j:assert (net(torch.where(ok[:,None],torch.randn_like(x),x),m,vis)-z).abs().max()>1e-6
        vals.append(z.cpu().numpy())
    assert np.allclose(vals[15],net(x,m).cpu().numpy(),atol=2e-3)
    phi,base=shapley(np.asarray(vals,dtype=float))
    assert np.allclose(base+sum(phi.values()),vals[15],atol=1e-10)
    print('Passed CLS, all 16 views, hidden pixels, positive control and Shapley checks.')
def view(i, v=None):
    """v=None: random training view. v=0..7: one of the eight exact flips and quarter turns. Image and region map move together."""
    i = torch.as_tensor(i, device=DEV); x, m, B = IMG[i].float() / 255, MAP[i].float()[:, None], len(i); r = lambda lo, hi, *s: lo + (hi - lo) * torch.rand(B, *s, device=DEV)
    k, f = (torch.randint(4, (B,), device=DEV), torch.randint(2, (B,), device=DEV)) if v is None else (torch.full((B,), v % 4, device=DEV), torch.full((B,), v // 4, device=DEV))
    c, s = torch.tensor([1., 0., -1., 0.], device=DEV)[k], torch.tensor([0., 1., 0., -1.], device=DEV)[k]; f = 1. - 2 * f; z = r(.9, 1.1) if v is None else torch.ones(B, device=DEV); t = r(-.08, .08, 2) if v is None else torch.zeros(B, 2, device=DEV)
    A = torch.stack([torch.stack([c * f * z, -s * z, t[:, 0]], 1), torch.stack([s * f * z, c * z, t[:, 1]], 1)], 1); g = F.affine_grid(A, x.shape, align_corners=False)
    x = F.grid_sample(x, g, mode="bilinear", padding_mode="reflection", align_corners=False); m = F.grid_sample(m, g, mode="nearest", padding_mode="reflection", align_corners=False)[:, 0].round().long()
    if v is None: x = (x * r(.9, 1.1, 3, 1, 1) * r(.85, 1.15, 1, 1, 1) + r(-.05, .05, 1, 1, 1)).clamp(0, 1)
    return (x - MU) / SD, m
def random_parts(n):
    size = torch.multinomial(torch.tensor([.04, .32, .32, .32], device=DEV), n, replacement=True); r = torch.rand(n, 4, device=DEV).argsort(1).argsort(1); return r < size[:, None]      # hides at least one region, each size equally often
def setup(k):
    global IMG,MAP
    IMG=tensor(np.array(RGB)).permute(0,3,1,2)
    MAP=tensor(maps_for(k)) if DS=='sip' else tensor(rings())[None].expand(len(Y),-1,-1)
def select_parts(n,arm):
    v=random_parts(n)
    if arm=='noS':
        rows=v[:,3] & (v.sum(1)==1)
        v=torch.where(rows[:,None],F.one_hot(torch.randint(3,(n,),device=DEV),4).bool(),v)
    if arm=='inside':
        rows=torch.rand(n,device=DEV)<.5
        v=torch.where(rows[:,None],tensor([True,True,True,False]).expand(n,-1),v)
    return v
def class_weight(tr):
    if DS=='sip':return None
    c=np.bincount(Y[tr],minlength=NC).astype(float).clip(1);w=c**-.5
    return tensor(w/(w*c).sum()*c.sum(),torch.float32)
def train(ds,arm,k,seed):
    use(ds);tr,te=split(k);groupsafe(tr,te)
    file=OUT/f'{ds}_{arm}_{k}_{seed}.pt'
    if file.exists():return
    setup(k);seed_all(seed*10+k);rng=np.random.default_rng(seed*10+k);cw=class_weight(tr)
    net=PartsNet().to(DEV)
    enc=[p for n,p in net.named_parameters() if p.requires_grad and n.startswith('vit.')]
    head=[p for n,p in net.named_parameters() if p.requires_grad and not n.startswith('vit.')]
    P=enc+head;rates=[.0003,.001];ep_=EPOCHS[ds]
    opt=torch.optim.AdamW([dict(params=enc,lr=rates[0]),dict(params=head,lr=rates[1])],weight_decay=.01)
    steps=ep_*math.ceil(len(tr)/BS)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,rates,total_steps=max(steps,30),pct_start=.1)
    sc=torch.amp.GradScaler(enabled=AMP);ema=[p.detach().clone() for p in P];n=0;log=[]
    for ep in range(ep_):
        net.train()
        for i in chunks(rng.permutation(tr),BS):
            torch.manual_seed(1000003*seed+10000*k+n)
            x,m=view(i);y=YT[i];opt.zero_grad(set_to_none=True)
            with torch.autocast(DEV.type,enabled=AMP):full=net(x,m)
            loss=F.cross_entropy(full,y,weight=cw,label_smoothing=.05)
            if arm!='plain':
                vis=select_parts(len(i),arm)
                with torch.autocast(DEV.type,enabled=AMP):partial=net(x,m,vis)
                if arm!='match':loss=loss+.5*F.cross_entropy(partial,y,weight=cw,label_smoothing=.05)
                if arm!='label':loss=loss+.5*F.kl_div(partial.log_softmax(1),full.detach().softmax(1),reduction='batchmean')
            if not torch.isfinite(loss):raise FloatingPointError(f'{arm} loss')
            sc.scale(loss).backward();sc.unscale_(opt);nn.utils.clip_grad_norm_(P,1.);sc.step(opt);sc.update();sch.step()
            n+=1;w=min(.99,n/(n+10))
            with torch.no_grad():
                for avg,p in zip(ema,P):avg.lerp_(p.detach(),1-w)
            log.append(float(loss.detach()))
    with torch.no_grad():
        for p,a in zip(P,ema):p.copy_(a)
    data={name:p.detach().cpu() for name,p in net.named_parameters() if p.requires_grad}
    if not all(torch.isfinite(x).all() for x in data.values()):raise FloatingPointError('Invalid weights')
    file.with_suffix('.json').write_text(json.dumps(dict(train_n=len(tr),eval_n=len(te),keys=hashlib.sha256('|'.join(KEY[tr]).encode()).hexdigest(),loss=log[::10])));save_pt(file,data)
    print('Fit',ds,arm,k,seed,'last loss',round(float(np.mean(log[-50:])),4),flush=True)
def reload_net(ds,arm,k,seed):
    f=OUT/f'{ds}_{arm}_{k}_{seed}.pt';tr,_=split(k)
    assert json.loads(f.with_suffix('.json').read_text())['keys']==hashlib.sha256('|'.join(KEY[tr]).encode()).hexdigest()
    net=PartsNet();data=state(f);assert set(data)=={n for n,p in net.named_parameters() if p.requires_grad}
    net.load_state_dict(data,strict=False);return net.eval().to(DEV)
def orient(t,v):return torch.rot90(t.flip(-1) if v//4 else t,v%4,(-2,-1))
VIEWS={'plain':[15,7,8],'parts':[15,7,8,0,1,2,3,4,5,6,9,10,11,12,13,14],'inside':[15,7,8,0,1,2,3,4,5,6],'label':[15,7,8],'match':[15,7,8],'noS':[15,7,8]}
def views_of(ds,arm):return VIEWS[arm] if ds=='sip' else [15,7]
def sfile(ds,arm,k,seed,c):return OUT/f'{ds}_{arm}_{k}_{seed}_v{c}.npz'
def turns(ds,c):return list(range(2 if SMOKE else 8 if ds=='sip' and c in (15,7) else 4))
@torch.no_grad()
def score(ds,arms,k,seed):
    use(ds);_,te=split(k);order=sorted({c for a in arms for c in views_of(ds,a)},key=lambda c:(c not in(15,7,8),c))
    if all(sfile(ds,a,k,seed,c).exists() for a in arms for c in views_of(ds,a)):return True
    setup(k);nets={a:reload_net(ds,a,k,seed) for a in arms};base=nets[arms[0]]
    for net in nets.values():
        for b in range(net.start):net.vit.blocks[b]=base.vit.blocks[b]
    with torch.autocast(DEV.type,enabled=AMP):
        for c in order:
            need=[a for a in arms if c in views_of(ds,a) and not sfile(ds,a,k,seed,c).exists()]
            if not need:continue
            if expired():return False
            out=[]
            for i in chunks(te,STEP):
                x=normalize(IMG[i]);m=MAP[i].long();flag=None if c==15 else tensor(ALL16[c]).expand(len(i),-1);votes=[]
                for v in turns(ds,c):
                    pay=base.prefix(orient(x,v),orient(m,v),flag);votes.append(torch.stack([nets[a].finish(pay) for a in need]))
                votes=torch.stack(votes);out.append(torch.stack((votes.mean(0),votes[0])).cpu().numpy())
            z=np.concatenate(out,axis=2);assert np.isfinite(z).all()
            for j,a in enumerate(need):save(sfile(ds,a,k,seed,c),keys=KEY[te],mean=z[0,j],one=z[1,j])
    print('Scored',ds,arms,k,seed,flush=True);return True
def paste_hosts(k):
    """For every evaluation cell: one photo of its own class and one of another class, both with 2+ cells and in the same fold."""
    _,te=split(k);rng=np.random.default_rng(800+k);cnt=pd.Series(G[te]).value_counts();ids=np.full((2,len(te)),-1)
    for col,j in enumerate(te):
        for side in (0,1):
            el=te[(G[te]!=G[j])&((Y[te]==Y[j])==(side==0))&(cnt.loc[G[te]].to_numpy()>1)]
            if len(el):g=rng.choice(np.unique(G[el]));ids[side,col]=rng.choice(el[G[el]==g])
    return ids
@torch.no_grad()
def paste(k,seed):
    """Real pixels: the cell keeps its own pixels, everything outside its outline comes from a crop of the host photo."""
    use('sip');f=OUT/f'paste_{k}_{seed}.npz'
    if f.exists():return True
    if expired():return False
    _,te=split(k);setup(k);ids=paste_hosts(k);nets={a:reload_net('sip',a,k,seed) for a in MAIN};base=nets['plain'];Z=np.full((len(MAIN),2,len(te),NC),np.nan,np.float32)
    for net in nets.values():
        for b in range(net.start):net.vit.blocks[b]=base.vit.blocks[b]
    with torch.autocast(DEV.type,enabled=AMP):
        for side in (0,1):
            for q in chunks(np.where(ids[side]>=0)[0],STEP):
                m=MAP[te[q]].long();x=normalize(torch.where((m==0)[:,None],IMG[ids[side][q]],IMG[te[q]]));v_=[]
                for v in range(2 if SMOKE else 4):
                    pay=base.prefix(orient(x,v),orient(m,v));v_.append(torch.stack([nets[a].finish(pay) for a in MAIN]))
                Z[:,side,q]=torch.stack(v_).mean(0).float().cpu().numpy()
    save(f,z=Z,keys=KEY[te],host=ids);return True
def ordinary(name,k):
    """Widely used networks, fine-tuned on the same crops, folds and augmentation."""
    import timm
    use('sip');f=OUT/f'sip_{name}_{k}_42_v15.npz'
    if f.exists():return
    tr,te=split(k);setup(k);seed_all(4242+k);rng=np.random.default_rng(4242+k)
    kw=dict(num_classes=NC);kw.update(dict(img_size=CANVAS) if 'swin' in name else {})
    net=timm.create_model('resnet10t' if SMOKE else name,pretrained=not SMOKE,**({} if SMOKE else kw),**(dict(num_classes=NC) if SMOKE else {})).to(DEV)
    ep_=EPOCHS['sip'];bs=2*BS;opt=torch.optim.AdamW(net.parameters(),2e-4,weight_decay=.05);steps=ep_*(len(tr)//bs)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,2e-4,total_steps=max(steps,30),pct_start=.15);sc=torch.amp.GradScaler(enabled=AMP)
    for ep in range(ep_):
        net.train();q=rng.permutation(tr)
        for a in range(0,len(q)-bs+1,bs):
            i=q[a:a+bs];x,_=view(i);opt.zero_grad(set_to_none=True)
            with torch.autocast(DEV.type,enabled=AMP):loss=F.cross_entropy(net(x),YT[i],label_smoothing=.05)
            sc.scale(loss).backward();sc.unscale_(opt);nn.utils.clip_grad_norm_(net.parameters(),1.);sc.step(opt);sc.update();sch.step()
    net.eval();out=[]
    with torch.no_grad(),torch.autocast(DEV.type,enabled=AMP):
        for i in chunks(te,STEP):x=normalize(IMG[i]);out.append(torch.stack([net(orient(x,v)) for v in turns('sip',15)]).mean(0).float().cpu().numpy())
    save(f,keys=KEY[te],mean=np.concatenate(out));print('Baseline',name,k,'accuracy',round(100*(np.concatenate(out).argmax(1)==Y[te]).mean(),2),flush=True)
def frozen(k):
    """UniCAS without fine-tuning: region averages and logistic regression."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    use('sip');f=OUT/f'sip_frozen_{k}_42_v15.npz'
    if f.exists():return
    tr,te=split(k);T=np.load(OUT/'tokens.npy',mmap_mode='r');M=maps_for(k);w=np.stack([M==3,(M==1)|(M==2),M==0],1).astype(np.float32);h=CANVAS//PATCH
    w=w.reshape(len(M),3,h,PATCH,h,PATCH).mean((3,5)).reshape(len(M),3,-1);X=np.zeros((len(Y),3*T.shape[1]),np.float32)
    for i in chunks(np.arange(len(Y)),256):X[i]=(np.einsum('nrt,ndt->nrd',w[i],np.asarray(T[i],np.float32).reshape(len(i),T.shape[1],-1))/w[i].sum(2,keepdims=True).clip(1e-6)).reshape(len(i),-1)
    m=make_pipeline(StandardScaler(),LogisticRegression(C=.01,max_iter=1500)).fit(X[tr],Y[tr]);save(f,keys=KEY[te],mean=np.log(m.predict_proba(X[te])+1e-9).astype(np.float32));print('Frozen UniCAS',k,flush=True)
def controls(k):
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    tr,te=split(k);maps=maps_for(k)
    models={'unicas':encoder().to(DEV)}
    if cfg['resnet'] and not SMOKE:
        from torchvision.models import resnet50,ResNet50_Weights
        if cfg['rn_file']:
            rn=resnet50(weights=None);rn.load_state_dict(state(cfg['rn_file']))
        else:rn=resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        rn.fc=nn.Identity();models['resnet50']=rn.eval().to(DEV)
    for kind in ['silhouette','texture']:
        ids=[];outputs={name:[] for name in models}
        for batch in chunks(np.r_[tr,te],BS):
            samples=[]
            for i in batch:
                cell=(maps[i]>0).astype(np.uint8)
                if not cell.any():continue
                if kind=='silhouette':im=np.repeat((255*cell)[...,None],3,axis=2)
                else:
                    side=8 if not SMOKE else 3
                    ext=1-cv2.dilate(cell,np.ones((7,7),np.uint8))
                    u=cv2.integral(ext)
                    y,x=np.where(u[side:,side:]+u[:-side,:-side]-u[side:,:-side]-u[:-side,side:]==side**2)
                    if len(y)<16:continue
                    chosen=np.random.default_rng(2767+int(i)).choice(len(y),16,replace=False)
                    tiles=np.stack([RGB[i,y[j]:y[j]+side,x[j]:x[j]+side] for j in chosen])
                    mosaic=tiles.reshape(4,4,side,side,3).transpose(0,2,1,3,4).reshape(4*side,4*side,3)
                    im=cv2.resize(mosaic,(CANVAS,CANVAS),interpolation=cv2.INTER_LINEAR)
                ids.append(i);samples.append(im)
            if not samples:continue
            x=normalize(tensor(np.stack(samples)).permute(0,3,1,2))
            with torch.no_grad(),torch.autocast(DEV.type,enabled=AMP):
                for name,model in models.items():outputs[name].append(model(x).float().cpu().numpy())
        ids=np.asarray(ids)
        fit=np.isin(ids,tr);ev=np.isin(ids,te)
        assert ev.any() and set(Y[ids[fit]])==set(range(NC))
        for name,emb in outputs.items():
            x=np.concatenate(emb)
            model=make_pipeline(StandardScaler(),LogisticRegression(C=.01,max_iter=1000))
            model.fit(x[fit],Y[ids[fit]])
            save(OUT/f'control_{kind}_{name}_{k}.npz',idx=ids[ev],keys=KEY[ids[ev]],prob=model.predict_proba(x[ev]),n_train=fit.sum())
@functools.lru_cache(4)
def draws(n):return np.random.default_rng(0).multinomial(n,np.full(n,1/n),size=200 if SMOKE else 5000).astype(float)
def pct(v,ids,mask=None):
    """Percentage with a 95% interval from resampling whole photos."""
    v=np.asarray(v,float);m=np.ones(len(v),bool) if mask is None else np.asarray(mask,bool)
    if not m.any():return [np.nan]*3
    _,g=np.unique(G[ids][m],return_inverse=True);w=draws(int(g.max())+1);d=w@np.bincount(g);r=np.divide(100*(w@np.bincount(g,weights=v[m])),d,out=np.full(len(d),np.nan),where=d>0)
    return [100*v[m].mean(),*np.nanpercentile(r,[2.5,97.5])]
def row(z,ids):
    y=Y[ids];h=z.argmax(1);a,l,u=pct(h==y,ids);p=softmax(z,axis=1)
    return dict(correct=int((h==y).sum()),n=len(y),accuracy=a,lo=l,hi=u,balanced=100*np.mean([(h[y==c]==c).mean() for c in range(NC) if (y==c).any()]),macro_f1=100*f1_score(y,h,labels=np.arange(NC),average='macro',zero_division=0),
        mcc=matthews_corrcoef(y,h),nll=float(-np.log(p[np.arange(len(y)),y].clip(1e-12)).mean()),**{'recall_'+c:100*np.mean(h[y==j]==j) if (y==j).any() else np.nan for j,c in enumerate(CLASSES)})
def versus(a,b,ids,mask=None):
    y=Y[ids];x,w=a.argmax(1)==y,b.argmax(1)==y;d,l,u=pct(x.astype(float)-w,ids,mask);m=np.ones(len(y),bool) if mask is None else mask
    return dict(change=d,change_lo=l,change_hi=u,gained=int((x&~w&m).sum()),lost=int((~x&w&m).sum()))
def logits(ds,arm,seeds,ks,c,ids,key='mean'):
    """seeds x cells x classes, or None when a run is missing."""
    Z=np.full((len(seeds),len(ids),NC),np.nan,np.float32)
    for k in ks:
        te=split(k)[1];pos=np.searchsorted(ids,te)
        for j,s in enumerate(seeds):
            f=sfile(ds,arm,k,s,c)
            if not f.exists():return None
            r=load(f);assert np.array_equal(r['keys'],KEY[te]);Z[j][pos]=r[key]
    assert np.isfinite(Z).all();return Z.astype(float)
FLOOR=1e-3
def evidence(Z):return np.log(softmax(Z,axis=-1).mean(0)+FLOOR)
def span(L):return np.ptp(L,axis=1,keepdims=True)
CAP,GAIN=.75,3.
def support(own,peers):
    """How plausible do the neighbours find the cell's own answer? 0 = their last choice, 1 = their first."""
    a=own.argmax(1);r=np.ptp(peers,axis=1);return np.where(r>1e-12,(peers[np.arange(len(own)),a]-peers.min(1))/np.maximum(r,1e-12),0.)
def advise(own,vote,peers=None,cap=CAP,gain=GAIN):
    """Score = own evidence + limit x (photo vote - 1/classes). limit = range of own evidence x min(cap, gain x support)."""
    s=np.full(len(own),cap) if peers is None else np.minimum(cap,gain*support(own,peers))
    return own+span(own)*s[:,None]*(softmax(vote,axis=1)-1/own.shape[1])
def protected(own,cap=CAP):
    """True: no neighbours can change this answer. With own = cell pixels only, no background can either (outline fixed)."""
    s=np.sort(own,axis=1);return s[:,-1]-s[:,-2]>cap*np.ptp(own,axis=1)+1e-12
def sums(L,g):return np.stack([np.bincount(g,L[:,c],minlength=g.max()+1) for c in range(L.shape[1])],1)
# e holds own evidence (full, cell, plain, plain_cell) and summed evidence of the neighbours (n_full, n_cell, n_plain, n_plain_cell)
RULES={
 'Plain network, cell alone':lambda e:e['plain'],
 'CytoParts, cell alone':lambda e:e['full'],
 'CytoParts, cell pixels only':lambda e:e['cell'],
 'Photo sum':lambda e:e['plain']+e['n_plain'],
 'Confidence gate 0.8':lambda e:np.where((np.exp(e['full']).max(1)-FLOOR<.8)[:,None],e['full']+e['n_plain'],e['full']),
 'Bounded':lambda e:advise(e['full'],e['n_plain'],cap=.5),
 'Reciprocal':lambda e:advise(e['full'],e['n_plain'],e['n_full']),
 'Inside-Outside':lambda e:advise(e['cell'],e['n_plain'],e['n_cell']),
 'I-O, no support check':lambda e:advise(e['cell'],e['n_plain']),
 'I-O, neighbours read by cell pixels only':lambda e:advise(e['cell'],e['n_cell'],e['n_cell']),
 'I-O, support from full crops':lambda e:advise(e['cell'],e['n_plain'],e['n_full']),
 'I-O, plain network inside':lambda e:advise(e['plain_cell'],e['n_plain'],e['n_plain_cell']),
}
CANDIDATES=['Bounded','Reciprocal','Inside-Outside']
OWN=['full','cell','plain','plain_cell']
def bundle(ds,arm,seeds,ks,ids):
    Z={'full':logits(ds,arm,seeds,ks,15,ids),'cell':logits(ds,arm,seeds,ks,7,ids),'plain':logits(ds,'plain',seeds,ks,15,ids),'plain_cell':logits(ds,'plain',seeds,ks,7,ids)}
    if any(v is None for v in Z.values()):return None
    _,g=np.unique(G[ids],return_inverse=True);e={k:evidence(v) for k,v in Z.items()};T={k:sums(e[k],g) for k in OWN}
    e.update({'n_'+k:T[k][g]-e[k] for k in OWN});return e,T,g
def planted(e,T,g,ids,names):
    """Exhaustive, on saved scores: every cell joins every other-class photo (2+ cells) of its fold. The cell keeps its old scores."""
    y=Y[ids];f=fold[ids];first=np.unique(g,return_index=True)[1];size=np.bincount(g);res={n:np.full(len(y),np.nan) for n in names};km={n:np.full(len(y),np.nan) for n in names};worst={n:np.ones(len(y),bool) for n in names}
    for k in np.unique(f):
        for c in range(NC):
            q=np.where((y==c)&(f==k))[0];H=np.where((f[first]==k)&(size>1)&(y[first]!=c))[0]
            if not len(q) or not len(H):continue
            hit={n:np.zeros((len(q),len(H)),bool) for n in names}
            for j,h in enumerate(H):
                x={o:e[o][q] for o in OWN};x.update({'n_'+o:np.repeat(T[o][h:h+1],len(q),0) for o in OWN})
                for n in names:hit[n][:,j]=RULES[n](x).argmax(1)==c
            for n in names:
                res[n][q]=hit[n].mean(1);worst[n][q]=hit[n].all(1)
                if c in (1,2):
                    s=y[first[H]]==3-c
                    if s.any():km[n][q]=hit[n][:,s].mean(1)
    return res,km,worst
def pasted(arm,e,T,g,names):
    """Real pixels: the cell sits in the background of another photo and gets that photo's neighbours."""
    y=Y[dev];Z=np.full((len(SEEDS),2,2,len(dev),NC),np.nan);host=np.full((2,len(dev)),-1);j=[MAIN.index(arm),0]
    for k in range(3):
        te=split(k)[1]
        for s,seed in enumerate(SEEDS):
            f=OUT/f'paste_{k}_{seed}.npz'
            if not f.exists():return None
            r=load(f);assert np.array_equal(r['keys'],KEY[te]);Z[s][:,:,te]=r['z'][j];host[:,te]=r['host']
    out={}
    for side,label in ((0,'same'),(1,'other')):
        q=np.where((host[side]>=0)&np.isfinite(Z[:,:,side]).all((0,1,3)))[0];h=g[host[side][q]]
        x=dict(full=evidence(Z[:,0,side][:,q]),plain=evidence(Z[:,1,side][:,q]),cell=e['cell'][q],plain_cell=e['plain_cell'][q]);x.update({'n_'+o:T[o][h] for o in OWN})
        out[label]={n:(RULES[n](x).argmax(1)==y[q],q,y[host[side][q]]) for n in names}
    return out
DONE=[];FAILED=[]
def section(f):
    def g(*a):
        try:r=f(*a);DONE.append(f.__name__);return r
        except Exception:FAILED.append(f.__name__);print('SECTION FAILED:',f.__name__);traceback.print_exc();return None
    return g
def out_table(rows,name,show=None):
    d=pd.DataFrame(rows);d.to_csv(OUT/f'{name}.csv',index=False);print(f'\n=== {name} ===');print((d if show is None else d[[c for c in show if c in d]]).round(2).to_string(index=False),flush=True);return d
SHOW=['model','correct','n','accuracy','lo','hi','macro_f1','recall_Koilocytotic','change','change_lo','change_hi','gained','lost']
def nice_axes(ax):ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',color='#e4e8ec',lw=.7);ax.set_axisbelow(True)
def savefig(fig,name):fig.savefig(OUT/f'{name}.png',dpi=220,bbox_inches='tight');fig.savefig(OUT/f'{name}.pdf',bbox_inches='tight');plt.close(fig)
def pick_reader():
    """CytoParts recipe with the lower log loss on cell pixels only, development cells."""
    r={}
    for a in ('parts','inside'):
        z=logits('sip',a,SEEDS,range(3),7,dev)
        if z is not None:L=evidence(z);r[a]=float(-np.log(softmax(L,axis=1)[np.arange(len(dev)),Y[dev]]).mean())
    a=min(r,key=r.get);print('Cell-only log loss',r,'-> reader used below:',a);return a
@section
def readers(arm):
    rows=[]
    for label,ks,ids in (('development',range(3),dev),('test372',[3],hist)):
        ref=logits('sip','plain',SEEDS,ks,15,ids)
        for a in MAIN:
            for c,w in ((15,'full crop'),(7,'cell pixels only'),(8,'surroundings only')):
                z=logits('sip',a,SEEDS,ks,c,ids)
                if z is not None:rows.append(dict(cohort=label,model=f'{a}, {w}',**row(evidence(z),ids),**versus(evidence(z),evidence(ref),ids)))
        for a in ['frozen']+NETS:
            z=logits('sip',a,[42],ks,15,ids)
            if z is not None:rows.append(dict(cohort=label,model=f'{a} (one run)',**row(evidence(z),ids),**versus(evidence(z),evidence(ref),ids)))
        if label=='test372' and not SMOKE and cfg['old372']:
            m=pd.read_csv(cfg['old372']).set_index('key').loc[KEY[ids]].to_numpy(float);z=np.log(m+FLOOR);_,g=np.unique(G[ids],return_inverse=True)
            rows+=[dict(cohort=label,model='MorphoProtoFormer (earlier paper)',**row(z,ids),**versus(z,evidence(ref),ids)),dict(cohort=label,model='MorphoProtoFormer + photo sum',**row(sums(z,g)[g],ids),**versus(sums(z,g)[g],evidence(ref),ids))]
    out_table(rows,'table1_readers',['cohort']+SHOW)
@section
def fusion(arm):
    e,T,g=bundle('sip',arm,SEEDS,range(3),dev);names=list(RULES);S={n:RULES[n](e) for n in names};P=pasted(arm,e,T,g,names);R,KM,W=planted(e,T,g,dev,names);rows=[];base=S['CytoParts, cell alone'];y=Y[dev]
    allruns=np.concatenate([logits('sip',a,SEEDS,range(3),15,dev) for a in ('plain',arm)]);hard=(allruns.argmax(-1)!=y).all(0)
    for n in names:
        r=dict(model=n,**row(S[n],dev),**versus(S[n],base,dev),hard_fixed=int((hard&(S[n].argmax(1)==y)).sum()),hard_total=int(hard.sum()))
        if P:
            for s in ('same','other'):
                ok,q,hy=P[s][n];a,l,u=pct(ok,dev[q]);r.update({f'pasted_{s}':a,f'pasted_{s}_lo':l,f'pasted_{s}_hi':u})
            ok,q,hy=P['other'][n];m=((y[q]==1)&(hy==2))|((y[q]==2)&(hy==1));r['pasted_KoilMeta']=100*ok[m].mean() if m.any() else np.nan
        r.update(planted=100*np.nanmean(R[n]),planted_KoilMeta=100*np.nanmean(KM[n]),planted_worst=100*W[n].mean());rows.append(r)
    d=out_table(rows,'table2_fusion_development',SHOW+['pasted_same','pasted_other','pasted_KoilMeta','planted','planted_KoilMeta','planted_worst','hard_fixed'])
    d['selection']=(d.accuracy+d.pasted_other)/2 if P else d.accuracy;c=d[d.model.isin(CANDIDATES)].sort_values('selection',ascending=False);final=c.model.iloc[0]
    (OUT/'final_model.json').write_text(json.dumps(dict(reader=arm,rule=final,selection={k:float(v) for k,v in zip(c.model,c.selection)},how='Highest mean of development accuracy and pasted-cell accuracy. Fixed before the 372 crops were scored here.')))
    print('\nFINAL MODEL, chosen on development cells only:',final,'| reader',arm)
    own=e['cell'] if final=='Inside-Outside' else e['full'];cap=.5 if final=='Bounded' else CAP;pr=protected(own,cap);h=S[final].argmax(1);assert (h[pr]==own[pr].argmax(1)).all()
    out_table([dict(rule=final,protected=int(pr.sum()),n=len(pr),protected_pct=100*pr.mean(),accuracy_protected=100*(h==y)[pr].mean(),accuracy_rest=100*(h==y)[~pr].mean() if (~pr).any() else np.nan,covers='neighbours and background, outline fixed' if final=='Inside-Outside' else 'neighbours')],'table3_protection')
    size=np.bincount(g)[g];rows=[]
    for n in ['CytoParts, cell alone']+CANDIDATES:
        ok=S[n].argmax(1)==y
        for kind,v in (('fold',fold[dev]),('cells in photo',np.minimum(size,6)),('class',np.array(CLASSES)[y])):
            for u in np.unique(v):m=v==u;rows.append(dict(model=n,slice=kind,value=u,n=int(m.sum()),accuracy=100*ok[m].mean()))
    for s,seed in enumerate(SEEDS):
        b=bundle('sip',arm,[seed],range(3),dev)[0]
        for n in ['CytoParts, cell alone']+CANDIDATES:rows.append(dict(model=n,slice='seed',value=seed,n=len(y),accuracy=100*(RULES[n](b).argmax(1)==y).mean()))
    pd.DataFrame(rows).to_csv(OUT/'table4_slices.csv',index=False)
    save(OUT/'development_scores.npz',keys=KEY[dev],y=y,photo=G[dev],names=np.array(names),scores=np.stack([S[n] for n in names]),protected=pr)
    _,first=np.unique(g,return_index=True);rng=np.random.default_rng(0);rows=[]          # control: same-size groups of unrelated cells
    for t in range(3 if SMOKE else 20):
        p=np.empty_like(g);p[rng.permutation(len(g))]=g;x=dict(e)
        for o in OWN:t_=sums(e[o],p);x['n_'+o]=t_[p]-e[o]
        rows.append({n:100*(RULES[n](x).argmax(1)==y).mean() for n in CANDIDATES+['Photo sum']})
    out_table([dict(model=k,shuffled_photos_accuracy=v) for k,v in pd.DataFrame(rows).mean().items()],'control_shuffled_photos');return final
@section
def limits(arm):
    """Sensitivity of the two constants, and constants learned on other photos only."""
    e,T,g=bundle('sip',arm,SEEDS,range(3),dev);y=Y[dev];P=pasted(arm,e,T,g,['CytoParts, cell alone']);grid=[(a,b) for a in (.25,.5,.75,1.,1.25) for b in (1.5,3.,6.,1e9)];N,O=[],[]
    r=[load(OUT/f'paste_{k}_{SEEDS[0]}.npz')['host'] for k in range(3)] if P else None
    if P:host=np.full(len(dev),-1);[host.__setitem__(split(k)[1],r[k][1]) for k in range(3)];q=np.where(host>=0)[0];h=g[host[q]]
    for a,b in grid:
        N.append(advise(e['cell'],e['n_plain'],e['n_cell'],a,b).argmax(1)==y);o=np.full(len(y),np.nan)
        if P:o[q]=advise(e['cell'][q],T['plain'][h],T['cell'][h],a,b).argmax(1)==y[q]
        O.append(o)
    N,O=np.array(N,float),np.array(O);out_table([dict(cap=a,gain=b,accuracy=100*N[i].mean(),pasted_other=100*np.nanmean(O[i]) if P else np.nan) for i,(a,b) in enumerate(grid)],'ablation_limits')
    cf=np.zeros(len(y),int)
    for k,(_,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=0).split(y,y,g)):cf[te]=k
    n=np.zeros(len(y));o=np.full(len(y),np.nan);used=[]
    for k in range(5):
        t=cf!=k;j=int(np.argmax(N[:,t].mean(1)+(np.nanmean(O[:,t],1) if P else 0)));used.append(grid[j]);n[~t]=N[j,~t];o[~t]=O[j,~t]
    a,l,u=pct(n,dev);out_table([dict(model='Inside-Outside, limits learned on other photos',accuracy=a,lo=l,hi=u,pasted_other=100*np.nanmean(o) if P else np.nan,limits=str(used))],'ablation_limits_learned')
@section
def test372(arm,final):
    e,T,g=bundle('sip',arm,SEEDS,[3],hist);S={n:f(e) for n,f in RULES.items()};b=S['CytoParts, cell alone']
    out_table([dict(model=('FINAL: ' if n==final else '')+n,**row(z,hist),**versus(z,b,hist)) for n,z in S.items()],'table5_test372',SHOW);save(OUT/'test372_scores.npz',keys=KEY[hist],y=Y[hist],photo=G[hist],names=np.array(list(S)),scores=np.stack(list(S.values())))
@section
def training_ablation():
    p=logits('sip','plain',[42],range(3),15,dev);rows=[];ref=None
    if p is None:return
    P_=evidence(p);_,g=np.unique(G[dev],return_inverse=True)
    for a,w in (('plain','No partial views'),('parts','CytoParts (full recipe)'),('inside','Half of the partial views = cell alone'),('label','Without the matching loss'),('match','Without the label loss'),('noS','Never surroundings alone')):
        z=[logits('sip',a,[42],range(3),c,dev) for c in (15,7,8)]
        if any(v is None for v in z):continue
        L=[evidence(v) for v in z];io=advise(L[1],sums(P_,g)[g]-P_,sums(L[1],g)[g]-L[1]);r=dict(arm=a,change_made=w)
        for n,v in zip(('full_crop','cell_only','surroundings_only','inside_outside'),L+[io]):r[n]=100*(v.argmax(1)==Y[dev]).mean()
        rows.append((r,L[1],io))
    ref=next((x for x in rows if x[0]['arm']=='parts'),None);tab=[]
    for r,c,io in rows:
        if ref is not None:
            for n,v,q in (('cell_only',c,ref[1]),('inside_outside',io,ref[2])):t=versus(v,q,dev);r.update({n+'_change':t['change'],n+'_lo':t['change_lo'],n+'_hi':t['change_hi']})
        tab.append(r)
    out_table(tab,'table6_training_ablation')
def game(own,vote,peers,pair):
    """own: 2^m views of the cell. Players: m regions and the photo. Exact Shapley values of the final margin."""
    m=int(math.log2(len(own)));i=np.arange(len(pair));mar=lambda z:z[i,pair[:,0]]-z[i,pair[:,1]];v=np.stack([mar(o) for o in own]+[mar(advise(o,vote,peers)) for o in own]);k=m+1;phi=np.zeros((k,len(pair)))
    for r in range(k):
        for c in range(2**k):
            if not c>>r&1:s=bin(c).count('1');phi[r]+=math.factorial(s)*math.factorial(k-1-s)/math.factorial(k)*(v[c|1<<r]-v[c])
    assert np.abs(v[0]+phi.sum(0)-v[-1]).max()<1e-9;return phi,v
@section
def explain(arm):
    """Explanation of the Inside-Outside answer: nucleus, perinuclear zone, outer cytoplasm, photo."""
    e,T,g=bundle('sip',arm,SEEDS,range(3),dev);V=[logits('sip',arm,SEEDS,range(3),c,dev) for c in range(8)];y=Y[dev];names=['nucleus','perinuclear','outer cytoplasm','photo']
    own=[evidence(v) for v in V];S=RULES['Inside-Outside'](e);np.testing.assert_allclose(own[7],e['cell']);pair=np.argsort(-S,axis=1,kind='stable')[:,:2];phi,v=game(own,e['n_plain'],e['n_cell'],pair);h=S.argmax(1);size=np.bincount(g)[g]
    d=pd.DataFrame(dict(key=KEY[dev],photo_id=G[dev],label=np.array(CLASSES)[y],answer=np.array(CLASSES)[h],against=np.array(CLASSES)[pair[:,1]],cell_alone=np.array(CLASSES)[e['cell'].argmax(1)],photo_vote=np.where(size>1,np.array(CLASSES)[e['n_plain'].argmax(1)],''),protected=protected(e['cell']),neighbour_support=support(e['cell'],e['n_cell']),start=v[0],**{n:phi[j] for j,n in enumerate(names)},margin=v[-1]));d['alarm']=(size>1)&(d.cell_alone!=d.photo_vote);d.to_csv(OUT/'explanations_development.csv',index=False)
    print('Explanations add up exactly for',len(d),'cells. Alarms',int(d.alarm.sum()))
    r3=phi[:3];top=r3.argmax(0);low=r3.argmin(0);i=np.arange(len(y));cell=lambda c:own[c][i,pair[:,0]]-own[c][i,pair[:,1]]
    allv=np.stack([cell(c) for c in range(8)]);drop=lambda r:allv[7]-allv[7-(1<<r),i];rnd=np.random.default_rng(0).integers(0,3,len(y))
    out_table([dict(region_removed=n,margin_drop=float(np.mean(drop(r))),answer_changed_pct=100*np.mean([own[7-(1<<r[j])][j].argmax()!=own[7][j].argmax() for j in i])) for n,r in (('most important',top),('random',rnd),('least important',low))],'explanation_removal')
    tops=[]
    for s in range(len(SEEDS)):
        o=[np.log(softmax(x[s],axis=-1)+FLOOR) for x in V];ph,_=game(o,e['n_plain'],e['n_cell'],pair);tops.append(ph[:3].argmax(0))
    if len(tops)>1:
        gap=np.sort(r3,0);gap=gap[-1]-gap[-2];q=np.digitize(gap,np.quantile(gap,[.25,.5,.75]));pairs_=np.mean([tops[a]==tops[b] for a,b in itertools.combinations(range(len(tops)),2)],0)
        rows=[]
        for k in range(4):a,l,u=pct(pairs_,dev,q==k);rows.append(dict(lead_of_top_region=f'quarter {k+1}',same_top_region_between_runs=a,lo=l,hi=u))
        a,l,u=pct(pairs_,dev);rows.append(dict(lead_of_top_region='all',same_top_region_between_runs=a,lo=l,hi=u));out_table(rows,'explanation_stability')
    m=d.groupby('label')[names].mean().reindex(CLASSES);m.to_csv(OUT/'explanation_by_class.csv')
    ex=[];rng=np.random.default_rng(2)
    for c,w in (((d.answer==d.label)&(d.cell_alone!=d.label)&(d.label=='Koilocytotic'),'photo corrected the cell'),((d.answer==d.label)&(d.cell_alone!=d.label)&(d.label!='Koilocytotic'),'photo corrected the cell'),(d.alarm&(d.answer==d.label)&(d.cell_alone==d.label),'cell kept its answer'),((d.answer!=d.label),'still wrong')):
        q=np.where(c)[0]
        if len(q):ex.append((int(rng.choice(q)),w))
    if not ex:return
    fig,ax=plt.subplots(2,len(ex),figsize=(2.9*len(ex),5.2),squeeze=False,gridspec_kw=dict(height_ratios=[1.25,1]),layout='constrained');lim=1.15*max(np.abs(phi[:,j]).max() for j,_ in ex)
    for a,(j,w) in enumerate(ex):
        u=ax[0,a];u.imshow(RGB[dev[j]]);u.axis('off');mk=[]
        for k in range(3):
            if fold[dev[j]]==k:mk=maps_for(k)[dev[j]]
        u.contour(mk>0,[.5],colors='white',linewidths=1);u.contour(mk==3,[.5],colors='#ffd23f',linewidths=1)
        u.set_title(f'{w}\nlabel: {d.label[j]}\ncell says: {d.cell_alone[j]}\nfinal: {d.answer[j]}',fontsize=9,loc='left')
        b=ax[1,a];b.barh(names,phi[:,j],color=['#3b3f8f','#c2572b','#4f9a8a','#8a8a8a']);b.axvline(0,color='k',lw=.7);b.set_xlim(-lim,lim);b.invert_yaxis();b.set_xlabel(f'push towards the answer,\nagainst {d.against[j]}',fontsize=8);nice_axes(b)
        if a:b.set_yticklabels([])
    savefig(fig,'fig_examples')
@section
def mixed(arm,final):
    use('mixed')
    try:
        b=bundle('mixed',arm,[42],range(3),dev)
        if b is None:print('not finished');return
        e,T,g=b;y=Y[dev];cnt=np.zeros((g.max()+1,NC),int);np.add.at(cnt,(g,y),1);oth=cnt[g].copy();oth[np.arange(len(y)),y]-=1;nb=oth.argmax(1);clear=(oth.sum(1)>=5)&(oth.max(1)>.5*oth.sum(1));minority=clear&(nb!=y);agree=clear&(nb==y)
        S={n:f(e) for n,f in RULES.items()};grid=[(a,q) for a in (0.,.25,.5,.75,1.,1.5) for q in (1.5,3.,6.,1e9)];C=[advise(e['cell'],e['n_plain'],e['n_cell'],a,q) for a,q in grid];ok=np.array([c.argmax(1)==y for c in C]);Z=np.zeros_like(C[0]);used=[]
        for k in range(3):t=fold[dev]!=k;j=int(ok[:,t].mean(1).argmax());used.append(grid[j]);Z[~t]=C[j][~t]
        S['Inside-Outside, limits learned on other photos']=Z;rows=[];ref={'Reciprocal':'CytoParts, cell alone','Bounded':'CytoParts, cell alone','Confidence gate 0.8':'CytoParts, cell alone','Photo sum':'Plain network, cell alone'}
        for n,z in S.items():
            o=S[ref.get(n,'CytoParts, cell pixels only' if n.startswith(('Inside','I-O')) else 'CytoParts, cell alone')];o=S['CytoParts, cell alone'];r=dict(model=('FINAL: ' if n==final else '')+n,**row(z,dev),**versus(z,o,dev))
            for w,m in (('agreeing',agree),('minority',minority)):a,l,u=pct(z.argmax(1)==y,dev,m);v=versus(z,o,dev,m);r.update({w:a,w+'_change':v['change'],w+'_lo':v['change_lo'],w+'_hi':v['change_hi'],w+'_n':int(m.sum())})
            rows.append(r)
        print('Mixed photos: photos',len(cnt),'mixed',int(((cnt>0).sum(1)>1).sum()),'| agreeing cells',int(agree.sum()),'minority cells',int(minority.sum()),'| learned limits',used)
        d=out_table(rows,'table7_mixed',['model','accuracy','lo','hi','balanced','macro_f1','change','change_lo','change_hi','agreeing','agreeing_change','minority','minority_change','minority_lo','minority_hi'])
        f=d[d.model.str.startswith('FINAL')].iloc[0];ok=bool(f.change_lo>0 and f.minority_change>-2);txt=f"Rule fixed in advance: overall change interval above 0 and minority cells lose less than 2 points. Overall {f.change:+.2f} [{f.change_lo:+.2f}, {f.change_hi:+.2f}], minority {f.minority_change:+.2f}. {'PASSED' if ok else 'NOT PASSED'}"
        print(txt);(OUT/'mixed_verdict.txt').write_text(txt)
        dom=(cnt.max(1)/cnt.sum(1))[g];bins=np.digitize(dom,[.6,.8,.999]);out_table([dict(largest_class_share=t,cells=int((bins==k).sum()),**{n:100*(S[n].argmax(1)==y)[bins==k].mean() for n in ['CytoParts, cell alone','CytoParts, cell pixels only']+CANDIDATES+['Photo sum']}) for k,t in enumerate(('under 60%','60-80%','80-99%','one class')) if (bins==k).any()],'table8_mixed_by_mixing')
        save(OUT/'mixed_scores.npz',keys=KEY[dev],y=y,photo=G[dev],names=np.array(list(S)),scores=np.stack(list(S.values())),minority=minority,agree=agree)
        n_=['CytoParts, cell alone','Photo sum']+CANDIDATES;t=d.set_index(d.model.str.replace('FINAL: ',''));fig,ax=plt.subplots(1,3,figsize=(10,2.7),sharey=True,layout='constrained')
        for a,(c,w) in zip(ax,(('accuracy','all cells'),('agreeing','cells like their neighbours'),('minority','cells unlike their neighbours'))):
            v=t.loc[n_,c];a.barh(n_,v,color=['#9aa5b1']*len(n_[:-1])+['#17616b']);a.set_title(w,fontsize=10,loc='left');a.set_xlabel('accuracy (%)');a.set_xlim(0,108);[a.text(x+1,k,f'{x:.1f}',va='center',fontsize=8) for k,x in enumerate(v)];nice_axes(a)
        ax[0].invert_yaxis();savefig(fig,'fig_mixed')
    finally:use('sip')
@section
def controls_table():
    rows=[]
    for kind in ('silhouette','texture'):
        for enc in ('unicas','resnet50'):
            f=[OUT/f'control_{kind}_{enc}_{k}.npz' for k in range(3)]
            if all(x.exists() for x in f):r=[load(x) for x in f];ids=np.concatenate([d['idx'] for d in r]);o=np.argsort(ids);p=np.concatenate([d['prob'] for d in r]);rows.append(dict(shown='outline only' if kind=='silhouette' else 'background tiles only',network=enc,cells=len(ids),**row(np.log(p[o]+1e-9),ids[o])))
    if rows:out_table(rows,'control_shortcuts',['shown','network','cells','accuracy','lo','hi'])
    num=np.zeros(2);den=np.zeros(2)
    for k in range(3):
        q=load(OUT/f'mask_{k}o.npz')
        for j in (1,2):a,b=LAB[q['te']]==j,q['pred']==j;num[j-1]+=2*(a&b).sum();den[j-1]+=a.sum()+b.sum()
    out_table([dict(region='cytoplasm',dice=num[0]/den[0]),dict(region='nucleus',dice=num[1]/den[1])],'segmentation')
@section
def figures(final):
    d=pd.read_csv(OUT/'table2_fusion_development.csv').set_index('model');c='pasted_other' if 'pasted_other' in d else 'planted'
    from matplotlib.lines import Line2D
    fig,ax=plt.subplots(figsize=(7.4,4.2),layout='constrained');mk=['o','s','^','v','P','X','p','D'];hd=[]
    for n,m in zip(['Plain network, cell alone','CytoParts, cell alone','CytoParts, cell pixels only','Photo sum','Confidence gate 0.8']+CANDIDATES,mk):
        f=n==final;col='#17616b' if f else '#c2572b' if n in CANDIDATES else '#8a97a3';ax.scatter(d.loc[n,c],d.loc[n,'accuracy'],s=120 if f else 60,marker=m,color=col,edgecolor='white',lw=.7,zorder=4 if f else 3);hd.append(Line2D([],[],ls='',marker=m,color=col,ms=9 if f else 7,label=n+(' (final)' if f else '')))
    ax.legend(handles=hd,loc='center left',bbox_to_anchor=(1.01,.5),frameon=False,fontsize=8)
    ax.set_xlabel('Cell moved into a photo of another class: own label kept (%)');ax.set_ylabel('Accuracy in its own photo (%)');nice_axes(ax);ax.grid(axis='y',color='#e4e8ec',lw=.7);savefig(fig,'fig_tradeoff')
    r=load(OUT/'development_scores.npz');names=list(r['names']);fig,ax=plt.subplots(1,2,figsize=(9,4),layout='constrained');sh=['Dysk','Koil','Meta','Para','Sup-Int']
    for a,n in zip(ax,('CytoParts, cell alone',final)):
        m=confusion_matrix(r['y'],r['scores'][names.index(n)].argmax(1),labels=np.arange(5));a.imshow(m/m.sum(1,keepdims=True).clip(1),cmap='Blues',vmin=0,vmax=1);a.set_xticks(range(5),sh);a.set_yticks(range(5),sh);a.set_xlabel('answer');a.set_ylabel('label');a.set_title(n,fontsize=10,loc='left')
        for i in range(5):
            for j in range(5):a.text(j,i,m[i,j],ha='center',va='center',fontsize=9,color='white' if i==j and m[i,j]>.5*m[i].sum() else 'black')
    savefig(fig,'fig_confusion')
def tex(s):return str(s).replace('_',' ').replace('%','\\%').replace('&','\\&')
@section
def paper_tables():
    out=[]
    for f in sorted(list(OUT.glob('table*.csv'))+list(OUT.glob('ablation*.csv'))+list(OUT.glob('explanation_[rs]*.csv'))+list(OUT.glob('control*.csv'))+[OUT/'segmentation.csv']):
        if not f.exists() or f.name=='table4_slices.csv':continue
        d=pd.read_csv(f);keep=[c for c in d if not c.startswith(('recall_','mcc','nll')) or c=='recall_Koilocytotic'][:14];d=d[keep]
        fm=lambda v:'' if pd.isna(v) else f'{v:.2f}' if isinstance(v,float) else tex(v)
        out.append('% '+f.name+'\n\\begin{table*}[t]\\centering\\scriptsize\\caption{'+tex(f.stem)+'}\n\\begin{tabular}{'+'l'*len(keep)+'}\\hline\n'+' & '.join(map(tex,keep))+' \\\\\\hline\n'+'\n'.join(' & '.join(fm(v) for v in r)+' \\\\' for r in d.itertuples(index=False))+'\n\\hline\\end{tabular}\\end{table*}\n')
    (OUT/'paper_tables.tex').write_text('\n'.join(out),encoding='utf-8')
def report():
    global plt
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    use('sip');arm=pick_reader();readers(arm);final=fusion(arm)
    if final is None:raise RuntimeError('The main comparison failed')
    limits(arm);test372(arm,final);training_ablation();explain(arm);mixed(arm,final);controls_table();figures(final);paper_tables()
    (OUT/'report_status.json').write_text(json.dumps(dict(done=DONE,failed=FAILED)));print('\nSections done',DONE,'| failed',FAILED)
def task(name):
    b=name.split('-')
    if name=='prep':return prepare()
    use('sip')
    if name=='quick':return unit_checks()
    if name=='cache':return cache()
    if b[0]=='mask':return maskfit(*list(plans(int(b[1])))[int(b[2])])
    if b[0]=='frozen':return frozen(int(b[1]))
    if b[0]=='fit':return train(b[1],b[2],int(b[3]),int(b[4]))
    if b[0]=='score':return score(b[1],b[2].split('+'),int(b[3]),int(b[4]))
    if b[0]=='paste':return paste(int(b[1]),int(b[2]))
    if b[0]=='net':return ordinary(b[1],int(b[2]))
    if b[0]=='shortcut':return controls(int(b[1]))
    if name=='report':
        global SEEDS
        full=[s for s in SEEDS if all(sfile('sip',a,k,s,c).exists() for a in MAIN for k in range(4) for c in views_of('sip',a))]
        print('Complete runs',full);assert full,'No complete run yet';SEEDS=full;return report()
    raise KeyError(name)
def worker():
    """Takes the next unclaimed job from the list until none is left or time is up."""
    lock=Path(sys.argv[2])
    for name in sys.argv[3:]:
        flag=OUT/(name+'.ok')
        if flag.exists():continue
        if name!='report' and expired():return
        try:os.close(os.open(lock/name,os.O_CREAT|os.O_EXCL))
        except FileExistsError:continue
        t=time.time()
        if task(name) is False:return
        if name!='report':flag.write_text(f'{time.time()-t:.0f}')
        gc.collect()
        if AMP:torch.cuda.empty_cache()
        print(f'Done {name} in {(time.time()-t)/60:.1f} min',flush=True)
if __name__=='__main__':worker()
