"""Rebuild only the images needed for SIPaKMeD cards and similarity review.
The scored predictions, true region shares, cohort and training digests stay read-only.
"""
from pathlib import Path
import os, sys, json, hashlib
import cv2
import numpy as np
import pandas as pd

def require(ok, message):
    if not ok:
        raise ValueError(message)

def sha(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def verify_table(root, reference):
    table = root/'cohort.csv'
    expected = json.loads((root/'data_identity.json').read_text())
    require(sha(table)==expected['keys_sha'], 'SIPaKMeD saved cohort checksum disagrees with Part 2.')
    t = pd.read_csv(table)
    ref = pd.read_csv(reference)
    pd.testing.assert_frame_equal(t[ref.columns],ref,check_dtype=False,check_exact=True)
    dev = t.fold >= 0
    require(len(t)==4024 and t.key.is_unique and dev.sum()==3652 and
            np.array_equal(np.flatnonzero(dev),np.arange(3652)) and
            t.groupby('group').fold.nunique().max()==1 and
            t.loc[dev,'group'].nunique()==869 and t.loc[~dev,'group'].nunique()==97,
            'Unexpected SIPaKMeD order, folds or photograph groups.')
    return t,expected

def find_images(inp, keys):
    classes = {k.split('/')[0] for k in keys}
    found = {}
    for root,dirs,files in os.walk(inp):
        d=Path(root)
        if d.name.lower()!='cropped':continue
        cl=next((a for a in reversed(d.parts) if a in classes),None)
        if cl:
            for name in sorted(files):
                if name.lower().endswith('.bmp'):
                    found.setdefault(cl+'/'+name,[]).append(d/name)
    missing=sorted(set(keys)-set(found))
    require(not missing, 'Missing SIPaKMeD images '+str(missing[:3]))
    return found

def outline(paths,shape,ann):
    mask=np.zeros(shape,np.uint8)
    for f in paths:
        raw=f.read_bytes()
        ann.update(raw)
        pts=[]
        for line in raw.decode('utf8',errors='ignore').splitlines():
            q=line.replace(',',' ').split()
            if len(q)>=2:
                try:pts.append([int(float(q[0])),int(float(q[1]))])
                except ValueError:pass
        if len(pts)>=3:cv2.fillPoly(mask,[np.int32(pts)],1)
    return mask

def render(root,inp,reference):
    cv2.setNumThreads(0)
    t,expected=verify_table(root,reference)
    found=find_images(inp,t.key)
    size=(224,224)
    buf=lambda name,tail:np.lib.format.open_memmap(root/name,mode='w+',dtype=np.uint8,shape=(len(t),*size,*tail))
    rgb=buf('rgb.npy',(3,))
    lab=buf('lab.npy',())
    ann=hashlib.sha256()
    for j,r in enumerate(t.itertuples(index=False)):
        if j%500==0:print('SIPaKMeD original images verified',j,'/',len(t),flush=True)
        for p in sorted(found[r.key]):
            raw=p.read_bytes()
            if hashlib.md5(raw).hexdigest()==r.image_md5:break
        else:raise ValueError('SIPaKMeD source BMP differs from training: '+r.key)
        bgr=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        require(bgr is not None and bgr.shape[:2]==(r.h,r.w),'Unexpected image dimensions: '+r.key)
        im=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        rgb[j]=cv2.resize(im,size,interpolation=cv2.INTER_CUBIC if min(r.h,r.w)<224 else cv2.INTER_AREA)
        m=np.zeros((r.h,r.w),np.uint8)
        for code,tag in [(1,'cyt'),(2,'nuc')]:
            paths=sorted(p.parent.glob(p.stem+'*'+tag+'*.dat'))
            mask=outline(paths,m.shape,ann)
            require(mask.any(),'Missing or empty SIPaKMeD outline: '+r.key+' '+tag)
            m[mask>0]=code
        lab[j]=cv2.resize(m,size,interpolation=cv2.INTER_NEAREST)
    rgb.flush()
    lab.flush()
    current=dict(annotation_sha=ann.hexdigest(),data_sha=sha(root/'rgb.npy'),
                 labels_sha=sha(root/'lab.npy'),keys_sha=sha(root/'cohort.csv'))
    changes=[k for k in current if current[k]!=expected[k]]
    overlays=('annotation_sha' not in changes or 'labels_sha' not in changes)
    notes=['All 4,024 BMP checksums, dimensions, cell IDs, labels, groups and folds verified.',
           'The 372 historical cells are excluded from scoring and display.']
    if changes:
        notes.append('Differences from training: '+', '.join(changes)+'. See sip/visual_audit.json.')
    if 'data_sha' in changes:
        notes.append('Resized RGB bytes differ. Cards and image similarity review use this rebuild. Scores use the saved predictions.')
    if not overlays:
        notes.append('Both annotation and mask digests differ. SIPaKMeD cards omit contours. Review before reuse.')
    audit=dict(original_bmp_verified=len(t),development=int((t.fold>=0).sum()),expected=expected,
               rebuilt=current,different=changes,show_contours=overlays,notes=notes)
    (root/'visual_audit.json').write_text(json.dumps(audit,indent=2))
    for msg in notes:print(msg,flush=True)
    return audit

if __name__=='__main__':
    cfg=json.loads(Path(sys.argv[1]).read_text())
    out=Path(cfg['out'])
    render(out/'sip',Path(cfg['input']),Path(cfg['here'])/'sip_cells.csv')
    (out/'prep-sip.ok').write_text('ok')
