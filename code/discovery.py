"""Index original notebook outputs by their internal marker. Never run Python from an input archive."""
from pathlib import Path, PurePosixPath
import collections,io,zipfile,hashlib,os,json,shutil
import numpy as np,pandas as pd
import apc_guard as ag
from apc_guard import require
BASES=('cervex','evidential','pvt','swin')
RUNS=['CytoMenu_Part1','CytoMenu_Part2']+['CytoBaseline_'+k for k in BASES]
MARKERS={n.lower()+'.txt':n for n in RUNS}
def catalog(inp):
    found=collections.defaultdict(list)
    def index(z,origin,depth=0):
        infos=z.infolist()
        for info in infos:
            path=PurePosixPath(info.filename)
            if path.name.lower() in MARKERS and not info.is_dir() and '__MACOSX' not in path.parts:
                prefix=info.filename[:-len(path.name)]
                names=[i.filename[len(prefix):] for i in infos if i.filename.startswith(prefix) and not i.is_dir()]
                require(len(set(names))==len(names),'Duplicate filenames in '+origin)
                found[MARKERS[path.name.lower()]].append((origin+'!'+prefix,names,lambda n,z=z,p=prefix:z.read(p+n)))
            if depth==0 and path.suffix.lower()=='.zip' and info.file_size<100_000_000 and '__MACOSX' not in path.parts:
                raw=io.BytesIO(z.read(info))
                if zipfile.is_zipfile(raw):index(zipfile.ZipFile(raw),origin+'!'+info.filename,1)
    for root,dirs,files in os.walk(inp):
        for f in files:
            p=Path(root)/f
            if f.lower() in MARKERS:
                r=p.parent;names=[u.relative_to(r).as_posix() for u in r.rglob('*') if u.is_file()]
                found[MARKERS[f.lower()]].append((str(r),names,lambda n,r=r:(r/n).read_bytes()))
            elif f.lower().endswith('.zip') and f.lower() not in ('apcdata.zip','riva_1.0.zip'):
                if zipfile.is_zipfile(p):index(zipfile.ZipFile(p),str(p))
    return found
def safe(n):
    p=PurePosixPath(n)
    return not p.is_absolute() and '..' not in p.parts and '\\' not in n and p.as_posix()==n
def select(found,name,m):
    options=[];reasons=[]
    for origin,names,read in found.get(name,[]):
        try:
            require(all(safe(n) for n in names),'Invalid member path')
            require(read('status.txt').decode().strip()=='COMPLETE','run marked incomplete')
            if name!='CytoMenu_Part1':
                require(ag.STAMP in names and read(ag.STAMP).decode().strip()==ag.digest(m),'wrong or missing v3 split')
            expected=['riva/mixed_cohort.csv','apc/mixed_cohort.csv']
            if name!='CytoMenu_Part1':expected+=['sip/cohort.csv','rivarandom/mixed_cohort.csv']
            require(all(f in names for f in expected),'cohort file missing')
            # The training notebooks hash arrays before writing the final ZIP.
            manifest={}
            if 'manifest.csv' in names:
                table=pd.read_csv(io.BytesIO(read('manifest.csv')))
                manifest=dict(zip(table.file,table.sha256))
            h=hashlib.sha256()
            for f in sorted(n for n in names if n.endswith(('.npz','.json','.csv')) and not n.startswith('code/') and n!='manifest.csv'):
                sha=hashlib.sha256(read(f))
                if f in manifest: require(sha.hexdigest()==manifest[f], 'Changed file '+f)
                h.update(f.encode());h.update(sha.digest())
            options.append((h.hexdigest(),origin,names,read))
        except Exception as e:reasons.append(origin+' ('+str(e)+')')
    for r in reasons:print('Skipped',r,flush=True)
    require(options,name+'.zip missing or unusable. Attach its successful output.'+' '.join(reasons))
    require(len({v[0] for v in options})==1,'Conflicting complete versions of '+name+'. Attach only the intended run.')
    print('Found',name,options[0][1],flush=True)
    return options[0]
def stage(inp,out,m,staging=None):
    found=catalog(inp); chosen={};errors=[];meta=[]
    for name in RUNS:
        try:
            sig,origin,names,read=select(found,name,m)
            chosen[name]=(names,read)
            meta.append(dict(run=name,source=origin,content_sha256=sig))
        except Exception as e:errors.append(str(e))
    if errors:raise ValueError('Input check failed before analysis.\n'+'\n'.join(errors))
    # Use the same marker and split checks as the v3 notebooks, without relying on exact external filenames.
    def resolved(inp,name,required=True):return chosen[name]
    ag.gather(inp,out,m,resolved)
    pd.DataFrame(meta).to_csv(out/'inputs_verified.csv',index=False)
    for d in ['riva','apc','sip','rivarandom']:
        f=d+('/cohort.csv' if d=='sip' else '/mixed_cohort.csv')
        for name,(_,read) in chosen.items():
            if name=='CytoMenu_Part1' and d!='riva':continue
            require(read(f)==(out/f).read_bytes(),name+' has a different '+f)
    for b in BASES:
        names,read=chosen['CytoBaseline_'+b]
        for k in range(3):
            n=f'rivarandom/paper_{b}_{k}.npz'
            ag.store(out,n,read(n))
        for n in ('results.csv','results_by_class.csv'):
            if n in names:ag.store(out,'runs/'+b+'_'+n,read(n))
    validate(out,m)
def validate(out,m):
    frame=lambda d:pd.read_csv(out/d/('cohort.csv' if d=='sip' else 'mixed_cohort.csv'))
    R=frame('riva');A=frame('apc');S=frame('sip');J=frame('all');U=frame('rivarandom')
    ag.match(A,m)
    require(len(R)==15215 and R.patient.nunique()==111 and R.group.nunique()==959,'Wrong RIVA run')
    require(len(S)==4024 and (S.fold>=0).sum()==3652 and (S.fold<0).sum()==372,'Wrong SIPaKMeD split')
    require(len(J)==18794 and list(J.key)==list(R.key)+list(A.key) and list(J.fold)==list(R.fold)+list(A.fold),'Joint cohort mismatch')
    require(list(U.key)==list(R.key) and list(U.y)==list(R.y),'RIVA random keys mismatch')
    log=[]
    def check(f,te,attrs,train=None):
        with np.load(out/f,allow_pickle=False) as z:
            require(np.array_equal(z['keys'].astype(str),te.key.astype(str).to_numpy()),'Wrong key order in '+f)
            for a,shape in attrs.items():
                x=z[a]
                require(x.shape==(len(te),*shape) and np.isfinite(x).all(),f+' invalid '+a)
                if a=='prob':require(np.min(x)>=-1e-6 and np.allclose(x.sum(1),1,atol=.001) and np.array_equal(z['label'],x.argmax(1)),'Invalid probability/label in '+f)
            if train is not None:
                h=hashlib.sha256('|'.join(train.key.astype(str)).encode()).hexdigest()
                if 'trained_on' in z:actual=str(z['trained_on'])
                else:
                    require('paper_' not in f,'Missing baseline training digest in '+f)
                    actual=json.loads((out/f.replace('reader_','sip_inside_' if f.startswith('sip/') else 'mixed_inside_').replace('.npz','.json')).read_text())['keys']
                require(h==actual,'Wrong training cells for '+f)
        log.append(dict(file=f,rows=len(te),training_hash_checked=train is not None))
    for d,t,K in [('riva',R,7),('apc',A,6),('sip',S,5),('rivarandom',U,7),('all',J,7)]:
        t=t[t.fold>=0]
        require(t.key.is_unique and set(t.fold)=={0,1,2} and t.groupby('group').fold.nunique().max()==1,d+' has invalid keys or split')
        if d in ('riva','apc'):require(t.groupby('patient').fold.nunique().max()==1,d+' has overlapping groups')
        for k in range(3):
            tr,te=t[t.fold!=k],t[t.fold==k]; z={'z':(K,)}
            for s in ((42,) if d in ('rivarandom','all') else (42,137,2026)):
                check(f'{d}/reader_{k}_{s}.npz',te,z,tr)
                if d in ('rivarandom','all'):continue
                sub=te
                if d=='riva':
                    g=np.unique(t.group.astype(str)); sub=te[te.group.isin(np.random.default_rng(0).permutation(g)[:int(.4*len(g))])]
                check(f'{d}/parts_{k}_{s}.npz',sub,dict(v=(20,K),area=(4,),**({'true_share':()} if d=='sip' else {})))
                if d=='apc':check(f'apc/from_riva_{k}_{s}.npz',A,{'z':(7,)})
            if d=='all':continue
            for b in BASES:
                attrs=dict(prob=(K,),label=())
                attrs.update(dict(doubt=(),views=(3,)) if b=='evidential' else dict(heat=(4,2),loss=(4,)))
                check(f'{d}/paper_{b}_{k}.npz',te,attrs,tr)
            if d=='rivarandom':continue
            check(f'{d}/probe_{k}.npz',te,z)
            if d=='riva':
                for a in ['cell','plain']:check(f'riva/{a}_{k}_42.npz',te,z)
                check(f'riva/shift_{k}_42.npz',te,dict(z10=(K,),z20=(K,)))
                for a in (['photo','share','twin'] if k==0 else ['photo']): check(f'riva/small_{a}_{k}.npz',te,z)
            if d in ('riva','apc'):
                for j,i in enumerate(x for x in range(3) if x!=k):
                    a=tr[tr.fold==i]
                    check(f'{d}nest{k}/reader_{j}_42.npz',a,z,tr[tr.fold!=i])
                    if d=='riva':check(f'riva/small_photo_{k}{i}.npz',a,z)
    t=frame('known');check('known/parts_0_42.npz',t[t.fold==0],dict(v=(20,5),area=(4,)))
    pd.DataFrame(log).to_csv(out/'prediction_audit.csv',index=False)
    print('PASS •',len(log),'prediction files validated, including',sum(x['training_hash_checked'] for x in log),'training-list checks.',flush=True)
