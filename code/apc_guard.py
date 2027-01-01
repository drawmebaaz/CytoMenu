"""APCData v3. The legacy column 'patient' below stores a splitting unit, never a verified patient ID."""
from pathlib import Path
import hashlib, re, io, json, zipfile
import numpy as np
import pandas as pd
FILE='APC_Folds_v3.csv'
LABELS=['ASC-H','ASC-US','HSIL','LSIL','Negative for intraepithelial lesion','SCC']
COUNTS=[178,336,419,444,2076,126]
def require(cond, why):
    if not cond: raise ValueError(why)
def inferred(s):
    # Same parsing rule as the supplied Part 2, with a prefix to avoid numeric coercion.
    s=re.sub(r'\(\d+\)\s*$', '', re.sub(r'^\s*\d+(?=\s*\D)', '', s))
    nums=re.findall(r'\d+',s); nums=[x for x in nums if len(x)>=3] or nums
    if re.search('image|img|foto|photo',s,re.I) or not nums: return 'unknown'
    return 'proxy_'+(nums[0].lstrip('0') or '0')
def base(t):
    a=t[['group','label']].copy().reset_index(drop=True)
    require(a.notna().all().all() and a.group.nunique()==425 and len(a)==3579,'Expected 425 photos and 3,579 rows, matching the Part 2 log.')
    require(a.label.value_counts().to_dict()==dict(zip(LABELS,COUNTS)),'Label totals differ from the supplied run. Check annotation version.')
    a.insert(0,'key',[f'a{i:05d}' for i in range(len(a))])
    if 'key' in t: require(list(t.key)==list(a.key),'Cell order differs.')
    a['y']=a.label.map(dict(zip(LABELS,range(6))))
    if 'key' in t and 'y' in t: require(list(t.y)==list(a.y),'Label codes differ.')
    return a
def validate(m):
    b=base(m)
    require(m.patient.notna().all() and m.patient.str.strip().ne('').all(),'Missing grouping unit')
    require(m.groupby('group').patient.nunique().max()==1 and m.groupby('patient').fold.nunique().max()==1,'Photo or grouping unit crosses folds.')
    require(set(m.fold)=={0,1,2} and m.groupby('fold').label.nunique().min()==6,'Each of three folds must contain all six labels.')
    if set(m.source)=={'filename'}:
        require(m.patient.equals(m.group.map(inferred)),'Filename groups changed.')
        require(m.patient.nunique()==82 and m[m.patient=='unknown'].group.nunique()==4,'Unexpected filename parsing. Review the photo list.')
    else:
        require(set(m.source)=={'study_map'} and m.patient.nunique()==73,'Expected an independently verified mapping to 73 studies.')
    return m
def describe(m):
    print('Grouping source:',m.source.iloc[0], '| units:',m.patient.nunique())
    print(pd.crosstab(m.fold,m.label).to_string())
    print(m.groupby('fold').agg(cells=('key','size'),photos=('group','nunique'),units=('patient','nunique')).to_string())
def digest(m):
    cols=['key','group','label','y','patient','fold','source']
    return hashlib.sha256(m[cols].to_csv(index=False,lineterminator='\n').encode()).hexdigest()
def load(inp=None):
    import gzip,base64
    raw=gzip.decompress(base64.b64decode(LOCKED))
    require(hashlib.sha256(raw).hexdigest()==HASH,'Corrupt built-in APC fold table.')
    m=validate(pd.read_csv(io.BytesIO(raw),dtype={'patient':str,'group':str}))
    require(m.loc[m.patient.isin(['proxy_29728','proxy_329728']),'fold'].nunique()==1,'Ambiguous filename pair split.')
    print('APC split SHA256',digest(m),flush=True)
    return m
def apply(t,inp):
    m=load(inp)
    require(base(t).equals(base(m)),'APC cell identity, label or ordering differs from the shared split.')
    t=t.copy(); t['patient']=m.patient.to_numpy(); t['fold']=m.fold.to_numpy()
    describe(m)
    print('PASS: 0 overlapping grouping units. No photograph fallback.',flush=True)
    return t
def inner(w,tr,seed):
    units=w.table.patient.astype(str).to_numpy()[tr]
    for i in range(200):
        g=np.random.default_rng(seed+1000*i).permutation(np.unique(units))
        v=np.isin(units,g[:max(1,len(g)//5)])
        if v.any() and len(np.unique(w.Y[tr[~v]]))==w.NC: return tr[~v],tr[v]
    raise RuntimeError('No class-complete training subset for grouped internal validation.')

def open_run(inp,name,required=True):
    files=list(Path(inp).rglob(name+'.zip'))
    roots=[p.parent for p in Path(inp).rglob(name.lower()+'.txt')]
    candidates=files+roots
    require(len(candidates)<=1, f'Multiple copies of {name}. Attach only the latest one.')
    if not candidates:
        require(not required,'Missing '+name+'.zip. Add the output of that run.')
        return None
    p=candidates[0]
    if p.is_file():
        z=zipfile.ZipFile(p)
        names=[n for n in z.namelist() if not n.endswith('/')]
        read=z.read
    else:
        names=[f.relative_to(p).as_posix() for f in p.rglob('*') if f.is_file()]
        read=lambda n:(p/n).read_bytes()
    require(len(names)==len(set(names)) and all(not Path(n).is_absolute() and '..' not in Path(n).parts and '\\' not in n for n in names),'Unsafe or duplicate archive entries.')
    require(name.lower()+'.txt' in names,'Wrong archive layout for '+name)
    print('Found',name,p,flush=True)
    return names,read

def store(out,n,b):
    f=out/n; f.parent.mkdir(exist_ok=True,parents=True); f.write_bytes(b)

STAMP='apc_v3_digest.txt'
def affected(n):
    d=Path(n).parts[0]
    return d in ('apc','all') or d.startswith('apcnest') or (n.endswith('.ok') and any(a in ('apc','all') or a.startswith('apcnest') for a in n[:-3].split('-')))
def carry(inp,out,name,m):
    # Only the latest run for this notebook can contribute. Ignore every legacy APC-related file and job marker.
    prev=open_run(inp,name,required=name!='CytoBaseline_swin')
    stamp=digest(m)
    if prev:
        names,read=prev
        same=STAMP in names and read(STAMP).decode().strip()==stamp
        if 'apc/mixed_cohort.csv' in names:
            old=pd.read_csv(io.BytesIO(read('apc/mixed_cohort.csv')),dtype={'patient':str})
            require(base(old).equals(base(m)),'Previous APC cell IDs, photos or labels differ.')
            if same: match(old,m)
        elif same: same=False
        count=0
        for n in names:
            if n.endswith('.ok') and not n.startswith(('prep-','fit-','mask-','cache-')): pass
            elif '/' in n and n.split('/')[0] in ('riva','rivarandom','sip','apc','all','apcnest0','apcnest1','apcnest2') and n.endswith(('.npz','.json','.csv','.txt')): pass
            else: continue
            if not same and affected(n): continue
            store(out,n,read(n));count+=1
        for n in ('run_log.txt','environment.txt','status.txt'):
            if n in names: store(out,'prior_'+n,read(n))
        print('Restored',count,'files.', 'Same locked split.' if same else 'Discarded previous APCData, nested and joint jobs.',flush=True)
    else:print('Swin starts from scratch.')
    store(out,STAMP,stamp.encode())

def match(t,m):
    require(base(t).equals(base(m)) and list(t.fold)==list(m.fold) and list(t.patient.astype(str))==list(m.patient),'APCData cohort differs from the shared folds.')
def check_predictions(read,m,method):
    def keys(t):return t.key.astype(str).to_numpy()
    def train_hash(t):return hashlib.sha256('|'.join(keys(t)).encode()).hexdigest()
    def check(f,t,trained=None):
        with np.load(io.BytesIO(read(f)),allow_pickle=False) as z:
            require(np.array_equal(z['keys'].astype(str),keys(t)),'Wrong prediction IDs: '+f)
            if trained is not None: require(str(z['trained_on'])==train_hash(trained),'Training mismatch: '+f)
    def reader(d,k,s,tr,te,parts=False):
        require(json.loads(read(f'{d}/mixed_inside_{k}_{s}.json'))['keys']==train_hash(tr),'Wrong training set: '+d)
        check(f'{d}/reader_{k}_{s}.npz',te)
        if parts: check(f'{d}/parts_{k}_{s}.npz',te)
    if method=='part2':
        pool=pd.read_csv(io.BytesIO(read('all/mixed_cohort.csv')))
        sub=pool[pool.data=='apc']
        require(list(sub.key)==list(m.key) and list(sub.fold)==list(m.fold) and list(sub.group)==list('apc_'+m.group),'Wrong APC rows in joint model.')
    for k in range(3):
        te=m[m.fold==k]; tr=m[m.fold!=k]
        if method=='part1':
            for s in (42,137,2026): check(f'apc/from_riva_{k}_{s}.npz',m)
        elif method=='part2':
            for s in (42,137,2026):reader('apc',k,s,tr,te,True)
            check(f'apc/probe_{k}.npz',te)
            others=[i for i in range(3) if i!=k]
            for j,i in enumerate(others):reader('apcnest'+str(k),j,42,tr[tr.fold!=i],tr[tr.fold==i])
            reader('all',k,42,pool[pool.fold!=k],pool[pool.fold==k])
        else:check(f'apc/paper_{method}_{k}.npz',te,tr)
def gather(inp,out,m):
    for method in ('part1','part2','cervex','evidential','pvt','swin'):
        name='CytoMenu_Part'+method[-1] if method.startswith('part') else 'CytoBaseline_'+method
        names,read=open_run(inp,name)
        require(read('status.txt').decode().strip()=='COMPLETE',name+' is incomplete.')
        t=pd.read_csv(io.BytesIO(read('apc/mixed_cohort.csv')),dtype={'patient':str})
        if method=='part1':require(base(t).equals(base(m)),'Part 1 cell identity mismatch.')
        else:
            require(STAMP in names and read(STAMP).decode().strip()==digest(m),name+' uses legacy or different folds.')
            match(t,m)
        check_predictions(read,m,method)
        for n in names:
            if n in ('run_log.txt','environment.txt','manifest.csv'):store(out,'runs/'+name+'_'+n,read(n))
            if method.startswith('part'):
                if n.count('/')==1 and not n.startswith(('code/','explain/','paper/')) or n=='speed.json' or n.endswith('.ok'):
                    if method=='part1' and n.startswith('apc/') and not n.startswith('apc/from_riva_'):continue
                    store(out,n,read(n))
            elif Path(n).name.startswith('paper_'+method+'_') and Path(n).parent.name in ('riva','apc','sip'):store(out,n,read(n))
        print('Verified',name,flush=True)
    store(out,STAMP,digest(m).encode())
    m.to_csv(out/'apc'/FILE,index=False)

HASH='6f80028d5bf5b9da71635b58f0f69b39d952e5903b845b60c8f6755505ccaf27'
LOCKED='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'
