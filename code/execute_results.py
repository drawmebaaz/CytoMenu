"""One CPU run. All training decisions stay in the original CytoMenu modules."""
from pathlib import Path
import os, sys, time, hashlib, json, shutil, subprocess, tempfile, zipfile, traceback, csv, importlib.metadata as md
ROOT=Path.cwd().resolve()
INP=Path('/kaggle/input')
NAME='CytoMenu_Results'
TMP=Path(tempfile.mkdtemp(prefix='results_',dir='/kaggle/temp' if Path('/kaggle/temp').is_dir() else None))
OUT=TMP/NAME
OUT.mkdir()
START=time.time()
LOG=(OUT/'run_log.txt').open('w',encoding='utf8')
def say(*items):
    msg=' '.join(str(s) for s in items)
    print(msg,flush=True);print(msg,file=LOG,flush=True)
def run(script,*args):
    env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2',CP_THREADS='2',MPLBACKEND='Agg',CUDA_VISIBLE_DEVICES='',PYTHONUNBUFFERED='1')
    child=subprocess.Popen([sys.executable,'-u',str(ROOT/script),str(TMP/'run.json'),*map(str,args)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=env,text=True,errors='replace')
    for line in child.stdout:say(line.rstrip())
    return child.wait()
def archive(status):
    import hashlib
    (OUT/'status.txt').write_text(status)
    target=ROOT/(NAME+('.zip' if status=='COMPLETE' else '_INCOMPLETE.zip'))
    paths=[p for p in sorted(OUT.rglob('*')) if p.is_file() and p.suffix in {'.csv','.py','.npz','.pdf','.png','.json','.txt','.tex','.ok'} and p.name!='manifest.csv']
    with open(OUT/'manifest.csv','w',newline='') as h:
        w=csv.writer(h);w.writerow(['file','bytes','sha256'])
        for p in paths:w.writerow([p.relative_to(OUT).as_posix(),p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest()])
    tmp=target.with_suffix('.partial')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in paths+[OUT/'manifest.csv']:z.write(p,p.relative_to(OUT))
    with zipfile.ZipFile(tmp) as z:
        bad=z.testzip()
        if bad or z.read('status.txt').decode()!=status:raise IOError('Output ZIP verification failed: '+str(bad))
    tmp.replace(target)
    print(target,'|',round(target.stat().st_size/1e6,1),'MB |',status,flush=True)
def check_final():
    files=['results_ledger.csv','verdict.txt','leakage_check.csv','worked_calculations.txt','experiments.csv','paper/numbers.tex','paper/tab_general.tex','paper/tab_missing.tex','paper/tab_together.tex','paper/tab_explain.tex','paper/tab_named.tex','final_riva_to_apc.npz','prediction_audit.csv','inputs_verified.csv']
    for d in ('riva','apc','sip'):
        files += [f'paper/tab_direct_{d}.tex',f'paper/fig_cards_{d}.pdf',f'explain/every_cell_{d}.csv',f'explain/look_alikes_{d}.csv',f'explain/cards_{d}.png']
        if d!='sip':files += [f'final_{d}.npz',f'missing_{d}.npz',f'paper/tab_rule_{d}.tex']
    for n in files:ag.require((OUT/n).is_file() and (OUT/n).stat().st_size>0,'Missing output '+n)
    for d in ('riva','apc','sip'):
        for b in ('cervex','evidential','pvt','swin'):
            ag.require((OUT/d/f'paper_{b}_0.npz').exists(),'Missing comparison '+b)
        ag.require(r'\pending' not in (OUT/'paper'/f'tab_direct_{d}.tex').read_text(),'Incomplete model comparison '+d)
        z=pd.read_csv(OUT/'explain'/f'every_cell_{d}.csv')
        ag.require(z.cell.is_unique and len(z)==dict(riva=6048,apc=3579,sip=3652)[d],'Unexpected explanation coverage for '+d)
    for d in ('riva','apc'):
        with np.load(OUT/f'final_{d}.npz') as z:
            for field in ['reader','cytomenu']:
                a=z[field];ag.require(np.isfinite(a).all() and np.allclose(a.sum(1),1,atol=1e-5),'Invalid '+field+' '+d)
    checks=pd.read_csv(OUT/'leakage_check.csv')
    ag.require(not (checks.result=='LOOK HERE').any(),'Check leakage_check.csv for a failed integrity check')
    if (checks.result!='PASS').any():say('Review flagged image similarities in leakage_check.csv.')
    for n in ['tab_general','tab_together','tab_named']:
        ag.require(r'\pending' not in (OUT/'paper'/(n+'.tex')).read_text(),'Unfilled table '+n)
    pending=[x for x in (OUT/'paper/numbers.tex').read_text().splitlines() if r'\pending' in x]
    (OUT/'review_notes.txt').write_text('APCData uses filename groups, not verified study IDs. SCC support per fold is 118, 1 and 7.\nRIVA region explanations cover a fixed subset of 6,048 cells.\nCheck leakage_check.csv for look-alikes. COMPLETE indicates execution, independent of the model verdict.\nMacros pending (some experiments have one seed or an empty subgroup)\n'+'\n'.join(pending))
    audit=json.loads((OUT/'sip/visual_audit.json').read_text())
    ag.require(audit['original_bmp_verified']==4024 and audit['development']==3652, 'Incorrect SIPaKMeD visual audit')
    with (OUT/'review_notes.txt').open('a') as notes:
        notes.write('\n\nSIPaKMeD image audit\n'+'\n'.join(audit['notes'])+'\n')
    if audit['different']:say('Review sip/visual_audit.json for rebuilt image differences:',audit['different'])
    say('Verified all main outputs. Pending optional macros:',len(pending))
def prepare():
    sip=False
    for root,dirs,files in os.walk(INP):
        if Path(root).name.lower()=='cropped' and any(f.lower().endswith('.bmp') for f in files):sip=True;break
    ag.require(sip,'SIPaKMeD input missing. Attach the same dataset with cropped BMP and DAT files as in Part 2.')
    initial={d:(OUT/d/('cohort.csv' if d=='sip' else 'mixed_cohort.csv')).read_bytes() for d in ('riva','apc','sip')}
    side=json.loads((OUT/'apc/crop.json').read_text())['side']
    for d in ('riva','apc','sip'):
        (OUT/f'prep-{d}.ok').unlink(missing_ok=True)
        say('Preparing',d,'images for cards and look-alike checks.')
        for attempt in range(2):
            lock=TMP/f'locks_{d}_{attempt}';lock.mkdir()
            code=run('sip_visuals.py') if d=='sip' else run('jobs.py',lock,'prep-'+d)
            if code==0 and (OUT/f'prep-{d}.ok').exists():break
            say('Image preparation failed for',d,'attempt',attempt+1)
        else:raise RuntimeError('Image preparation failed for '+d+'. See run_log.txt. Check Get_Data and SIPaKMeD inputs.')
        path=OUT/d/('cohort.csv' if d=='sip' else 'mixed_cohort.csv')
        pd.testing.assert_frame_equal(pd.read_csv(io.BytesIO(initial[d])),pd.read_csv(path),check_dtype=False)
        if d=='apc':ag.require(side==json.loads((OUT/'apc/crop.json').read_text())['side'],'APC crop scale mismatch')
        ag.require((OUT/d/('rgb.npy' if d=='sip' else 'mixed_rgb.npy')).is_file(),'No RGB cells for '+d)
    ag.match(pd.read_csv(OUT/'apc/mixed_cohort.csv',dtype={'patient':str}),locked)
if __name__=='__main__':
    import io
    status='NOT COMPLETE'
    try:
        import apc_guard as ag, discovery, numpy as np, pandas as pd
        say('1/4 • Checking saved outputs, folds, IDs and training lists')
        locked=ag.load();discovery.stage(INP,OUT,locked,None)
        import sip_visuals
        sip_visuals.verify_table(OUT/'sip',ROOT/'sip_cells.csv')
        say('All six inputs and the SIPaKMeD cohort verified.')
        (OUT/'code').mkdir()
        for n in ('apc_guard.py','discovery.py','execute_results.py','cytomenu.py','cells.py','jobs.py','sip_visuals.py','cytoio_worker.py','evidence.py','explain.py','stability.py','riva_cells.csv','riva_labels.csv','sip_cells.csv','riva_files.csv'):
            shutil.copy(ROOT/n,OUT/'code'/n)
        cfg=dict(out=str(OUT),input=str(INP),here=str(ROOT),tmp=str(TMP),mode='full',unicas='',sip='',meta='',old372='',batch=32,deadline=START+3600*10.7,mixed_root='',resnet=False,rn_file='',baselines=[])
        (TMP/'run.json').write_text(json.dumps(cfg))
        env=subprocess.check_output([sys.executable,'-c','import sys,numpy,pandas,torch,scipy,sklearn,matplotlib,cv2; print(sys.version); [print(m.__name__,m.__version__) for m in (numpy,pandas,torch,scipy,sklearn,matplotlib,cv2)]'],text=True)
        (OUT/'environment.txt').write_text(env);say(env)
        say('2/4 • Matching original images to saved prediction rows')
        prepare()
        say('3/4 • Computing full experiments, tables, stability and explanations')
        if run('evidence.py'):raise RuntimeError('Analysis stopped. The previous lines identify the stage.')
        say('4/4 • Checking results before saving')
        check_final()
        status='COMPLETE'
    except Exception:
        say(traceback.format_exc())
        say('NOT COMPLETE. Read the error above. The diagnostic ZIP contains the log and any intermediate outputs.')
    finally:
        say('Elapsed minutes:',round((time.time()-START)/60,1)); LOG.close();archive(status)
        shutil.rmtree(TMP,ignore_errors=True)
