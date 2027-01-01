"""Downloads RIVA and APCData once, checks that they can be read, and tries out the preparation that the other notebooks use. Needs no graphics card."""
import sys as _s, faulthandler as _f
_f.enable()                                                  # a crash of a library is reported with the line where it happened
for _m in ('pyarrow', 'bottleneck', 'numexpr'):              # optional compiled helpers of pandas, which can crash Python if their versions do not fit. Nothing here needs them
    if _m not in _s.modules: _s.modules[_m] = None
import pandas as _p                                          # pandas looks for them only while it is loaded. After that they are visible again for other libraries
for _m in ('pyarrow', 'bottleneck', 'numexpr'):
    if _s.modules.get(_m, 0) is None: del _s.modules[_m]
import sys, json, time, zipfile, shutil, os, signal, subprocess, importlib.util
from pathlib import Path
HERE = Path('.').resolve(); KAGGLE = Path('/kaggle').is_dir(); TMP = Path('/kaggle/temp/get' if KAGGLE else '.get_temp').resolve(); TMP.mkdir(parents=True, exist_ok=True); INPUT = os.environ.get('GET_INPUT', '/kaggle/input')
NAMES = ['ASC-H', 'ASC-US', 'HSIL', 'LSIL', 'Negative for intraepithelial lesion', 'SCC']
def config(name, inp, out): (TMP / name).write_text(json.dumps(dict(out=str(out), here=str(HERE), input=str(inp), tmp=str(TMP), mode='full', deadline=9e18, unicas='', sip='', meta='', old372='', batch=32, mixed_root='', resnet=False, rn_file='', baselines=[]))); return str(TMP / name)

def one(part):
    """Runs in a process of its own, so that a crash cannot take the other part with it."""
    sys.argv = ['jobs.py', config('run.json', INPUT, TMP)]; sys.path.insert(0, str(HERE)); import pandas as pd, jobs, cells
    keep = lambda p: p if p.parent == HERE else Path(shutil.copy(p, HERE / p.name))
    if part == 'APCData':
        z = keep(jobs.fetch(jobs.APC_URL, HERE / 'apcdata.zip', None, 4, 'APCData', 'Download it from https://data.mendeley.com/datasets/ytd568rh3p/1 on your computer, add it as an input under the name apcdata.zip and run again.')); q = jobs.unpack_apc(z, TMP / 'apc'); t = cells.apc_cells(q / 'APCData_points', NAMES); print('APCData', len(t), 'cells', t.group.nunique(), 'photographs'); print(t.label.value_counts().to_string()); print(pd.crosstab(t.fold, t.label).to_string())
    else:
        p = keep(jobs.fetch('https://zenodo.org/records/17288879/files/riva_1.0.zip?download=1', HERE / 'riva_1.0.zip', jobs.RIVA_MD5)); t, _, ties = cells.riva_cells(HERE); have = {Path(n).name for n in zipfile.ZipFile(p).namelist()}; assert set(t.photo) <= have, 'photographs are missing in the RIVA file'; print('RIVA', len(t), 'cells', t.photo.nunique(), 'photographs', t.patient.nunique(), 'patients', ties, 'ties left out')

def run(title, command):
    print(f'\n##### {title}', flush=True); t = time.time(); p = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace', env=dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONUNBUFFERED='1', OMP_NUM_THREADS='2'))
    for l in p.stdout: print(l, end='', flush=True)
    c = p.wait(); why = '' if c >= 0 else f' (signal {signal.Signals(-c).name}: ' + ('stopped from outside, often because the memory is full' if c == -9 else 'a library crashed. The lines above say where') + ')'
    print(f'OK, {title}: {(time.time() - t) / 60:.1f} min' if c == 0 else f'!!! {title} did not finish: code {c}{why}', flush=True); return c == 0

if __name__ == '__main__':
    if len(sys.argv) > 1: one(sys.argv[1]); sys.exit()
    for m, p in (('timm', 'timm'), ('cv2', 'opencv-python-headless'), ('sklearn', 'scikit-learn')):
        if not importlib.util.find_spec(m): subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', p])
    from importlib.metadata import version, PackageNotFoundError
    def v(n):
        try: return n + ' ' + version(n)
        except PackageNotFoundError: return n + ' missing'
    print('python', sys.version.split()[0], '|', ' | '.join(v(n) for n in ('numpy', 'pandas', 'pyarrow', 'scipy', 'scikit-learn', 'torch', 'timm')), flush=True)
    bad = [n for n in ('APCData', 'RIVA') if not run(n, [sys.executable, '-u', 'get_data.py', n])]
    if not bad:                                              # the same step that the other notebooks do first. An error shows here and costs no GPU time
        out = TMP / 'try'; out.mkdir(exist_ok=True); lock = TMP / 'lock'; lock.mkdir(exist_ok=True); c = config('try.json', HERE, out)
        for n in ('riva', 'apc'):
            if not run(f'Trial of the preparation: {n}', [sys.executable, '-u', 'jobs.py', c, str(lock), f'prep-{n}']): bad.append(f'preparation of {n}')
    for p in HERE.glob('*.part'): p.unlink()
    shutil.rmtree(TMP, ignore_errors=True)
    print('\n' + ('ALL DATA READY. Add the output of this notebook as an input to the other notebooks.' if not bad else 'NOT READY: ' + ', '.join(bad) + '. Send me this log.'), flush=True); sys.exit(bool(bad))