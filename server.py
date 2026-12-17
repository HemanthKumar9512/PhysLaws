"""Physical-law discovery from video: local web application.   python server.py  ->  http://127.0.0.1:8000"""
import os, sys, json, uuid, time, shutil, threading, traceback, argparse
from concurrent.futures import ThreadPoolExecutor
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import numpy as np
import torch
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from physlaw import pipeline, demos, report
from physlaw.symbolic import SymbolicLaw

JOBS_DIR = os.path.join(ROOT, 'runs', 'jobs')
os.makedirs(JOBS_DIR, exist_ok=True)
app = FastAPI(title='Physical laws from video')
pool = ThreadPoolExecutor(max_workers=1)
JOBS = {}
LOCK = threading.Lock()
# Optional limits for small cloud instances (unset locally = no limit)
MAX_UPLOAD_MB = float(os.environ.get('PHYSLAW_MAX_UPLOAD_MB', 0))
EFFORTS = ['quick', 'standard', 'thorough']
MAX_EFFORT = os.environ.get('PHYSLAW_MAX_EFFORT', 'thorough')
MAX_EFFORT = MAX_EFFORT if MAX_EFFORT in EFFORTS else 'thorough'
# Showcase mode (free hosting too small to train): demos are served from precomputed/ and uploads are disabled.
SHOWCASE = os.environ.get('PHYSLAW_SHOWCASE', '') == '1'
PRECOMP = os.path.join(ROOT, 'precomputed')
REPO_URL = os.environ.get('PHYSLAW_REPO_URL', 'https://github.com/HemanthKumar9512/PhysLaws')


def _job_dir(jid):
    if not jid.replace('-', '').isalnum():
        raise HTTPException(400, 'bad id')
    if jid.startswith('demo-'):                      # precomputed demo result (read-only)
        return os.path.join(PRECOMP, jid[5:])
    return os.path.join(JOBS_DIR, jid)


def _precomputed(key):
    p = os.path.join(PRECOMP, os.path.basename(key), 'job.json')
    return json.load(open(p)) if os.path.exists(p) else None


def _work(jid, path, opts):
    J = JOBS[jid]
    J.update(state='running', started=time.time())
    def prog(p, m):
        J.update(progress=float(p), message=m)
    try:
        R = pipeline.run_job(path, _job_dir(jid), opts, prog, lambda: J.get('cancel', False))
        J.update(state='done', progress=100, message='Done', result=R['summary'])
    except pipeline.Cancelled:
        J.update(state='cancelled', message='Cancelled')
    except Exception as ex:
        traceback.print_exc()
        J.update(state='error', message=str(ex) or ex.__class__.__name__)
    json.dump({k: v for k, v in J.items() if k != 'cancel'}, open(os.path.join(_job_dir(jid), 'job.json'), 'w'), default=str)


@app.get('/api/status')
def status():
    return dict(models=pipeline.available_models(), torch=torch.__version__, cuda=torch.cuda.is_available(),
                showcase=SHOWCASE, repo=REPO_URL,
                demos=[dict(key=k, title=d['title'], blurb=d['blurb'], system=d['system'], url=f'/demo_videos/{k}.mp4') for k, d in demos.DEMOS.items()
                       if os.path.exists(os.path.join(ROOT, 'demo_videos', f'{k}.mp4'))
                       and (not SHOWCASE or os.path.exists(os.path.join(PRECOMP, k, 'job.json')))])


@app.post('/api/jobs')
async def create_job(file: UploadFile = File(None), demo: str = Form(''), mode: str = Form('auto'), effort: str = Form('standard'),
                     metres_per_pixel: float = Form(0), fps: float = Form(0), holdout: float = Form(0.3), n_objects: str = Form('auto')):
    if SHOWCASE:
        J = _precomputed(demo) if demo else None
        if J is None:
            raise HTTPException(403, f'This online showcase only shows the built-in demos. To analyse your own videos, run PhysLaws on your computer: {REPO_URL}')
        return J
    jid = uuid.uuid4().hex[:12]
    d = _job_dir(jid); os.makedirs(d)
    if demo:
        src = os.path.join(ROOT, 'demo_videos', os.path.basename(demo) + '.mp4')
        if not os.path.exists(src): shutil.rmtree(d, ignore_errors=True); raise HTTPException(404, 'unknown demo')
        path, name = os.path.join(d, 'input.mp4'), demo
        shutil.copy(src, path)
    elif file is not None:
        name = os.path.basename(file.filename or 'video')
        path = os.path.join(d, 'input' + (os.path.splitext(name)[1].lower() or '.mp4'))
        size = 0
        with open(path, 'wb') as f:
            while chunk := await file.read(1 << 20):
                size += len(chunk)
                if MAX_UPLOAD_MB and size > MAX_UPLOAD_MB * (1 << 20):
                    f.close(); shutil.rmtree(d, ignore_errors=True)
                    raise HTTPException(413, f'Video is larger than {MAX_UPLOAD_MB:g} MB. Please upload a shorter clip.')
                f.write(chunk)
    else:
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(400, 'Send a video file or choose a demo.')
    if effort not in EFFORTS: effort = 'standard'
    if EFFORTS.index(effort) > EFFORTS.index(MAX_EFFORT): effort = MAX_EFFORT
    opts = dict(mode=mode, effort=effort, metres_per_pixel=metres_per_pixel, fps=fps, holdout=min(max(holdout, 0), 0.5),
                n_objects=n_objects if n_objects in ('1', '2') else 'auto')
    JOBS[jid] = dict(id=jid, name=name, state='queued', progress=0, message='Waiting for a free worker', created=time.time(), input=os.path.basename(path), options=opts)
    pool.submit(_work, jid, path, opts)
    return JOBS[jid]


@app.get('/api/jobs')
def list_jobs():
    if SHOWCASE:
        return [J for k in demos.DEMOS if (J := _precomputed(k))]
    out = []
    for jid in sorted(os.listdir(JOBS_DIR), key=lambda j: -os.path.getmtime(os.path.join(JOBS_DIR, j))):
        if jid in JOBS: out.append({k: v for k, v in JOBS[jid].items() if k != 'cancel'})
        elif os.path.exists(os.path.join(JOBS_DIR, jid, 'job.json')): out.append(json.load(open(os.path.join(JOBS_DIR, jid, 'job.json'))))
    return out[:30]


@app.get('/api/jobs/{jid}')
def get_job(jid: str):
    J = JOBS.get(jid)
    if J is None:
        p = os.path.join(_job_dir(jid), 'job.json')
        if not os.path.exists(p): raise HTTPException(404, 'unknown job')
        J = json.load(open(p))
    out = {k: v for k, v in J.items() if k != 'cancel'}
    rp = os.path.join(_job_dir(jid), 'result.json')
    if J.get('state') == 'done' and os.path.exists(rp):
        out['full'] = json.load(open(rp))
    return out


@app.delete('/api/jobs/{jid}')
def cancel(jid: str):
    if jid in JOBS: JOBS[jid]['cancel'] = True
    return dict(ok=True)


@app.get('/api/jobs/{jid}/report.html')
def get_report(jid: str):
    J = JOBS.get(jid) or (_precomputed(jid[5:]) if jid.startswith('demo-') else None) or {}
    name = J.get('name', 'video')
    return HTMLResponse(report.build(_job_dir(jid), name),
                        headers={'Content-Disposition': f'attachment; filename="physics_report_{jid}.html"'})


@app.get('/files/{jid}/{name}')
def files(jid: str, name: str):
    p = os.path.join(_job_dir(jid), os.path.basename(name))
    if not os.path.exists(p): raise HTTPException(404)
    return FileResponse(p)


@app.post('/api/simulate')
def simulate(body: dict):
    """What-if sandbox: integrate a discovered law from chosen initial conditions."""
    try:
        law = SymbolicLaw.from_json(body['law'])
        x0, v0 = np.array(body['x0'], float), np.array(body['v0'], float)
        n, dt = int(min(body.get('steps', 200), 1000)), float(body.get('dt', 0.1))
        if x0.shape[0] != law.D or v0.shape[0] != law.D: raise ValueError(f'expected {law.D} initial values')
        X, V = law.simulate(x0, v0, n, dt)
        if not np.isfinite(X).all(): raise ValueError('The trajectory diverges.')
        return dict(t=(np.arange(n + 1) * dt).tolist(), X=X.tolist(), V=V.tolist())
    except Exception as ex:
        raise HTTPException(400, str(ex))


@app.get('/api/benchmarks')
def benchmarks():
    p = os.path.join(ROOT, 'benchmarks.json')
    return json.load(open(p)) if os.path.exists(p) else {}


@app.get('/')
def index():
    return FileResponse(os.path.join(ROOT, 'web', 'index.html'))


app.mount('/demo_videos', StaticFiles(directory=os.path.join(ROOT, 'demo_videos')), name='demos')
app.mount('/static', StaticFiles(directory=os.path.join(ROOT, 'web')), name='static')

if __name__ == '__main__':
    import uvicorn, webbrowser
    ap = argparse.ArgumentParser(); ap.add_argument('--host', default='127.0.0.1'); ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--threads', type=int, default=0); ap.add_argument('--no-browser', action='store_true')
    a = ap.parse_args()
    torch.set_num_threads(a.threads or max(1, (os.cpu_count() or 2) - 1))
    if not a.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(f'http://{a.host}:{a.port}')).start()
    uvicorn.run(app, host=a.host, port=a.port, log_level='warning')
