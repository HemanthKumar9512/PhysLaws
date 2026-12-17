"""Precompute results for the built-in demo videos, for the hosted showcase (PHYSLAW_SHOWCASE=1).

    python scripts/build_showcase.py [--effort standard] [demo ...]

Writes precomputed/<demo>/ (result.json, figures, job.json). Commit that folder; the server
then serves those results instantly instead of training on a small cloud instance.
"""
import os, sys, json, time, shutil, argparse
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import torch
from physlaw import pipeline, demos

ap = argparse.ArgumentParser()
ap.add_argument('demos', nargs='*')
ap.add_argument('--effort', default='standard', choices=['quick', 'standard', 'thorough'])
a = ap.parse_args()
torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))

for key in a.demos or list(demos.DEMOS):
    src = os.path.join(ROOT, 'demo_videos', f'{key}.mp4')
    if not os.path.exists(src):
        print('skip (no video):', key); continue
    out = os.path.join(ROOT, 'precomputed', key)
    shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
    opts = dict(mode='auto', effort=a.effort, metres_per_pixel=0, fps=0, holdout=0.3, n_objects='auto')
    t0 = time.time()
    print(f'{key}: running ({a.effort})...', flush=True)
    R = pipeline.run_job(src, out, opts)
    for f in os.listdir(out):                       # the demo video itself is served from demo_videos/
        if f.startswith('input.'): os.remove(os.path.join(out, f))
    job = dict(id=f'demo-{key}', name=key, state='done', progress=100, message='Done', created=t0, started=t0,
               input=None, options=opts, result=R['summary'], precomputed=True)
    json.dump(job, open(os.path.join(out, 'job.json'), 'w'), default=str)
    print(f'{key}: done in {time.time() - t0:.0f}s  ->  {R["summary"]["headline"]}', flush=True)
