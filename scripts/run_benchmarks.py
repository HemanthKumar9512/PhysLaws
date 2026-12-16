"""Measure the app on its own demo videos (ground truth known), a noise sweep, and black-box baselines.
Resumable: results are cached in runs/bench/*.json.   usage: python scripts/run_benchmarks.py [--effort standard] [--threads 2] [--only laws,noise,baselines]"""
import sys, os, json, time, argparse, shutil
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np, torch
from physlaw import pipeline, demos, core as pl, ingest as ig
ap = argparse.ArgumentParser(); ap.add_argument('--effort', default='standard'); ap.add_argument('--threads', type=int, default=2); ap.add_argument('--only', default='laws,noise,baselines')
ap.add_argument('--budget', type=float, default=1e9, help='stop after this many seconds (resume later)')
a = ap.parse_args(); torch.set_num_threads(a.threads)
B = os.path.join(ROOT, 'runs', 'bench'); os.makedirs(B, exist_ok=True)
T0 = time.time()
def cached(name, fn):
    p = os.path.join(B, name + '.json')
    if os.path.exists(p): return json.load(open(p))
    if time.time() - T0 > a.budget: raise SystemExit('budget reached; run again to continue')
    r = pipeline.jsonable(fn()); json.dump(r, open(p, 'w')); return r

# --- truth in pixel units for the 256-px demo camera
def truth(key):
    d = demos.DEMOS[key]; s = pl.SYSTEMS[d['system']]; px = 256 / (2 * s.extent)
    if d['system'] == 'pendulum': return {('sin(q1)', 0): -pl.G_PEND}
    if d['system'] == 'spring': return {('q1', 0): -pl.K_SPR}
    if d['system'] == 'damped_spring': return {('q1', 0): -pl.K_DAMP, ('v1', 0): -pl.C_DAMP}
    if d['system'] == 'kepler': return {('q1/r1^3', 0): -pl.MU_KEP * px ** 3, ('q2/r1^3', 1): -pl.MU_KEP * px ** 3}
    return {('d1_12/r_12^3', 0): -pl.M2 * px ** 3, ('d2_12/r_12^3', 1): -pl.M2 * px ** 3, ('d1_12/r_12^3', 2): pl.M1 * px ** 3, ('d2_12/r_12^3', 3): pl.M1 * px ** 3}

def _score(terms, tr):
    exact = set(terms) == set(tr)
    errs = [abs(terms[k] - tr[k]) / abs(tr[k]) * 100 for k in tr if k in terms]
    return exact, (float(np.mean(errs)) if errs else None)

def score(R, tr, which='neural'):
    src = R['equation']['neural']['terms'] if which == 'neural' else R['equation']['final']['terms']
    terms = {(n, k): c for n, k, c in src}
    best = _score(terms, tr)
    if R['coords']['kind'] == 'xy2':                       # the tracker may list the two bodies in either order
        px = 256 / (2 * pl.SYSTEMS['twobody'].extent)
        sw = {('d1_12/r_12^3', 0): -pl.M1 * px ** 3, ('d2_12/r_12^3', 1): -pl.M1 * px ** 3, ('d1_12/r_12^3', 2): pl.M2 * px ** 3, ('d2_12/r_12^3', 3): pl.M2 * px ** 3}
        alt = _score(terms, sw)
        if alt[1] is not None and (best[1] is None or alt[1] < best[1]): best = alt
    return best

def run_demo(key, effort, tag=None, video=None):
    out = os.path.join(B, 'job_' + (tag or key))
    R = pipeline.run_job(video or os.path.join(ROOT, 'demo_videos', key + '.mp4'), out, dict(mode='scratch', effort=effort))
    return R

def laws():
    rows = []
    for key in demos.DEMOS:
        R = cached(f'law_{key}_{a.effort}', lambda: run_demo(key, a.effort))
        tr = truth(key)
        ex_n, er_n = score(R, tr, 'neural'); ex_c, er_c = score(R, tr, 'final')
        eq = '; '.join(e['lhs'] + ' = ' + e['rhs'] for e in R['equation']['final']['eqs'])
        rows.append(dict(system=demos.DEMOS[key]['title'], law=eq, exact=ex_c, coef_err_pct=er_c, exact_neural=ex_n, coef_err_neural=er_n, r2=R['latent']['r2_vs_tracking'],
                         forecast=(R.get('forecast') or {}).get('law_mean'), forecast_baseline=min((R.get('forecast') or {}).get('cv_mean', np.nan), (R.get('forecast') or {}).get('poly_mean', np.nan)), forecast_mlp=(R.get('forecast') or {}).get('mlp_mean'),
                         ssim=(R.get('pixels') or {}).get('ssim'), seconds=R['elapsed_s'], symmetry=[s['holds'] for s in R['symmetry']]))
    return rows

def noise():
    import imageio
    rows = []
    src = os.path.join(ROOT, 'demo_videos', 'pendulum.mp4')
    for sg in (0, 10, 25, 50):
        def job():
            p = os.path.join(B, f'pend_noise{sg}.mp4')
            fr = np.array(imageio.mimread(src, memtest=False)); rng = np.random.default_rng(0)
            fr = np.clip(fr.astype(np.float32) + rng.normal(0, sg, fr.shape), 0, 255).astype(np.uint8)
            imageio.mimwrite(p, list(fr), fps=30, codec='libx264', quality=10, macro_block_size=1, pixelformat='yuv420p')
            return run_demo('pendulum', a.effort, f'noise{sg}', p)
        R = cached(f'noise_{sg}_{a.effort}', job)
        tr = {('sin(q1)', 0): -pl.G_PEND}
        ex_n, er_n = score(R, tr, 'neural'); ex_c, er_c = score(R, tr, 'final')
        rows.append({'pixel noise sigma (of 255)': sg, 'final law: exact terms': ex_c, 'final law: g error %': er_c, 'neural alone: exact terms': ex_n, 'neural alone: g error %': er_n})
    return rows

def baselines():
    sysm = pl.SYSTEMS['pendulum']; cfg = pl.default_cfg('FAST'); cfg.update(steps=900, B=48, n_train=120, n_val=24, n_ext=24, n_eval=24, log_every=10 ** 6)
    data = pl.make_dataset(sysm, cfg['n_train'], cfg['n_val'], cfg['n_ext'], seed=0)
    rows = []
    for kind, label in (('law', 'Symbolic law (this project)'), ('node', 'Neural ODE (black box)'), ('hnn', 'Hamiltonian NN')):
        def job():
            net = pl.train_net(sysm, data, cfg, kind=kind, verbose=False, tag=kind)
            ev = pl.evaluate(net, data['ext'], cfg['n_eval'])
            dv = pl.dynamics_error(net, sysm, data['val'], data['ext'], cfg['n_eval'])
            dn = pl.dynamics_error(net, sysm, data['val'], data['val'], cfg['n_eval'])
            return dict(model=label, params=sum(p.numel() for p in net.dyn.parameters()), in_range=dn and dn['rel_long'], out_of_range=dv and dv['rel_long'], ssim_out=ev.get('ssim'), time=net.train_time)
        r = cached(f'base_{kind}', job); rows.append({'Model': r['model'], 'Parameters': r['params'], 'Error, motion like training': round(r['in_range'], 3), 'Error, larger swings than training': round(r['out_of_range'], 3), 'Train time (s)': round(r['time'])})
    return rows

def extrap():
    """Train on a small-amplitude / near-circular motion, test on a motion the training data never visited.
    Uses simulated coordinates (the video->coordinates step is benchmarked above), same data for law and black box."""
    from physlaw import analysis as an
    rows = []
    def run(name, sysm, q0, v0, q1, v1, kind, n=100):
        def job():
            dt = 0.1; acc = sysm.accel
            def traj(q, v):
                Q = [q[0].copy()]
                for _ in range(n):
                    for _ in range(20): q, v = pl._rk4_np(acc, q, v, dt / 20)
                    Q.append(q[0].copy())
                return np.array(Q)
            Xtr, Xte = traj(np.array([q0], float), np.array([v0], float)), traj(np.array([q1], float), np.array([v1], float))
            k0 = 70
            lib = pl.Library(sysm.lib, sysm.n_obj, sysm.od); allowed = pl.allowed_features(lib, sysm.sym).numpy().astype(bool)
            cl = an.classical_fit(sysm.lib, sysm.n_obj, sysm.od, allowed, Xtr[:k0], dt, kind, n_boot=5)
            from physlaw.pipeline import _mlp_forecast
            Vte, _ = an.kin(Xte, dt)
            Xs, _ = cl['law'].simulate(Xte[0], Vte[0], n, dt)
            sd = Xte.std(0).mean()
            # the black box is trained on the training trajectory only (all 100 steps), then asked about the new motion
            Xtr_mlp = np.vstack([Xtr, Xte[:1]]); mp = _mlp_forecast(Xtr, dt, len(Xtr) - 1, 0) if False else None
            import physlaw.pipeline as P
            Xcat = np.vstack([Xtr, Xte]); mp = P._mlp_forecast(Xcat, dt, len(Xtr) + 0, n - 1, steps=1500) if False else None
            # simple route: train the MLP on Xtr, integrate from the test start
            torch_mlp = P._mlp_train_apply(Xtr, Xte, dt, n)
            e = lambda A: float(np.sqrt(((A - Xte) ** 2).mean(1)).mean() / sd)
            return dict(case=name, law=' ; '.join(x['lhs'] + ' = ' + x['rhs'] for x in cl['law'].equations()), law_error=e(Xs), black_box_error=e(torch_mlp))
        rows.append(cached('extrap_' + name.replace(' ', '_'), job))
    pen, kep = pl.SYSTEMS['pendulum'], pl.SYSTEMS['kepler']
    run('Pendulum: train on 0.4 rad swing, test on 2.3 rad', pen, [0.4], [0.0], [2.3], [0.0], 'angle')
    run('Orbit: train on near-circular, test on eccentric', kep, [1.1 * np.cos(0.6), 1.1 * np.sin(0.6)], [-0.95 * np.sin(0.6) / 1.05, 0.95 * np.cos(0.6) / 1.05], [1.3 * np.cos(2.0), 1.3 * np.sin(2.0)], [0.75 * np.sin(2.0) / 1.14, -0.75 * np.cos(2.0) / 1.14], 'xy')
    return rows

out = {}
old = json.load(open(os.path.join(ROOT, 'benchmarks.json'))) if os.path.exists(os.path.join(ROOT, 'benchmarks.json')) else {}
which = a.only.split(',')
if 'laws' in which: out['systems'] = laws()
if 'noise' in which: out['noise'] = dict(rows=noise())
if 'extrap' in which: out['extrapolation'] = dict(rows=extrap(), note='Errors are relative to the size of the motion over 10 s. Both models see the same training motion; the test motion starts somewhere they have never been.')
if 'baselines' in which: out['baselines'] = dict(rows=[{k: v for k, v in r.items()} for r in baselines()],
                                                   note='Pendulum videos. Errors are relative to the size of the motion, integrating the learned dynamics from the true initial state; "out of range" means swings larger than any seen in training.')
old.update(out)
old['note'] = f'Measured by scripts/run_benchmarks.py on simulated videos with known ground truth (effort: {a.effort}). Coefficients are compared in pixel units of the 256-px demo camera.'
json.dump(pipeline.jsonable(old), open(os.path.join(ROOT, 'benchmarks.json'), 'w'), indent=1)
print('benchmarks.json written')
