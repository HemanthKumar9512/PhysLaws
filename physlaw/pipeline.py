"""End-to-end job: video -> tracking -> (pretrained | from-scratch) discovery -> calibrated law -> physics -> figures."""
import os, json, time, math, traceback
import numpy as np
import torch
from . import core as pl, ingest as ig, analysis as an, physics as ph
from .symbolic import SymbolicLaw, pretty_equations

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, 'models')
CANDS = {1: ['pendulum', 'spring', 'damped_spring', 'kepler'], 2: ['twobody']}
STEPS = {'quick': 700, 'standard': 1500, 'thorough': 3000}


class Cancelled(Exception):
    pass


def jsonable(o):
    if isinstance(o, dict): return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray): return jsonable(o.tolist())
    if isinstance(o, (np.floating, float)): return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.bool_,)): return bool(o)
    return o


def available_models():
    return [n for n in pl.SYSTEMS if os.path.exists(os.path.join(MODELS, f'{n}.pt'))]


def _mlp_forecast(X, dt, k0, n, steps=1500, seed=0):
    """Black-box baseline: a small MLP a = f(x, v) trained on the tracked fit portion, then integrated (RK4) like the law."""
    torch.manual_seed(seed)
    V, A = an.kin(X, dt)
    sl = slice(2, k0 - 1)
    S = np.c_[X, V][sl]; Y = A[sl]
    mu, sd = S.mean(0), S.std(0) + 1e-9; ym = Y.std(0) + 1e-9
    net = torch.nn.Sequential(torch.nn.Linear(S.shape[1], 64), torch.nn.Tanh(), torch.nn.Linear(64, 64), torch.nn.Tanh(), torch.nn.Linear(64, Y.shape[1]))
    St, Yt = torch.tensor((S - mu) / sd, dtype=torch.float32), torch.tensor(Y / ym, dtype=torch.float32)
    opt = torch.optim.Adam(net.parameters(), 3e-3)
    for _ in range(steps):
        opt.zero_grad(); l = ((net(St) - Yt) ** 2).mean(); l.backward(); opt.step()
    f = lambda x, v: net(torch.tensor((np.r_[x, v] - mu) / sd, dtype=torch.float32)).detach().numpy().astype(np.float64) * ym
    q, v = X[k0].copy(), V[k0].copy(); out = [q.copy()]; h = dt / 4
    for _ in range(n):
        for _ in range(4):
            k1v = f(q, v); k2v = f(q + .5 * h * v, v + .5 * h * k1v); k3v = f(q + .5 * h * (v + .5 * h * k1v), v + .5 * h * k2v); k4v = f(q + h * (v + .5 * h * k2v), v + h * k3v)
            q, v = q + h * (v + h / 6 * (k1v + k2v + k3v)), v + h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
            q = np.clip(q, -1e6, 1e6); v = np.clip(v, -1e6, 1e6)
        out.append(q.copy())
    return np.array(out)


def _mlp_train_apply(Xtr, Xte, dt, n, steps=1500, seed=0):
    """Train the black-box MLP on one trajectory and integrate it from the start of another."""
    torch.manual_seed(seed)
    V, A = an.kin(Xtr, dt); sl = slice(2, len(Xtr) - 2)
    S = np.c_[Xtr, V][sl]; Y = A[sl]
    mu, sd = S.mean(0), S.std(0) + 1e-9; ym = Y.std(0) + 1e-9
    net = torch.nn.Sequential(torch.nn.Linear(S.shape[1], 64), torch.nn.Tanh(), torch.nn.Linear(64, 64), torch.nn.Tanh(), torch.nn.Linear(64, Y.shape[1]))
    St, Yt = torch.tensor((S - mu) / sd, dtype=torch.float32), torch.tensor(Y / ym, dtype=torch.float32)
    opt = torch.optim.Adam(net.parameters(), 3e-3)
    for _ in range(steps):
        opt.zero_grad(); l = ((net(St) - Yt) ** 2).mean(); l.backward(); opt.step()
    f = lambda x, v: net(torch.tensor((np.r_[x, v] - mu) / sd, dtype=torch.float32)).detach().numpy().astype(np.float64) * ym
    Vte, _ = an.kin(Xte, dt)
    q, v = Xte[0].copy(), Vte[0].copy(); out = [q.copy()]; h = dt / 4
    for _ in range(n):
        for _ in range(4):
            k1v = f(q, v); k2v = f(q + .5 * h * v, v + .5 * h * k1v); k3v = f(q + .5 * h * (v + .5 * h * k1v), v + .5 * h * k2v); k4v = f(q + h * (v + .5 * h * k2v), v + h * k3v)
            q, v = q + h * (v + h / 6 * (k1v + k2v + k3v)), v + h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
            q = np.clip(q, -1e6, 1e6); v = np.clip(v, -1e6, 1e6)
        out.append(q.copy())
    return np.array(out)


def _forecast_eval(law, X, dt, k0):
    """Integrate the law from the state at frame k0 and compare with tracked coordinates; two trivial baselines."""
    V, _ = an.kin(X, dt)
    n = len(X) - 1 - k0
    if n < 3:
        return None
    Xs, _ = law.simulate(X[k0], V[k0], n, dt)
    sd = X.std(0).mean() + 1e-9
    err = np.sqrt(((Xs - X[k0:]) ** 2).mean(1)) / sd
    cv = X[k0] + V[k0] * (np.arange(n + 1) * dt)[:, None]
    ecv = np.sqrt(((cv - X[k0:]) ** 2).mean(1)) / sd
    t = np.arange(k0 + 1) * dt
    deg = min(5, k0 - 1)
    pc = np.stack([np.polyval(np.polyfit(t, X[:k0 + 1, j], deg), (np.arange(n + 1) + k0) * dt) for j in range(X.shape[1])], 1)
    epo = np.sqrt(((pc - X[k0:]) ** 2).mean(1)) / sd
    try:
        mp = _mlp_forecast(X, dt, k0, n)
        emp = np.sqrt(((mp - X[k0:]) ** 2).mean(1)) / sd
    except Exception:
        emp = np.full(n + 1, np.nan)
    return dict(k0=k0, horizon_s=n * dt, mlp=emp.tolist(), mlp_mean=float(np.nanmean(emp)) if np.isfinite(emp).any() else None, law=err.tolist(), const_velocity=ecv.tolist(), polynomial=epo.tolist(),
                law_mean=float(err.mean()), cv_mean=float(ecv.mean()), poly_mean=float(epo.mean()), Xs=Xs, Xobs=X[k0:])


def _fig_forecast(fc, dt, path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.0))
    t = np.arange(len(fc['law'])) * dt
    ax[0].plot(t, fc['Xobs'][:, 0], color=an.AMBER, lw=1.8, label='observed (held out)'); ax[0].plot(t, fc['Xs'][:, 0], color=an.TEAL, ls='--', lw=1.8, label='discovered law')
    ax[0].set_title('First coordinate, predicted from one starting state'); ax[0].set_xlabel('seconds after start of test'); ax[0].legend(fontsize=7)
    ax[1].semilogy(t, np.maximum(fc['law'], 1e-5), color=an.TEAL, lw=2, label=f"discovered law ({fc['law_mean']:.3f})")
    ax[1].semilogy(t, np.maximum(fc['const_velocity'], 1e-5), color=an.RED, lw=1.2, label=f"constant velocity ({fc['cv_mean']:.3f})")
    ax[1].semilogy(t, np.maximum(fc['polynomial'], 1e-5), color=an.GREY, lw=1.2, label=f"polynomial in time ({fc['poly_mean']:.3f})")
    if fc.get('mlp_mean') is not None: ax[1].semilogy(t, np.maximum(np.nan_to_num(fc['mlp'], nan=1e3), 1e-5), color=an.AMBER, lw=1.2, label=f"black-box neural ODE ({fc['mlp_mean']:.3f})")
    ax[1].set_title('Forecast error (relative to motion size)'); ax[1].set_xlabel('seconds'); ax[1].legend(fontsize=7)
    return an._save(fig, path)


def run_job(video_path, outdir, opts=None, progress=lambda p, msg: None, cancelled=lambda: False):
    opts = dict(opts or {})
    try:
        return _run_job(video_path, outdir, opts, progress, cancelled)
    except Cancelled:
        raise
    except Exception:
        if opts.get('mode', 'auto') == 'auto' and available_models():        # a pretrained model misbehaved: train on the video instead
            opts['mode'] = 'scratch'
            R = _run_job(video_path, outdir, opts, progress, cancelled)
            R.setdefault('warnings', []).append('A pretrained model could not be used for this video, so a model was trained on it instead.')
            json.dump(jsonable(R), open(os.path.join(outdir, 'result.json'), 'w'), indent=1)
            return R
        raise


def _run_job(video_path, outdir, opts, progress, cancelled):
    os.makedirs(outdir, exist_ok=True)
    t_start = time.time()
    P = lambda p, m: (_chk(), progress(p, m))
    def _chk():
        if cancelled(): raise Cancelled()
    R = dict(warnings=[], files={}, options=opts)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    F = lambda name: os.path.join(outdir, name)

    # 1 -- decode
    P(2, 'Reading the video')
    vid = ig.read_video(video_path, fps_override=opts.get('fps') or None)
    fr, dt = vid['frames'], vid['dt']
    T = len(fr)
    R['video'] = dict(frames_used=T, fps=vid['fps'], dt=dt, duration_s=T * dt, size=list(vid['size']), stride=vid['stride'])
    if abs(dt - 0.1) > 0.02: R['warnings'].append(f'Frame step is {dt:.3f} s (not 0.1 s); pretrained models are skipped.')
    import imageio
    imageio.imwrite(F('frame0.png'), fr[0])

    # 2 -- track
    P(8, 'Finding and tracking the moving objects')
    trk = ig.track_generic(fr, opts.get('n_objects', 'auto'))
    tr, K = trk['tracks'], trk['K']
    kind = ig.classify_motion(tr)
    mpp_user = float(opts.get('metres_per_pixel') or 0)
    mpp = (mpp_user / vid['scale_used']) if mpp_user > 0 else 1.0
    R['tracking'] = dict(objects=K, motion=kind, threshold=trk['thr'])
    an.fig_tracking(fr[0], tr, ig.coords_from_tracks(tr, kind, mpp)[1], F('tracking.png'), kind)
    R['files']['tracking'] = 'tracking.png'

    # 3 -- route
    mode = opts.get('mode', 'auto')
    net = sysm = None; route = 'scratch'; cand_scores = {}
    have = [m for m in available_models() if m in CANDS.get(K, []) ] if abs(dt - 0.1) <= 0.02 else []
    chs_lab = None
    if mode in ('auto', 'pretrained') and have:
        P(14, 'Checking whether a pretrained model explains this video')
        chs, hi = ig.frames_lab(fr, K)
        for n in have:
            m, s, ck = pl.load_bundle(os.path.join(MODELS, f'{n}.pt'))
            Z, Xh, _ = an.video_rollout(m, hi, 0, 0)
            rm = an.rollout_metrics(hi, Xh, 0)
            cand_scores[n] = rm['mse'] if rm else 1.0
        best = min(cand_scores, key=cand_scores.get)
        R['route_scores'] = cand_scores
        if cand_scores[best] < 0.02 or mode == 'pretrained':
            route, sysm_name = 'pretrained', best
            net, sysm, ck = pl.load_bundle(os.path.join(MODELS, f'{best}.pt'))
        elif mode == 'pretrained':
            raise ValueError('The pretrained models cannot reproduce this video.')
    elif mode == 'pretrained':
        raise ValueError('No pretrained model is available for this video (needs a 0.1 s frame step and 1–2 objects).')

    # 4 -- inputs for the network
    if route == 'pretrained':
        chs, hi = ig.frames_lab(fr, K)
        X, meta = ig.coords_from_tracks(tr, kind, mpp, lab_map=(sysm.extent, fr.shape[2], fr.shape[1]))
        frames_net = hi
        kind_s = {'angle': 'angle', 'line': 'line'}.get(kind, kind)
        if sysm.name == 'pendulum': kind_s = 'angle'
        elif sysm.name in ('spring', 'damped_spring'): kind_s = 'line'
        elif sysm.name == 'kepler': kind_s = 'xy'
        else: kind_s = 'xy2'
        if kind_s == 'line': X, meta = ig.coords_from_tracks(tr, 'line', mpp, lab_map=(sysm.extent, fr.shape[2], fr.shape[1]))
        if kind_s == 'angle': X, meta = ig.coords_from_tracks(tr, 'angle', mpp, lab_map=(sysm.extent, fr.shape[2], fr.shape[1]))
        if kind_s in ('xy', 'xy2'): X, meta = ig.coords_from_tracks(tr, 'xy2' if kind_s == 'xy2' else 'xy', mpp, lab_map=(sysm.extent, fr.shape[2], fr.shape[1]))
        kind = kind_s
        R['model'] = dict(route='pretrained', system=sysm.name)
        P(40, f'Matched the pretrained "{sysm.name}" model')
    else:
        P(16, 'Preparing training data from the video')
        X, meta = ig.coords_from_tracks(tr, kind, mpp)
        out, info = ig.frames_generic(trk)
        frames_net = out
        od = 1 if kind in ('angle', 'line') else 2
        nobj = K if kind == 'xy2' else 1
        hold = float(opts.get('holdout', 0.3))
        ntr = int(T * (1 - hold)) if hold > 0 else T
        ntr = max(ntr, 14)
        Tw = min(24, ntr)
        starts = list(range(0, ntr - Tw + 1, 2))
        Xw = torch.tensor(np.stack([out[s:s + Tw] for s in starts]), dtype=torch.float32)
        sysm = pl.generic_system(nobj, od, dt, Tw)
        cfg = pl.default_cfg('FAST'); cfg.update(steps=STEPS.get(opts.get('effort', 'standard'), 1500), B=32, log_every=10 ** 6, od=od)
        data = dict(train=dict(X=Xw.half()), sys='video')
        def cb(step, S, info):
            P(18 + 52 * step / S, f"Training the network: step {step}/{S} (stage {info['stage']})")
            return False
        net = pl.train_net(sysm, data, cfg, device=dev, verbose=False, tag='video', callback=cb)
        R['model'] = dict(route='scratch', steps=cfg['steps'], train_frames=ntr, train_time_s=getattr(net, 'train_time', None), symmetry_level=int(getattr(net.dyn, 'sym_level', 0)))
        kind = 'xy2' if kind == 'xy2' else ('xy' if kind == 'xy' else kind)
    R['coords'] = dict(kind=kind, meta=meta, unit=meta.get('unit_q'))
    d = X.shape[1]

    # 5 -- latent -> law
    P(72, 'Reading out the learned law')
    net.eval()
    Z, Xh, _ = an.video_rollout(net, frames_net, 0, int(opts.get('extra', 20)))
    k_fit = int(T * (1 - float(opts.get('holdout', 0.3)))) if float(opts.get('holdout', 0.3)) > 0 else T
    k_fit = max(k_fit, 12)
    r2_lat = an.fig_latent(Z, X, kind, F('latent.png'))
    tol = float(min(0.04, max(0.0, 1.5 * (1 - r2_lat))))
    st = None
    if sysm.ladder:
        st = an.pick_structure(sysm, net.od, X[:k_fit], dt, kind)
        R['structure'] = dict(level=st['level'], scores=st['scores'], origin=st['origin'])
    law, ci = an.calibrate_law(net, sysm.lib, Z[:k_fit], X[:k_fit], dt, kind, origin=None if st is None else st['origin'], allowed=None if st is None else st['allowed'], tol=tol)
    nlaw = law
    R['equation'] = dict(neural=dict(eqs=nlaw.equations(), terms=nlaw.terms, distill_r2=ci['distill_r2']))
    R['latent'] = dict(r2_vs_tracking=r2_lat, dim=int(Z.shape[1]), tolerance=tol)
    R['files']['latent'] = 'latent.png'

    # 6 -- classical cross-check
    P(80, 'Cross-checking with classical sparse regression and bootstrap')
    cl = an.classical_fit(sysm.lib, net.n_obj, net.od, ci['allowed'], ci['Xc'][:k_fit], dt, kind)
    ag = an.agreement(nlaw, cl)
    law = cl['law']
    R['equation']['final'] = dict(eqs=law.equations(), terms=law.terms)
    R['classical'] = dict(eqs=cl['law'].equations(), rows=cl['rows'], r2=cl['r2'], agreement=ag)
    R['identifiability'] = dict(coherence=cl['coherence'], bound=cl['bound'], sparsity=cl['sparsity'], unique=cl['identifiable'], n_library=cl['n_library'],
                                stable_terms=[dict(term=r['term'], freq=r['freq']) for r in cl['rows']])
    pretty = lambda r: __import__('physlaw.symbolic', fromlist=['x']).pretty_term(r['term'], kind, r['output'])
    names_fmt = lambda r: f"{pretty(r)}  (out {r['output'] + 1})"
    rows_plot = [dict(r, neural=nlaw.coef(r['term'], r['output'])) for r in cl['rows']]
    if an.fig_boot(rows_plot, names_fmt, F('bootstrap.png')): R['files']['bootstrap'] = 'bootstrap.png'
    Xc = X - np.array(ci['origin']) if d > 1 else X
    V, _ = an.kin(Xc, dt)
    r2s = an.fig_lawfit(law, Xc[:k_fit], V[:k_fit], cl['a'], F('lawfit.png')); R['files']['lawfit'] = 'lawfit.png'
    R['equation']['fit_r2'] = r2s
    # 7 -- physics
    P(86, 'Interpreting the physics')
    Vc = V
    R['physics'] = ph.interpret(law, meta, X, dt)
    R['symmetry'] = ph.symmetry_report(law, Xc[2:-2], Vc[2:-2])
    cons, fcast = ph.conservation_report(law, Xc[2:-2], Vc[2:-2], dt)
    R['conservation'] = [{k: v for k, v in c.items()} for c in cons]
    an.fig_conservation(cons, dt, F('conservation.png')); R['files']['conservation'] = 'conservation.png'

    # 8 -- predictions
    P(90, 'Testing prediction on frames the law has not seen')
    fc = _forecast_eval(law, Xc, dt, max(k_fit - 1, 5)) if k_fit < T - 4 else _forecast_eval(law, Xc, dt, 5)
    if fc:
        R['forecast'] = {k: v for k, v in fc.items() if k not in ('Xs', 'Xobs')}
        R['forecast']['holdout'] = k_fit < T - 4
        _fig_forecast(fc, dt, F('forecast.png')); R['files']['forecast'] = 'forecast.png'
    n_ext = int(opts.get('extra', 20))
    Xv, _ = an.law_video(net, law, ci['zmap'], X, dt, ci['origin'], T - 3 + n_ext, start=2)
    rm = an.rollout_metrics(frames_net, Xv, -1)
    if rm:
        k0 = 4
        cut = max(k_fit - k0, 0)
        mc, sc = np.array(rm['mse_curve']), np.array(rm['ssim_curve'])
        R['pixels'] = {k: v for k, v in rm.items() if k not in ('mse_curve', 'ssim_curve')}
        if k_fit < T - 4:
            R['pixels'].update(ssim_fit=float(sc[:cut].mean()), ssim_holdout=float(sc[cut:].mean()), psnr_holdout=float(10 * np.log10(1 / max(mc[cut:].mean(), 1e-10))))
        an.fig_pred_curve(rm, dt, '', F('pixels.png')); R['files']['pixels'] = 'pixels.png'
    an.make_gif(frames_net, Xv, -1, dt, F('rollout.gif'), train_end=k_fit if k_fit < T else None)
    R['files']['gif'] = 'rollout.gif'
    # truth check for built-in demos
    R['summary'] = _summary(R, law, sysm)
    R['law'] = law.to_json()
    R['coords']['origin'] = list(ci['origin'])
    R['elapsed_s'] = time.time() - t_start
    json.dump(jsonable(R), open(F('result.json'), 'w'), indent=1)
    progress(100, 'Done')
    return R


def _latent_terms(net):
    return []


def _summary(R, law, sysm):
    law = SymbolicLaw.from_json(R['law']) if False else law
    f = R.get('forecast') or {}
    return dict(headline=' ; '.join(e['latex'] for e in law.equations()), n_terms=len(law.terms),
                forecast_err=f.get('law_mean'), baseline_err=min(f.get('cv_mean', 9), f.get('poly_mean', 9)) if f else None,
                support_agrees=R['classical']['agreement']['same_support'])
