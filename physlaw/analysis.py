"""Analysis stages: calibration to physical units, classical cross-check with uncertainty, video rollouts, figures."""
import io, math, os, itertools
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
from . import core as pl
from .symbolic import SymbolicLaw
from .ingest import deriv5
from scipy.signal import savgol_filter


def kin(X, dt, win=7, order=4):
    """Smoothed velocity and acceleration (Savitzky-Golay); robust to tracking noise."""
    w = min(win, (len(X) // 2) * 2 - 1)
    return savgol_filter(X, w, min(order, w - 2), deriv=1, delta=dt, axis=0), savgol_filter(X, w, min(order, w - 2), deriv=2, delta=dt, axis=0)

INK, PAPER, BLUE, TEAL, AMBER, RED, GREY = '#1B2430', '#F6F7F4', '#2457D6', '#1E8C7A', '#C9871F', '#C2410C', '#8A93A0'
plt.rcParams.update({'figure.facecolor': PAPER, 'axes.facecolor': PAPER, 'savefig.facecolor': PAPER, 'axes.edgecolor': INK, 'axes.labelcolor': INK,
                     'xtick.color': INK, 'ytick.color': INK, 'text.color': INK, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': '#D9DDD6', 'grid.linewidth': .6, 'font.size': 9, 'axes.titlesize': 10, 'axes.titleweight': 'bold',
                     'legend.frameon': False, 'figure.dpi': 110})


def _T(a, dev='cpu'):
    return torch.tensor(np.asarray(a), dtype=torch.float32, device=dev)


def _best_subset_np(Th, y, pen, kmax=3):
    sg = np.sqrt((Th ** 2).mean(0)) + 1e-12
    A = Th / sg
    ak = np.sqrt((y ** 2).mean()) + 1e-12
    yn = y / ak
    M = len(A)
    sc, S, w, res = pl.best_subset_gram(A.T @ A / M, A.T @ yn / M, float((yn ** 2).mean()), pen, kmax)
    full = np.zeros(Th.shape[1]); full[S] = w * ak / sg[S]
    return full, 1 - res                       # coefficients (raw units), R^2


# ------------------------------------------------------------------ calibration (latent law -> physical gauge)
@torch.no_grad()
def calibrate_law(net, spec, Z, X, dt, kind, kmax=3, origin=None, allowed=None, tol=0.0):
    """Distil the learned latent law into the physical coordinates tracked in the video.  The coordinates come from
    tracking (no labels): the latent -> coordinate map is a fit between two views of the same video."""
    d, D = X.shape[1], net.D
    if d != D:
        raise ValueError(f'latent dimension {D} does not match the {d} tracked coordinates')
    dev = next(net.parameters()).device
    V, _ = kin(X, dt)
    sl = slice(2, len(X) - 2)
    X0 = np.zeros(d)
    if d == 1:
        F4 = np.c_[np.ones(len(X)), X, X ** 2, X ** 3]
        c = np.linalg.lstsq(F4, Z[:, 0], rcond=None)[0]
        h1 = c[1] + 2 * c[2] * X[:, 0] + 3 * c[3] * X[:, 0] ** 2
        h2 = 2 * c[2] + 6 * c[3] * X[:, 0]
        aq = net.dyn.accel(_T(F4 @ c[:, None], dev), _T((h1 * V[:, 0])[:, None], dev)).double().cpu().numpy()
        ax = ((aq[:, 0] - h2 * V[:, 0] ** 2) / h1)[:, None]
        if origin is not None: X0 = np.asarray(origin, float).reshape(1)
        Xc = X - X0
        zmap = ('cubic', c)
    else:
        A = np.linalg.lstsq(np.c_[X, np.ones(len(X))], Z, rcond=None)[0]
        M, b = A[:d], A[-1]
        X0 = (-b) @ np.linalg.inv(M) if origin is None else np.asarray(origin, float)
        Xc = X - X0
        zmap = ('affine', A)
        aq = net.dyn.accel(_T(X @ M + b, dev), _T(V @ M, dev)).double().cpu().numpy()
        ax = aq @ np.linalg.inv(M)
    lib = pl.Library(spec, net.n_obj, net.od)
    lib.alpha.data.fill_(1.0)
    allowed = net.dyn.allowed.cpu().numpy().astype(bool) if allowed is None else np.asarray(allowed, bool)
    Th = lib(_T(Xc[sl]), _T(V[sl])).numpy().astype(np.float64)
    cols = np.flatnonzero(allowed)
    pen = 0.01 + tol + 0.0004 * np.array([lib.names[j].startswith(('sin(', 'cos(')) for j in cols])
    terms, r2 = [], []
    for k in range(d):
        w, r = _best_subset_np(Th[:, cols], ax[sl, k], pen, kmax)
        terms += [(lib.names[cols[j]], k, float(w[j])) for j in range(len(cols)) if w[j] != 0]
        r2.append(r)
    law = SymbolicLaw(spec, net.n_obj, net.od, terms, kind)
    return law, dict(origin=X0.tolist(), distill_r2=float(np.mean(r2)), Xc=Xc, V=V, allowed=allowed, zmap=zmap)


# ------------------------------------------------------------------ classical cross-check (no neural network)
def classical_fit(spec, n_obj, od, allowed, Xc, dt, kind, n_boot=80, block=6, kmax=3, seed=0):
    d = Xc.shape[1]
    V, a = kin(Xc, dt)
    sl = slice(2, len(Xc) - 2)
    lib = pl.Library(spec, n_obj, od); lib.alpha.data.fill_(1.0)
    Th = lib(_T(Xc[sl]), _T(V[sl])).detach().numpy().astype(np.float64)
    cols = np.flatnonzero(allowed)
    pen = 0.01 + 0.0004 * np.array([lib.names[j].startswith(('sin(', 'cos(')) for j in cols])
    Y = a[sl]
    n = len(Th)
    full = [_best_subset_np(Th[:, cols], Y[:, k], pen, kmax) for k in range(d)]
    terms = [(lib.names[cols[j]], k, float(full[k][0][j])) for k in range(d) for j in range(len(cols)) if full[k][0][j] != 0]
    rng = np.random.default_rng(seed)
    nb = max(1, n // block)
    bs = np.zeros((n_boot, len(cols), d)); 
    for b in range(n_boot):
        ii = np.concatenate([np.arange(s, min(s + block, n)) for s in rng.integers(0, max(n - block + 1, 1), nb)])
        for k in range(d):
            bs[b, :, k] = _best_subset_np(Th[ii][:, cols], Y[ii, k], pen, kmax)[0]
    freq = (bs != 0).mean(0)
    rows = []
    for (nm, k, c) in terms:
        j = list(cols).index(lib.names.index(nm))
        v = bs[:, j, k]; v = v[v != 0]
        rows.append(dict(term=nm, output=k, coef=c, lo=float(np.percentile(v, 2.5)) if len(v) else c, hi=float(np.percentile(v, 97.5)) if len(v) else c, freq=float(freq[j, k])))
    # coherence / identifiability on the observed states
    An = Th[:, cols] / (np.linalg.norm(Th[:, cols], axis=0, keepdims=True) + 1e-12)
    G = np.abs(An.T @ An); np.fill_diagonal(G, 0)
    mu = float(G.max()) if G.size > 1 else 0.0
    sparsity = max([sum(1 for (_, kk, _) in terms if kk == k) for k in range(d)] + [1])
    bound = (1 + 1 / max(mu, 1e-9)) / 2
    return dict(law=SymbolicLaw(spec, n_obj, od, terms, kind), rows=rows, r2=float(np.mean([f[1] for f in full])), coherence=mu, bound=float(bound),
                sparsity=sparsity, identifiable=bool(sparsity < bound), n_library=len(cols), a=a, V=V)


def agreement(neural, classical):
    """Compare the two laws: same terms? coefficient inside the bootstrap interval?"""
    nt = {(n, k): c for n, k, c in neural.terms}
    ct = {(r['term'], r['output']): r for r in classical['rows']}
    same_support = set(nt) == set(ct)
    out = []
    for key in sorted(set(nt) | set(ct)):
        c, r = nt.get(key), ct.get(key)
        out.append(dict(term=key[0], output=key[1], neural=c, classical=r['coef'] if r else None,
                        lo=r['lo'] if r else None, hi=r['hi'] if r else None,
                        within=bool(c is not None and r is not None and r['lo'] <= c <= r['hi']),
                        rel_diff=(abs(c - r['coef']) / max(abs(r['coef']), 1e-9)) if (c is not None and r) else None))
    return dict(same_support=same_support, rows=out)


# ------------------------------------------------------------------ rollouts
@torch.no_grad()
def video_rollout(net, frames, start=0, extra=0):
    """frames (T,K,32,32) float.  Encode 5 context frames at `start`, roll the latent law, decode.
    Returns latents (T,D), predicted frames for indices start+3 ... T-1+extra."""
    dev = next(net.parameters()).device
    x = torch.tensor(frames, dtype=torch.float32, device=dev)[None]
    Z = net.encode(x)
    _, v, _ = pl.stencil5(Z[:, start:start + 5], net.dt)
    n = x.shape[1] - start - 3 + extra
    Qh = pl.rollout(net.dyn, Z[:, start + 2], v[:, 0], n, net.dt, net.n_sub)
    Xh = net.decode(Qh)
    return Z[0].cpu().numpy(), Xh[0].cpu().numpy(), Qh[0].cpu().numpy()


def rollout_metrics(obs, pred, start):
    """obs (T,K,H,W); pred covers frames start+3...  Evaluate frames start+5 ... T-1."""
    T = len(obs)
    k0 = start + 5
    if T - k0 < 1:
        return None
    o = torch.tensor(obs[k0:T]); p = torch.tensor(pred[k0 - start - 3: T - start - 3])
    mse = ((o - p) ** 2).flatten(1).mean(1).numpy()
    ss = np.array([float(pl.ssim_torch(p[i], o[i]).mean()) for i in range(len(o))])
    return dict(mse_curve=mse.tolist(), ssim_curve=ss.tolist(), mse=float(mse.mean()), psnr=float(10 * np.log10(1 / max(mse.mean(), 1e-10))), ssim=float(ss.mean()),
                steps=int(len(o)))


# ------------------------------------------------------------------ GIF
PALS = {1: [((255, 236, 190),)], 2: [((255, 120, 104), (112, 232, 140))]}


def _font(sz):
    for p in ['DejaVuSans.ttf', 'Arial.ttf', 'arial.ttf', '/System/Library/Fonts/Helvetica.ttc', 'C:/Windows/Fonts/segoeui.ttf']:
        try:
            return ImageFont.truetype(p, sz)
        except Exception:
            continue
    return ImageFont.load_default()


def _colorize(fr, cols, scale=6, bg=(14, 20, 33)):
    K = fr.shape[0]
    img = np.zeros(fr.shape[1:] + (3,), np.float32)
    img += np.array(bg, np.float32)
    for k in range(K):
        img = np.maximum(img, fr[k][..., None] * np.array(cols[k], np.float32) * 1.0 + (1 - fr[k][..., None]) * np.array(bg, np.float32)) if False else img + fr[k][..., None] * (np.array(cols[k], np.float32) - np.array(bg, np.float32))
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).resize((fr.shape[2] * scale, fr.shape[1] * scale), Image.BICUBIC)
    return im


def make_gif(obs, pred, start, dt, path, train_end=None, scale=6):
    """obs (T,K,H,W) observed; pred covers frames start+3...; panels: observed | law | error."""
    T, K = obs.shape[:2]
    cols = [(255, 236, 190)] if K == 1 else [(255, 120, 104), (112, 232, 140)]
    pcols = [(96, 224, 204)] if K == 1 else cols
    n = len(pred)
    f_title, f_small = _font(13), _font(11)
    frames = []
    for i in range(start + 3, start + 3 + n):
        t = i
        is_fc = t >= T
        pi = pred[t - start - 3]
        oi = obs[min(t, T - 1)]
        a = _colorize(oi, cols, scale)
        b = _colorize(pi, pcols, scale)
        err = np.abs(pi - oi).max(0)
        e = Image.fromarray(np.clip(np.array([14, 20, 33]) + err[..., None] * (np.array([255, 120, 60]) - np.array([14, 20, 33])) * 1.6, 0, 255).astype(np.uint8)).resize(a.size, Image.BICUBIC)
        if is_fc:
            a = Image.new('RGB', a.size, (14, 20, 33)); e = Image.new('RGB', a.size, (14, 20, 33))
        w, h = a.size
        canvas = Image.new('RGB', (w * 3 + 8, h + 26), (246, 247, 244))
        canvas.paste(a, (0, 26)); canvas.paste(b, (w + 4, 26)); canvas.paste(e, (2 * w + 8, 26))
        dr = ImageDraw.Draw(canvas)
        dr.text((6, 5), 'observed' if not is_fc else 'no video (forecast)', fill=(27, 36, 48), font=f_title)
        dr.text((w + 10, 5), 'discovered law', fill=(30, 140, 122), font=f_title)
        dr.text((2 * w + 14, 5), 'difference', fill=(194, 65, 12), font=f_title)
        tag = f't = {t * dt:.1f} s' + ('   forecast' if is_fc else ('   (training data)' if (train_end is not None and t < train_end) else ('   (held out)' if train_end is not None else '')))
        dr.text((w + 10, h + 8), tag, fill=(246, 247, 244), font=f_small)
        frames.append(canvas)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(max(60, dt * 1000)), loop=0, optimize=False)
    return path


# ------------------------------------------------------------------ figures
def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def fig_tracking(img0, tracks, meta, path, kind):
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    ax.imshow(img0); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    cols = [AMBER, TEAL]
    for k in range(tracks.shape[1]):
        ax.plot(tracks[:, k, 0], tracks[:, k, 1], '-', color=cols[k], lw=1.6, alpha=.9)
        ax.plot(tracks[0, k, 0], tracks[0, k, 1], 'o', color=cols[k], ms=6, mec='white')
    if kind == 'angle' and meta.get('pivot') is not None:
        c = meta['pivot']; R = meta.get('radius_px', 0)
        ax.plot(*c, '+', color=RED, ms=12, mew=2)
        ax.add_patch(plt.Circle(c, R, fill=False, color=RED, lw=1, ls='--', alpha=.7))
        ax.set_xlim(0, img0.shape[1]); ax.set_ylim(img0.shape[0], 0)
    ax.set_title('Tracked objects')
    return _save(fig, path)


def fig_latent(Z, X, kind, path):
    D, d = Z.shape[1], X.shape[1]
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.2))
    t = np.arange(len(Z))
    for i in range(D):
        ax[0].plot(t, Z[:, i], lw=1.4, label=f'z{i + 1}')
    ax[0].set_xlabel('frame'); ax[0].set_title('Learned latent variables'); ax[0].legend(ncol=4, fontsize=7)
    r2s = []
    A = np.c_[X, X ** 2 if d == 1 else np.zeros((len(X), 0)), np.ones(len(X))]
    for i in range(D):
        c = np.linalg.lstsq(A, Z[:, i], rcond=None)[0]
        fit = A @ c
        r2 = 1 - ((Z[:, i] - fit) ** 2).sum() / max(((Z[:, i] - Z[:, i].mean()) ** 2).sum(), 1e-12)
        r2s.append(r2)
        ax[1].scatter(fit, Z[:, i], s=9, alpha=.7, label=f'z{i + 1} (R²={r2:.3f})')
    ax[1].set_xlabel('latent predicted from tracked coordinates'); ax[1].set_ylabel('learned latent'); ax[1].set_title('Latent variables vs tracked motion'); ax[1].legend(fontsize=7)
    _save(fig, path)
    return float(np.mean(r2s)) if r2s else float('nan')


def fig_lawfit(law, Xc, V, A, path):
    d = law.D
    pred = law.accel(Xc[2:-2], V[2:-2])
    fig, ax = plt.subplots(1, min(d, 4), figsize=(3.0 * min(d, 4), 3.0), squeeze=False)
    r2s = []
    for k in range(min(d, 4)):
        y, p = A[2:-2, k], pred[:, k]
        r2 = 1 - ((y - p) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12); r2s.append(r2)
        a = ax[0, k]; a.scatter(y, p, s=8, alpha=.6, color=BLUE)
        lo, hi = min(y.min(), p.min()), max(y.max(), p.max()); a.plot([lo, hi], [lo, hi], color=RED, lw=1)
        a.set_title(f'output {k + 1}   R² = {r2:.3f}', fontsize=8); a.set_xlabel('measured acceleration'); a.set_ylabel('equation')
    _save(fig, path)
    return r2s


def fig_conservation(rep, dt, path):
    n = len(rep)
    fig, ax = plt.subplots(1, n, figsize=(4.4 * n, 3.1), squeeze=False)
    for i, r in enumerate(rep):
        a = ax[0, i]
        a.plot(np.arange(len(r['observed'])) * dt, r['observed'], color=AMBER, lw=1.6, label='observed (tracked)')
        a.plot(np.arange(len(r['law'])) * dt, r['law'], color=TEAL, lw=1.6, ls='--', label='discovered law')
        a.set_title(r['name']); a.set_xlabel('time (s)'); a.legend(fontsize=7)
    return _save(fig, path)


def fig_pred_curve(m, dt, split_note, path):
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 2.8))
    t = (np.arange(len(m['mse_curve'])) + 1) * dt
    ax[0].semilogy(t, np.maximum(m['mse_curve'], 1e-7), color=BLUE); ax[0].set_title('Pixel error vs prediction horizon'); ax[0].set_xlabel('seconds ahead'); ax[0].set_ylabel('MSE')
    ax[1].plot(t, m['ssim_curve'], color=TEAL); ax[1].set_ylim(0, 1.02); ax[1].set_title('Structural similarity'); ax[1].set_xlabel('seconds ahead')
    return _save(fig, path)


def fig_boot(rows, names_fmt, path):
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(6.2, 0.55 * len(rows) + 1.2))
    for i, r in enumerate(rows):
        ax.plot([r['lo'], r['hi']], [i, i], color=BLUE, lw=3, solid_capstyle='round', alpha=.5)
        ax.plot(r['coef'], i, 'o', color=BLUE)
        if r.get('neural') is not None:
            ax.plot(r['neural'], i, 'D', color=TEAL, ms=6)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([names_fmt(r) for r in rows], fontsize=8); ax.invert_yaxis()
    ax.axvline(0, color=GREY, lw=.8); ax.set_xlabel('coefficient   (● classical fit with 95% bootstrap interval,  ◆ neural network)')
    return _save(fig, path)


def fig_phase(law, X, V, Xs, kind, path):
    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    if law.D == 1:
        ax.plot(X[:, 0], V[:, 0], 'o-', color=AMBER, ms=3, lw=1, label='observed'); ax.plot(Xs[:, 0], Vs_ := np.gradient(Xs[:, 0], axis=0) * 0 + np.nan, alpha=0)
        ax.plot(Xs[:, 0], (np.gradient(Xs[:, 0]) / 1.0), alpha=0)
        ax.set_xlabel('coordinate'); ax.set_ylabel('velocity')
    else:
        ax.plot(X[:, 0], X[:, 1], 'o-', color=AMBER, ms=3, lw=1, label='observed'); ax.plot(Xs[:, 0], Xs[:, 1], '-', color=TEAL, lw=1.5, label='law')
        if law.n_obj == 2:
            ax.plot(X[:, 2], X[:, 3], 'o-', color=BLUE, ms=3, lw=1); ax.plot(Xs[:, 2], Xs[:, 3], '-', color=TEAL, lw=1.5)
        ax.set_aspect('equal'); ax.set_xlabel('x'); ax.set_ylabel('y')
    ax.legend(); ax.set_title('Trajectory: observed vs equation')
    return _save(fig, path)


def fig_phase_1d(X, V, Xs, Vs, path):
    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    ax.plot(X[:, 0], V[:, 0], 'o', color=AMBER, ms=3, label='observed'); ax.plot(Xs[:, 0], Vs[:, 0], '-', color=TEAL, lw=1.6, label='equation (integrated)')
    ax.set_xlabel('coordinate'); ax.set_ylabel('velocity'); ax.legend(); ax.set_title('Phase portrait')
    return _save(fig, path)


# ------------------------------------------------------------------ structure selection on tracked kinematics
def _level_score(spec, n_obj, od, allowed, Xc, V, A, kmax):
    lib = pl.Library(spec, n_obj, od); lib.alpha.data.fill_(1.0)
    cols = np.flatnonzero(allowed)
    Th = lib(_T(Xc), _T(V)).detach().numpy().astype(np.float64)[:, cols]
    pen = 0.01 + 0.0004 * np.array([lib.names[j].startswith(('sin(', 'cos(')) for j in cols])
    tot = 0.0
    for k in range(A.shape[1]):
        w, r2 = _best_subset_np(Th, A[:, k], pen, kmax)
        tot += (1 - r2) + float(pen[w != 0].sum())
    return tot / A.shape[1]


def pick_structure(sysm, net_od, X, dt, kind, margin=0.01, refine=True):
    """Choose (a) the force-centre / equilibrium offset and (b) the most restrictive symmetry hypothesis that explains the
    tracked motion.  Uses only tracked kinematics (no network, no labels)."""
    from scipy.optimize import minimize
    n_obj, od, d = sysm.n_obj, net_od, X.shape[1]
    V, a = kin(X, dt)
    sl = slice(2, len(X) - 2)
    lib = pl.Library(sysm.lib, n_obj, od)
    levels = [pl.allowed_features(lib, f).numpy().astype(bool) for f in sysm.ladder]
    if kind != 'angle':                                   # sin/cos only make sense for angles, not for pixel or metre coordinates
        trig = np.array([n.startswith(('sin(', 'cos(')) for n in lib.names])
        levels = [lv & ~trig for lv in levels]
    origin = np.zeros(d)
    scale = X.std() + 1e-9
    if refine and kind in ('xy', 'line') and n_obj == 1:
        f = lambda c: _level_score(sysm.lib, n_obj, od, levels[0], X[sl] - c * scale, V[sl], a[sl], 2)
        mid = (X.max(0) + X.min(0)) / 2 / scale
        starts = [X.mean(0) / scale, mid] + [mid + dlt for dlt in (np.eye(d) * 0.4).tolist() + (-np.eye(d) * 0.4).tolist()]
        fits = [minimize(f, c0, method='Nelder-Mead', options=dict(xatol=1e-3, fatol=1e-7, maxiter=140)) for c0 in starts]
        origin = min(fits, key=lambda r: r.fun).x * scale
    scores = [_level_score(sysm.lib, n_obj, od, lv, X[sl] - origin, V[sl], a[sl], 3) for lv in levels]
    best = min(scores)
    pick = next(i for i, sc in enumerate(scores) if sc <= best + margin)
    return dict(origin=origin, allowed=levels[pick], level=pick, scores=scores)


@torch.no_grad()
def law_video(net, law, zmap, Xobs, dt, origin, n_total, start=2):
    """pixels -> law -> pixels: integrate the *symbolic* law in physical coordinates from the tracked state at `start`,
    map the trajectory into latent space with the calibration map and decode it.  Returns frames for indices start..start+n_total."""
    dev = next(net.parameters()).device
    V, _ = kin(Xobs, dt)
    org = np.asarray(origin, float).reshape(1, -1)
    Xs, _ = law.simulate(Xobs[start] - org[0], V[start], n_total, dt)
    Xp = Xs + org                                               # back to the tracked (uncentred) frame of the map
    kind, c = zmap
    Zs = (np.c_[np.ones(len(Xp)), Xp, Xp ** 2, Xp ** 3] @ c[:, None]) if kind == 'cubic' else (np.c_[Xp, np.ones(len(Xp))] @ c)
    Zs = np.nan_to_num(Zs, nan=0.0, posinf=1e3, neginf=-1e3)
    out = net.decode(torch.tensor(Zs, dtype=torch.float32, device=dev)[None])[0].cpu().numpy()
    return out, Xs
