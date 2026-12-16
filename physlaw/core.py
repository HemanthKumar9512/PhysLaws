"""
physlaw_core.py
===============
Discovering Interpretable Physical Laws from Raw Video
Symmetry-Constrained Neural Discovery of Governing Equations for Multi-Object Dynamics

Modules (Review-1 architecture)
  A  Perception            : ObjEncoder / ObjDecoder (shared per-object CNN, tiny bottleneck)
  B  Law discovery         : Library + LawDyn  (SINDy-style sparse  q'' = Theta(q, q') W)
  C  Prediction            : differentiable RK4 rollout in latent space -> decoder -> frames
  D  Symmetry/conservation : time-reversal, parity, rotation, translation, Galilean boost,
                             velocity-independence (energy) and curl-free (conservative force)

Everything here is self-contained (torch + numpy + scipy-free) and is re-used by the web app.
"""
import math, time, json, os, itertools, copy
from dataclasses import dataclass, field
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# =====================================================================================
# 1. Physical systems and synthetic video generation
# =====================================================================================
G_PEND, K_SPR, K_DAMP, C_DAMP, MU_KEP, M1, M2 = 9.81, 4.0, 4.0, 0.4, 1.0, 1.0, 1.5


def _acc_pendulum(q, v):
    return -G_PEND * np.sin(q)


def _acc_spring(q, v):
    return -K_SPR * q


def _acc_damped(q, v):
    return -K_DAMP * q - C_DAMP * v


def _acc_kepler(q, v):
    r = np.linalg.norm(q, axis=-1, keepdims=True)
    return -MU_KEP * q / r ** 3


def _acc_twobody(q, v):
    d = q[:, :2] - q[:, 2:]
    r3 = np.linalg.norm(d, axis=-1, keepdims=True) ** 3
    return np.concatenate([-M2 * d / r3, M1 * d / r3], axis=-1)


def _U(rng, lo, hi, n):
    return rng.uniform(lo, hi, size=(n, 1))


def _sgn(rng, n):
    return rng.choice([-1.0, 1.0], size=(n, 1))


def _ic_pendulum(rng, n, regime):
    if regime == 'train':
        return _U(rng, -1.2, 1.2, n), _U(rng, -1.0, 1.0, n)
    return _sgn(rng, n) * _U(rng, 1.5, 2.6, n), _U(rng, -1.0, 1.0, n)


def _ic_spring(rng, n, regime):
    if regime == 'train':
        return _U(rng, -0.6, 0.6, n), _U(rng, -1.0, 1.0, n)
    return _sgn(rng, n) * _U(rng, 0.9, 1.2, n), _U(rng, -1.5, 1.5, n)


def _ic_kepler(rng, n, regime):
    if regime == 'train':
        r0, kap = _U(rng, 0.9, 1.3, n), _U(rng, 0.85, 1.05, n)
    else:                                   # more eccentric orbits, closer pericentre (new regime)
        r0, kap = _U(rng, 1.0, 1.4, n), _U(rng, 0.70, 0.82, n)
    phi = _U(rng, 0, 2 * np.pi, n)
    q = np.concatenate([r0 * np.cos(phi), r0 * np.sin(phi)], -1)
    sp = kap * np.sqrt(MU_KEP / r0) * _sgn(rng, n)
    v = np.concatenate([-sp * np.sin(phi), sp * np.cos(phi)], -1)
    return q, v


def _ic_twobody(rng, n, regime):
    mu = M1 + M2
    if regime == 'train':
        rho, kap, cv = _U(rng, 0.9, 1.3, n), _U(rng, 0.85, 1.05, n), 0.15
    else:
        rho, kap, cv = _U(rng, 1.0, 1.4, n), _U(rng, 0.70, 0.82, n), 0.25
    phi = _U(rng, 0, 2 * np.pi, n)
    d = np.concatenate([rho * np.cos(phi), rho * np.sin(phi)], -1)
    sp = kap * np.sqrt(mu / rho) * _sgn(rng, n)
    vr = np.concatenate([-sp * np.sin(phi), sp * np.cos(phi)], -1)
    c = rng.uniform(-0.3, 0.3, size=(n, 2))
    u = rng.uniform(-cv, cv, size=(n, 2))
    r1, r2 = c + (M2 / mu) * d, c - (M1 / mu) * d
    v1, v2 = u + (M2 / mu) * vr, u - (M1 / mu) * vr
    return np.concatenate([r1, r2], -1), np.concatenate([v1, v2], -1)


def _pos_pendulum(q):                       # (N,T,1) -> (N,T,1,2)
    return np.stack([np.sin(q[..., 0]), -np.cos(q[..., 0])], -1)[:, :, None, :]


def _pos_spring(q):
    return np.stack([q[..., 0], 0 * q[..., 0]], -1)[:, :, None, :]


def _pos_kepler(q):
    return q[:, :, None, :]


def _pos_twobody(q):
    return np.stack([q[..., :2], q[..., 2:]], 2)


@dataclass
class System:
    name: str
    n_obj: int
    od: int
    dt: float
    T: int
    extent: float
    accel: callable
    sample_ic: callable
    render_pos: callable
    lib: dict
    sym: dict
    truth_terms: dict           # output index -> set of true term names
    truth_coef: dict            # (term, output) -> physical coefficient
    marker: bool = False
    desc: str = ''
    ladder: list = None          # optional symmetry ladder (most restrictive first) used by automatic symmetry selection

    @property
    def D(self):
        return self.n_obj * self.od


SYSTEMS = {
    'pendulum': System('pendulum', 1, 1, 0.1, 40, 1.25, _acc_pendulum, _ic_pendulum, _pos_pendulum,
                       dict(poly=3, trig=True),
                       dict(tr=True, parity=True, vindep=True),
                       {0: {'sin(q1)'}}, {('sin(q1)', 0): -G_PEND},
                       desc='theta_ddot = -9.81 sin(theta)'),
    'spring': System('spring', 1, 1, 0.1, 40, 1.8, _acc_spring, _ic_spring, _pos_spring,
                     dict(poly=3, trig=True),
                     dict(tr=True, parity=True, vindep=True),
                     {0: {'q1'}}, {('q1', 0): -K_SPR},
                     desc='x_ddot = -4 x'),
    'damped_spring': System('damped_spring', 1, 1, 0.1, 40, 1.8,
                            _acc_damped, _ic_spring, _pos_spring,
                            dict(poly=3, trig=True),
                            dict(tr=False, parity=True, vindep=False),
                            {0: {'q1', 'v1'}}, {('q1', 0): -K_DAMP, ('v1', 0): -C_DAMP},
                            desc='x_ddot = -4 x - 0.4 x_dot  (non-conservative: time-reversal OFF)'),
    'kepler': System('kepler', 1, 2, 0.1, 48, 2.0, _acc_kepler, _ic_kepler, _pos_kepler,
                     dict(poly=3, trig=False, rad_self=(1, 2, 3)),
                     dict(tr=True, parity=True, vindep=True, rot=True, curl=True),
                     {0: {'q1/r1^3'}, 1: {'q2/r1^3'}},
                     {('q1/r1^3', 0): -MU_KEP, ('q2/r1^3', 1): -MU_KEP},
                     marker=True, desc='r_ddot = -1.0 r/|r|^3'),
    'twobody': System('twobody', 2, 2, 0.1, 48, 2.4, _acc_twobody, _ic_twobody, _pos_twobody,
                      dict(poly=1, trig=False, rad_self=(1, 2, 3), rad_pair=(0, 1, 2, 3)),
                      dict(tr=True, parity=True, vindep=True, rot=True, trans=True, boost=True),
                      {0: {'d1_12/r_12^3'}, 1: {'d2_12/r_12^3'}, 2: {'d1_12/r_12^3'}, 3: {'d2_12/r_12^3'}},
                      {('d1_12/r_12^3', 0): -M2, ('d2_12/r_12^3', 1): -M2,
                       ('d1_12/r_12^3', 2): M1, ('d2_12/r_12^3', 3): M1},
                      desc='a1 = -1.5 d/|d|^3 , a2 = +1.0 d/|d|^3  (two interacting bodies, d = r1 - r2)'),
}


def generic_system(n_obj, od, dt, T, name='video'):
    """System description for an unlabelled video: library chosen from the number of objects / latent dim,
    symmetry hypotheses tested by data (most restrictive hypothesis that still explains the motion wins)."""
    if od == 1:
        lib = dict(poly=3, trig=True)
    elif n_obj == 1:
        lib = dict(poly=3, trig=False, rad_self=(1, 2, 3))
    else:
        lib = dict(poly=1, trig=False, rad_self=(1, 2, 3), rad_pair=(0, 1, 2, 3))
    extra = dict(trans=True, boost=True) if (n_obj >= 2 and od == 2) else {}
    ladder = [dict(tr=True, parity=True, vindep=True, **extra), dict(parity=True, **extra), dict(**extra), {}]
    return System(name, n_obj, od, dt, T, 1.0, None, None, None, lib, ladder[0], {}, {}, ladder=ladder,
                  desc='unlabelled video')


def true_coords(sysm, q):
    """Ground-truth generalized coordinates used ONLY for evaluation (never for training)."""
    return q


def _rk4_np(acc, q, v, h):
    k1q, k1v = v, acc(q, v)
    k2q, k2v = v + 0.5 * h * k1v, acc(q + 0.5 * h * k1q, v + 0.5 * h * k1v)
    k3q, k3v = v + 0.5 * h * k2v, acc(q + 0.5 * h * k2q, v + 0.5 * h * k2v)
    k4q, k4v = v + h * k3v, acc(q + h * k3q, v + h * k3v)
    return (q + h / 6 * (k1q + 2 * k2q + 2 * k3q + k4q),
            v + h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v))


def simulate(sysm, n, regime, seed, substeps=20):
    rng = np.random.default_rng(seed)
    q, v = sysm.sample_ic(rng, n, regime)
    h = sysm.dt / substeps
    Q, V = [q], [v]
    for _ in range(sysm.T - 1):
        for _ in range(substeps):
            q, v = _rk4_np(sysm.accel, q, v, h)
        Q.append(q), V.append(v)
    return np.stack(Q, 1).astype(np.float32), np.stack(V, 1).astype(np.float32)


def render(sysm, q, res=32, sigma_px=1.6, chunk=64):
    """q (N,T,d) -> frames float32 (N,T,O,res,res) in [0,1]; one channel per object."""
    ext = sysm.extent
    s = sigma_px * 2 * ext / res
    gx = (np.arange(res) + 0.5) / res * 2 * ext - ext
    gy = ext - (np.arange(res) + 0.5) / res * 2 * ext
    out = []
    for i in range(0, len(q), chunk):
        pos = sysm.render_pos(q[i:i + chunk]).astype(np.float32)       # (n,T,O,2)
        ax = np.exp(-(gx - pos[..., 0:1]) ** 2 / (2 * s * s))
        ay = np.exp(-(gy - pos[..., 1:2]) ** 2 / (2 * s * s))
        img = ay[..., :, None] * ax[..., None, :]
        if sysm.marker:
            mx = np.exp(-(gx) ** 2 / (2 * s * s)); my = np.exp(-(gy) ** 2 / (2 * s * s))
            img = np.clip(img + 0.6 * my[:, None] * mx[None, :], 0, 1)
        out.append(img.astype(np.float32))
    return np.concatenate(out, 0)


def corrupt(x, noise=0.0, blur=0.0, seed=0):
    """Pixel noise / blur used for the noise-robustness study (torch tensor in [0,1])."""
    if blur > 0:
        k = int(2 * math.ceil(2 * blur) + 1)
        ax = torch.arange(k, dtype=torch.float32) - k // 2
        g = torch.exp(-ax ** 2 / (2 * blur ** 2)); g = g / g.sum()
        sh = x.shape
        y = x.reshape(-1, 1, sh[-2], sh[-1])
        y = F.conv2d(F.pad(y, (k // 2, k // 2, 0, 0), mode='replicate'), g.view(1, 1, 1, k))
        y = F.conv2d(F.pad(y, (0, 0, k // 2, k // 2), mode='replicate'), g.view(1, 1, k, 1))
        x = y.reshape(sh)
    if noise > 0:
        gen = torch.Generator().manual_seed(seed)
        x = (x + noise * torch.randn(x.shape, generator=gen)).clamp(0, 1)
    return x


def make_dataset(sysm, n_train=400, n_val=64, n_ext=64, seed=0, noise=0.0, blur=0.0, device='cpu'):
    """Returns dict of splits. frames stored float16 on `device`. 'X' = network input, 'Xc' = clean target."""
    out = {'sys': sysm.name}
    for split, n, reg, sd in [('train', n_train, 'train', seed), ('val', n_val, 'train', seed + 1000),
                              ('ext', n_ext, 'ext', seed + 2000)]:
        q, v = simulate(sysm, n, reg, sd)
        xc = torch.from_numpy(render(sysm, q))
        x = corrupt(xc, noise, blur, seed=sd) if (noise > 0 or blur > 0) else xc
        out[split] = dict(X=x.half().to(device), Xc=xc.half().to(device), q=q, v=v)
        if noise == 0 and blur == 0:
            out[split]['Xc'] = out[split]['X']
    return out


# =====================================================================================
# 2. Module A  - Perception (encoder / decoder)
# =====================================================================================
class ObjEncoder(nn.Module):
    """Small CNN + spatial-softmax keypoint head -> MLP bottleneck (od numbers per object)."""

    def __init__(self, od, res=32, ch=16):
        super().__init__()
        self.c1, self.c2, self.c3 = nn.Conv2d(1, 16, 5, 2, 2), nn.Conv2d(16, ch, 3, 1, 1), nn.Conv2d(ch, ch, 3, 1, 1)
        g = res // 2
        lin = torch.linspace(-1, 1, g)
        self.register_buffer('gx', lin.view(1, 1, 1, g).expand(1, 1, g, g).clone())
        self.register_buffer('gy', lin.view(1, 1, g, 1).expand(1, 1, g, g).clone())
        self.beta = nn.Parameter(torch.tensor(4.0))
        self.f1, self.f2 = nn.Linear(2 * ch, 128), nn.Linear(128, od)

    def forward(self, x):
        h = self.c3(F.silu(self.c2(F.silu(self.c1(x)))))
        n, c, H, W = h.shape
        p = F.softmax(h.flatten(2) * self.beta, -1).view(n, c, H, W)
        k = torch.cat([(p * self.gx).sum((2, 3)), (p * self.gy).sum((2, 3))], 1)
        return self.f2(F.silu(self.f1(k)))


class ObjDecoder(nn.Module):
    """Spatial-broadcast decoder: latent is tiled over a coordinate grid, then convolved and up-sampled."""

    def __init__(self, od, res=32, ch=24):
        super().__init__()
        self.g = res // 2
        lin = torch.linspace(-1, 1, self.g)
        co = torch.stack([lin.view(1, -1).expand(self.g, -1), lin.view(-1, 1).expand(-1, self.g)], 0)
        self.register_buffer('co', co[None].clone())
        self.a1, self.a2 = nn.Conv2d(od + 2, ch, 1), nn.Conv2d(ch, ch, 1)
        self.a3 = nn.Conv2d(ch, ch, 3, 1, 1)
        self.up = nn.ConvTranspose2d(ch, 12, 4, 2, 1)
        self.out = nn.Conv2d(12, 1, 3, 1, 1)
        nn.init.constant_(self.out.bias, -3.0)

    def forward(self, z):
        n = z.shape[0]
        h = torch.cat([z[:, :, None, None].expand(-1, -1, self.g, self.g), self.co.expand(n, -1, -1, -1)], 1)
        h = F.silu(self.a3(F.silu(self.a2(F.silu(self.a1(h))))))
        return torch.sigmoid(self.out(F.silu(self.up(h))))


# =====================================================================================
# 3. Module B  - Law discovery (sparse library) + baselines' dynamics
# =====================================================================================
def _poly_name(c, vn):
    if len(c) == 0:
        return '1'
    cnt = {}
    for j in c:
        cnt[j] = cnt.get(j, 0) + 1
    return '*'.join(vn[j] + (f'^{p}' if p > 1 else '') for j, p in sorted(cnt.items()))


class Library(nn.Module):
    """Candidate-term library Theta(q, v). Names are human readable; evaluation is fully vectorised."""

    def __init__(self, spec, n_obj, od):
        super().__init__()
        self.n_obj, self.od, D = n_obj, od, n_obj * od
        self.D, self.spec = D, spec
        vn = [f'q{i + 1}' for i in range(D)] + [f'v{i + 1}' for i in range(D)]
        P = spec.get('poly', 1)
        combos = []
        for deg in range(P + 1):
            combos += list(itertools.combinations_with_replacement(range(2 * D), deg))
        idx = torch.zeros(len(combos), max(P, 1), dtype=torch.long)
        names = []
        for i, c in enumerate(combos):
            row = [j + 1 for j in c]
            if row:
                idx[i, :len(row)] = torch.tensor(row)
            names.append(_poly_name(c, vn))
        self.register_buffer('idx', idx)
        self.n_poly = len(combos)
        self.trig = bool(spec.get('trig', False))
        self.alpha = nn.Parameter(torch.ones(1))          # latent-scale (frequency) of the trig features
        if self.trig:
            names += [f'sin(q{i + 1})' for i in range(D)] + [f'cos(q{i + 1})' for i in range(D)]
        self.rad_self = tuple(spec.get('rad_self', ())) if od == 2 else ()
        self.rad_pair = tuple(spec.get('rad_pair', ())) if od == 2 and n_obj > 1 else ()
        for o in range(n_obj if self.rad_self else 0):
            for p in self.rad_self:
                for c in range(2):
                    names.append(f'q{o * 2 + c + 1}/r{o + 1}^{p}')
        self.pairs = [(a, b) for a in range(n_obj) for b in range(a + 1, n_obj)] if self.rad_pair else []
        for (a, b) in self.pairs:
            for p in self.rad_pair:
                for c in range(2):
                    names.append(f'd{c + 1}_{a + 1}{b + 1}/r_{a + 1}{b + 1}^{p}')
        self.names, self.L = names, len(names)

    def forward(self, q, v):
        lead = q.shape[:-1]
        q, v = q.reshape(-1, self.D), v.reshape(-1, self.D)
        sp = torch.cat([torch.ones_like(q[:, :1]), q, v], -1)
        feats = [sp[:, self.idx].prod(-1)]
        if self.trig:
            feats += [torch.sin(self.alpha * q), torch.cos(self.alpha * q)]
        if self.rad_self:
            for o in range(self.n_obj):
                vec = q[:, o * 2:o * 2 + 2]
                r = torch.sqrt((vec ** 2).sum(-1, keepdim=True) + 1e-6)
                for p in self.rad_self:
                    feats.append(vec / r ** p)
        for (a, b) in self.pairs:
            d = q[:, a * 2:a * 2 + 2] - q[:, b * 2:b * 2 + 2]
            r = torch.sqrt((d ** 2).sum(-1, keepdim=True) + 1e-6)
            for p in self.rad_pair:
                feats.append(d / r ** p)
        return torch.cat(feats, -1).reshape(*lead, self.L)


@torch.no_grad()
def allowed_features(lib, flags):
    """Hard symmetry projection: a candidate term survives only if it is odd/even/invariant under the declared
    symmetries (parity, time reversal, velocity independence, translation, Galilean boost)."""
    g = torch.Generator().manual_seed(0)
    n, D = 256, lib.D
    q, v = torch.randn(n, D, generator=g), torch.randn(n, D, generator=g)
    th = lib(q, v)
    ok = torch.ones(lib.L, dtype=torch.bool)
    inv = lambda t2, sg: ((t2 - sg * th).abs().max(0).values < 1e-4)
    if flags.get('parity'):
        ok &= inv(lib(-q, -v), -1)
    if flags.get('tr'):
        ok &= inv(lib(q, -v), 1)
    if flags.get('vindep'):
        ok &= inv(lib(q, torch.zeros_like(v)), 1)
    if lib.od == 2:
        if flags.get('trans'):
            c = torch.randn(n, 1, 2, generator=g).expand(n, lib.n_obj, 2).reshape(n, -1)
            ok &= inv(lib(q + c, v), 1)
        if flags.get('boost'):
            u = torch.randn(n, 1, 2, generator=g).expand(n, lib.n_obj, 2).reshape(n, -1)
            ok &= inv(lib(q, v + u), 1)
    return ok


class LawDyn(nn.Module):
    """q'' = asc * ( Theta(q,v)/sig ) @ (W*mask)   (normalised coefficient parametrisation)."""

    def __init__(self, spec, n_obj, od, hard_flags=None):
        super().__init__()
        self.lib = Library(spec, n_obj, od)
        self.D, self.L = self.lib.D, self.lib.L
        self.W = nn.Parameter(torch.zeros(self.L, self.D))
        allowed = allowed_features(self.lib, hard_flags or {})
        self.register_buffer('allowed', allowed)
        self.register_buffer('mask', allowed[:, None].float().repeat(1, self.D))
        self.register_buffer('sig', torch.ones(self.L))
        self.register_buffer('asc', torch.ones(self.D))
        self.kind = 'law'

    def accel(self, q, v):
        return (self.lib(q, v) / self.sig) @ (self.W * self.mask) * self.asc

    def deriv(self, q, v):
        return v, self.accel(q, v)

    def coeffs(self):
        return (self.asc[None, :] * self.W * self.mask / self.sig[:, None]).detach()

    def n_active(self):
        return int((self.mask * (self.W.abs() > 0)).sum().item())


class NODEDyn(nn.Module):
    """Black-box Neural-ODE baseline: q'' = MLP(q, v)."""

    def __init__(self, D, hid=64):
        super().__init__()
        self.D, self.kind = D, 'node'
        self.net = nn.Sequential(nn.Linear(2 * D, hid), nn.SiLU(), nn.Linear(hid, hid), nn.SiLU(), nn.Linear(hid, D))

    def accel(self, q, v):
        return self.net(torch.cat([q, v], -1))

    def deriv(self, q, v):
        return v, self.accel(q, v)


class HNNDyn(nn.Module):
    """Hamiltonian-NN baseline from latent coordinates: dq = dH/dv , dv = -dH/dq with H = MLP(q, v)."""

    def __init__(self, D, hid=64):
        super().__init__()
        self.D, self.kind = D, 'hnn'
        self.H = nn.Sequential(nn.Linear(2 * D, hid), nn.Tanh(), nn.Linear(hid, hid), nn.Tanh(), nn.Linear(hid, 1))

    def deriv(self, q, v):
        with torch.enable_grad():
            qq = q if q.requires_grad else q.detach().requires_grad_(True)
            vv = v if v.requires_grad else v.detach().requires_grad_(True)
            H = self.H(torch.cat([qq, vv], -1)).sum()
            dHq, dHv = torch.autograd.grad(H, [qq, vv], create_graph=self.training)
        return dHv, -dHq


def rk4(dyn, q, v, dt, n_sub=1):
    h = dt / n_sub
    for _ in range(n_sub):
        k1q, k1v = dyn.deriv(q, v)
        k2q, k2v = dyn.deriv(q + 0.5 * h * k1q, v + 0.5 * h * k1v)
        k3q, k3v = dyn.deriv(q + 0.5 * h * k2q, v + 0.5 * h * k2v)
        k4q, k4v = dyn.deriv(q + h * k3q, v + h * k3v)
        q = q + h / 6 * (k1q + 2 * k2q + 2 * k3q + k4q)
        v = v + h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        q, v = q.clamp(-40, 40), v.clamp(-400, 400)
    return q, v


def rollout(dyn, q0, v0, n, dt, n_sub=1):
    qs, q, v = [], q0, v0
    for _ in range(n):
        q, v = rk4(dyn, q, v, dt, n_sub)
        qs.append(q)
    return torch.stack(qs, 1)


# =====================================================================================
# 4. Full network container, stencils, losses
# =====================================================================================
class PhysNet(nn.Module):
    def __init__(self, n_obj, od, dyn, res=32):
        super().__init__()
        self.n_obj, self.od, self.D, self.res = n_obj, od, n_obj * od, res
        self.enc, self.dec, self.dyn = ObjEncoder(od, res), ObjDecoder(od, res), dyn

    def encode(self, x):                       # (B,T,O,H,W) -> (B,T,O*od)
        B, T, O, H, W = x.shape
        z = self.enc(x.reshape(B * T * O, 1, H, W))
        return z.reshape(B, T, O * self.od)

    def decode(self, z):                       # (B,T,D) -> (B,T,O,H,W)
        B, T, _ = z.shape
        y = self.dec(z.reshape(B * T * self.n_obj, self.od))
        return y.reshape(B, T, self.n_obj, self.res, self.res)


def stencil5(Z, dt):
    """5-point central stencils. Z (B,W,D) -> q,v,a at centres 2..W-3 (each (B,W-4,D))."""
    W = Z.shape[1]
    q = Z[:, 2:W - 2]
    v = (-Z[:, 4:W] + 8 * Z[:, 3:W - 1] - 8 * Z[:, 1:W - 3] + Z[:, 0:W - 4]) / (12 * dt)
    a = (-Z[:, 4:W] + 16 * Z[:, 3:W - 1] - 30 * Z[:, 2:W - 2] + 16 * Z[:, 1:W - 3] - Z[:, 0:W - 4]) / (12 * dt * dt)
    return q, v, a


def _f(x):
    return float(x.detach()) if torch.is_tensor(x) else float(x)


def img_loss(pred, tgt):
    """Per-image summed binary cross-entropy (minus target entropy, so the optimum is 0), averaged over
    (batch, time).  BCE avoids the 'predict a blank frame' local minimum that plain MSE falls into on sparse blobs."""
    p = pred.clamp(1e-5, 1 - 1e-5)
    t = tgt.clamp(0, 1)
    ent = -(t * torch.log(t.clamp_min(1e-5)) + (1 - t) * torch.log((1 - t).clamp_min(1e-5)))
    return (-(t * torch.log(p) + (1 - t) * torch.log(1 - p)) - ent).flatten(2).sum(-1).mean()


def _rot(x, phi, n_obj):
    M = x.shape[0]
    x = x.reshape(M, n_obj, 2)
    c, s = torch.cos(phi)[:, None], torch.sin(phi)[:, None]
    y = torch.stack([c * x[..., 0] - s * x[..., 1], s * x[..., 0] + c * x[..., 1]], -1)
    return y.reshape(M, -1)


def symmetry_loss(dyn, q, v, flags, od, n_obj, sc):
    """Consistency losses: the learned law must obey the symmetries / conservation structure."""
    sdq = q.detach().std().clamp_min(1e-3)
    a0 = dyn.accel(q, v)
    parts = {}
    if flags.get('tr'):
        parts['tr'] = (((dyn.accel(q, -v) - a0) / sc) ** 2).mean()
    if flags.get('parity'):
        parts['parity'] = (((dyn.accel(-q, -v) + a0) / sc) ** 2).mean()
    if flags.get('vindep'):
        parts['vindep'] = (((dyn.accel(q, torch.zeros_like(v)) - a0) / sc) ** 2).mean()
    M = q.shape[0]
    if flags.get('rot') and od == 2:
        phi = torch.rand(M, device=q.device) * 2 * math.pi
        parts['rot'] = (((dyn.accel(_rot(q, phi, n_obj), _rot(v, phi, n_obj)) - _rot(a0, phi, n_obj)) / sc) ** 2).mean()
    if flags.get('trans') and od == 2:
        c = (torch.randn(M, 1, 2, device=q.device) * sdq).expand(M, n_obj, 2).reshape(M, -1)
        parts['trans'] = (((dyn.accel(q + c, v) - a0) / sc) ** 2).mean()
    if flags.get('boost') and od == 2:
        u = (torch.randn(M, 1, 2, device=q.device) * v.detach().std().clamp_min(1e-3)).expand(M, n_obj, 2).reshape(M, -1)
        parts['boost'] = (((dyn.accel(q, v + u) - a0) / sc) ** 2).mean()
    if flags.get('curl') and dyn.D >= 2:
        eps = 0.05 * sdq
        u = F.normalize(torch.randn_like(q), dim=-1) * eps
        w = F.normalize(torch.randn_like(q), dim=-1) * eps
        Ju = dyn.accel(q + u, v) - dyn.accel(q - u, v)
        Jw = dyn.accel(q + w, v) - dyn.accel(q - w, v)
        parts['curl'] = ((((w * Ju).sum(-1) - (u * Jw).sum(-1)) / (2 * eps * eps)) ** 2).mean() / \
                        ((sc.mean() / sdq) ** 2)
    return sum(parts.values()) if parts else q.sum() * 0, parts


def _ridge(A, y, alpha):
    M = A.shape[0]
    AtA = A.T @ A / M + alpha * torch.eye(A.shape[1], dtype=A.dtype, device=A.device)
    return torch.linalg.solve(AtA, A.T @ y / M)


def best_subset_gram(G, g, yy, pen, max_k=3, ridge=1e-6):
    """Exhaustive best-subset selection from Gram matrices (all supports up to size max_k).
    score = residual variance fraction + per-term penalty  (a BIC-like parsimony rule that is robust to the
    strong collinearity of SINDy libraries, e.g. q, q^3 and sin(q))."""
    n = len(pen)
    best = (np.inf, None, None, None)
    kmax = max_k
    while kmax > 1 and sum(math.comb(n, k) for k in range(1, kmax + 1)) > 25000:
        kmax -= 1
    for k in range(1, kmax + 1):
        for S in itertools.combinations(range(n), k):
            S = list(S)
            Gs = G[np.ix_(S, S)] + ridge * np.eye(k)
            try:
                w = np.linalg.solve(Gs, g[S])
            except np.linalg.LinAlgError:
                continue
            res = max(yy - float(w @ g[S]), 0.0)
            sc = res + float(pen[S].sum())
            if sc < best[0]:
                best = (sc, S, w, res)
    return best


def _stlsq_fit(dyn, q, v, a, thr, sparse, alpha, iters, allowed=None, max_k=3):
    th = dyn.lib(q.float(), v.float()).double()
    sig = th.pow(2).mean(0).sqrt().clamp_min(1e-6)
    asc = a.pow(2).mean(0).sqrt().clamp_min(1e-6)
    thn, y = th / sig, a / asc
    M = len(thn)
    G, gg, yy = (thn.T @ thn / M).cpu().numpy(), (thn.T @ y / M).cpu().numpy(), (y ** 2).mean(0).cpu().numpy()
    allowed = dyn.allowed if allowed is None else allowed
    cols = allowed.nonzero().squeeze(1).cpu().numpy()
    is_trig = np.zeros(dyn.L, bool)
    if dyn.lib.trig:
        is_trig[dyn.lib.n_poly:dyn.lib.n_poly + 2 * dyn.D] = True
    pen = 0.01 + 0.003 * is_trig[cols]
    Wn = np.zeros((dyn.L, dyn.D)); mask = np.zeros((dyn.L, dyn.D)); score = 0.0
    Gc = G[np.ix_(cols, cols)]
    for k in range(dyn.D):
        if sparse:
            sc, S, w, res = best_subset_gram(Gc, gg[cols, k], yy[k], pen, max_k)
            if S is None:
                continue
            idx = cols[S]
        else:
            w = np.linalg.solve(Gc + alpha * np.eye(len(cols)), gg[cols, k]); idx = cols
            sc = float(yy[k] - w @ gg[cols, k]) + float(pen.sum())
        Wn[idx, k] = w; mask[idx, k] = 1; score += sc
    dev = th.device
    return (torch.tensor(Wn, device=dev), torch.tensor(mask, device=dev), sig, asc, score / dyn.D, int(mask.sum()))


def _fit_level(dyn, q, v, a, thr, sparse, alpha, iters, allowed):
    """Fit the law inside one candidate library; returns (score, Wn, mask, sig, asc, alpha_value)."""
    alpha_val = float(dyn.lib.alpha)
    if dyn.lib.trig and sparse:
        sd = float(q.std().clamp_min(1e-6))
        grid = torch.logspace(math.log10(0.15 / max(sd, 0.3)), math.log10(6.0 / max(sd, 0.3)), 24).tolist()

        def score(al):
            dyn.lib.alpha.fill_(al)
            return _stlsq_fit(dyn, q, v, a, thr, sparse, alpha, iters, allowed)[4]
        best = min(grid, key=score)
        best = min([best * f for f in np.linspace(0.88, 1.12, 17)], key=score)
        dyn.lib.alpha.fill_(best)
        no_trig = allowed.clone()
        no_trig[dyn.lib.n_poly:dyn.lib.n_poly + 2 * dyn.D] = False
        r_trig = _stlsq_fit(dyn, q, v, a, thr, sparse, alpha, iters, allowed)
        r_poly = _stlsq_fit(dyn, q, v, a, thr, sparse, alpha, iters, no_trig)
        allowed = no_trig if r_poly[4] <= r_trig[4] else allowed
        alpha_val = best
    Wn, mask, sig, asc, sc, _ = _stlsq_fit(dyn, q, v, a, thr, sparse, alpha, iters, allowed)
    return sc, Wn, mask, sig, asc, alpha_val


@torch.no_grad()
def stlsq_refit(net, X, dt, thr=0.06, sparse=True, n_traj=96, alpha=1e-3, iters=10, chunk=16, ladder=None, margin=0.01):
    """Sparse-regression step on the *current* latent trajectories: calibrates scales, searches the latent frequency
    of trig features, optionally selects the most restrictive symmetry hypothesis (`ladder` = list of allowed-masks,
    restrictive first) that still explains the data, and picks the best sparse support."""
    dyn = net.dyn
    net.eval()
    Z = torch.cat([net.encode(X[i:i + chunk].float()) for i in range(0, min(n_traj, len(X)), chunk)], 0)
    q, v, a = [t.reshape(-1, net.D).double() for t in stencil5(Z, dt)]
    ok = torch.isfinite(q).all(1) & torch.isfinite(a).all(1)
    q, v, a = q[ok], v[ok], a[ok]
    levels = ladder if (ladder and sparse) else [dyn.allowed]
    fits = []
    for lvl in levels:
        fits.append(_fit_level(dyn, q, v, a, thr, sparse, alpha, iters, lvl.to(dyn.allowed.device)))
    best = min(f[0] for f in fits)
    pick = next(i for i, f in enumerate(fits) if f[0] <= best + margin)
    sc, Wn, mask, sig, asc, alpha_val = fits[pick]
    dyn.lib.alpha.fill_(alpha_val)
    dyn.sig.copy_(sig.float()); dyn.asc.copy_(asc.float())
    dyn.W.copy_(Wn.float()); dyn.mask.copy_(mask.float())
    if ladder:
        dyn.allowed.copy_(levels[pick].to(dyn.allowed.device))
        dyn.sym_level = pick
    net.train()


def default_cfg(mode='FAST'):
    base = dict(B=128, R=6, lr=2e-3, lr_w=1e-2, n_sub=2, w_pred=1.0, w_lat=2.0, w_dd=2.0, l1=0.01, w_sym=1.0,
                thr=0.06, s1=0.30, s2=0.50, s3=0.70, sparsity=True, sym=True, pred=True, staged=True,
                n_train=300, n_val=48, n_ext=48, steps=1500, n_eval=64, seed=0, od=None, log_every=100, law_fit=True, hard_sym=True, w_scale=1.0, soft_rot=False)
    if mode == 'SMOKE':
        base.update(B=32, steps=60, n_train=24, n_val=8, n_ext=8, n_eval=8, log_every=20)
    elif mode == 'QUICK':
        base.update(steps=1200)
    elif mode == 'FULL':
        base.update(steps=4000, n_train=800, n_val=96, n_ext=96, B=192)
    return base


def build_net(sysm, cfg, kind='law', device='cpu'):
    od = cfg.get('od') or sysm.od
    D = sysm.n_obj * od
    if kind == 'law':
        dyn = LawDyn(sysm.lib, sysm.n_obj, od, sysm.sym if (cfg.get('sym', True) and cfg.get('hard_sym', True)) else {})
    elif kind == 'node':
        dyn = NODEDyn(D)
    else:
        dyn = HNNDyn(D)
    return PhysNet(sysm.n_obj, od, dyn).to(device)


def train_net(sysm, data, cfg, kind='law', device='cpu', verbose=True, tag='', callback=None):
    """Staged training: (A) autoencoder + dense law  ->  (B) STLSQ sparsification in the loop  ->  (C) fine-tune."""
    torch.manual_seed(cfg['seed']); np.random.seed(cfg['seed'])
    net = build_net(sysm, cfg, kind, device)
    dyn, dt, R, S, B = net.dyn, sysm.dt, cfg['R'], cfg['steps'], cfg['B']
    Wn = R + 3
    is_law = kind == 'law'
    hard = cfg.get('hard_sym', True)
    flags = {k: val for k, val in sysm.sym.items() if (not hard) or k in ('rot', 'curl')} if (cfg['sym'] and is_law) else {}
    if sysm.ladder:
        flags = {'rot': True} if (cfg.get('soft_rot') and sysm.od == 2 and cfg['sym']) else {}
    X = data['train']['X']
    N, T = X.shape[0], X.shape[1]
    ar = torch.arange(Wn, device=X.device)
    pg = [dict(params=[p for n, p in net.named_parameters() if not n.startswith('dyn.')], lr=cfg['lr']),
          dict(params=[p for n, p in net.named_parameters() if n.startswith('dyn.W')], lr=cfg['lr_w']),
          dict(params=[p for n, p in net.named_parameters() if n.startswith('dyn.lib.alpha')], lr=cfg['lr_w'] * 0.1)]
    if kind != 'law':
        pg = [dict(params=list(net.parameters()), lr=cfg['lr'])]
    opt = torch.optim.AdamW(pg, weight_decay=0.0)
    base_lrs = [g['lr'] for g in opt.param_groups]
    s1, s2, s3 = int(cfg['s1'] * S), int(cfg['s2'] * S), int(cfg['s3'] * S)
    if not cfg['staged']:
        s1, s2, s3 = 5, int(0.5 * S), int(0.7 * S)
    hist = dict(step=[], loss=[], rec=[], pred=[], lat=[], dd=[], sym=[], nact=[])
    ladder = [allowed_features(net.dyn.lib, f).to(device) for f in sysm.ladder] if (is_law and sysm.ladder and cfg['sym']) else None
    t0 = time.time()
    net.train()
    for step in range(S):
        lr_f = min(1.0, (step + 1) / 50) * 0.5 * (1 + math.cos(math.pi * step / S))
        for g, bl in zip(opt.param_groups, base_lrs):
            g['lr'] = bl * max(lr_f, 0.02)
        if is_law and cfg['law_fit'] and step in (s1, s2, s3):
            stlsq_refit(net, X, dt, thr=cfg['thr'], sparse=cfg['sparsity'], ladder=ladder)
        b = torch.randint(0, N, (B,), device=X.device)
        s0 = torch.randint(0, T - Wn + 1, (B,), device=X.device)
        x = X[b[:, None], s0[:, None] + ar[None, :]].float()                       # (B,Wn,O,H,W)
        Z = net.encode(x)
        q, v, a = stencil5(Z, dt)
        rec = img_loss(net.decode(Z[:, ::2]), x[:, ::2])
        Qh = rollout(dyn, Z[:, 2], v[:, 0], Wn - 3, dt, cfg['n_sub'])               # predicts frames 3..Wn-1
        sd = Z.detach().reshape(-1, net.D).std(0).clamp_min(1e-3)
        lat = (((Qh - Z[:, 3:]) / sd) ** 2).mean()
        pred = img_loss(net.decode(Qh[:, 1::2]), x[:, 3:][:, 1::2]) if cfg['pred'] else rec * 0
        warm = int(cfg.get('warm', 0.15) * S)
        w_ramp = 0.0 if step < warm else min(1.0, (step - warm) / max(1, 0.2 * S))
        scale_pen = (torch.log(Z.reshape(-1, net.D).std(0) + 1e-6) ** 2).mean()        # unit-variance gauge for every latent
        center_pen = (Z.reshape(-1, net.D).mean(0) ** 2).mean() / Z.reshape(-1, net.D).var(0).mean().clamp_min(1e-6).detach()
        loss = rec + w_ramp * (cfg['w_pred'] * pred + cfg['w_lat'] * lat + cfg['w_scale'] * (scale_pen + center_pen))
        dd = sym = rec * 0
        calib = None
        if is_law:
            if step < s1 and cfg['law_fit']:                                         # EMA scale calibration (applied after the step)
                calib = (q.detach(), v.detach(), a.detach())
            a_rms = a.detach().reshape(-1, net.D).pow(2).mean(0).sqrt().clamp_min(1e-3)   # scale-free normaliser
            dd = (((dyn.accel(q, v) - a) / a_rms) ** 2).mean()
            loss = loss + cfg['w_dd'] * w_ramp * dd
            if flags:
                M = min(256, q.shape[0] * q.shape[1])
                sel = torch.randint(0, q.shape[0] * q.shape[1], (M,), device=q.device)
                sym, _ = symmetry_loss(dyn, q.reshape(-1, net.D)[sel], v.reshape(-1, net.D)[sel], flags, net.od, net.n_obj, a_rms)
                loss = loss + cfg['w_sym'] * w_ramp * sym
            if cfg['sparsity'] and step >= s1:
                loss = loss + cfg['l1'] * (dyn.W * dyn.mask).abs().sum(0).mean()
        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            if verbose:
                print(f'  [{tag}] non-finite loss at step {step}; skipping')
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
        opt.step()
        if calib is not None:
            with torch.no_grad():
                cq, cv, ca = calib
                th = dyn.lib(cq, cv).reshape(-1, dyn.L)
                m = 0.98 if step > 0 else 0.0
                dyn.sig.mul_(m).add_((1 - m) * th.pow(2).mean(0).sqrt().clamp_min(1e-3))
                dyn.asc.mul_(m).add_((1 - m) * ca.reshape(-1, net.D).pow(2).mean(0).sqrt().clamp_min(1e-3))
        if callback is not None and (step % 10 == 0 or step == S - 1):
            if callback(step, S, dict(loss=_f(loss), rec=_f(rec), stage='A' if step < s1 else ('B' if step < s3 else 'C'))):
                break
        if step % cfg['log_every'] == 0 or step == S - 1:
            hist['step'].append(step); hist['loss'].append(loss.item()); hist['rec'].append(rec.item())
            hist['pred'].append(_f(pred)); hist['lat'].append(lat.item()); hist['dd'].append(_f(dd))
            hist['sym'].append(_f(sym)); hist['nact'].append(dyn.n_active() if is_law else 0)
            if verbose:
                print(f'  [{tag}] step {step:5d}/{S}  loss {loss.item():8.3f}  rec {rec.item():7.3f}  '
                      f'pred {_f(pred):7.3f}  lat {lat.item():6.3f}  dd {_f(dd):6.3f}  '
                      f'sym {_f(sym):6.3f}  terms {hist["nact"][-1]:3d}  ({time.time() - t0:5.1f}s)')
    net.eval()
    net.hist = hist
    net.dt, net.n_sub = dt, cfg['n_sub']
    net.train_time = time.time() - t0
    return net


# =====================================================================================
# 5. Black-box pixel baseline  (ConvLSTM)
# =====================================================================================
class ConvLSTMNet(nn.Module):
    def __init__(self, O, hid=32):
        super().__init__()
        self.O, self.hid = O, hid
        self.gates = nn.Conv2d(O + hid, 4 * hid, 3, padding=1)
        self.head = nn.Conv2d(hid, O, 1)
        self.kind = 'convlstm'

    def forward(self, x, n_ctx, n_out=None):
        """x (B,T,O,H,W). frames < n_ctx are teacher forced; afterwards own predictions are fed back.
        returns predictions of frames 1..(T) i.e. preds[:, t] predicts frame t+1."""
        B, T, O, H, W = x.shape
        h = x.new_zeros(B, self.hid, H, W); c = x.new_zeros(B, self.hid, H, W)
        preds, inp = [], x[:, 0]
        n_steps = (T - 1) if n_out is None else n_out
        for t in range(n_steps):
            if t < n_ctx:
                inp = x[:, t]
            i, f, o, g = self.gates(torch.cat([inp, h], 1)).chunk(4, 1)
            c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
            h = torch.sigmoid(o) * torch.tanh(c)
            inp = torch.sigmoid(self.head(h))
            preds.append(inp)
        return torch.stack(preds, 1)


def train_convlstm(sysm, data, cfg, device='cpu', verbose=True, tag='convlstm'):
    torch.manual_seed(cfg['seed'])
    m = ConvLSTMNet(sysm.n_obj).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3)
    X = data['train']['X']
    N, T = X.shape[0], X.shape[1]
    Wn = 5 + cfg['R']
    ar = torch.arange(Wn, device=X.device)
    B, S = max(16, cfg['B'] // 2), cfg['steps']
    t0 = time.time()
    for step in range(S):
        for g in opt.param_groups:
            g['lr'] = 2e-3 * max(0.02, 0.5 * (1 + math.cos(math.pi * step / S)))
        b = torch.randint(0, N, (B,), device=X.device)
        s0 = torch.randint(0, T - Wn + 1, (B,), device=X.device)
        x = X[b[:, None], s0[:, None] + ar[None, :]].float()
        pr = m(x, n_ctx=5)
        loss = img_loss(pr, x[:, 1:])
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step()
        if verbose and (step % cfg['log_every'] == 0 or step == S - 1):
            print(f'  [{tag}] step {step:5d}/{S}  loss {loss.item():8.3f}  ({time.time() - t0:5.1f}s)')
    m.eval(); m.train_time = time.time() - t0
    return m


# =====================================================================================
# 6. Evaluation
# =====================================================================================
def ssim_torch(x, y, win=7):
    x, y = x.reshape(-1, 1, *x.shape[-2:]), y.reshape(-1, 1, *y.shape[-2:])
    p = win // 2
    mx, my = F.avg_pool2d(x, win, 1, p, count_include_pad=False), F.avg_pool2d(y, win, 1, p, count_include_pad=False)
    sxx = F.avg_pool2d(x * x, win, 1, p, count_include_pad=False) - mx ** 2
    syy = F.avg_pool2d(y * y, win, 1, p, count_include_pad=False) - my ** 2
    sxy = F.avg_pool2d(x * y, win, 1, p, count_include_pad=False) - mx * my
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx ** 2 + my ** 2 + C1) * (sxx + syy + C2))
    return s.reshape(-1, s.shape[-2] * s.shape[-1]).mean(-1)


N_CTX = 5            # every model sees frames 0..4, metrics are on frames 5..T-1


@torch.no_grad()
def predict_frames(model, X):
    """Unified long-horizon prediction. X (N,T,O,H,W) float -> predicted frames for idx N_CTX..T-1."""
    if isinstance(model, ConvLSTMNet):
        pr = model(X, n_ctx=N_CTX, n_out=X.shape[1] - 1)          # preds[:, t] predicts frame t+1
        return pr[:, N_CTX - 1:], None
    net = model
    dt = net.dt
    Z = net.encode(X[:, :N_CTX])
    q, v, a = stencil5(Z, dt)
    n = X.shape[1] - 3
    Qh = rollout(net.dyn, Z[:, 2], v[:, 0], n, dt, net.n_sub)     # frames 3..T-1
    Xh = net.decode(Qh)
    return Xh[:, N_CTX - 3:], Qh


@torch.no_grad()
def evaluate(model, split, n_eval=64, short=8, chunk=32):
    """Pixel metrics on frames N_CTX..T-1 (clean targets)."""
    Xin, Xc = split['X'][:n_eval], split['Xc'][:n_eval]
    mse_c, ssim_c = [], []
    for i in range(0, len(Xin), chunk):
        xi, xc = Xin[i:i + chunk].float(), Xc[i:i + chunk].float()
        pr, _ = predict_frames(model, xi)
        pr = torch.nan_to_num(pr, nan=0.5)
        tgt = xc[:, N_CTX:]
        mse_c.append(((pr - tgt) ** 2).flatten(2).mean(-1))                       # (B,steps)
        ssim_c.append(torch.stack([ssim_torch(pr[:, k], tgt[:, k]).reshape(len(xi), -1).mean(-1)
                                   for k in range(pr.shape[1])], 1))
    mse, ss = torch.cat(mse_c).mean(0), torch.cat(ssim_c).mean(0)
    return dict(mse_curve=mse.cpu().numpy(), ssim_curve=ss.cpu().numpy(),
                mse_short=float(mse[:short].mean()), mse_long=float(mse.mean()),
                psnr_long=float(10 * torch.log10(1 / mse.mean().clamp_min(1e-10))),
                ssim_long=float(ss.mean()), ssim_short=float(ss[:short].mean()))


def _lstsq(A, y):
    return np.linalg.lstsq(A, y, rcond=None)[0]


def _r2(y, yh):
    return float(1 - ((y - yh) ** 2).sum() / max(((y - y.mean(0)) ** 2).sum(), 1e-12))


@torch.no_grad()
def encode_split(net, split, n=64, chunk=32):
    X = split['X'][:n]
    return torch.cat([net.encode(X[i:i + chunk].float()) for i in range(0, len(X), chunk)], 0).cpu().numpy()


def latent_alignment(net, sysm, split, n=64):
    """How well does the learned latent correspond to the true coordinates?  (evaluation only)"""
    Z = encode_split(net, split, n).reshape(-1, net.D).astype(np.float64)
    Xt = split['q'][:n].reshape(-1, sysm.D).astype(np.float64)
    out = {}
    feat_lin = np.c_[Xt, np.ones(len(Xt))]
    A = _lstsq(feat_lin, Z)
    out['r2_lin'] = _r2(Z, feat_lin @ A) if net.D == sysm.D else float('nan')
    cub = np.c_[Xt, Xt ** 2, Xt ** 3, np.ones(len(Xt))]
    # true state decodable from latent (works for any latent size)
    feats = np.c_[Z, Z ** 2, Z ** 3, np.ones(len(Z))] if net.D <= 4 else np.c_[Z, np.ones(len(Z))]
    out['r2_true_from_latent'] = _r2(Xt, feats @ _lstsq(feats, Xt))
    if net.D == sysm.D:
        out['r2_cubic'] = _r2(Z, cub @ _lstsq(cub, Z))
        Am = A[:sysm.D]
        sv = np.linalg.svd(Am, compute_uv=False)
        out['scale'] = float(np.exp(np.log(np.abs(sv) + 1e-12).mean()))
        out['aniso'] = float(sv.max() / max(sv.min(), 1e-12))
        out['offset'] = A[-1]
    return out


def twonn_dim(Z, n_boot=20, max_pts=2000, seed=0):
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    Z = Z[rng.choice(len(Z), min(max_pts, len(Z)), replace=False)]
    d, _ = cKDTree(Z).query(Z, k=3)
    ok = d[:, 1] > 1e-9
    mu = d[ok, 2] / d[ok, 1]
    if len(mu) < 20 or not np.isfinite(np.log(mu).sum()) or np.log(mu).sum() <= 0:
        return float('nan'), float('nan')
    est = lambda m: len(m) / np.log(m).sum()
    boots = [est(mu[rng.integers(0, len(mu), len(mu))]) for _ in range(n_boot)]
    return float(est(mu)), float(np.std(boots))


def support_f1(net, sysm):
    dyn = net.dyn
    names = dyn.lib.names
    Wm = (dyn.W * dyn.mask).detach().cpu().numpy()
    tp = fp = fn = 0
    exact = True
    for k in range(dyn.D):
        pred = {names[j] for j in range(dyn.L) if abs(Wm[j, k]) > 0}
        tru = sysm.truth_terms.get(k, set())
        tp += len(pred & tru); fp += len(pred - tru); fn += len(tru - pred)
        exact &= (pred == tru)
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return dict(precision=p, recall=r, f1=2 * p * r / max(p + r, 1e-9), exact=bool(exact),
                n_terms=int(tp + fp))


@torch.no_grad()
def param_estimates(net, sysm, align):
    """Gauge-invariant physical parameters read from the learned law (evaluation only)."""
    dyn = net.dyn
    dev = next(net.parameters()).device
    res = {}
    if net.D != sysm.D or 'scale' not in align:
        return res
    s, off = align['scale'], align['offset']
    T_ = lambda a: torch.tensor(np.asarray(a, dtype=np.float32), device=dev)
    if sysm.name in ('pendulum', 'spring', 'damped_spring'):
        b = T_(off).reshape(1, 1)
        eps = 0.05 * s
        z = torch.zeros(1, 1, device=dev)
        fq = lambda x: dyn.accel(b + x, z)
        k = -(fq(eps) - fq(-eps)).item() / (2 * eps)
        res['k (omega0^2)'] = (k, {'pendulum': G_PEND, 'spring': K_SPR, 'damped_spring': K_DAMP}[sysm.name])
        if sysm.name == 'damped_spring':
            c = -(dyn.accel(b, z + eps) - dyn.accel(b, z - eps)).item() / (2 * eps)
            res['c (damping)'] = (c, C_DAMP)
    elif sysm.name == 'kepler':
        c0 = T_(off).reshape(1, 2)
        rs = torch.linspace(0.6, 1.6, 12, device=dev) * s
        fm = []
        for r in rs:
            qq = c0 + torch.tensor([[float(r), 0.0]], device=dev)
            fm.append(dyn.accel(qq, torch.zeros_like(qq)).norm().item())
        fm, rr = np.array(fm), rs.cpu().numpy()
        slope = np.polyfit(np.log(rr), np.log(fm + 1e-12), 1)[0]
        res['force exponent'] = (float(slope), -2.0)
        res['mu'] = (float(np.mean(fm * rr ** 2) / s ** 3), MU_KEP)
    elif sysm.name == 'twobody':
        rs = torch.linspace(0.6, 1.6, 12, device=dev) * s
        f1, f2 = [], []
        for r in rs:
            q = torch.tensor([[0.5 * float(r), 0.0, -0.5 * float(r), 0.0]], device=dev)
            a = dyn.accel(q, torch.zeros_like(q))[0]
            f1.append(a[:2].norm().item()); f2.append(a[2:].norm().item())
        f1, f2, rr = np.array(f1), np.array(f2), rs.cpu().numpy()
        res['force exponent'] = (float(np.polyfit(np.log(rr), np.log(f1 + 1e-12), 1)[0]), -2.0)
        res['mass ratio m2/m1'] = (float(np.mean(f1 / np.maximum(f2, 1e-9))), M2 / M1)
        res['m2'] = (float(np.mean(f1 * rr ** 2) / s ** 3), M2)
        res['m1'] = (float(np.mean(f2 * rr ** 2) / s ** 3), M1)
    return res


def equation_strings(net, sysm=None, digits=3):
    dyn = net.dyn
    if dyn.kind != 'law':
        return ['(black-box model: no symbolic law)']
    C = dyn.coeffs().cpu().numpy()
    al = float(dyn.lib.alpha.detach().cpu())
    names = [n.replace('sin(q', f'sin({al:.3g}*q').replace('cos(q', f'cos({al:.3g}*q') for n in dyn.lib.names]
    out = []
    lab = [f'q{i + 1}' for i in range(dyn.D)]
    for k in range(dyn.D):
        terms = [(C[j, k], names[j]) for j in range(dyn.L) if abs(C[j, k]) > 0]
        terms.sort(key=lambda t: -abs(t[0]))
        rhs = ' '.join((f'{c:+.{digits}g}' + ('' if n == '1' else f'*{n}')) if n != '1' else f'{c:+.{digits}g}'
                       for c, n in terms) or '0'
        out.append(f"{lab[k]}'' = {rhs}")
    return out


def coefficient_table(net, sysm):
    """Recovered vs true coefficients (physical gauge only meaningful when the latent is aligned)."""
    dyn = net.dyn
    C = dyn.coeffs().cpu().numpy()
    rows = []
    for k in range(dyn.D):
        for j, n in enumerate(dyn.lib.names):
            if abs(C[j, k]) > 0 or (n, k) in sysm.truth_coef:
                rows.append(dict(output=f'q{k + 1}', term=n, learned=float(C[j, k]),
                                 true=sysm.truth_coef.get((n, k), 0.0)))
    return rows



@torch.no_grad()
def calibrated_equation(net, sysm, split, n=64, thr=0.06):
    """Distil the learned latent law into PHYSICAL coordinates.  A tiny calibration (fit of latent vs. true
    coordinates, i.e. choosing units/zero) maps the learned vector field back to the physical gauge, then sparse
    regression is run there.  The latent-space equation is gauge dependent; this one is directly comparable to the
    textbook law.  Uses ground-truth coordinates ONLY for this post-hoc calibration (never for training)."""
    if net.D != sysm.D or net.dyn.kind != 'law':
        return None
    d, D = sysm.D, net.D
    dev = next(net.parameters()).device
    X = split['q'][:n].reshape(-1, d).astype(np.float64)
    Vt = split['v'][:n].reshape(-1, d).astype(np.float64)
    Z = encode_split(net, split, n).reshape(-1, D).astype(np.float64)
    T_ = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=dev)
    if d == 1:
        F4 = np.c_[np.ones(len(X)), X, X ** 2, X ** 3]
        c = _lstsq(F4, Z)[:, 0]
        h1 = c[1] + 2 * c[2] * X[:, 0] + 3 * c[3] * X[:, 0] ** 2
        h2 = 2 * c[2] + 6 * c[3] * X[:, 0]
        aq = net.dyn.accel(T_(F4 @ c[:, None]), T_((h1 * Vt[:, 0])[:, None])).double().cpu().numpy()
        ax = ((aq[:, 0] - h2 * Vt[:, 0] ** 2) / h1)[:, None]
    else:
        A = _lstsq(np.c_[X, np.ones(len(X))], Z)
        M, b = A[:d], A[-1]
        aq = net.dyn.accel(T_(X @ M + b), T_(Vt @ M)).double().cpu().numpy()
        ax = aq @ np.linalg.inv(M)
    lib = Library(sysm.lib, sysm.n_obj, sysm.od)
    allowed = allowed_features(lib, sysm.sym).numpy()
    Th = lib(T_(X), T_(Vt)).numpy().astype(np.float64)[:, allowed]
    names = [nm for nm, a_ in zip(lib.names, allowed) if a_]
    eqs, tp, fp, fn, errs, exact, coefs = [], 0, 0, 0, [], True, {}
    sg = np.sqrt((Th ** 2).mean(0)) + 1e-9
    Thn = Th / sg
    Gm, M_ = Thn.T @ Thn / len(Thn), len(Thn)
    pen = 0.01 + 0.003 * np.array([nm.startswith(('sin(', 'cos(')) for nm in names])
    for k in range(d):
        asc_k = np.sqrt((ax[:, k] ** 2).mean()) + 1e-9
        yk = ax[:, k] / asc_k
        _, S, wS, _ = best_subset_gram(Gm, Thn.T @ yk / M_, float((yk ** 2).mean()), pen, 3)
        w = np.zeros(len(names)); w[S] = wS * asc_k / sg[S]
        terms = sorted([(w[j], names[j]) for j in range(len(w)) if w[j] != 0], key=lambda t: -abs(t[0]))
        coefs.update({(n_, k): float(c_) for c_, n_ in terms})
        eqs.append(f"x{k + 1}'' = " + (' '.join(f'{c_:+.4g}*{n_}' for c_, n_ in terms) or '0'))
        pred, tru = {n_ for _, n_ in terms}, sysm.truth_terms.get(k, set())
        tp += len(pred & tru); fp += len(pred - tru); fn += len(tru - pred); exact &= (pred == tru)
        for (tn, kk), tv in sysm.truth_coef.items():
            if kk == k:
                got = dict((n_, c_) for c_, n_ in terms).get(tn, 0.0)
                errs.append(abs(got - tv) / abs(tv))
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    out = dict(equations=eqs, f1=2 * p * r / max(p + r, 1e-9), exact=bool(exact), coef_err_pct=100 * float(np.mean(errs)),
               n_terms=tp + fp, terms=[[n_, k, c_] for (n_, k), c_ in coefs.items()])
    return out


def equation_rollout_error(sysm, calib, split, n=48, sub=4):
    """Integrate the DISCOVERED SYMBOLIC equation (physical units) from the true initial states of `split`
    and compare with the true trajectories -> does the equation extrapolate like a law?"""
    if not calib:
        return None
    lib = Library(sysm.lib, sysm.n_obj, sysm.od)
    W = torch.zeros(lib.L, sysm.D)
    for n_, k, c_ in calib['terms']:
        W[lib.names.index(n_), k] = c_
    def acc(x, v):
        with torch.no_grad():
            return (lib(torch.from_numpy(x).float(), torch.from_numpy(v).float()) @ W).numpy().astype(np.float64)
    X, V = split['q'][:n].astype(np.float64), split['v'][:n].astype(np.float64)
    q, v, h, out = X[:, 0], V[:, 0], sysm.dt / sub, []
    for _ in range(X.shape[1] - 1):
        for _ in range(sub):
            k1q, k1v = v, acc(q, v)
            k2q, k2v = v + .5 * h * k1v, acc(q + .5 * h * k1q, v + .5 * h * k1v)
            k3q, k3v = v + .5 * h * k2v, acc(q + .5 * h * k2q, v + .5 * h * k2v)
            k4q, k4v = v + h * k3v, acc(q + h * k3q, v + h * k3v)
            q, v = q + h / 6 * (k1q + 2 * k2q + 2 * k3q + k4q), v + h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
            q, v = np.clip(q, -50, 50), np.clip(v, -500, 500)
        out.append(q)
    Xh = np.stack(out, 1)
    err = np.sqrt(((Xh - X[:, 1:]) ** 2).mean((0, 2)))
    return dict(rmse_curve=err.tolist(), rmse_short=float(err[:8].mean()), rmse_long=float(err.mean()),
                rel_long=float(err.mean() / X.std()))


@torch.no_grad()
def dynamics_error(net, sysm, split_cal, split_eval, n=48):
    """Dynamics-only accuracy in PHYSICAL units.  The latent->physical (affine) calibration is fitted on the TRAINING-regime
    split; the learned dynamics are then integrated from the true initial state of every trajectory of `split_eval`
    and compared with the true trajectory.  This isolates 'does the learned law extrapolate?' from 'can the CNN encode
    pixels it has never seen?'."""
    d, D = sysm.D, net.D
    if d != D:
        return None
    dev = next(net.parameters()).device
    Xc = split_cal['q'][:n].reshape(-1, d).astype(np.float64)
    Zc = encode_split(net, split_cal, n).reshape(-1, D).astype(np.float64)
    A = _lstsq(np.c_[Xc, np.ones(len(Xc))], Zc)
    M, b = A[:d], A[-1]
    Xe, Ve = split_eval['q'][:n].astype(np.float64), split_eval['v'][:n].astype(np.float64)
    T = Xe.shape[1]
    T_ = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=dev)
    q0, v0 = T_(Xe[:, 0] @ M + b), T_(Ve[:, 0] @ M)
    Qh = rollout(net.dyn, q0, v0, T - 1, net.dt, net.n_sub).double().cpu().numpy()
    Qh = np.nan_to_num(Qh, nan=1e3)
    Xh = (Qh - b) @ np.linalg.inv(M)
    sd = Xe.reshape(-1, d).std()
    err = np.sqrt(((Xh - Xe[:, 1:]) ** 2).mean((0, 2)))               # RMSE per step (physical units)
    return dict(rmse_curve=err.tolist(), rmse_short=float(err[:8].mean()), rmse_long=float(err.mean()),
                rel_long=float(err.mean() / sd))

def full_report(net, sysm, data, cfg):
    """Everything needed for the results tables of ONE trained model."""
    rep = dict(system=sysm.name, train_time=getattr(net, 'train_time', float('nan')))
    for sp in ('val', 'ext'):
        e = evaluate(net, data[sp], cfg['n_eval'])
        rep[sp] = {k: v for k, v in e.items()}
    for sp in ('val', 'ext'):
        rep[sp]['dyn'] = dynamics_error(net, sysm, data['val'], data[sp], cfg['n_eval'])
    al = latent_alignment(net, sysm, data['val'], cfg['n_eval'])
    rep['align'] = {k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in al.items()}
    if net.dyn.kind == 'law':
        rep['support'] = support_f1(net, sysm)
        rep['params'] = {k: list(v) for k, v in param_estimates(net, sysm, al).items()}
        rep['equations'] = equation_strings(net, sysm)
        rep['n_terms'] = rep['support']['n_terms']
        rep['calib'] = calibrated_equation(net, sysm, data['val'], cfg['n_eval'])
        for sp in ('val', 'ext'):
            rep[sp]['eq'] = equation_rollout_error(sysm, rep['calib'], data[sp], cfg['n_eval'])
    Z = encode_split(net, data['val'], cfg['n_eval']).reshape(-1, net.D)
    rep['id_hat'], rep['id_std'] = twonn_dim(Z)
    return rep


# =====================================================================================
# 7. Identifiability / uncertainty tools (training-free)
# =====================================================================================
def mutual_coherence(Th):
    A = Th - 0 * Th.mean(0)
    A = A / (np.linalg.norm(A, axis=0, keepdims=True) + 1e-12)
    G = np.abs(A.T @ A)
    np.fill_diagonal(G, 0)
    return float(G.max()), G


def library_on_truth(sysm, split, n=64):
    """Library matrix evaluated on GROUND-TRUTH states (for coherence / gauge analysis)."""
    q, v = split['q'][:n], split['v'][:n]
    lib = Library(sysm.lib, sysm.n_obj, sysm.od)
    th = lib(torch.from_numpy(q.reshape(-1, sysm.D)).float(), torch.from_numpy(v.reshape(-1, sysm.D)).float())
    return th.detach().numpy(), lib.names


def donoho_elad_bound(mu):
    return (1 + 1 / max(mu, 1e-12)) / 2          # unique sparsest solution if ||xi||_0 < this


def stlsq_numpy(Th, y, thr, alpha=1e-3, iters=10):
    sig = np.sqrt((Th ** 2).mean(0)) + 1e-9
    asc = np.sqrt((y ** 2).mean()) + 1e-9
    A, b = Th / sig, y / asc
    sup = np.ones(A.shape[1], bool)
    w = np.zeros(A.shape[1])
    for _ in range(iters):
        S = np.where(sup)[0]
        ww = np.linalg.solve(A[:, S].T @ A[:, S] / len(A) + alpha * np.eye(len(S)), A[:, S].T @ b / len(A))
        big = np.abs(ww) >= thr
        w[:] = 0; w[S] = ww
        if big.all() or not big.any():
            break
        sup[S[~big]] = False
    resid = np.sqrt(np.mean((A @ w - b) ** 2))
    return w * asc / sig, int((w != 0).sum()), float(resid)


@torch.no_grad()
def stability_selection(net, sysm, data, n_boot=30, thr=0.06, n_traj=96, seed=0):
    """Bootstrap over trajectories -> inclusion frequency of every library term (equation uncertainty)."""
    dyn, dt = net.dyn, sysm.dt
    X = data['train']['X'][:n_traj]
    Z = torch.cat([net.encode(X[i:i + 16].float()) for i in range(0, len(X), 16)], 0)
    q, v, a = stencil5(Z, dt)                                   # (N,T-4,D)
    th = dyn.lib(q, v).double()                                  # (N,T-4,L)
    rng = np.random.default_rng(seed)
    freq = np.zeros((dyn.L, dyn.D))
    for _ in range(n_boot):
        ii = torch.from_numpy(rng.integers(0, len(Z), len(Z)))
        T_, A_ = th[ii].reshape(-1, dyn.L).cpu().numpy(), a[ii].reshape(-1, dyn.D).double().cpu().numpy()
        for k in range(dyn.D):
            w, _, _ = stlsq_numpy(T_, A_[:, k], thr)
            freq[:, k] += (w != 0)
    return freq / n_boot


# =====================================================================================
# 8. Export / inference helpers (used by the application)
# =====================================================================================
def save_bundle(path, net, sysm, cfg, report=None):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    torch.save(dict(system=sysm.name, od=net.od, n_obj=net.n_obj, kind=net.dyn.kind, state=net.state_dict(),
                    dt=sysm.dt, n_sub=cfg['n_sub'], cfg={k: v for k, v in cfg.items()},
                    equations=equation_strings(net, sysm), names=getattr(net.dyn, 'lib', None) and net.dyn.lib.names,
                    report=report), path)


def load_bundle(path, device='cpu'):
    ck = torch.load(path, map_location=device, weights_only=False)
    sysm = SYSTEMS[ck['system']]
    cfg = dict(ck['cfg']); cfg['od'] = ck['od']
    net = build_net(sysm, cfg, ck['kind'], device)
    net.load_state_dict(ck['state'])
    net.eval(); net.dt, net.n_sub = ck['dt'], ck['n_sub']
    return net, sysm, ck


@torch.no_grad()
def predict_video(net, frames, horizon=48):
    """frames: float array/tensor (T>=5, O, H, W) in [0,1].  Returns dict(latent, predicted frames, equation)."""
    dev = next(net.parameters()).device
    x = torch.as_tensor(np.asarray(frames), dtype=torch.float32, device=dev)[None]
    Z = net.encode(x[:, :5])
    q, v, a = stencil5(Z, net.dt)
    Qh = rollout(net.dyn, Z[:, 2], v[:, 0], horizon, net.dt, net.n_sub)
    return dict(latent_obs=net.encode(x)[0].cpu().numpy(), latent_pred=Qh[0].cpu().numpy(),
                frames_pred=net.decode(Qh)[0].cpu().numpy(), equations=equation_strings(net))


def attach_runtime(net, sysm, cfg):
    net.dt, net.n_sub = sysm.dt, cfg['n_sub']
    return net


def video_to_frames(path, res=32, n_frames=None, stride=1, invert=False):
    """OPTIONAL: convert any video file into the (T,1,res,res) float tensor format used by the pipeline
    (grayscale, centre-crop to square, area-resize).  Needs `pip install opencv-python-headless`."""
    import cv2
    cap, fr = cv2.VideoCapture(path), []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        h, w = g.shape
        s = min(h, w)
        g = g[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
        g = cv2.resize(g, (res, res), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        fr.append(1 - g if invert else g)
    fr = np.stack(fr[::stride])
    fr = (fr - fr.min()) / (fr.max() - fr.min() + 1e-8)
    return fr[:n_frames, None]
