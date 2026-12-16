"""Physics interpretation of a discovered law: named laws, derived quantities, symmetry tests, conservation analysis."""
import math
import numpy as np

G_STD = 9.81


def _f(v, d=4):
    return float(f'{v:.{d}g}')


def interpret(law, meta, X=None, dt=0.1):
    """Return list of findings: dict(title, statement, params=[(label, value, unit)], note)."""
    kind, F = law.kind, []
    unit_q = meta.get('unit_q', 'u')
    L = lambda u: u
    if kind in ('angle', 'line'):
        cs, ck, cv, c3 = law.coef('sin(q1)'), law.coef('q1'), law.coef('v1'), law.coef('q1^3')
        w2 = None
        if cs < 0:
            w2 = -cs
            p = [('g / L', _f(w2), 's⁻²'), ('small-swing angular frequency ω₀ = √(g/L)', _f(math.sqrt(w2)), 'rad/s'),
                 ('small-swing period T₀ = 2π/ω₀', _f(2 * math.pi / math.sqrt(w2)), 's')]
            note = ''
            Rm = meta.get('radius_m')
            if Rm:
                p.append(('pendulum length from the video (given scale)', _f(Rm), 'm'))
                p.append(('implied g = (g/L)·L', _f(w2 * Rm), 'm/s²'))
                note = 'g is computed from the pendulum length measured in the video using the pixel scale you entered.'
            else:
                p.append(('length if g = 9.81 m/s²', _f(G_STD / w2), 'm'))
                note = 'Without a length scale only g/L is determined from video; the length shown assumes g = 9.81 m/s².'
            if X is not None and len(X):
                am = float(np.max(np.abs(X[:, 0])))
                T0 = 2 * math.pi / math.sqrt(w2)
                Tn = T0 * (1 + am ** 2 / 16 + 11 * am ** 4 / 3072) if am < 2.2 else None
                p.append(('observed amplitude', _f(math.degrees(am), 3), '°'))
                if Tn:
                    p.append(('predicted period at this amplitude', _f(Tn), 's'))
            F.append(dict(title='Pendulum law', statement='The angular acceleration is proportional to −sin θ. Gravity pulls the bob back toward the lowest point, and the pull is not proportional to the angle for large swings.',
                          params=p, note=note, tag='pendulum'))
        elif ck < 0:
            w2 = -ck
            t = 'Hooke’s law (simple harmonic motion)'
            st = 'The acceleration is proportional to −x: a linear restoring force, as in an ideal spring or a small-angle pendulum.'
            F.append(dict(title=t, statement=st, tag='harmonic',
                          params=[('stiffness per unit mass k/m', _f(w2), 's⁻²'), ('angular frequency ω = √(k/m)', _f(math.sqrt(w2)), 'rad/s'),
                                  ('frequency f', _f(math.sqrt(w2) / (2 * math.pi)), 'Hz'), ('period T = 2π/ω', _f(2 * math.pi / math.sqrt(w2)), 's')],
                          note='If the object is a pendulum swinging through small angles, k/m equals g/L.' if kind == 'angle' else ''))
            if abs(c3) > 0:
                F.append(dict(title='Anharmonic correction', tag='anharmonic', statement=('Softening' if c3 > 0 else 'Hardening') + ' spring: the restoring force grows ' + ('slower' if c3 > 0 else 'faster') + ' than linearly at large displacement.',
                              params=[('cubic coefficient', _f(c3), 's⁻² / ' + unit_q + '²')], note=''))
        if cv < 0:
            g = -cv
            w = math.sqrt(w2) if w2 else None
            p = [('damping rate γ', _f(g), 's⁻¹'), ('amplitude e-folding time 2/γ', _f(2 / g), 's'), ('energy half-life ln2/γ', _f(math.log(2) / g), 's')]
            if w:
                p.append(('quality factor Q = ω/γ', _f(w / g), ''))
            F.append(dict(title='Viscous damping (friction ∝ velocity)', tag='damping', statement='A velocity-dependent term removes energy: the motion decays exponentially. Time-reversal symmetry is broken.', params=p, note=''))
        if not F:
            F.append(dict(title='No standard law matched', tag='none', statement='The recovered terms do not match a pendulum, spring or damping law. See the equation tab.', params=[], note=''))
        return F
    if kind == 'xy':
        ps = {p: (law.coef(f'q1/r1^{p}', 0), law.coef(f'q2/r1^{p}', 1)) for p in (1, 2, 3)}
        pbest = max(ps, key=lambda p: abs(ps[p][0]) + abs(ps[p][1]))
        cx, cy = ps[pbest]
        if abs(cx) + abs(cy) > 0:
            c = -(cx + cy) / 2
            iso = 1 - abs(cx - cy) / max(abs(cx) + abs(cy), 1e-12)
            n = pbest - 1
            p = [('force-law exponent n  (force ∝ 1/rⁿ)', n, ''), ('strength μ', _f(c), f'{unit_q}^{n + 1}/s²'), ('x/y coefficient agreement (isotropy)', _f(iso, 3), '')]
            if X is not None:
                r = np.hypot(X[:, 0], X[:, 1])
                p += [('mean orbital radius observed', _f(r.mean()), unit_q), ('closest approach', _f(r.min()), unit_q), ('farthest point', _f(r.max()), unit_q)]
                if n == 2 and c > 0:
                    a = (r.min() + r.max()) / 2
                    p.append(('Kepler period for this orbit T = 2π√(a³/μ)', _f(2 * math.pi * math.sqrt(a ** 3 / c)), 's'))
            title = {2: 'Inverse-square central force (Newtonian gravity / Coulomb)'}.get(n, f'Central force ∝ 1/r^{n}')
            st = ('The acceleration points toward a fixed centre and falls off as 1/r². Orbits are conic sections and Kepler’s laws hold: equal areas in equal times, and T² ∝ a³.' if n == 2
                  else f'The acceleration points toward a fixed centre and falls off as 1/r^{n}.')
            F.append(dict(title=title, statement=st, params=p, tag='central', note='Angular momentum is conserved because the force is central.' if iso > 0.9 else ''))
        lin = [law.coef('q1', 0), law.coef('q2', 1)]
        if lin[0] < 0 or lin[1] < 0:
            F.append(dict(title='Isotropic Hooke’s law', tag='harmonic', statement='A linear restoring force in both directions.', params=[('k/m', _f(-np.mean([c for c in lin if c < 0])), 's⁻²')], note=''))
        g = law.coef('1', 1)
        if g != 0:
            F.append(dict(title='Uniform gravitational field (projectile motion)', tag='gravity', statement='A constant acceleration along y.', params=[('g', _f(-g), f'{unit_q}/s²')], note='Equals 9.81 m/s² when the unit is metres.'))
        dv = [law.coef('v1', 0), law.coef('v2', 1)]
        if min(dv) < 0:
            F.append(dict(title='Viscous drag', tag='damping', statement='A force opposing velocity removes energy.', params=[('drag rate', _f(-np.mean([c for c in dv if c < 0])), 's⁻¹')], note=''))
        return F or [dict(title='No standard law matched', tag='none', statement='See the equation tab.', params=[], note='')]
    if kind == 'xy2':
        found = False
        for p in (3, 2, 1, 0):
            c1 = (law.coef(f'd1_12/r_12^{p}', 0) + law.coef(f'd2_12/r_12^{p}', 1)) / 2
            c2 = (law.coef(f'd1_12/r_12^{p}', 2) + law.coef(f'd2_12/r_12^{p}', 3)) / 2
            if c1 == 0 and c2 == 0:
                continue
            found = True
            n = p - 1 if p > 0 else -1
            pr = []
            ratio = abs(c1 / c2) if c2 else float('nan')
            third = (c1 < 0 < c2) or (c2 < 0 < c1)
            pr = [('force-law exponent n (force ∝ 1/rⁿ)' if p > 0 else 'force law', n if p > 0 else 'linear (spring)', ''),
                  ('acceleration coefficient of body 1', _f(c1), ''), ('acceleration coefficient of body 2', _f(c2), ''),
                  ('mass ratio m₂ / m₁ = |c₁ / c₂|', _f(ratio), ''), ('opposite signs (Newton’s third law)', 'yes' if third else 'no', ''),
                  ('total strength G(m₁+m₂) = |c₁|+|c₂|', _f(abs(c1) + abs(c2)), 'u³/s²' if p == 3 else '')]
            title = 'Mutual inverse-square attraction (Newton’s law of gravitation)' if p == 3 else (f'Pairwise central force ∝ 1/r^{n}' if p > 0 else 'Coupled by a spring')
            F.append(dict(title=title, tag='pair', statement='Each body accelerates toward the other. The accelerations have opposite signs and their ratio equals the inverse mass ratio, so m₁a₁ + m₂a₂ = 0: momentum is conserved (Newton’s third law).' if third else 'The two bodies interact through their separation.',
                          params=pr, note='Only ratios of masses are identifiable from video; the absolute scale is a choice of units.'))
            break
        return F or [dict(title='No standard law matched', tag='none', statement='See the equation tab.', params=[], note='')]
    return []


# ------------------------------------------------------------------ symmetry
def _rot2(x, phi, n):
    x = x.reshape(len(x), n, 2)
    c, s = np.cos(phi)[:, None], np.sin(phi)[:, None]
    return np.stack([c * x[..., 0] - s * x[..., 1], s * x[..., 0] + c * x[..., 1]], -1).reshape(len(x), -1)


def symmetry_report(law, X, V, seed=0):
    rng = np.random.default_rng(seed)
    n = min(len(X), 200)
    idx = rng.choice(len(X), n, replace=False)
    x, v = X[idx], V[idx]
    a = law.accel(x, v)
    nrm = np.sqrt(np.mean(a ** 2)) + 1e-12
    rel = lambda b, ref: float(np.sqrt(np.mean((b - ref) ** 2)) / nrm)
    out = [('Time reversal  (v → −v leaves a unchanged)', rel(law.accel(x, -v), a), 'The motion looks the same when the film is played backwards.'),
           ('Parity  (x, v → −x, −v flips a)', rel(law.accel(-x, -v), -a), 'Mirror symmetry about the equilibrium point or centre.'),
           ('Velocity independence  (no friction-like terms)', rel(law.accel(x, 0 * v), a), 'Needed for mechanical energy to be conserved.')]
    D = law.D
    if law.od == 2:
        sd = x.std() + 1e-9
        c = np.tile(rng.normal(size=(n, 1, 2)) * sd, (1, law.n_obj, 1)).reshape(n, -1)
        out.append(('Translation  (shift all positions)', rel(law.accel(x + c, v), a), 'Physics does not depend on where the experiment is placed.'))
        phi = rng.uniform(0, 2 * math.pi, n)
        out.append(('Rotation  (rotate positions, velocities, accelerations)', rel(law.accel(_rot2(x, phi, law.n_obj), _rot2(v, phi, law.n_obj)), _rot2(a, phi, law.n_obj)), 'Physics does not depend on orientation.'))
        u = np.tile(rng.normal(size=(n, 1, 2)) * (v.std() + 1e-9), (1, law.n_obj, 1)).reshape(n, -1)
        out.append(('Galilean boost  (add a constant velocity)', rel(law.accel(x, v + u), a), 'Physics looks the same in a uniformly moving frame.'))
    res = [dict(test=t, residual=r, holds=bool(r < 0.04), meaning=m) for t, r, m in out]
    if law.n_obj == 1 and law.od == 2:
        for q in res:
            if q['test'].startswith('Translation'):
                q['meaning'] += ' A fixed attracting centre breaks it, so “broken” is the expected answer for orbits around a fixed centre.'; q['expected'] = False
    return res


# ------------------------------------------------------------------ conservation
def _cumtrapz(y, x):
    return np.concatenate([[0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x))])


def energy_functions(law, X):
    """Return function E(x,v) for the discovered law (potential from the force field), plus a description."""
    D = law.D
    if D == 1:
        lo, hi = X[:, 0].min(), X[:, 0].max()
        pad = 0.6 * (hi - lo + 1e-6)
        g = np.linspace(min(lo, 0) - pad, max(hi, 0) + pad, 801)
        f = law.accel(g[:, None], np.zeros((len(g), 1)))[:, 0]
        V = -_cumtrapz(f, g); V -= np.interp(0.0, g, V)
        return (lambda x, v: 0.5 * v[:, 0] ** 2 + np.interp(x[:, 0], g, V)), 'E = ½ẋ² + V(x),  V = −∫ a dx'
    if law.n_obj == 1:
        r = np.hypot(X[:, 0], X[:, 1])
        g = np.geomspace(max(r.min() * 0.5, 1e-3), r.max() * 1.5 + 1e-3, 1200)
        f = law.accel(np.c_[g, 0 * g], np.zeros((len(g), 2)))[:, 0]
        V = -_cumtrapz(f, g)
        return (lambda x, v: 0.5 * (v ** 2).sum(1) + np.interp(np.hypot(x[:, 0], x[:, 1]), g, V)), 'E = ½|v|² + V(r),  V = −∫ a_r dr'
    r = np.hypot(X[:, 0] - X[:, 2], X[:, 1] - X[:, 3])
    g = np.geomspace(max(r.min() * 0.5, 1e-3), r.max() * 1.5 + 1e-3, 1200)
    q = np.zeros((len(g), 4)); q[:, 0] = g
    a = law.accel(q, np.zeros((len(g), 4)))
    m2 = float(np.median(np.hypot(a[:, 0], a[:, 1]) / np.maximum(np.hypot(a[:, 2], a[:, 3]), 1e-12)))
    U = -_cumtrapz(a[:, 0], g)                                    # m1 = 1
    return (lambda x, v: 0.5 * (v[:, :2] ** 2).sum(1) + 0.5 * m2 * (v[:, 2:] ** 2).sum(1) + np.interp(np.hypot(x[:, 0] - x[:, 2], x[:, 1] - x[:, 3]), g, U)), \
        f'E = ½m₁v₁² + ½m₂v₂² + U(r),  m₂/m₁ = {m2:.3g}'


def conservation_report(law, X, V, dt, horizon=None):
    """Conserved quantities along (a) the observed trajectory and (b) the law integrated forward from frame 0."""
    T = len(X)
    horizon = horizon or T - 1
    Xs, Vs = law.simulate(X[0], V[0], horizon, dt)
    res = []
    Ef, desc = energy_functions(law, np.vstack([X, Xs]))
    def stat(series):
        s = np.asarray(series)
        scale = max(np.abs(s).mean(), np.abs(s - s.mean()).max() * 0 + 1e-12)
        return float((s.max() - s.min()) / max(np.abs(s).mean(), 1e-9))
    Eo, Es = Ef(X, V), Ef(Xs, Vs)
    frictional = abs(law.coef('v1', 0)) > 0 or abs(law.coef('v2', 1)) > 0
    res.append(dict(name='Mechanical energy', formula=desc, observed=Eo.tolist(), law=Es.tolist(), drift_observed=stat(Eo), drift_law=stat(Es),
                    verdict=('decays (dissipative law)' if frictional else ('conserved' if stat(Es) < 0.03 else 'not conserved')),
                    expected='conserved' if not frictional else 'decays'))
    if law.od == 2 and law.n_obj == 1:
        Lo = X[:, 0] * V[:, 1] - X[:, 1] * V[:, 0]
        Ls = Xs[:, 0] * Vs[:, 1] - Xs[:, 1] * Vs[:, 0]
        res.append(dict(name='Angular momentum', formula='L = x v_y − y v_x', observed=Lo.tolist(), law=Ls.tolist(), drift_observed=stat(Lo), drift_law=stat(Ls),
                        verdict='conserved' if stat(Ls) < 0.03 else 'not conserved', expected='conserved'))
    if law.od == 2 and law.n_obj == 2:
        a = law.accel(np.array([[1., 0, 0, 0]]), np.zeros((1, 4)))[0]
        m2 = float(np.hypot(a[0], a[1]) / max(np.hypot(a[2], a[3]), 1e-12))
        Po = V[:, :2] + m2 * V[:, 2:]; Ps = Vs[:, :2] + m2 * Vs[:, 2:]
        po, ps = np.hypot(Po[:, 0], Po[:, 1]), np.hypot(Ps[:, 0], Ps[:, 1])
        sp = lambda P: float(np.sqrt(((P - P.mean(0)) ** 2).sum(1)).max() / max(np.hypot(*P.mean(0)), np.sqrt((V ** 2).mean()) * 0.5 + 1e-9))
        res.append(dict(name='Total momentum', formula='P = m₁v₁ + m₂v₂ (m₁ = 1)', observed=po.tolist(), law=ps.tolist(), drift_observed=sp(Po), drift_law=sp(Ps),
                        verdict='conserved' if sp(Ps) < 0.03 else 'not conserved', expected='conserved'))
    return res, dict(X=Xs.tolist(), V=Vs.tolist())
