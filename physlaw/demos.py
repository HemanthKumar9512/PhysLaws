"""Built-in demo videos: physically simulated, rendered at 256x256, 30 fps (the same camera as the pretrained models)."""
import os, math
import numpy as np
from . import core as pl

FPS, RES, SIGMA = 30, 256, 1.6 * 256 / 32

def _kepler(r0, kap, phi, sgn=1):
    q = np.array([[r0 * math.cos(phi), r0 * math.sin(phi)]])
    sp = sgn * kap * math.sqrt(pl.MU_KEP / r0)
    return q, np.array([[-sp * math.sin(phi), sp * math.cos(phi)]])

def _twobody(rho, kap, phi, c, u, sgn=1):
    mu = pl.M1 + pl.M2
    d = np.array([[rho * math.cos(phi), rho * math.sin(phi)]])
    sp = sgn * kap * math.sqrt(mu / rho)
    vr = np.array([[-sp * math.sin(phi), sp * math.cos(phi)]])
    c, u = np.array([c]), np.array([u])
    return (np.concatenate([c + pl.M2 / mu * d, c - pl.M1 / mu * d], -1), np.concatenate([u + pl.M2 / mu * vr, u - pl.M1 / mu * vr], -1))

DEMOS = {
    'pendulum':        dict(system='pendulum', title='Pendulum', secs=8, ic=lambda: (np.array([[1.0]]), np.array([[0.3]])),
                            blurb='A pendulum swinging through about 57 degrees (inside the range the models were trained on).'),
    'pendulum_large':  dict(system='pendulum', title='Pendulum, large swing', secs=8, ic=lambda: (np.array([[2.3]]), np.array([[0.0]])),
                            blurb='A 130 degree swing, far beyond the training range: the small-angle approximation fails here.'),
    'spring':          dict(system='spring', title='Spring-mass', secs=8, ic=lambda: (np.array([[0.5]]), np.array([[0.5]])),
                            blurb='A mass on an ideal spring.'),
    'damped_spring':   dict(system='damped_spring', title='Damped spring', secs=10, ic=lambda: (np.array([[0.55]]), np.array([[0.0]])),
                            blurb='A spring with friction: the oscillation slowly dies out.'),
    'kepler':          dict(system='kepler', title='Orbit', secs=10, ic=lambda: _kepler(1.1, 0.95, 0.6),
                            blurb='A body orbiting a fixed centre (the dot) under an attractive force.'),
    'kepler_eccentric': dict(system='kepler', title='Eccentric orbit', secs=10, ic=lambda: _kepler(1.3, 0.75, 2.0, -1),
                             blurb='A stretched orbit with a close pass of the centre, outside the training range.'),
    'twobody':         dict(system='twobody', title='Two bodies', secs=10, ic=lambda: _twobody(1.1, 0.95, 0.4, (0.1, -0.05), (0.08, 0.05)),
                            blurb='Two bodies attracting each other (red and green), drifting through the frame.'),
}

def simulate_demo(key):
    d = DEMOS[key]; s = pl.SYSTEMS[d['system']]
    q, v = d['ic']()
    n = int(d['secs'] * FPS); h = 1.0 / FPS / 10
    Q = [q]
    for _ in range(n - 1):
        for _ in range(10):
            q, v = pl._rk4_np(s.accel, q, v, h)
        Q.append(q)
    return s, np.stack(Q, 1).astype(np.float32)          # (1,T,d)

def render_demo_frames(key):
    s, Q = simulate_demo(key)
    img = pl.render(s, Q, res=RES, sigma_px=SIGMA)[0]    # (T,O,H,W)
    if img.shape[1] == 2:
        rgb = np.stack([img[:, 0], img[:, 1], 0 * img[:, 0]], -1)
    else:
        rgb = np.repeat(img[:, 0][..., None], 3, -1)
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8), s

def write_demo(key, out_dir):
    import imageio
    fr, s = render_demo_frames(key)
    p = os.path.join(out_dir, f'{key}.mp4')
    imageio.mimwrite(p, list(fr), fps=FPS, codec='libx264', quality=8, macro_block_size=1, pixelformat='yuv420p')
    return p

def make_all(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    return [write_demo(k, out_dir) for k in DEMOS]
