"""Fast checks (< 1 min):  python -m pytest -q"""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from physlaw import core as pl, demos, ingest as ig, analysis as an
from physlaw.symbolic import SymbolicLaw
from physlaw import physics as ph
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def _track(key, kind):
    v = ig.read_video(os.path.join(ROOT, 'demo_videos', key + '.mp4'))
    trk = ig.track_generic(v['frames'])
    return v, trk, ig.coords_from_tracks(trk['tracks'], kind)

def test_pendulum_law_from_tracking():
    v, trk, (X, meta) = _track('pendulum', 'angle')
    assert trk['K'] == 1 and ig.classify_motion(trk['tracks']) == 'angle'
    sysm = pl.generic_system(1, 1, v['dt'], 24)
    lib = pl.Library(sysm.lib, 1, 1)
    cl = an.classical_fit(sysm.lib, 1, 1, pl.allowed_features(lib, sysm.ladder[0]).numpy().astype(bool), X, v['dt'], 'angle', n_boot=10)
    assert [t[0] for t in cl['law'].terms] == ['sin(q1)']
    assert abs(cl['law'].terms[0][2] + 9.81) < 0.15

def test_kepler_inverse_square_and_centre():
    v, trk, (X, meta) = _track('kepler_eccentric', 'xy')
    sysm = pl.generic_system(1, 2, v['dt'], 24)
    st = an.pick_structure(sysm, 2, X, v['dt'], 'xy')
    cl = an.classical_fit(sysm.lib, 1, 2, st['allowed'], X - st['origin'], v['dt'], 'xy', n_boot=10)
    assert {t[0] for t in cl['law'].terms} == {'q1/r1^3', 'q2/r1^3'}
    mu = -np.mean([t[2] for t in cl['law'].terms])
    assert abs(mu / 64 ** 3 - 1) < 0.03

def test_symbolic_simulation_conserves_energy():
    law = SymbolicLaw(dict(poly=3, trig=True), 1, 1, [('sin(q1)', 0, -9.81)], 'angle')
    X, V = law.simulate([1.0], [0.0], 80, 0.1)
    cons, _ = ph.conservation_report(law, X, V, 0.1)
    assert cons[0]['verdict'] == 'conserved'

def test_demo_videos_exist():
    for k in demos.DEMOS:
        assert os.path.getsize(os.path.join(ROOT, 'demo_videos', k + '.mp4')) > 5000
