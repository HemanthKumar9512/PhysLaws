"""Symbolic law container: evaluation, simulation, pretty printing (unicode + LaTeX)."""
import math, re
import numpy as np
import torch
from . import core as pl

SYMS = {'angle': (['θ'], ['θ̇'], ['\\theta']), 'line': (['x'], ['ẋ'], ['x']), 'xy': (['x', 'y'], ['ẋ', 'ẏ'], ['x', 'y']),
        'xy2': (['x₁', 'y₁', 'x₂', 'y₂'], ['ẋ₁', 'ẏ₁', 'ẋ₂', 'ẏ₂'], ['x_1', 'y_1', 'x_2', 'y_2'])}
SUP = {'0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴'}


def _dd(sym):
    return 'd²' + sym + '/dt²'


def _lead(c, first):
    return (('−' if c < 0 else ('' if first else '+')) if first else ('−' if c < 0 else '+'))


def pretty_term(name, kind, k, latex=False):
    q, v, ql = SYMS[kind]
    D = len(q)
    qn = {f'q{i + 1}': (ql[i] if latex else q[i]) for i in range(D)}
    vn = {f'v{i + 1}': (('\\dot{%s}' % ql[i]) if latex else v[i]) for i in range(D)}
    sub = lambda t: qn.get(t) or vn.get(t) or t
    pw = lambda b, e: (f'{b}^{{{e}}}' if latex else b + SUP.get(e, '^' + e))
    m = re.fullmatch(r'(sin|cos)\(q(\d+)\)', name)
    if m:
        return (f'\\{m.group(1)}\\,{sub("q" + m.group(2))}' if latex else f'{m.group(1)} {sub("q" + m.group(2))}')
    m = re.fullmatch(r'q(\d+)/r(\d+)\^(\d+)', name)
    if m:
        r = 'r' if kind != 'xy2' else (f'r_{m.group(2)}' if latex else 'r' + '₁₂'[int(m.group(2)) - 1 if False else 0:0] + ['₁', '₂'][int(m.group(2)) - 1])
        num = sub('q' + m.group(1))
        return f'\\frac{{{num}}}{{{pw(r, m.group(3))}}}' if latex else f'{num}/{pw(r, m.group(3))}'
    m = re.fullmatch(r'd(\d)_(\d)(\d)/r_\d+\^(\d+)', name)
    if m:
        c, a, b, p = int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4)
        qa, qb = sub(f'q{(a - 1) * 2 + c}'), sub(f'q{(b - 1) * 2 + c}')
        if latex:
            den = 'r_{12}' if p == '0' else pw('r_{12}', p)
            return f'({qa}-{qb})' if p == '0' else f'\\frac{{{qa}-{qb}}}{{{den}}}'
        return f'({qa}−{qb})' if p == '0' else f'({qa}−{qb})/{pw("r₁₂", p)}'
    if name == '1':
        return '1'
    parts = []
    for tok in name.split('*'):
        mm = re.fullmatch(r'([qv]\d+)(?:\^(\d+))?', tok)
        if mm:
            parts.append(pw(sub(mm.group(1)), mm.group(2)) if mm.group(2) else sub(mm.group(1)))
        else:
            parts.append(tok)
    return (' '.join(parts)) if latex else '·'.join(parts)


def fmt_num(c, digits=4):
    return f'{abs(c):.{digits}g}'


def pretty_equations(terms, kind):
    """terms: [(name,k,coef)] -> list of dict(lhs, rhs, latex)"""
    q, v, ql = SYMS[kind]
    out = []
    for k in range(len(q)):
        ts = sorted([(c, n) for (n, kk, c) in terms if kk == k], key=lambda t: -abs(t[0]))
        lhs, lhs_l = _dd(q[k]), '\\ddot{%s}' % ql[k]
        if not ts:
            out.append(dict(lhs=lhs, rhs='0', latex=f'{lhs_l} = 0')); continue
        rhs, rl = '', ''
        for i, (c, n) in enumerate(ts):
            sg = ('−' if c < 0 else '') if i == 0 else (' − ' if c < 0 else ' + ')
            sgl = ('-' if c < 0 else '') if i == 0 else (' - ' if c < 0 else ' + ')
            pt, ptl = pretty_term(n, kind, k), pretty_term(n, kind, k, True)
            rhs += sg + fmt_num(c) + ('' if n == '1' else ('·' if not pt.startswith(('sin', 'cos', '(')) else ' ') + pt) if n != '1' else sg + fmt_num(c)
            rl += sgl + fmt_num(c) + ('' if n == '1' else ' ' + ptl)
        out.append(dict(lhs=lhs, rhs=rhs, latex=f'{lhs_l} = {rl}'))
    return out


class SymbolicLaw:
    def __init__(self, lib_spec, n_obj, od, terms, kind, allowed=None):
        self.lib = pl.Library(lib_spec, n_obj, od)
        self.lib.alpha.data.fill_(1.0)
        self.D, self.kind, self.n_obj, self.od, self.spec = n_obj * od, kind, n_obj, od, lib_spec
        self.terms = [(n, int(k), float(c)) for n, k, c in terms]
        self.W = torch.zeros(self.lib.L, self.D)
        for n, k, c in self.terms:
            self.W[self.lib.names.index(n), k] = c

    def accel(self, x, v):
        with torch.no_grad():
            x, v = np.atleast_2d(x), np.atleast_2d(v)
            return (self.lib(torch.from_numpy(x).float(), torch.from_numpy(v).float()) @ self.W).numpy().astype(np.float64)

    def simulate(self, x0, v0, n, dt, sub=8):
        h = dt / sub
        q, v = np.atleast_2d(np.asarray(x0, float)), np.atleast_2d(np.asarray(v0, float))
        X, V = [q[0].copy()], [v[0].copy()]
        for _ in range(n):
            for _ in range(sub):
                k1q, k1v = v, self.accel(q, v)
                k2q, k2v = v + .5 * h * k1v, self.accel(q + .5 * h * k1q, v + .5 * h * k1v)
                k3q, k3v = v + .5 * h * k2v, self.accel(q + .5 * h * k2q, v + .5 * h * k2v)
                k4q, k4v = v + h * k3v, self.accel(q + h * k3q, v + h * k3v)
                q = q + h / 6 * (k1q + 2 * k2q + 2 * k3q + k4q)
                v = v + h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
                q, v = np.clip(q, -1e4, 1e4), np.clip(v, -1e5, 1e5)
            X.append(q[0].copy()); V.append(v[0].copy())
        return np.array(X), np.array(V)

    def coef(self, name, k=0):
        for n, kk, c in self.terms:
            if n == name and kk == k:
                return c
        return 0.0

    def equations(self):
        return pretty_equations(self.terms, self.kind)

    def to_json(self):
        return dict(spec=self.spec, n_obj=self.n_obj, od=self.od, kind=self.kind, terms=self.terms)

    @staticmethod
    def from_json(j):
        sp = j['spec']
        for key in ('rad_self', 'rad_pair'):
            if key in sp:
                sp[key] = tuple(sp[key])
        return SymbolicLaw(sp, j['n_obj'], j['od'], j['terms'], j['kind'])
