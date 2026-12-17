"""Video ingest: decode -> time-stride -> object tracking -> network-ready 32x32 object channels -> physical coordinates."""
import math, itertools
import numpy as np
import cv2

NET_RES = 32


# ------------------------------------------------------------------ decoding
def read_video(path, max_side=256, target_dt=0.1, max_frames=360, fps_override=None):
    """Returns dict(frames (T,H,W,3) uint8 RGB, fps, stride, dt, T_total, size).
    Frames are time-strided and downscaled while decoding, so memory stays bounded by max_frames small frames
    (important on low-memory hosts: decoding a full-resolution phone video first can need several GB)."""
    def _fps(f):
        if fps_override:
            f = float(fps_override)
        return f if f and np.isfinite(f) and 0 < f <= 1000 else 30.0

    def _decode(it, fps):
        stride = max(1, int(round(target_dt * fps)))
        sel, n, size, s = [], 0, None, 1.0
        for im in it:
            if size is None:
                H, W = im.shape[:2]
                size, s = (W, H), min(1.0, max_side / max(H, W))
            if n % stride == 0 and len(sel) < max_frames:
                if s < 1.0:
                    im = cv2.resize(im, (int(round(size[0] * s)), int(round(size[1] * s))), interpolation=cv2.INTER_AREA)
                sel.append(im)
            n += 1
        return sel, n, size, s, stride

    def _cv_frames(cap):
        while True:
            ok, im = cap.read()
            if not ok:
                break
            yield cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

    def _io_frames(rd):
        for im in rd:
            im = np.asarray(im)
            if im.ndim == 2:
                im = np.stack([im] * 3, -1)
            yield im[..., :3]

    sel, n = [], 0
    cap = cv2.VideoCapture(path)
    if cap.isOpened():
        fps = _fps(cap.get(cv2.CAP_PROP_FPS))
        sel, n, size, s, stride = _decode(_cv_frames(cap), fps)
        cap.release()
    if n < 10:                                            # fallback decoder (gif, odd codecs)
        import imageio
        rd = imageio.get_reader(path)
        fps = _fps(rd.get_meta_data().get('fps'))
        sel, n, size, s, stride = _decode(_io_frames(rd), fps)
        rd.close()
    if n < 10:
        raise ValueError('The video has fewer than 10 readable frames.')
    if len(sel) < 12:
        raise ValueError(f'Only {len(sel)} usable frames after time-sampling ({fps:.1f} fps). Use a longer clip (>= 4 s).')
    return dict(frames=np.stack(sel), fps=float(fps), stride=stride, dt=stride / fps, T_total=n,
                size=size, scale_used=s)


# ------------------------------------------------------------------ tracking
def _centroid(d, mask):
    ys, xs = np.nonzero(mask)
    w = d[ys, xs].astype(np.float64) + 1e-6
    return (np.sum(xs * w) / w.sum() + 0.5, np.sum(ys * w) / w.sum() + 0.5)


def _interp_nan(a):
    a = a.copy()
    for k in range(a.shape[1]):
        for j in range(a.shape[2]):
            v = a[:, k, j]
            bad = ~np.isfinite(v)
            if bad.all():
                raise ValueError('An object could not be tracked in any frame.')
            if bad.any():
                v[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), v[~bad])
    return a


def track_generic(frames, n_objects='auto', _bg=None, _refine=True, _alt=True):
    """Background subtraction + connected components. Returns dict(tracks (T,K,2) px, labels list, diff (T,H,W), K)."""
    fr = frames.astype(np.int16)
    bg = np.median(frames, axis=0).astype(np.int16) if _bg is None else _bg.astype(np.int16)
    diff = np.abs(fr - bg).sum(-1) / 3.0                                  # (T,H,W)
    d8 = np.clip(diff, 0, 255).astype(np.uint8)
    peak = np.percentile(d8[d8 > 0], 99) if (d8 > 0).any() else 0
    if peak < 8:
        raise ValueError('No moving object found: the frames hardly differ from the background. Use a fixed camera and a clearly visible object.')
    thr, _ = cv2.threshold(d8[d8 > 8].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(10, min(thr, 0.5 * peak))
    H, W = d8.shape[1:]
    k = max(3, int(round(0.012 * max(H, W))) | 1)
    ker = np.ones((k, k), np.uint8)
    cands, labs = [], []
    for t in range(len(d8)):
        m = (d8[t] > thr).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ker)
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        items = []
        for i in range(1, n):
            if st[i, cv2.CC_STAT_AREA] >= max(6, 0.00015 * H * W):
                items.append((st[i, cv2.CC_STAT_AREA], i))
        items.sort(reverse=True)
        cands.append([(a, i, _centroid(diff[t], lab == i)) for a, i in items[:3]])
        labs.append(lab)
    amax = max((c[0][0] for c in cands if c), default=0)
    if amax == 0:
        raise ValueError('The moving object is too small to track. Move the camera closer or use a larger object.')
    counts = [sum(1 for a, _, _ in c if a >= 0.35 * amax) for c in cands]
    K = int(np.clip(int(np.median(counts)), 1, 2)) if n_objects == 'auto' else int(n_objects)
    T = len(cands)
    tr = np.full((T, K, 2), np.nan); lid = np.zeros((T, K), int)
    prev = None; vel = np.zeros((K, 2))
    for t in range(T):
        c = [x for x in cands[t] if x[0] >= 0.25 * amax][:max(K, 1)]
        if not c:
            continue
        if prev is None:
            if len(c) < K:
                continue
            c = sorted(c[:K], key=lambda x: x[2][0])
            for j, (a, i, p) in enumerate(c):
                tr[t, j], lid[t, j] = p, i
            prev = tr[t].copy(); continue
        pred = prev + vel
        if K == 1:
            j = min(range(len(c)), key=lambda q: np.hypot(c[q][2][0] - pred[0, 0], c[q][2][1] - pred[0, 1]))
            tr[t, 0], lid[t, 0] = c[j][2], c[j][1]
        else:
            if len(c) >= 2:
                best = min(itertools.permutations(range(len(c)), 2),
                           key=lambda pm: sum(np.hypot(c[pm[o]][2][0] - pred[o, 0], c[pm[o]][2][1] - pred[o, 1]) for o in range(2)))
                for o in range(2):
                    tr[t, o], lid[t, o] = c[best[o]][2], c[best[o]][1]
            else:                                                       # merged / occluded: nearest object gets the blob
                o = int(np.argmin([np.hypot(c[0][2][0] - pred[q, 0], c[0][2][1] - pred[q, 1]) for q in range(2)]))
                tr[t, o], lid[t, o] = c[0][2], c[0][1]
        ok = np.isfinite(tr[t]).all(1)
        vel[ok] = tr[t][ok] - prev[ok]
        prev = np.where(ok[:, None], tr[t], pred)
    ar = np.array([c[0][0] for c in cands if c], float)
    area_cv = float(ar.std() / max(ar.mean(), 1e-9)) if len(ar) else 9.0
    tr = _interp_nan(tr)
    out = dict(area_cv=area_cv, bg_mode='median', tracks=tr, labels=np.stack(labs), lid=lid, diff=diff, K=K, thr=float(thr), bg=bg.astype(np.uint8))
    if _refine and _bg is None:
        # An object that dwells (turning points of an oscillation) leaks into the median background and its centroid is biased.
        # Re-estimate the background from the pixels the objects do NOT cover, then track again.
        kk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
        cover = np.stack([cv2.dilate((l > 0).astype(np.uint8), kk) > 0 for l in out['labels']])
        fm = np.where(cover[..., None], np.nan, frames.astype(np.float32))
        with np.errstate(all='ignore'):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                bg2 = np.nanmedian(fm, axis=0)
        bg2 = np.where(np.isnan(bg2), np.median(frames, axis=0), bg2)
        try:
            out2 = track_generic(frames, n_objects, _bg=bg2, _refine=False)
            out2['bg_mode'] = 'median without the object'
            out = out2 if out2['area_cv'] <= out['area_cv'] + 0.02 else out
        except ValueError:
            pass
    if _alt and _bg is None and out['area_cv'] > 0.2:
        # The object dwells so long that it is part of the median background (e.g. a damped oscillator at rest).
        # Try backgrounds that assume the object is brighter / darker than the scene.
        best = out
        for q, name in ((3, 'darkest value per pixel'), (97, 'brightest value per pixel')):
            try:
                o = track_generic(frames, n_objects, _bg=np.percentile(frames, q, axis=0), _refine=False, _alt=False)
                o['bg_mode'] = name
                if o['area_cv'] < best['area_cv'] - 0.05:
                    best = o
            except ValueError:
                continue
        out = best
    return out


def track_channels(chs):
    """Lab-camera tracking: chs (T,K,H,W) in [0,1]; each channel is one object on a dark background."""
    T, K, H, W = chs.shape
    out = np.zeros((T, K, 2))
    for k in range(K):
        c = chs[:, k]
        d = np.clip(c - np.median(c, 0), 0, None)
        for t in range(T):
            m = d[t] > 0.3 * d[t].max() if d[t].max() > 0.05 else np.zeros_like(d[t], bool)
            out[t, k] = _centroid(d[t], m) if m.any() else (np.nan, np.nan)
    return _interp_nan(out)


# ------------------------------------------------------------------ network frames
def _gauss_blur(x, s=0.7):
    return cv2.GaussianBlur(x, (0, 0), s)


def frames_lab(frames, K):
    """Fixed 'physics-lab camera': area-downsample to 32x32, one channel per object (gray for 1, R/G for 2)."""
    T = len(frames)
    f = frames.astype(np.float32) / 255.0
    if K == 1:
        chs = f.mean(-1, keepdims=True).transpose(0, 3, 1, 2)
    else:
        chs = f[..., :2].transpose(0, 3, 1, 2)
    hi = np.stack([[cv2.resize(chs[t, k], (NET_RES, NET_RES), interpolation=cv2.INTER_AREA) for k in range(chs.shape[1])] for t in range(T)])
    return chs, hi.astype(np.float32)


def frames_generic(trk, pad=0.3):
    """Camera-normalised object channels from background-subtracted pixels (no labels, no synthetic rendering)."""
    tr, diff, lab, lid, K = trk['tracks'], trk['diff'], trk['labels'], trk['lid'], trk['K']
    T, H, W = diff.shape
    pts = tr.reshape(-1, 2)
    lo, hi = pts.min(0), pts.max(0)
    ctr, side = (lo + hi) / 2, max((hi - lo).max(), 0.06 * max(H, W))
    side = side * (1 + 2 * pad) + 0.08 * max(H, W)
    x0, y0 = ctr[0] - side / 2, ctr[1] - side / 2
    M = np.array([[NET_RES / side, 0, -x0 * NET_RES / side], [0, NET_RES / side, -y0 * NET_RES / side]], np.float32)
    ref = np.percentile(diff[diff > trk['thr']], 99.5) if (diff > trk['thr']).any() else diff.max()
    ker = np.ones((5, 5), np.uint8)
    out = np.zeros((T, K, NET_RES, NET_RES), np.float32)
    for t in range(T):
        d = np.clip(diff[t] / max(ref, 1e-6), 0, 1).astype(np.float32)
        d[d < 0.25 * (trk['thr'] / max(ref, 1e-6))] = 0
        for k in range(K):
            if K == 1:
                m = d
            else:
                m = d * cv2.dilate((lab[t] == lid[t, k]).astype(np.uint8), ker) if lid[t, k] > 0 else np.zeros_like(d)
            out[t, k] = _gauss_blur(cv2.warpAffine(m, M, (NET_RES, NET_RES), flags=cv2.INTER_AREA), 0.6)
    mx = np.percentile(out[out > 0.02], 99.5) if (out > 0.02).any() else 1.0
    out = np.clip(out / max(mx, 1e-6), 0, 1)
    return out, dict(side_px=float(side), origin_px=(float(x0), float(y0)))


# ------------------------------------------------------------------ physical coordinates
def fit_circle(xy):
    x, y = xy[:, 0], xy[:, 1]
    A = np.c_[2 * x, 2 * y, np.ones(len(x))]
    b = x ** 2 + y ** 2
    c, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = c[0], c[1]
    R = math.sqrt(max(c[2] + cx ** 2 + cy ** 2, 1e-12))
    res = np.sqrt(np.mean((np.hypot(x - cx, y - cy) - R) ** 2))
    return (cx, cy), R, res


def classify_motion(tr):
    """tr (T,K,2) in px (y down). Decide the coordinate kind and degrees of freedom."""
    K = tr.shape[1]
    if K >= 2:
        return 'xy2'
    p = tr[:, 0]
    sd = np.linalg.svd(p - p.mean(0), compute_uv=False)
    if sd[1] / max(sd[0], 1e-9) < 0.07:
        return 'line'
    c, R, res = fit_circle(p)
    ang = np.unwrap(np.arctan2(p[:, 0] - c[0], p[:, 1] - c[1]))
    span = ang.max() - ang.min()
    if res / R < 0.08 and 0.25 < span < 5.5 and R < 8 * (np.ptp(p, 0).max() + 1):
        return 'angle'
    return 'xy'


def coords_from_tracks(tr, kind, mpp=1.0, lab_map=None):
    """Physical coordinate series. tr (T,K,2) px with y down.  Returns coords (T,d), meta."""
    meta = dict(kind=kind)
    if lab_map is not None:                                      # known lab camera: px -> world units
        ext, W, H = lab_map
        xw = (tr[..., 0] / W * 2 - 1) * ext
        yw = (1 - tr[..., 1] / H * 2) * ext
        pos = np.stack([xw, yw], -1)
        meta['units'] = 'u'
        if kind == 'angle':
            return np.arctan2(pos[:, 0, 0], -pos[:, 0, 1])[:, None], {**meta, 'pivot': (0, 0), 'radius': 1.0, 'unit_q': 'rad'}
        if kind == 'line':
            return pos[:, 0, :1], {**meta, 'unit_q': 'u'}
        return pos.reshape(len(pos), -1), {**meta, 'unit_q': 'u'}
    if kind == 'angle':
        p = tr[:, 0]
        c, R, res = fit_circle(p)
        th = np.arctan2(p[:, 0] - c[0], p[:, 1] - c[1])
        th = np.unwrap(th)
        # angle is measured from the downward vertical through the pivot (gravity direction), wrapped so its mean lies in (-pi, pi]
        cm = np.arctan2(np.mean(np.sin(th)), np.mean(np.cos(th)))
        th = th - 2 * np.pi * np.round((th.mean() - cm) / (2 * np.pi)) - 0 * cm
        return th[:, None], {**meta, 'pivot': c, 'radius_px': float(R), 'radius_m': float(R * mpp) if mpp != 1.0 else None, 'unit_q': 'rad', 'fit_rms_px': float(res)}
    if kind == 'line':
        p = tr[:, 0] - tr[:, 0].mean(0)
        u, s, vt = np.linalg.svd(p, full_matrices=False)
        x = (p @ vt[0]) * mpp
        return x[:, None], {**meta, 'unit_q': 'm' if mpp != 1.0 else 'px', 'axis': vt[0].tolist()}
    pos = tr.copy()
    pos[..., 1] *= -1                                            # y up
    pos = pos * mpp
    return pos.reshape(len(pos), -1), {**meta, 'unit_q': 'm' if mpp != 1.0 else 'px'}


def deriv5(x, dt):
    """5-point derivative of x (T,d): returns v (T,d) valid at centres; edges via one-sided fallbacks."""
    T = len(x)
    v = np.zeros_like(x)
    v[2:-2] = (-x[4:] + 8 * x[3:-1] - 8 * x[1:-3] + x[:-4]) / (12 * dt)
    v[:2] = (x[1:3] - x[:2]) / dt
    v[-2:] = (x[-2:] - x[-3:-1]) / dt
    return v
