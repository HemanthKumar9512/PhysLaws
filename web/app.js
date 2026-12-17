'use strict';
const $ = (s, r = document) => r.querySelector(s);
const el = (t, a = {}, ...kids) => { const e = document.createElement(t); for (const [k, v] of Object.entries(a)) { if (k === 'class') e.className = v; else if (k.startsWith('on')) e.addEventListener(k.slice(2), v); else if (v !== false && v != null) e.setAttribute(k, v); } for (const c of kids.flat()) e.append(c instanceof Node ? c : document.createTextNode(c)); return e; };
const html = (s) => { const d = document.createElement('div'); d.innerHTML = s; return d; };
const view = $('#view'); let poll = null, STATUS = null;
const fmt = (v, d = 4) => (v === null || v === undefined || Number.isNaN(v)) ? '–' : (typeof v === 'number' ? Number(v.toPrecision(d)).toString() : v);
async function api(path, opt) { const r = await fetch(path, opt); if (!r.ok) { let m = r.statusText; try { m = (await r.json()).detail || m; } catch (e) { } throw new Error(m); } return r.json(); }
function stop() { if (poll) { clearInterval(poll); poll = null; } }
function nav(which) { ['new', 'hist', 'bench', 'about'].forEach(k => $('#nav-' + k).classList.toggle('on', k === which)); }

// ---------------------------------------------------------------- home
async function home() {
  stop(); nav('new'); STATUS = STATUS || await api('/api/status');
  view.replaceChildren();
  const file = el('input', { type: 'file', accept: 'video/*,.gif', hidden: true });
  const drop = el('div', { class: 'drop', tabindex: 0, role: 'button', 'aria-label': 'Choose a video file' }, el('b', {}, 'Drop a video here, or click to choose one'), el('p', { class: 'note' }, 'Fixed camera, a clearly visible moving object (or two), 4 to 40 seconds. MP4, MOV, AVI, WebM or GIF.'));
  const chosen = el('p', { class: 'note' }); let picked = null;
  const setFile = f => { picked = f; chosen.textContent = f ? `Selected: ${f.name} (${(f.size / 1e6).toFixed(1)} MB)` : ''; go.disabled = !f; };
  drop.onclick = () => file.click(); drop.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); file.click(); } };
  file.onchange = () => setFile(file.files[0]);
  ['dragover', 'dragenter'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add('over'); }));
  ['dragleave', 'drop'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove('over'); }));
  drop.addEventListener('drop', e => setFile(e.dataTransfer.files[0]));
  const has = STATUS.models.length > 0;
  const mode = el('select', {}, el('option', { value: 'auto' }, has ? 'Automatic (pretrained model if it fits, otherwise train on this video)' : 'Train on this video'), el('option', { value: 'scratch' }, 'Always train on this video'), has ? el('option', { value: 'pretrained' }, 'Pretrained models only (fastest)') : '');
  const effort = el('select', {}, el('option', { value: 'quick' }, 'Quick (about 2 minutes)'), el('option', { value: 'standard', selected: true }, 'Standard (about 4 minutes)'), el('option', { value: 'thorough' }, 'Thorough (about 9 minutes)'));
  const mpp = el('input', { type: 'number', step: 'any', min: '0', placeholder: 'e.g. 0.002' });
  const hold = el('input', { type: 'number', step: '0.05', min: '0', max: '0.5', value: '0.3' });
  const nob = el('select', {}, el('option', { value: 'auto' }, 'Detect automatically'), el('option', { value: '1' }, '1 object'), el('option', { value: '2' }, '2 objects'));
  const fps = el('input', { type: 'number', step: 'any', min: '0', placeholder: 'use the value stored in the file' });
  const go = el('button', { disabled: true }, 'Discover the law');
  const start = async (demo) => {
    const fd = new FormData(); if (demo) fd.append('demo', demo); else fd.append('file', picked);
    fd.append('mode', mode.value); fd.append('effort', effort.value); fd.append('metres_per_pixel', mpp.value || 0); fd.append('holdout', hold.value || 0.3); fd.append('n_objects', nob.value); fd.append('fps', fps.value || 0);
    go.disabled = true;
    try { const j = await api('/api/jobs', { method: 'POST', body: fd }); location.hash = '#/job/' + j.id; } catch (e) { alert(e.message); go.disabled = false; }
  };
  go.onclick = () => start(null);
  const opts = el('details', { class: 'opts' }, el('summary', {}, 'Options'),
    el('label', {}, 'Method', mode), el('label', {}, 'Training effort (when training on the video)', effort),
    el('label', {}, 'Number of objects', nob),
    el('label', {}, 'Scale: metres per pixel in the original video (optional)', mpp, el('small', {}, 'Lets pendulum length and g be reported in real units. Without it, only quantities that do not need a length are reported.')),
    el('label', {}, 'Fraction of the video held out for the prediction test', hold, el('small', {}, 'The law is fitted on the first part and must predict the rest. Use 0 to fit everything.')),
    el('label', {}, 'Frames per second (optional override)', fps));
  const demos = el('div', { class: 'grid three' }, STATUS.demos.map(d => el('div', { class: 'card demo' }, el('video', { src: d.url + '#t=0.8', muted: true, loop: true, playsinline: true, preload: 'metadata', onmouseenter: e => e.target.play(), onmouseleave: e => e.target.pause() }), el('div', {}, el('h3', {}, d.title), el('p', {}, d.blurb), el('button', { class: 'ghost', onclick: () => start(d.key) }, 'Analyse this video')))));
  const left = STATUS.showcase
    ? el('div', { class: 'card' }, el('h2', {}, 'Online showcase'),
        el('p', { class: 'note' }, 'This free online version shows the results for the built-in videos below. Training a network on a new video needs more computing power than free hosting provides.'),
        el('p', { class: 'note' }, 'To analyse your own videos, download PhysLaws and run it on your computer (one command, Windows, macOS or Linux).'),
        el('div', { class: 'row mt' }, el('a', { href: STATUS.repo, target: '_blank', rel: 'noopener' }, el('button', {}, 'Get PhysLaws on GitHub'))))
    : el('div', {}, drop, file, chosen, el('div', { class: 'row mt' }, go), opts);
  view.append(el('h1', {}, 'Upload a video. Get the equation of motion.'),
    el('p', { class: 'lead' }, 'The program watches the video, finds the variables that describe the motion, and writes the law as a short equation. It then tests that law against symmetry, conservation and prediction.'),
    el('div', { class: 'grid two mt' }, left, el('div', { class: 'card' }, el('h2', {}, 'What you get'), el('ul', { class: 'note' }, ...[
      'The governing equation, typeset, with a cross-check by classical regression and confidence intervals',
      'Named physical laws and the numbers inside them (g/L, spring constant, damping, orbit strength, mass ratio)',
      'Symmetry tests (time reversal, mirror, rotation, translation, boost) and conserved quantities',
      'A forecast on frames the law never saw, compared with simple baselines',
      'An identifiability check: could a different equation explain the same video?',
      'A sandbox to change the starting conditions and watch the law respond'].map(t => el('li', {}, t))))),
    el('h2', { class: 'mt' }, 'Or try a built-in video'), demos);
}

// ---------------------------------------------------------------- job
const STAGES = [[0, 'Read the video'], [8, 'Track the objects'], [16, 'Learn the latent variables and the law'], [72, 'Read out the equation'], [80, 'Cross-check with classical regression'], [86, 'Interpret the physics'], [90, 'Test prediction'], [100, 'Done']];
async function job(id) {
  stop(); nav('new'); view.replaceChildren(el('p', {}, 'Loading…'));
  const draw = async () => {
    let j; try { j = await api('/api/jobs/' + id); } catch (e) { stop(); view.replaceChildren(el('div', { class: 'err' }, e.message)); return; }
    if (j.state === 'done') { stop(); return results(j); }
    if (j.state === 'error' || j.state === 'cancelled') { stop(); view.replaceChildren(el('h1', {}, j.state === 'error' ? 'This video could not be analysed' : 'Cancelled'), el('div', { class: 'err' }, j.message), el('p', { class: 'note' }, 'Tips: use a fixed camera, keep the object clearly different from the background, and include at least 4 seconds of motion.'), el('button', { onclick: () => location.hash = '#/' }, 'Try another video')); return; }
    const p = j.progress || 0;
    view.replaceChildren(el('h1', {}, 'Analysing ' + j.name), el('div', { class: 'card', style: 'max-width:640px' }, el('div', { class: 'bar', role: 'progressbar', 'aria-valuenow': Math.round(p), 'aria-valuemin': 0, 'aria-valuemax': 100 }, el('i', { style: `width:${p}%` })), el('p', {}, `${Math.round(p)}%  ${j.message || ''}`),
      el('ul', { class: 'stages' }, STAGES.slice(0, -1).map(([t, n], i) => el('li', { class: p >= STAGES[i + 1][0] ? 'done' : (p >= t ? 'now' : '') }, n))), el('button', { class: 'ghost', onclick: () => api('/api/jobs/' + id, { method: 'DELETE' }) }, 'Cancel')));
  };
  await draw(); poll = setInterval(draw, 1200);
}

// ---------------------------------------------------------------- results
const tag = (ok, y = 'holds', n = 'broken') => el('span', { class: 'pill ' + (ok ? 'ok' : 'no') }, ok ? y : n);
function results(j) {
  const R = j.full, id = j.id, f = k => R.files[k] ? `/files/${id}/${R.files[k]}` : null;
  const eqs = R.equation.final.eqs, ne = R.equation.neural.eqs, cl = R.classical;
  const hero = el('div', { class: 'hero' }, el('div', { class: 'eqbox' }, el('div', {}, ...eqs.map(e => el('div', { class: 'eq' }, `${e.lhs} = ${e.rhs}`))),
    el('div', { class: 'sub' }, 'Discovered law, fitted to the tracked motion and checked by bootstrap'), el('div', { class: 'eq sm' }, ...ne.map(e => el('div', {}, `${e.lhs} = ${e.rhs}`))), el('div', { class: 'sub' }, `Neural network on the raw pixels: ${cl.agreement.same_support ? 'same terms' : 'different terms'}${cl.agreement.same_support ? '' : ' (see the Equation tab)'}`)),
    el('div', {}, el('img', { src: f('gif'), alt: 'Observed video, the video rebuilt from the discovered law, and the difference' }), el('p', { class: 'note' }, 'Left: the video. Middle: redrawn from the discovered equation alone, starting from one frame. Right: the difference.')));
  const tabs = {
    'Equation': tEquation, 'Physical laws': tPhysics, 'Symmetry and conservation': tSym, 'Prediction': tPred, 'Identifiability': tIdent, 'Sandbox': tSandbox, 'Details': tDetails
  };
  const body = el('div'); const bar = el('div', { class: 'tabs', role: 'tablist' });
  const show = n => { [...bar.children].forEach(b => b.classList.toggle('on', b.textContent === n)); body.replaceChildren(tabs[n](R, f, j)); };
  Object.keys(tabs).forEach(n => bar.append(el('button', { role: 'tab', onclick: () => show(n) }, n)));
  const warns = (R.warnings || []).map(w => el('div', { class: 'warn' }, w));
  view.replaceChildren(el('div', { class: 'row', style: 'justify-content:space-between' }, el('h1', {}, j.name), el('div', { class: 'row' }, el('a', { class: 'btn', href: `/api/jobs/${id}/report.html` }, 'Download report'), el('button', { class: 'ghost', onclick: () => location.hash = '#/' }, 'New analysis'))), ...warns, hero, bar, body);
  show('Equation');
}
function tEquation(R, f) {
  const n = R.equation.neural, cl = R.classical, ag = cl.agreement;
  const rows = ag.rows.map(r => el('tr', {}, el('td', { class: 'mono' }, r.term + ` (output ${r.output + 1})`), el('td', { class: 'num' }, fmt(r.neural)), el('td', { class: 'num' }, fmt(r.classical)), el('td', { class: 'num' }, r.lo == null ? '–' : `${fmt(r.lo)} to ${fmt(r.hi)}`), el('td', {}, tag(r.within, 'inside', 'outside'))));
  return el('div', { class: 'grid two' }, el('div', { class: 'card' }, el('h2', {}, 'Two independent routes'),
    el('p', { class: 'note' }, `Route 1 reads an equation out of the raw pixels with a neural network (latent variables, differentiable simulation, sparse symbolic regression). Route 2 tracks the objects and runs classical sparse regression with bootstrap intervals; its result is the headline equation. When both routes pick the same terms, the equation does not depend on either method. The network’s coefficients are usually rougher because it is a small model trained on one clip.`),
    el('table', {}, el('thead', {}, el('tr', {}, ...['Term', 'Neural', 'Classical', '95% bootstrap interval', ''].map(h => el('th', {}, h)))), el('tbody', {}, rows)),
    el('p', { class: 'note' }, `Fit quality (R²) of the equation against measured accelerations: ${R.equation.fit_r2.map(x => fmt(x, 4)).join(', ')}.`)),
    el('div', { class: 'card' }, f('bootstrap') ? el('img', { class: 'img', src: f('bootstrap'), alt: 'Coefficient estimates with bootstrap intervals' }) : '', el('img', { class: 'img mt', src: f('lawfit'), alt: 'Equation versus measured acceleration' })));
}
function tPhysics(R) {
  return el('div', { class: 'grid' }, R.physics.map(p => el('div', { class: 'card' }, el('h2', {}, p.title), el('p', {}, p.statement),
    p.params.length ? el('table', {}, el('tbody', {}, p.params.map(([a, b, c]) => el('tr', {}, el('td', {}, a), el('td', { class: 'num' }, fmt(b)), el('td', {}, c))))) : '', p.note ? el('p', { class: 'note' }, p.note) : '')));
}
function tSym(R, f) {
  const mean = (R.conservation || []);
  return el('div', { class: 'grid two' }, el('div', { class: 'card' }, el('h2', {}, 'Symmetry tests on the discovered law'), el('p', { class: 'note' }, 'Each row transforms the state, then asks whether the equation responds as physics requires. The residual is relative to the size of the acceleration.'),
    el('table', {}, el('tbody', {}, R.symmetry.map(s => el('tr', {}, el('td', {}, el('b', {}, s.test), el('div', { class: 'note' }, s.meaning)), el('td', { class: 'num mono' }, s.residual.toExponential(1)), el('td', {}, s.expected === false && !s.holds ? el('span', { class: 'pill mid' }, 'broken, as expected') : tag(s.holds))))))),
    el('div', { class: 'card' }, el('h2', {}, 'Conserved quantities'), el('table', {}, el('tbody', {}, mean.map(c => el('tr', {}, el('td', {}, el('b', {}, c.name), el('div', { class: 'note mono' }, c.formula)), el('td', {}, c.verdict), el('td', { class: 'num' }, 'drift ' + fmt(c.drift_law, 2)))))),
      el('img', { class: 'img mt', src: f('conservation'), alt: 'Conserved quantities over time' })));
}
function tPred(R, f) {
  const fc = R.forecast, px = R.pixels;
  return el('div', { class: 'grid two' }, el('div', { class: 'card' }, el('h2', {}, 'Does the law predict what it has not seen?'),
    fc ? el('div', {}, el('p', { class: 'note' }, fc.holdout ? `The law was fitted on the first part of the video. Starting from one state, it was integrated over the remaining ${fmt(fc.horizon_s, 3)} s and compared with the tracked motion.` : 'No frames were held out, so this is a fit check, not a prediction test.'),
      el('div', { class: 'stat' }, el('div', {}, el('b', {}, fmt(fc.law_mean, 3)), el('span', {}, 'discovered law')), el('div', {}, el('b', {}, fmt(fc.cv_mean, 3)), el('span', {}, 'constant velocity')), el('div', {}, el('b', {}, fmt(fc.poly_mean, 3)), el('span', {}, 'polynomial in time')), fc.mlp_mean != null ? el('div', {}, el('b', {}, fmt(fc.mlp_mean, 3)), el('span', {}, 'black-box neural ODE')) : ''),
      el('p', { class: 'note' }, 'Mean error relative to the size of the motion. Lower is better.'), el('img', { class: 'img', src: f('forecast'), alt: 'Forecast versus observed' })) : el('p', {}, 'Video too short for a forecast.')),
    el('div', { class: 'card' }, el('h2', {}, 'Video prediction in pixels'), px ? el('div', {}, el('div', { class: 'stat' }, el('div', {}, el('b', {}, fmt(px.ssim, 3)), el('span', {}, 'SSIM')), el('div', {}, el('b', {}, fmt(px.psnr, 3) + ' dB'), el('span', {}, 'PSNR')), el('div', {}, el('b', {}, px.steps), el('span', {}, 'frames ahead'))), el('img', { class: 'img', src: f('pixels'), alt: 'Pixel error versus horizon' }), el('p', { class: 'note' }, 'Pixels to law to pixels: the equation is integrated from one frame and the decoder redraws every later frame, including 2 s past the end of the video.' + (px.ssim_holdout != null ? ` On the held-out part alone, SSIM is ${fmt(px.ssim_holdout, 3)}.` : ''))) : ''));
}
function tIdent(R, f) {
  const i = R.identifiability;
  return el('div', { class: 'grid two' }, el('div', { class: 'card' }, el('h2', {}, 'Could a different equation fit the same video?'),
    el('div', { class: 'stat' }, el('div', {}, el('b', {}, fmt(i.coherence, 3)), el('span', {}, 'mutual coherence of the candidate terms')), el('div', {}, el('b', {}, fmt(i.bound, 3)), el('span', {}, 'uniqueness bound ½(1 + 1/μ)')), el('div', {}, el('b', {}, i.sparsity), el('span', {}, 'terms per equation'))),
    el('p', {}, i.unique ? 'The equation has fewer terms than the Donoho–Elad bound, so no other equally sparse combination of the candidate terms can reproduce the same motion.' : 'The candidate terms are strongly correlated on this motion, so the uniqueness guarantee does not apply. Treat the chosen terms as the simplest explanation, not the only one. A video with larger or more varied motion separates them.'),
    el('h3', { class: 'mt' }, 'How often each term is selected (bootstrap)'), el('table', {}, el('tbody', {}, i.stable_terms.map(s => el('tr', {}, el('td', { class: 'mono' }, s.term), el('td', { class: 'num' }, Math.round(s.freq * 100) + '%'))))),
    ''),
    el('div', { class: 'card' }, el('h2', {}, 'Latent variables'), el('img', { class: 'img', src: f('latent'), alt: 'Latent variables' }), el('p', { class: 'note' }, `Agreement of the learned latent with the tracked coordinate (R²): ${fmt(R.latent.r2_vs_tracking, 4)}. The network was never given coordinates; tracking is used only to put the equation in physical units.`)));
}
function tSandbox(R) {
  const law = R.law, D = law.n_obj * law.od; const x0 = [], v0 = [];
  const trk = R.coords.kind;
  const names = D === 1 ? ['θ or x'] : D === 2 ? ['x', 'y'] : ['x₁', 'y₁', 'x₂', 'y₂'];
  const mk = (arr, i, def) => { const e = el('input', { type: 'number', step: 'any', value: def }); arr[i] = e; return e; };
  const dx = D === 1 ? [1.0] : D === 2 ? [1.0, 0] : [0.5, 0, -0.5, 0], dv = D === 1 ? [0] : D === 2 ? [0, 1.0] : [0, 0.6, 0, -0.6];
  const cv = el('canvas', { width: 640, height: 360, style: 'width:100%;border:1px solid var(--line);border-radius:6px;background:var(--card)' });
  const dt = el('input', { type: 'number', value: R.video.dt, step: '0.01' }), steps = el('input', { type: 'number', value: 200, min: 10, max: 1000 });
  const msg = el('p', { class: 'note' });
  const run = async () => {
    try {
      const r = await api('/api/simulate', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ law, x0: x0.map(e => +e.value), v0: v0.map(e => +e.value), dt: +dt.value, steps: +steps.value }) });
      msg.textContent = ''; draw(cv, r, D);
    } catch (e) { msg.textContent = e.message; }
  };
  return el('div', { class: 'grid two' }, el('div', { class: 'card' }, el('h2', {}, 'What if the start were different?'), el('p', { class: 'note' }, 'Change the starting position and velocity, then integrate the discovered equation. This is the law extrapolating to motions that are not in your video.'),
    el('table', {}, el('tbody', {}, names.map((n, i) => el('tr', {}, el('td', {}, n + ' start'), el('td', {}, mk(x0, i, dx[i])), el('td', {}, 'velocity'), el('td', {}, mk(v0, i, dv[i])))))),
    el('div', { class: 'row mt' }, el('label', {}, 'step (s) ', dt), el('label', {}, 'steps ', steps)), el('div', { class: 'row mt' }, el('button', { onclick: run }, 'Simulate'), msg)), el('div', { class: 'card' }, cv));
}
function draw(cv, r, D) {
  const c = cv.getContext('2d'), W = cv.width, H = cv.height; const css = getComputedStyle(document.body);
  c.clearRect(0, 0, W, H); c.strokeStyle = css.getPropertyValue('--line'); c.lineWidth = 1; c.strokeRect(0, 0, W, H);
  const cols = [css.getPropertyValue('--blue'), css.getPropertyValue('--teal'), css.getPropertyValue('--amber'), css.getPropertyValue('--red')];
  const pairs = D >= 2 ? (D === 2 ? [[0, 1]] : [[0, 1], [2, 3]]) : null;
  if (!pairs) { const t = r.t, y = r.X.map(a => a[0]); const [lo, hi] = [Math.min(...y), Math.max(...y)], pd = (hi - lo) * 0.1 + 1e-9; c.strokeStyle = cols[0]; c.lineWidth = 2; c.beginPath(); y.forEach((v, i) => { const px = i / (y.length - 1) * (W - 20) + 10, py = H - 10 - (v - lo + pd) / (hi - lo + 2 * pd) * (H - 20); i ? c.lineTo(px, py) : c.moveTo(px, py); }); c.stroke(); c.font = '13px system-ui'; c.fillStyle = css.getPropertyValue('--ink'); c.fillText('coordinate against time, 0 to ' + t[t.length - 1].toFixed(1) + ' s', 12, 18); return; }
  let xs = [], ys = []; pairs.forEach(([a, b]) => r.X.forEach(p => { xs.push(p[a]); ys.push(p[b]); }));
  let x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys); const s = Math.max(x1 - x0, y1 - y0, 1e-6) * 1.1, cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
  const M = Math.min(W, H) - 20, X = v => W / 2 + (v - cx) / s * M, Y = v => H / 2 - (v - cy) / s * M;
  c.font = '13px system-ui'; c.fillStyle = css.getPropertyValue('--ink'); c.fillText('path in the plane (dot = start)', 12, 18);
  pairs.forEach(([a, b], k) => { c.strokeStyle = cols[k]; c.lineWidth = 2; c.beginPath(); r.X.forEach((p, i) => i ? c.lineTo(X(p[a]), Y(p[b])) : c.moveTo(X(p[a]), Y(p[b]))); c.stroke(); c.fillStyle = cols[k]; c.beginPath(); c.arc(X(r.X[0][a]), Y(r.X[0][b]), 5, 0, 7); c.fill(); });
}
function tDetails(R, f, j) {
  const v = R.video, m = R.model, T = R.tracking;
  const kv = (a, b) => el('tr', {}, el('td', {}, a), el('td', {}, String(b)));
  return el('div', { class: 'grid two' }, el('div', { class: 'card' }, el('h2', {}, 'How this video was processed'), el('table', {}, el('tbody', {},
    kv('Frames used', `${v.frames_used} at ${fmt(v.dt, 3)} s (${fmt(v.fps, 3)} fps, every ${v.stride}th frame)`), kv('Objects tracked', T.objects), kv('Motion type', { angle: 'rotation about a pivot (one angle)', line: 'motion along a line', xy: 'motion in a plane', xy2: 'two bodies in a plane' }[T.motion] || T.motion),
    kv('Method', m.route === 'pretrained' ? `pretrained model "${m.system}"` : `trained on this video (${m.steps} steps, ${m.train_frames} frames, ${fmt(m.train_time_s, 3)} s)`), kv('Total time', fmt(R.elapsed_s, 3) + ' s'),
    ...(R.route_scores ? [kv('Pretrained fit (pixel MSE)', Object.entries(R.route_scores).map(([k, x]) => k + ' ' + fmt(x, 2)).join(', '))] : []))), el('p', { class: 'note' }, 'Scale: without a metres-per-pixel value, lengths are in pixels or in the pretrained camera units, and only length-free quantities carry physical meaning. Masses are identifiable only as ratios.'), el('h3', { class: 'mt' }, 'Raw equation terms'), el('pre', { class: 'mono' }, JSON.stringify(R.equation.neural.terms, null, 1))),
    el('div', { class: 'card' }, el('img', { class: 'img', src: f('tracking'), alt: 'Tracked objects' })));
}

// ---------------------------------------------------------------- history / bench / about
async function history() {
  stop(); nav('hist'); const L = await api('/api/jobs');
  view.replaceChildren(el('h1', {}, 'History'), L.length ? el('table', {}, el('thead', {}, el('tr', {}, ['Video', 'Result', 'Status', ''].map(h => el('th', {}, h)))), el('tbody', {}, L.map(j => el('tr', {}, el('td', {}, j.name), el('td', { class: 'mono' }, (j.result && j.result.headline) || j.message || ''), el('td', {}, j.state), el('td', {}, el('a', { href: '#/job/' + j.id }, 'open')))))) : el('p', { class: 'note' }, 'Nothing here yet. Analyse a video and it will appear.'));
}
async function bench() {
  stop(); nav('bench'); const B = await api('/api/benchmarks');
  if (!B.systems) { view.replaceChildren(el('h1', {}, 'Benchmarks'), el('p', { class: 'note' }, 'Run python scripts/run_benchmarks.py to generate benchmarks.json.')); return; }
  const cols = ['system', 'law', 'exact', 'coef_err_pct', 'r2', 'forecast', 'forecast_mlp', 'ssim'];
  const heads = { system: 'System', law: 'Recovered equation', exact: 'Exact terms', coef_err_pct: 'Coefficient error %', r2: 'Latent R²', forecast: 'Law forecast error (held-out 30%)', forecast_mlp: 'Black-box forecast error', ssim: 'Pixel SSIM' };
  const cell = (c, v) => c === 'exact' ? tag(!!v, 'yes', 'no') : (typeof v === 'number' ? fmt(v, 3) : (v ?? '–'));
  view.replaceChildren(el('h1', {}, 'Benchmarks'), el('p', { class: 'lead' }, B.note || ''),
    el('div', { class: 'card' }, el('h2', {}, 'Reference systems (simulated video, ground truth known)'), el('table', {}, el('thead', {}, el('tr', {}, cols.map(c => el('th', {}, heads[c])))), el('tbody', {}, B.systems.map(r => el('tr', {}, cols.map(c => el('td', { class: c === 'law' ? 'mono' : '' }, cell(c, r[c])))))))),
    B.baselines ? el('div', { class: 'card mt' }, el('h2', {}, 'Latent-dynamics baselines (inside the network)'), el('p', { class: 'note' }, B.baselines.note || ''), el('table', {}, el('thead', {}, el('tr', {}, Object.keys(B.baselines.rows[0]).map(c => el('th', {}, c)))), el('tbody', {}, B.baselines.rows.map(r => el('tr', {}, Object.values(r).map(v => el('td', {}, typeof v === 'number' ? fmt(v, 3) : String(v)))))))) : '',
    B.extrapolation ? el('div', { class: 'card mt' }, el('h2', {}, 'Extrapolation to a new starting state'), el('p', { class: 'note' }, B.extrapolation.note), el('table', {}, el('thead', {}, el('tr', {}, ['Case', 'Recovered law', 'Law error', 'Black-box error'].map(c => el('th', {}, c)))), el('tbody', {}, B.extrapolation.rows.map(r => el('tr', {}, el('td', {}, r.case), el('td', { class: 'mono' }, r.law), el('td', { class: 'num' }, fmt(r.law_error, 3)), el('td', { class: 'num' }, fmt(r.black_box_error, 3))))))) : '',
    B.noise ? el('div', { class: 'card mt' }, el('h2', {}, 'Noise robustness'), el('table', {}, el('thead', {}, el('tr', {}, Object.keys(B.noise.rows[0]).map(c => el('th', {}, c)))), el('tbody', {}, B.noise.rows.map(r => el('tr', {}, Object.values(r).map(v => el('td', {}, typeof v === 'number' ? fmt(v, 3) : String(v)))))))) : '');
}
function about() {
  stop(); nav('about');
  view.replaceChildren(el('h1', {}, 'Method'), el('div', { class: 'card', style: 'max-width:760px' }, ...[
    ['1  Perception', 'Each object gets its own encoder that finds its location in the image (spatial soft-argmax) and compresses it to a few latent numbers. A decoder redraws the frame from those numbers.'],
    ['2  Dynamics', 'The latent variables obey q̈ = Θ(q, q̇) ξ, where Θ is a library of candidate terms (powers, sin and cos, 1/rⁿ central and pairwise forces) and ξ is a sparse coefficient vector. The law is integrated with a differentiable Runge–Kutta solver and must reproduce the next frames.'],
    ['3  Symmetry', 'Time reversal, mirror, translation, rotation and Galilean boosts remove the library terms that would violate them. For an unlabelled video the program picks the most restrictive set that still explains the motion.'],
    ['4  Sparsity', 'Best-subset regression keeps at most three terms, chosen by error and simplicity.'],
    ['5  Calibration', 'A latent variable has arbitrary scale and zero. To state the law in physical units, the learned field is re-expressed in the tracked coordinates. Tracking is not used for training.'],
    ['6  Checks', 'A second, network-free regression on tracked positions with bootstrap intervals; symmetry residuals; conservation of energy, momentum and angular momentum; forecast against held-out frames; Donoho–Elad identifiability bound.'],
    ['Limits', 'Fixed camera, 1 or 2 visible bodies, motion governed by a closed-form law from the library. Real footage needs sharp tracking; the equation is only as good as the tracked positions. Mass is identifiable only as a ratio, and lengths need a scale.']].map(([h, t]) => el('div', {}, el('h3', {}, h), el('p', {}, t)))));
}

// ---------------------------------------------------------------- router
function route() { const h = location.hash; if (h.startsWith('#/job/')) job(h.slice(6)); else if (h === '#/history') history(); else if (h === '#/bench') bench(); else if (h === '#/about') about(); else home(); }
$('#nav-new').onclick = () => { location.hash = '#/'; route(); }; $('#nav-hist').onclick = () => location.hash = '#/history'; $('#nav-bench').onclick = () => location.hash = '#/bench'; $('#nav-about').onclick = () => location.hash = '#/about';
window.addEventListener('hashchange', route); route();
