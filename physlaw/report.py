"""Standalone HTML report (images embedded) for a finished job."""
import base64, html, json, os


def _img(path):
    if not os.path.exists(path):
        return ''
    ext = path.rsplit('.', 1)[-1]
    return f'<img src="data:image/{ext};base64,{base64.b64encode(open(path, "rb").read()).decode()}" style="max-width:100%">'


def build(job_dir, name='video'):
    R = json.load(open(os.path.join(job_dir, 'result.json')))
    e = html.escape
    fig = lambda k: _img(os.path.join(job_dir, R['files'][k])) if k in R['files'] else ''
    h = [f'<!doctype html><meta charset=utf-8><title>Physical-law report</title><style>body{{font:15px/1.55 system-ui,sans-serif;max-width:900px;margin:30px auto;padding:0 16px;color:#1B2430}}'
         f'h1,h2{{font-family:Georgia,serif}}table{{border-collapse:collapse;width:100%}}td,th{{border-bottom:1px solid #ddd;padding:5px 8px;text-align:left}}.eq{{font:22px Georgia,serif;margin:6px 0}}</style>',
         f'<h1>Discovered physical law: {e(name)}</h1>']
    h.append('<h2>Equation</h2>' + ''.join(f'<div class=eq>{e(x["lhs"])} = {e(x["rhs"])}</div>' for x in R['equation']['neural']['eqs']))
    h.append(f'<p>Classical cross-check (no neural network): ' + '; '.join(f'{e(x["lhs"])} = {e(x["rhs"])}' for x in R['classical']['eqs']) + f'. Same terms: {R["classical"]["agreement"]["same_support"]}.</p>')
    h.append('<h2>Physics</h2>')
    for f in R['physics']:
        h.append(f'<h3>{e(f["title"])}</h3><p>{e(f["statement"])}</p><table>' + ''.join(f'<tr><td>{e(str(a))}</td><td>{e(str(b))} {e(str(c))}</td></tr>' for a, b, c in f['params']) + f'</table><p><i>{e(f.get("note", ""))}</i></p>')
    h.append('<h2>Symmetry tests</h2><table>' + ''.join(f'<tr><td>{e(s["test"])}</td><td>residual {s["residual"]:.3g}</td><td>{"holds" if s["holds"] else "broken"}</td></tr>' for s in R['symmetry']) + '</table>')
    h.append('<h2>Conservation</h2><table>' + ''.join(f'<tr><td>{e(c["name"])}</td><td>{e(c["verdict"])}</td><td>drift in law {c["drift_law"]:.3g}</td></tr>' for c in R['conservation']) + '</table>' + fig('conservation'))
    if 'forecast' in R:
        f = R['forecast']
        h.append(f'<h2>Prediction test</h2><p>Mean relative error over {f["horizon_s"]:.1f} s from one starting state: discovered law {f["law_mean"]:.3f}, constant velocity {f["cv_mean"]:.3f}, polynomial {f["poly_mean"]:.3f}.</p>' + fig('forecast'))
    i = R['identifiability']
    h.append(f'<h2>Identifiability</h2><p>Mutual coherence {i["coherence"]:.3f}; uniqueness bound {i["bound"]:.2f}; sparsity {i["sparsity"]}; guaranteed unique: {i["unique"]}.</p>' + fig('bootstrap'))
    h.append('<h2>Figures</h2>' + fig('tracking') + fig('latent') + fig('lawfit') + fig('pixels'))
    h.append(f'<p style="color:#667">Route: {e(R["model"]["route"])} · {R["video"]["frames_used"]} frames at {R["video"]["dt"]:.2f} s · processed in {R["elapsed_s"]:.0f} s</p>')
    return ''.join(h)
