"""Train the five reference systems and store models + reports in ./models  (CPU: ~15-35 min per system).
usage: python scripts/train_pretrained.py pendulum spring ...   [--steps 2400] [--threads 1]"""
import sys, os, json, argparse, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, numpy as np
from physlaw import core as pl
ap = argparse.ArgumentParser(); ap.add_argument('systems', nargs='+'); ap.add_argument('--steps', type=int, default=2400)
ap.add_argument('--B', type=int, default=64); ap.add_argument('--n_train', type=int, default=200); ap.add_argument('--threads', type=int, default=1)
a = ap.parse_args(); torch.set_num_threads(a.threads)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def jsonable(o):
    if isinstance(o, dict): return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, (np.floating, np.integer)): return o.item()
    return o
for n in a.systems:
    sysm = pl.SYSTEMS[n]; cfg = pl.default_cfg('FAST'); cfg.update(steps=a.steps, B=a.B, n_train=a.n_train, n_val=32, n_ext=32, n_eval=32, log_every=200)
    data = pl.make_dataset(sysm, cfg['n_train'], cfg['n_val'], cfg['n_ext'], seed=0, device=dev)
    t = time.time(); net = pl.train_net(sysm, data, cfg, device=dev, tag=n)
    rep = pl.full_report(net, sysm, data, cfg); rep['hist'] = net.hist
    pl.save_bundle(f'{root}/models/{n}.pt', net, sysm, cfg, report={k: v for k, v in rep.items() if k != 'hist'})
    json.dump(jsonable(rep), open(f'{root}/models/{n}_report.json', 'w'), indent=1)
    print('DONE', n, f'{time.time()-t:.0f}s', rep['equations'], rep['calib']['equations'], flush=True)
