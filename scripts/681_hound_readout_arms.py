"""Readout-level arms on the cached, frozen HOUND trunk features, CPU only."""
from pathlib import Path
import argparse, json, math, sys, time
import numpy as np
from scipy import sparse
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from hound import sha, save_json
from hound_cross_species import profile_loss
from hound_hyperbolic import expmap0_ball, project_ball, mlr_logits

NF = 27  # factor columns of h; column 27 is log RNA depth


class Readout(torch.nn.Module):
    """563's readout(): w = u + z W^T, factor coefficients scaled by the frozen temperature."""
    def __init__(self, head):
        super().__init__()
        self.W = torch.nn.Parameter(head['W'].float().clone())
        self.u = torch.nn.Parameter(head['u'].float().clone())
        self.register_buffer('scale', head['log_temperature'].float().clamp(math.log(.5), math.log(4.)).exp())

    def forward(self, z):
        w = self.u + z @ self.W.T
        return torch.cat([w[:, :NF] * self.scale, w[:, NF:]], -1)


class Nested(torch.nn.Module):
    """N1: rotate the factor code by an orthonormal Q; eta = (h_f Q^T masked) . w'_f + depth term."""
    def __init__(self, head):
        super().__init__()
        self.readout = Readout(head)
        rot = torch.nn.Linear(NF, NF, bias=False)
        with torch.no_grad():
            rot.weight.copy_(torch.eye(NF))
        self.rot = torch.nn.utils.parametrizations.orthogonal(rot)

    def Q(self):
        return self.rot.weight

    def coefficients(self, z, keep=None):
        """Coefficients in the ORIGINAL cell space, so eta = h @ w^T as for HOUND: w_f = (w'_f * mask) Q."""
        w = self.readout(z)
        wf = w[:, :NF] if keep is None else w[:, :NF] * keep
        return torch.cat([wf @ self.Q(), w[:, NF:]], -1)


class Hyperbolic(torch.nn.Module):
    """N4: cells are fixed points in the Poincare ball (script 685, RNA only); each peak's DNA head emits a
    gyroplane (point p = expmap0(v), normal a') and a depth coefficient; eta = Ganea MLR logit + depth term.
    float64 throughout the hyperbolic branch (geoopt's float32 ball margin would cap distances)."""
    def __init__(self, cells, depth, d, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.d = d
        self.W = torch.nn.Parameter(torch.randn(2 * d + 1, 256, generator=g, dtype=torch.float64) * 0.01)
        self.b = torch.nn.Parameter(torch.zeros(2 * d + 1, dtype=torch.float64))
        self.register_buffer('cells', project_ball(cells.double()))
        self.register_buffer('depth', depth.double())

    def params(self, z):
        return z.double() @ self.W.T + self.b

    def eta_from(self, out, cells, depth):
        d = self.d
        return mlr_logits(cells, expmap0_ball(out[:, :d]), out[:, d:2 * d]) + depth[:, None] * out[:, 2 * d][None]

    def eta(self, z):
        return self.eta_from(self.params(z), self.cells, self.depth)


class EuclideanCells(torch.nn.Module):
    """E4: eta = [logmap0(p), depth] . (z W^T + b); same init scale and seed as Hyperbolic."""
    def __init__(self, cells, depth, d, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.d = d
        self.W = torch.nn.Parameter(torch.randn(d + 1, 256, generator=g) * 0.01)
        self.b = torch.nn.Parameter(torch.zeros(d + 1))
        p = project_ball(cells.double())
        n = p.norm(dim=-1, keepdim=True).clamp_min(1e-15)
        self.register_buffer('cells', torch.cat([torch.atanh(n) * p / n, depth.double()[:, None]], 1).float())

    def params(self, z):
        return z @ self.W.T + self.b

    def eta(self, z):
        return self.cells @ self.params(z).T


def eta_of(D, model, coef, z):
    """Cell-by-peak eta: the arm's own (N4) or HOUND's bilinear h . w."""
    return model.eta(z) if hasattr(model, 'eta') else D['h'] @ coef(model, z).T


def load(cfg):
    q = np.load(cfg['prepared'])
    feat = Path(cfg['features'])
    assert json.loads((feat / 'complete.json').read_text())['status'] == 'complete'
    idx = np.load(feat / 'indices.npz')
    sources = idx['train_sources']
    cols = np.searchsorted(q['columns'], sources)
    np.testing.assert_array_equal(q['columns'][cols], sources)
    train = np.flatnonzero(np.isin(sources, q['train']))
    inner = np.flatnonzero(np.isin(sources, q['inner']))
    assert len(train) == 24759 and len(inner) == 2500 and not np.intersect1d(train, inner).size
    np.testing.assert_array_equal(inner, np.flatnonzero(idx['train_is_inner']))
    y = sparse.load_npz(cfg['train_counts'])[q['fit']][:, cols].tocsc()
    # 563 (continuation) normalises by the microstate count table (stored float32); use its value and
    # check it agrees with the integer fit-cell sum
    normalization = float(q['counts'][:, cols[train]].sum(0).mean())
    np.testing.assert_allclose(normalization, float(np.asarray(y[:, train].sum(0)).mean()), rtol=1e-6)
    whit = np.load(cfg['whitening'])
    mean, std, P = [torch.tensor(whit[k], dtype=torch.float32) for k in ('whiten_mean', 'whiten_std', 'whiten_P')]
    X = np.load(feat / 'training_pooled.npy')  # ~1 GB; held in memory (random reads from the drive were the bottleneck)
    assert X.shape == (6, len(sources), 1536)
    return dict(
        h=torch.tensor(q['h'][q['fit']], dtype=torch.float32), y=y, train=train, inner=inner,
        groups=torch.tensor(q['groups'], dtype=torch.long),
        exposure=torch.tensor(q['group_exposure'], dtype=torch.float32),
        reliability=torch.tensor(q['reliability'][cols], dtype=torch.float32),
        normalization=normalization, X=X, mean=mean, std=std, P=P, views=idx['views'],
        poincare={d: torch.tensor(np.load(Path(cfg['hyperbolic']) / f'd{d}' / 'poincare.npy')[q['fit']])
                  for d in cfg.get('hyperbolic_dims', [])},
        graded=load_graded(cfg, sources) if 'graded' in cfg else None)


def load_graded(cfg, sources):
    t = np.load(Path(cfg['graded']) / 'targets.npz')
    np.testing.assert_array_equal(t['peak_sources'], sources)
    return dict(anchors=torch.tensor(t['anchors']), u=torch.tensor(t['u'], dtype=torch.float32),
                U=torch.tensor(t['U']), I=torch.tensor(t['Y']) * torch.tensor(t['v'], dtype=torch.float32)[:, None],
                size=t['members'].shape[1])


def graded_term(D, lp, W, ids):
    """N3 local-slope loss on one chunk from the per-view log-softmaxes lp and coefficients W (see docstring)."""
    G = D['graded']
    s = torch.softmax(torch.stack([l[G['anchors']] for l in lp]), 0)
    pred = (s * torch.stack([G['u'] @ w[:, :NF].T for w in W])).sum(0)
    term = 0.5 * G['I'][:, ids] * pred ** 2 - G['U'][:, ids] * pred
    return term.sum(0).mean() / (G['size'] * D['normalization'])


def whiten(D, ids, v):
    """Pooled 1,536 features -> 256 whitened inputs, exactly as 563's embedding_cores()."""
    raw = torch.tensor(np.asarray(D['X'][v, ids]), dtype=torch.float32)
    return (raw - D['mean']) / D['std'] @ D['P']


def batch_loss(D, cfg, ids, eta):
    obs = torch.tensor(D['y'][:, ids].toarray(), dtype=torch.float32)
    total = obs.sum(0).clamp_min(1e-20)
    return profile_loss(eta, total.log(), obs, D['groups'], D['exposure'], torch.ones(len(D['h'])),
                        D['reliability'][ids], D['normalization'], cfg['profile_auxiliary_weight'])


def evaluate(D, cfg, model, ids, coef, arm='control'):
    """563's objective(): per-view log-softmax over cells, rates averaged over the 6 views. For N1 also the
    nested term's expected profile (centre view), so selection uses the arm's own training objective."""
    out = {}
    with torch.no_grad():
        for j in range(0, len(ids), cfg['eval_batch']):
            b = ids[j:j + cfg['eval_batch']]
            W = [coef(model, whiten(D, b, v)) for v in range(6)] if arm.startswith('N3') else None
            lp = ([torch.log_softmax(D['h'] @ w.T, 0) for w in W] if W is not None else
                  [torch.log_softmax(eta_of(D, model, coef, whiten(D, b, v)), 0) for v in range(6)])
            eta = torch.logsumexp(torch.stack(lp), 0) - math.log(6)
            _, parts = batch_loss(D, cfg, b, eta)
            if W is not None:
                parts['graded'] = graded_term(D, lp, W, b)
            if arm == 'N1':
                z = whiten(D, b, cfg['nested_view'])
                parts['nested_profile'] = sum(float(pb) * batch_loss(D, cfg, b, D['h'] @ model.coefficients(
                    z, (torch.arange(NF) < k).float()[None]).T)[1]['profile']
                    for k, pb in enumerate(nested_weights(cfg['nested_rho']), start=1))
            for k, v in parts.items():
                out[k] = out.get(k, 0.) + float(v) * len(b) / len(ids)
    out['selection'] = out['profile'] + out.get('nested_profile', 0.) + graded_weight(arm) * out.get('graded', 0.)
    return out


def predict_development(cfg, model, coef, path):
    """Selected readout on all development peaks and views, in epoch_7_development.npz's format.
    count_values (the frozen count model) are copied: no readout arm changes them."""
    parent = np.load(Path(cfg['reference']) / 'epoch_7_development.npz')
    feat = Path(cfg['features'])
    np.testing.assert_array_equal(np.load(feat / 'indices.npz')['views'], parent['views'])
    X = np.load(feat / 'development_pooled.npy', mmap_mode='r')
    whit = np.load(cfg['whitening'])
    mean, std, P = [torch.tensor(whit[k], dtype=torch.float32) for k in ('whiten_mean', 'whiten_std', 'whiten_P')]
    hyperbolic = isinstance(model, Hyperbolic)
    euclid = isinstance(model, EuclideanCells)
    width = 2 * model.d + 1 if hyperbolic else model.d + 1 if euclid else parent['values'].shape[2]
    values = np.zeros((6, X.shape[1], width), np.float64 if hyperbolic else np.float32)
    with torch.no_grad():
        for v in range(6):
            for j in range(0, X.shape[1], 4096):
                raw = torch.tensor(np.asarray(X[v, j:j + 4096]), dtype=torch.float32)
                values[v, j:j + 4096] = coef(model, (raw - mean) / std @ P).numpy()
    # N4 saves per-peak gyroplane parameters [v (d), a' (d), depth coefficient]; rates need the cells (script 683)
    np.savez(path, columns=parent['columns'], values=values, count_values=parent['count_values'],
             cell_ids=parent['cell_ids'], views=parent['views'], kind='N4' if hyperbolic else 'E4' if euclid else 'bilinear',
             hyperbolic_dim=model.d if (hyperbolic or euclid) else 0)


ARMS = {
    'control': dict(build=lambda head, D: Readout(head), coef=lambda m, z: m(z)),
    'N1': dict(build=lambda head, D: Nested(head), coef=lambda m, z: m.coefficients(z)),
}


def arm_spec(arm, cfg):
    if arm in ARMS:
        return ARMS[arm]
    if arm.startswith('N3_l'):
        assert graded_weight(arm) in cfg['graded_weights'], arm
        return ARMS['control']
    assert arm.startswith(('N4_d', 'E4_d')), arm
    d = int(arm[4:])
    assert d in cfg['hyperbolic_dims']
    model = Hyperbolic if arm.startswith('N4') else EuclideanCells
    return dict(build=lambda head, D: model(D['poincare'][d], D['h'][:, NF], d, cfg['seed']),
                coef=lambda m, z: m.params(z))


def view_averaged_eta(D, model, coef, ids):
    """563's evaluation eta: per-view log-softmax over cells, rates averaged over the 6 views."""
    lp = [torch.log_softmax(eta_of(D, model, coef, whiten(D, ids, v)), 0) for v in range(6)]
    return torch.logsumexp(torch.stack(lp), 0) - math.log(6)


def nested_weights(rho):
    """Rippel et al. 2014: p(b) = rho^(b-1) (1 - rho) for b < 27; b = 27 takes the remaining tail mass."""
    p = np.array([rho ** (b - 1) * (1 - rho) for b in range(1, NF)] + [rho ** (NF - 1)])
    assert abs(p.sum() - 1) < 1e-12
    return p


def graded_weight(arm):
    return float(arm[4:]) if arm.startswith('N3_l') else 0.


def objective(D, cfg, model, arm, ids):
    """Training objective on one chunk: HOUND's loss on the view-averaged eta; for N1, plus the nested-dropout
    loss as its exact expectation over truncation lengths b (centre view), instead of sampling b."""
    if arm.startswith('N3'):
        W = [arm_spec(arm, cfg)['coef'](model, whiten(D, ids, v)) for v in range(6)]
        lp = [torch.log_softmax(D['h'] @ w.T, 0) for w in W]
        loss, _ = batch_loss(D, cfg, ids, torch.logsumexp(torch.stack(lp), 0) - math.log(6))
        return loss + graded_weight(arm) * graded_term(D, lp, W, ids)
    loss, _ = batch_loss(D, cfg, ids, view_averaged_eta(D, model, arm_spec(arm, cfg)['coef'], ids))
    if arm == 'N1':
        z = whiten(D, ids, cfg['nested_view'])
        for b, pb in enumerate(nested_weights(cfg['nested_rho']), start=1):
            keep = (torch.arange(NF) < b).float()[None]
            nb, _ = batch_loss(D, cfg, ids, D['h'] @ model.coefficients(z, keep).T)
            loss = loss + float(pb) * nb
    return loss


def train_arm(cfg, D, head, arm, out):
    """Full-data L-BFGS (strong Wolfe), deterministic; the inner profile is recorded after every iteration
    and the lowest one, iteration 0 included, is selected."""
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'complete.json').exists():
        return json.loads((out / 'complete.json').read_text())
    spec = arm_spec(arm, cfg)
    model = spec['build'](head, D)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.LBFGS(params, lr=1, max_iter=1, history_size=cfg['lbfgs_history'], line_search_fn='strong_wolfe')
    ids_all = D['train']

    def closure():
        opt.zero_grad()
        total = 0.
        for j in range(0, len(ids_all), cfg['chunk']):
            ids = ids_all[j:j + cfg['chunk']]
            loss = objective(D, cfg, model, arm, ids) * len(ids) / len(ids_all)
            loss.backward()
            total += float(loss)
        return torch.tensor(total)

    row = dict(iteration=0, inner=evaluate(D, cfg, model, D['inner'], spec['coef'], arm))
    history, best, best_it = [row], row['inner']['selection'], 0
    torch.save(model.state_dict(), out / 'selected.pt')
    for it in range(1, cfg['lbfgs_iterations'] + 1):
        tick = time.monotonic()
        train_objective = float(opt.step(closure))
        row = dict(iteration=it, seconds=time.monotonic() - tick, train_objective_before_step=train_objective,
                   inner=evaluate(D, cfg, model, D['inner'], spec['coef'], arm))
        history.append(row)
        if row['inner']['selection'] < best:
            best, best_it = row['inner']['selection'], it
            torch.save(model.state_dict(), out / 'selected.pt')
        save_json(history, out / 'learning_curve.json')
        print('READOUT_ITERATION', arm, json.dumps(row), flush=True)
    model.load_state_dict(torch.load(out / 'selected.pt', weights_only=True))
    predict_development(cfg, model, spec['coef'], out / 'development.npz')
    done = dict(status='complete', arm=arm, best_iteration=best_it, best_inner_selection=best,
                best_inner_profile=history[best_it]['inner']['profile'], best_inner_graded=history[best_it]['inner'].get('graded'),
                iteration0_inner_profile=history[0]['inner']['profile'], fold3_used=False, held_cells_used=False,
                development_outcomes_used=False, compute_units=0)
    save_json(done, out / 'complete.json')
    return done


def run(config, known_answer=False, arm=None):
    cfg = json.loads(config.read_text())
    assert cfg['compute_units'] == 0 and cfg['sealed_fold'] == 3
    assert np.__version__ == cfg['numpy_version'], 'run under m2h_env'
    assert Path('/HOUND_DATA').is_dir()
    torch.set_num_threads(cfg['threads'])
    ref = Path(cfg['reference'])
    assert sha(ref / 'best.pt') == cfg['reference_checkpoint_sha']
    head = torch.load(ref / 'best.pt', map_location='cpu', weights_only=False)['state']['head']
    D = load(cfg)
    out = Path(cfg['output'])
    out.mkdir(parents=True, exist_ok=True)
    # known answer: HOUND's readout reproduces 563's epoch-7 inner profile; N1 at init equals HOUND
    got = evaluate(D, cfg, Readout(head), D['inner'], ARMS['control']['coef'])
    err = max(abs(got['profile'] - cfg['known_inner_profile']), abs(got['auxiliary'] - cfg['known_inner_auxiliary']))
    z = whiten(D, D['inner'][:64], 1)
    n1 = float((Nested(head).coefficients(z) - Readout(head)(z)).abs().max())
    report = dict(inner=got, expected_profile=cfg['known_inner_profile'], expected_auxiliary=cfg['known_inner_auxiliary'], abs_error=err,
                  tolerance=cfg['known_answer_tolerance'], n1_init_max_diff=n1)
    save_json(report, out / f'known_answer_{arm or "check"}.json')
    print('KNOWN_ANSWER', json.dumps(report), flush=True)
    assert err < cfg['known_answer_tolerance'] and n1 < 1e-5, 'known answer failed'
    if known_answer:
        return
    identity = dict(config=cfg, code=sha(__file__), loss=sha(ROOT / 'src/hound_cross_species.py'), arm=arm)
    (out / arm).mkdir(exist_ok=True)
    if (out / arm / 'identity.json').exists():
        assert json.loads((out / arm / 'identity.json').read_text()) == identity, 'config or code changed'
    else:
        save_json(identity, out / arm / 'identity.json')
    train_arm(cfg, D, head, arm, out / arm)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--known-answer', action='store_true')
    p.add_argument('--arm', help='control, N1 or N4_d<dim>')
    run(**vars(p.parse_args()))
