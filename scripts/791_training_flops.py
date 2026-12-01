"""Floating-point operations of ONE real training step of each model, counted, for the accuracy-against-compute figure."""
from pathlib import Path
import argparse, hashlib, json, sys
import torch
from torch.utils.flop_counter import FlopCounterMode

ROOT = Path(__file__).resolve().parents[1]


def counted(fn):
    with FlopCounterMode(display=False) as fc:
        fn()
    return int(fc.get_total_flops()), {str(k): int(v) for k, v in fc.get_flop_counts()['Global'].items()}


def hound(stage1, peaks):
    import importlib.util
    import numpy as np
    sys.path.insert(0, str(ROOT / 'src'))
    spec = importlib.util.spec_from_file_location('v2', ROOT / 'scripts/429_hound_v2_train.py')
    V = importlib.util.module_from_spec(spec); spec.loader.exec_module(V)
    C, A, S = V.C, V.A, V.S
    from hound_v2 import padded_insert, enable_adapter_dropout
    from hound_rank import expand_attention, trainable_parameters
    dev = torch.device(DEV)
    base = json.loads((ROOT / 'configs/hound_v1.json').read_text())
    cfg = json.loads((ROOT / 'configs/hound_arm_mouseonly_seed42.json').read_text())
    model, T = A.initialize(base, dev); model.eval()
    if stage1:                                                            # script 325 --tower: adapters only, full context, checkpointing
        for name, p in model.named_parameters():
            p.requires_grad_(name.endswith(('.A', '.B')))
        x = torch.nn.functional.one_hot(torch.randint(4, (1, 524288), device=dev), 4).permute(0, 2, 1).float()
        head = torch.randn(1536, device=dev, requires_grad=True) * 1e-3

        def forward(training):
            with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == 'cuda'):
                emb = T.features_tower(model, x, training)
            return (emb.float().mean(-1) @ head).exp().mean()
        unit, n = 'window', 1
    else:                                                                 # script 684, as the mouse-only run trains
        S.set_context(model, cfg['context'], model.crop); expand_attention(model, cfg['attention_rank'])
        trainable_parameters(model); enable_adapter_dropout(model, cfg['adapter_dropout'])
        modules = [m for m in model.modules() if hasattr(m, 'adapter_training')]
        whit = np.load(C.V2 / 'head_inputs/head_inputs.npz')
        mean, std, P = [torch.tensor(whit[k], device=dev, dtype=torch.float32) for k in ('whiten_mean', 'whiten_std', 'whiten_P')]
        W = (torch.randn(28, P.shape[1], device=dev) * 1e-3).requires_grad_(True)
        H = torch.randn(2560, 28, device=dev); Y = torch.rand(2560, peaks, device=dev)
        core = torch.randint(4, (peaks, 501), device=dev)

        def forward(training):
            for m in modules:
                m.adapter_training = training
            shifts = torch.zeros(peaks, dtype=torch.long, device=dev); rc = torch.zeros(peaks, dtype=torch.bool, device=dev)
            x, starts = padded_insert(core, shifts, rc, torch.randint(4, (peaks, cfg['context']), device=dev))
            with torch.autocast(DEV, dtype=torch.bfloat16, enabled=training and DEV == 'cuda'):
                emb = T.features_tower(model, x, False)
            z = (S.pool_targets(emb, starts, starts + 501, torch.zeros_like(starts)).float() - mean) / std @ P
            return -(torch.log_softmax(H @ (z @ W.T).T, 0) * Y).sum() / peaks
        unit, n = 'peak', peaks

    def train_step():
        forward(True).backward()

    def infer_step():
        with torch.no_grad():
            forward(False)
    return unit, n, counted(train_step), counted(infer_step), dict(trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                                                                   parameters=sum(p.numel() for p in model.parameters()))


def scooby(transform, cells):
    from scooby.modeling import Scooby
    from scooby.utils.utils import get_lora
    dev = DEV
    model = Scooby.from_pretrained(PRETRAINED, cell_emb_dim=EMB, embedding_dim=1920, n_tracks=3,
                                   return_center_bins_only=True, disable_cache=True, use_transform_borzoi_emb=transform)
    model = get_lora(model, train=True).to(dev).train()
    x = torch.nn.functional.one_hot(torch.randint(4, (1, 524288), device=dev), 4).permute(0, 2, 1).float()
    emb = torch.randn(1, cells, EMB, device=dev)

    def forward():
        with torch.autocast(DEV, enabled=DEV == 'cuda'):
            out = model(x, emb)
        return out.float().mean(), out.shape

    def train_step():
        forward()[0].backward()

    def infer_step():
        with torch.no_grad():
            forward()
    shape = list(forward()[1]); model.zero_grad(set_to_none=True)
    return 'window', 1, counted(train_step), counted(infer_step), dict(output_shape=shape, cells=cells,
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad), parameters=sum(p.numel() for p in model.parameters()))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=['hound', 'hound_stage1', 'scooby'], required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--transform', default='false')
    p.add_argument('--peaks', type=int, default=64)
    p.add_argument('--cells', type=int, default=64)
    p.add_argument('--run', type=Path, help='scooby: a 764 run folder (for pretrained_model and cell_emb_dim)')
    a = p.parse_args()
    DEV = 'cuda' if torch.cuda.is_available() else 'cpu'          # the count does not depend on the device or the precision
    torch.manual_seed(0)
    if a.model == 'scooby':
        y = json.loads((a.run / 'config_multiome.yaml').read_text())
        PRETRAINED, EMB = y['model']['pretrained_model'], y['model']['cell_emb_dim']
        unit, n, train, infer, extra = scooby(a.transform == 'true', a.cells)
        extra['transform'] = a.transform == 'true'
    else:
        unit, n, train, infer, extra = hound(a.model == 'hound_stage1', a.peaks)
    result = dict(model=a.model, unit=unit, units_in_step=n, train_flops_per_unit=train[0] / n, forward_flops_per_unit=infer[0] / n,
                  train_over_forward=train[0] / infer[0], train_by_operation=train[1], forward_by_operation=infer[1], device=DEV,
                  torch=torch.__version__, code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), **extra)
    a.out.parent.mkdir(parents=True, exist_ok=True); a.out.write_text(json.dumps(result, indent=1))
    print('FLOPS', json.dumps({k: v for k, v in result.items() if 'by_operation' not in k}), flush=True)
