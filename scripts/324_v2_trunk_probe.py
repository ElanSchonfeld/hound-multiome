"""Feasibility probe for v2 trunk adaptation on this Mac (Apple MPS), before any training run."""
from pathlib import Path
import json, math, runpy, time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
probe = runpy.run_path(str(ROOT / 'scripts/160_probe_borzoi.py'))
torch, pd = probe['torch'], probe['pd']
nn = torch.nn
BASE = probe['OUT']
OUT = BASE / 'accessibility_genomic_v2' / 'trunk_probe'
RANK, ALPHA = 8, 16


class LoRALinear(nn.Module):
    def __init__(self, base, rank=RANK, alpha=ALPHA):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.randn(rank, base.in_features) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))
        self.scale = alpha / rank

    @property
    def weight(self):          # borzoi-pytorch reads to_v.weight.device
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale


def add_adapters(model):
    n = 0
    for block in model.transformer:
        attn = block[0].fn[1]
        for name in ['to_q', 'to_k', 'to_v', 'to_out']:
            setattr(attn, name, LoRALinear(getattr(attn, name))); n += 1
        ff = block[1].fn
        for i in (1, 4):
            ff[i] = LoRALinear(ff[i]); n += 1
    return n


class LoRAConv1d(nn.Module):
    """LoRA on a Conv1d, as peft does it: A is a convolution with the base's kernel, stride, padding and dilation into
    `rank` channels, B a 1 x 1 convolution back, initialised to zero (added 2026-10-19 for 325 --tower)."""
    def __init__(self, base, rank=RANK, alpha=ALPHA):
        super().__init__()
        assert base.groups == 1
        self.base = base
        fan_in = base.in_channels * base.kernel_size[0]
        self.A = nn.Parameter(torch.randn(rank, base.in_channels, base.kernel_size[0]) / math.sqrt(fan_in))
        self.B = nn.Parameter(torch.zeros(base.out_channels, rank, 1))
        self.scale = alpha / rank

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        b = self.base
        a = torch.nn.functional.conv1d(x, self.A, None, b.stride, b.padding, b.dilation)
        return b(x) + torch.nn.functional.conv1d(a, self.B) * self.scale


TOWER_PATTERN = r"(?!separable\d+|final_joined_convs).*conv_layer"   # Scooby's convolution targets that feed our layer


def add_tower_adapters(model):
    """LoRA on the convolutions Scooby adapts (its get_lora pattern), except final_joined_convs, which comes after the
    cropped embedding our head reads and so would never get a gradient."""
    import re
    names = [n for n, mod in model.named_modules() if re.fullmatch(TOWER_PATTERN, n) and isinstance(mod, nn.Conv1d)]
    for n in names:
        parent, child = n.rsplit('.', 1)
        setattr(model.get_submodule(parent), child, LoRAConv1d(getattr(model.get_submodule(parent), child)))
    return names


def features_tower(model, x, checkpoint):
    """features() with gradients through the convolution tower as well; per-block checkpointing everywhere."""
    run = (lambda f, *a: torch.utils.checkpoint.checkpoint(f, *a, use_reentrant=False)) if checkpoint else (lambda f, *a: f(*a))
    h = run(model.conv_dna, x)
    for block in model.res_tower:
        h = run(block, h)
    u0 = h
    u1 = u0
    for block in model.unet1:
        u1 = run(block, u1)
    h = model._max_pool(u1); u1 = run(model.horizontal_conv1, u1); u0 = run(model.horizontal_conv0, u0)
    h = h.permute(0, 2, 1)
    for block in model.transformer:
        h = run(block, h)
    h = h.permute(0, 2, 1)
    h = run(model.upsampling_unet1, h) + u1; h = run(model.separable1, h)
    h = run(model.upsampling_unet0, h) + u0; h = run(model.separable0, h)
    return model.crop(h.permute(0, 2, 1)).permute(0, 2, 1)


def features(model, x, checkpoint):
    """get_embs_after_crop with the convolution tower under no_grad and optional per-block checkpointing."""
    with torch.no_grad():
        h = model.conv_dna(x); u0 = model.res_tower(h); u1 = model.unet1(u0)
        h = model._max_pool(u1); u1 = model.horizontal_conv1(u1); u0 = model.horizontal_conv0(u0)
    h = h.permute(0, 2, 1)
    for block in model.transformer:
        h = torch.utils.checkpoint.checkpoint(block, h, use_reentrant=False) if checkpoint else block(h)
    h = h.permute(0, 2, 1)
    h = model.upsampling_unet1(h) + u1; h = model.separable1(h)
    h = model.upsampling_unet0(h) + u0; h = model.separable0(h)
    return model.crop(h.permute(0, 2, 1)).permute(0, 2, 1)


def main():
    assert Path('/HOUND_DATA').is_dir()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    model = probe['Borzoi'](probe['BorzoiConfig'](**json.loads((BASE / 'checkpoint/config.json').read_text())))
    model.load_state_dict(probe['load_file'](str(BASE / 'checkpoint/model.safetensors')), strict=True)
    model.requires_grad_(False).eval()
    adapters = add_adapters(model)
    model.to('mps')
    trainable = [p for n, p in model.named_parameters() if n.endswith('.A') or n.endswith('.B')]
    for p in trainable:
        p.requires_grad_(True)
    # shard 00000 of script 163 (probe windows were extracted first, so read its window id from the record)
    i = 0; window_id = json.loads((BASE / f'features/windows/{i:05d}.json').read_text())['window_id']
    row = pd.read_csv(BASE / 'windows.csv.gz').set_index('window_id').loc[window_id]
    with np.load(BASE / f'features/windows/{i:05d}.npz') as saved:
        peaks, frozen = saved['peaks'], saved['features']
    mapping = pd.concat([pd.read_csv(BASE / f'{r}_peak_windows.csv.gz') for r in ['da2_42', 'da3_42']])
    manifest = mapping[mapping.window_id == window_id].drop_duplicates('peak').set_index('peak').loc[peaks]
    fasta = probe['pysam'].FastaFile(str(ROOT / 'data/processed/atac_v1/regulatory/genome.bgzf.fa.gz'))
    array, _ = probe['encoded'](fasta, row.chrom, int(row.input_start), int(row.input_end))
    x = torch.from_numpy(array).unsqueeze(0).to('mps')
    pool = lambda emb: torch.stack([probe['pool_interval'](emb[0], int(p.start), int(p.end), int(row.output_start)) for p in manifest.itertuples()])
    # 1. known answer at B = 0
    with torch.no_grad():
        got = pool(features(model, x, checkpoint=False)).cpu().numpy()
    known = float(np.abs(got - frozen).max())
    result = {'window': window_id, 'peaks': int(len(peaks)), 'adapted_linear_layers': adapters,
              'trainable_parameters': int(sum(p.numel() for p in trainable)), 'rank': RANK,
              'known_answer_max_abs_difference_B0': known, 'known_answer_pass': bool(known < 1e-3)}
    head = torch.randn(1536, device='mps') / math.sqrt(1536)
    for ck in (True, False):
        for p in trainable:
            p.grad = None
        torch.mps.empty_cache(); torch.mps.synchronize(); start = time.perf_counter(); loss = None
        try:
            loss = (pool(features(model, x, checkpoint=ck)) @ head).exp().mean()
            loss.backward(); torch.mps.synchronize()
            graded = sum(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in trainable)
            frozen_graded = sum(p.grad is not None for n, p in model.named_parameters() if not (n.endswith('.A') or n.endswith('.B')))
            result[f'checkpoint_{ck}'] = {'seconds': time.perf_counter() - start, 'mps_driver_GB': torch.mps.driver_allocated_memory() / 1e9,
                                          'adapters_with_gradient': int(graded), 'adapters': len(trainable), 'frozen_with_gradient': int(frozen_graded)}
        except RuntimeError as e:
            result[f'checkpoint_{ck}'] = {'error': str(e)[:300]}
        print(ck, result[f'checkpoint_{ck}'], flush=True)
        del loss
    (OUT / 'probe.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    torch.mps.set_per_process_memory_fraction(.9)
    main()
