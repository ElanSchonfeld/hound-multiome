"""Score the published-recipe Scooby (script 764) on HOUND's development peaks."""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
import pandas as pd
import pysam
import torch
from scooby.modeling import Scooby
from scooby.utils.utils import get_lora

BINS = 6144


def encoded(fasta, chrom, start, end):
    """(4, L) one-hot, ACGT; N and off-chromosome positions are all zero (script 761)."""
    size = fasta.get_reference_length(chrom); left, right = max(0, start), min(size, end)
    sequence = 'N' * max(0, -start) + fasta.fetch(chrom, left, right).upper() + 'N' * max(0, end - size)
    assert len(sequence) == end - start
    bases = np.frombuffer(sequence.encode(), dtype=np.uint8)
    return np.stack([bases == ord(c) for c in 'ACGT']).astype(np.float32)


def main(config, data, run, weights, rehearsal):
    cfg = json.loads(config.read_text()); D = Path(data); run = Path(run)
    y = json.loads((run / 'config_multiome.yaml').read_text())
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    assert dev == 'cuda' or rehearsal, 'full scoring needs a GPU'
    base = D / cfg['baseline']; nt = y['model']['num_tracks']; track = cfg['atac_track']

    cell_ids = np.load(D / cfg['prepared'], allow_pickle=True)['cell_ids'].astype(str)
    emb_table = pd.read_parquet(y['data']['embedding_path'])
    assert (emb_table['obs_names'].astype(str).to_numpy() == cell_ids).all(), 'embedding is not in prepared.npz cell order'
    h = torch.tensor(np.vstack(emb_table['embedding'].values), dtype=torch.float32, device=dev)
    assert h.shape == (len(cell_ids), y['model']['cell_emb_dim'])

    untrained = weights == 'untrained'
    if untrained:
        torch.manual_seed(0)
    scooby = Scooby.from_pretrained(y['model']['pretrained_model'], cell_emb_dim=h.shape[1], embedding_dim=1920, n_tracks=nt,
                                    return_center_bins_only=True, disable_cache=True,
                                    use_transform_borzoi_emb=y['model']['use_transform_borzoi_emb'])
    scooby = get_lora(scooby, train=True)
    wpath = run / ('epoch_0' if untrained else weights)
    if untrained:
        state = {}
    elif wpath.suffix == '.safetensors':
        from safetensors.torch import load_file
        state = load_file(str(wpath))
    else:
        state = torch.load(wpath, map_location='cpu')
    state = {k.removeprefix('module.'): v for k, v in state.items()}
    own = scooby.state_dict(); trainable = {n for n, p in scooby.named_parameters() if p.requires_grad}
    assert not set(state) - set(own), sorted(set(state) - set(own))[:5]
    assert untrained or not trainable - set(state), sorted(trainable - set(state))[:5]
    scooby.load_state_dict(state, strict=False); scooby = scooby.to(dev).eval(); m = scooby.base_model.model

    windows = pd.read_csv(D / cfg['targets'] / 'windows.csv.gz').set_index('window_id')
    man = pd.read_csv(base / 'borzoi_v1/rna_genomic_v1/peak_manifest.csv.gz')
    man = man[(man.cache_run == cfg['cache_run']) & man.eligible & man.genomic_split.eq('validation')].reset_index(drop=True)
    man['column'] = np.arange(len(man))                        # the development-count column order (script 752)
    fold4 = sorted(man.window_id.unique())
    if rehearsal:
        fold4 = fold4[:cfg['rehearsal_windows']]
    fasta = pysam.FastaFile(y['data']['genome_path'])
    OUT = run / ('score_rehearsal' if rehearsal else wpath.stem); OUT.mkdir(exist_ok=True)
    dest, part, mask = OUT / 'rates.npy', OUT / 'rates.partial.npy', OUT / 'rates.done.npy'
    mu = np.load(part) if part.exists() else np.full((len(h), len(man)), np.nan, np.float32)
    done = np.load(mask) if mask.exists() else np.zeros(len(fold4), bool)
    j, chunk, amp = np.arange(BINS), cfg['predict_cell_chunk'], dict(device_type=dev, dtype=torch.bfloat16)
    for i, wid in enumerate(fold4):
        if done[i]:
            continue
        rows = man[man.window_id == wid]; row = windows.loc[wid]; o = int(row.output_start)
        Wp = torch.tensor(np.stack([np.maximum(0, np.minimum(r.end, o + (j + 1) * 32) - np.maximum(r.start, o + j * 32)) / 32
                                    for r in rows.itertuples()]).astype(np.float32), device=dev)
        x = torch.from_numpy(encoded(fasta, row.chrom, int(row.input_start), int(row.input_end))).unsqueeze(0).to(dev)
        with torch.no_grad(), torch.autocast(**amp):
            emb = m.forward_seq_to_emb(x)
            for a in range(0, len(h), chunk):
                w, b = m.forward_cell_embs_only(h[a:a + chunk].unsqueeze(0))
                pred = m.forward_convs_on_emb(emb, w.to(emb.dtype), b.to(emb.dtype))[0].float()      # (bins, cells x tracks), cell-major
                assert pred.shape == (BINS, len(h[a:a + chunk]) * nt)
                atac = pred[:, track::nt]                                                           # (bins, cells)
                with torch.autocast(device_type=dev, enabled=False):
                    mu[a:a + chunk, rows.column.to_numpy()] = (Wp @ atac).T.cpu().numpy() / cfg['atac_scale']
        done[i] = True
        if (i + 1) % 100 == 0:
            np.save(part, mu); np.save(mask, done); print(f'predict: fold-4 windows {i + 1}/{len(fold4)}', flush=True)
    ok = np.isfinite(mu).any(0)
    if not rehearsal:
        assert np.isfinite(mu).all() and (mu >= 0).all(), 'development peaks without a prediction'
    pending = OUT / 'rates.pending.npy'; np.save(pending, mu); pending.replace(dest)
    part.unlink(missing_ok=True); mask.unlink(missing_ok=True)
    (OUT / 'rates.json').write_text(json.dumps(dict(weights=str(wpath), scale='predicted ATAC insertions per peak', track=track,
                                                    code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), config=cfg, run=y), indent=1))
    print('SCORE_REHEARSAL_OK' if rehearsal else 'SCORE_DONE', dict(peaks_predicted=int(ok.sum()), rate_mean=float(np.nanmean(mu[:, ok])),
                                                                    loaded_tensors=len(state)), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--run', required=True)
    p.add_argument('--weights', required=True)
    p.add_argument('--rehearsal', action='store_true')
    main(**vars(p.parse_args()))
