"""Prepare Scooby's own training script for our data: the published script with a short, explicit list of edits."""
from pathlib import Path
import argparse, gzip, hashlib, json


EDITS = [
    ('E1', '        use_transform_borzoi_emb=False,\n', '        use_transform_borzoi_emb=config["model"]["use_transform_borzoi_emb"],\n'),
    ('E2a', '    otf_dataset = onTheFlyMultiomeDataset(\n',
     '    cell_weights = np.load(config["data"]["cell_weights_path"]) if config["data"].get("cell_weights_path") else None\n'
     '    otf_dataset = onTheFlyMultiomeDataset(\n'),
    ('E2b', '        cell_sample_size=64,\n        cell_weights=None,\n', '        cell_sample_size=64,\n        cell_weights=cell_weights,\n'),
    ('E3a', '    # Training loop\n    for epoch in range(num_epochs):\n'
            '        for i, [inputs, rc_augs, targets, cell_emb_idx] in tqdm.tqdm(enumerate(training_loader)):\n',
     '    # Training loop (E3, E4: resume, stop)\n'
     '    import json as _json, time as _time, sys as _sys\n'
     '    _A = config["training"].get("accumulate", 1)\n'
     '    _tr = config["training"]; _latest = f"{output_dir}/state_latest"; _progress = f"{output_dir}/progress.json"\n'
     '    start_epoch, start_i = 0, 0\n'
     '    if os.path.exists(_progress):\n'
     '        _p = _json.load(open(_progress)); start_epoch, start_i = _p["epoch"], _p["iteration"]\n'
     '        if accelerator.is_main_process and not os.path.isdir(_latest) and os.path.isdir(_latest + "_old"): os.replace(_latest + "_old", _latest)   # a save died between its two renames\n'
     '        accelerator.wait_for_everyone()\n'
     '        accelerator.load_state(_latest)\n'
     '        accelerator.print("RESUMED at epoch", start_epoch, "iteration", start_i)\n'
     '        scooby.train()\n'
     '    def _save(epoch, iteration):\n'
     '        # crash-safe (2026-11-19, after the shared disk filled twice): everything that can fail for lack of space is written\n'
     '        # beside the last good state first; the old state is replaced only by renames, which need no new space.\n'
     '        import shutil as _shutil, glob as _glob\n'
     '        _pending = _latest + "_pending"\n'
     '        accelerator.wait_for_everyone()\n'
     '        if accelerator.is_main_process: _shutil.rmtree(_pending, ignore_errors=True); _shutil.rmtree(_latest + "_old", ignore_errors=True)\n'
     '        accelerator.wait_for_everyone()\n'
     '        accelerator.save_state(output_dir=_pending)\n'
     '        accelerator.wait_for_everyone()\n'
     '        if accelerator.is_main_process:\n'
     '            for _f in _glob.glob(_latest + "/random_states_*.pkl"):   # ranks of an earlier, wider job shape keep their last state, as before\n'
     '                if not os.path.exists(_pending + "/" + os.path.basename(_f)): _shutil.copy2(_f, _pending)\n'
     '            _json.dump(dict(epoch=epoch, iteration=iteration), open(_progress + ".pending", "w"))\n'
     '            assert os.path.getsize(_pending + "/model.safetensors") > 0\n'
     '            if os.path.isdir(_latest): os.replace(_latest, _latest + "_old")\n'
     '            os.replace(_pending, _latest); os.replace(_progress + ".pending", _progress)\n'
     '            _shutil.rmtree(_latest + "_old", ignore_errors=True)\n'
     '        accelerator.wait_for_everyone()\n'
     '    _done_iterations = 0\n'
     '    for epoch in range(start_epoch, min(num_epochs, _tr["stop_after_epochs"])):\n'
     '        _first = start_i if epoch == start_epoch else 0\n'
     '        _loader = accelerator.skip_first_batches(training_loader, _first) if _first else training_loader\n'
     '        for i, [inputs, rc_augs, targets, cell_emb_idx] in enumerate(_loader, start=_first):\n'),
    ('E3b', '            if (i % 1000 == 0 and epoch != 0) or (i % 2000 == 0 and epoch == 0 and i != 0):\n'
            '                accelerator.save_state(output_dir=f"{output_dir}/scooby_epoch_{epoch}_{i}_{run_name}")\n',
     '            _done_iterations += 1\n'
     '            _boundary = (i + 1) % _A == 0\n'
     '            _out_of_time = _boundary and _tr.get("deadline") and _time.time() > _tr["deadline"] - 1200\n'
     '            _rehearsed = _boundary and _tr.get("max_iterations") and _done_iterations >= _tr["max_iterations"]\n'
     '            if (i + 1) % 1000 == 0 or _out_of_time or _rehearsed:\n'
     '                _save(epoch, i + 1)\n'
     '                accelerator.print("SAVED epoch", epoch, "iteration", i + 1, "loss", float(loss))\n'
     '            if _out_of_time or _rehearsed:\n'
     '                accelerator.print("STOPPED", "deadline" if _out_of_time else "rehearsal")\n'
     '                accelerator.end_training(); _sys.exit(0)\n'
     '        _save(epoch + 1, 0)\n'
     '        if accelerator.is_main_process and (epoch + 1) in _tr["keep_epochs"]:\n'
     '            _m = accelerator.unwrap_model(scooby)\n'
     '            _names = {n for n, p in _m.named_parameters() if p.requires_grad} | {n for n, _ in _m.named_buffers()}\n'
     '            torch.save({k: v.cpu() for k, v in _m.state_dict().items() if k in _names}, f"{output_dir}/epoch_{epoch + 1}.pt")\n'
     '            accelerator.print("EPOCH_DONE", epoch + 1)\n'),
    ('E6a', '            optimizer.zero_grad()\n', '            if i % _A == 0:\n                optimizer.zero_grad()\n'),
    ('E6b', '            accelerator.backward(loss)\n            accelerator.clip_grad_norm_(scooby.parameters(), clip_global_norm)\n',
     '            accelerator.backward(loss / _A)\n            if (i + 1) % _A == 0:\n'
     '                accelerator.clip_grad_norm_(scooby.parameters(), clip_global_norm)\n'),
    ('E6c', '            optimizer.step()\n            scheduler.step()\n            if i % eval_every_n == 0:\n',
     '            if (i + 1) % _A == 0:\n                optimizer.step()\n                scheduler.step()\n'
     '            if (i + 1) % _A == 0 and ((i + 1) // _A - 1) % eval_every_n == 0:\n'),
    ('E7', '    # Set up accelerator\n',
     '    import faulthandler as _fh, signal as _signal\n    _fh.register(_signal.SIGUSR1, all_threads=True)\n    # Set up accelerator\n'),
]


def main(config, data, variant, out, rehearsal, deadline, accumulate, transform):
    cfg = json.loads(config.read_text()); D = Path(data); here = Path(__file__).resolve().parent
    src = (here / 'train_multiome.py') if (here / 'train_multiome.py').exists() else here.parent / 'vendor/scooby/train_multiome.py'
    text = src.read_text()
    assert hashlib.sha256(text.encode()).hexdigest() == cfg['train_script_sha256'], 'train_multiome.py is not the pinned file'
    for name, old, new in EDITS:
        assert text.count(old) == 1, f'edit {name} does not match exactly once'
        text = text.replace(old, new)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    (out / 'train_multiome_patched.py').write_text(text)

    emb = D / cfg['embedding'] / variant
    rec = json.loads((emb / 'embedding_record.json').read_text())
    bed = out / 'sequences.bed'
    if not bed.exists():
        bed.write_bytes(gzip.open(D / cfg['sequences']).read())
    pre = out / 'pretrained_mouse'; pre.mkdir(exist_ok=True)
    ck = D / cfg['checkpoint']
    c = json.loads((ck / 'config.json').read_text()); c['enable_human_head'] = True   # Scooby's constructor deletes the head it expects
    (pre / 'config.json').write_text(json.dumps(c))
    if not (pre / 'model.safetensors').exists():
        (pre / 'model.safetensors').symlink_to(ck / 'model.safetensors')
    fd = D / cfg['faithful_data']
    tr = dict(cfg['training'])
    if rehearsal:
        tr.update(cfg['rehearsal'])
    if deadline:
        tr['deadline'] = deadline
    assert 1000 % accumulate == 0, 'state is saved every 1,000 iterations, which must be an update boundary'
    tr['accumulate'] = accumulate
    y = {'output_dir': str(out), 'run_name': f'faithful_{variant}',
         'data': {'rna_plus_path': str(fd / 'snapatac_merged_plus.h5ad'), 'rna_minus_path': str(fd / 'snapatac_merged_minus.h5ad'),
                  'atac_path': str(fd / 'snapatac_merged_atac.h5ad'), 'embedding_path': str(emb / 'embedding.pq'),
                  'neighbors_path': str(emb / 'no_neighbors.npz'), 'sequences_path': str(bed), 'genome_path': str(D / cfg['genome']),
                  'test_fold': 3, 'val_fold': 4, 'context_length': 524288, 'shift_augs': [-3, 3], 'rc_aug': True,
                  'cell_weights_path': str(emb / 'cell_weights.npy') if variant == 'heldout' else None},
         'model': {'cell_emb_dim': rec['n_latent'], 'num_tracks': 3, 'pretrained_model': str(pre),
                   'use_transform_borzoi_emb': cfg['use_transform_borzoi_emb'] if transform is None else transform == 'true'},
         'training': tr}
    (out / 'config_multiome.yaml').write_text(json.dumps(y, indent=1))      # JSON is valid YAML
    (out / 'launch_record.json').write_text(json.dumps(dict(variant=variant, edits=[e[0] for e in EDITS], config=cfg, rehearsal=rehearsal), indent=1))
    print('LAUNCH_READY', out, 'cell_emb_dim', rec['n_latent'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--variant', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--rehearsal', action='store_true')
    p.add_argument('--deadline', type=float, default=0)
    p.add_argument('--accumulate', type=int, default=1)
    p.add_argument('--transform', choices=['true', 'false'], default=None,
                   help='override use_transform_borzoi_emb; false is the public train_multiome.py setting, true the released model')
    main(**vars(p.parse_args()))
