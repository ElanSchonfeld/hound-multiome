"""List missing private inputs for reconstruction without reading any matrix into memory."""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work', required=True, type=Path)
    p.add_argument('--stage', required=True, choices=['counts', 'features', 'starting-fit', 'training', 'scooby'])
    a = p.parse_args()
    work = a.work.resolve()
    code = work / 'hound_rebuild/code'
    data = work / 'private_data'
    def config(name):
        return json.loads((code / 'configs' / (name + '.json')).read_text())
    k = config('mouse_k_sensitivity')
    b = data / 'mouse/adult/mcgill_multiome/cleanstart/baseline_v2'
    if a.stage == 'counts':
        paths = [b / 'da2_42/cells.csv', data / k['inputs']['peak_manifest']]
        for lib in k['inputs']['tenx_h5'].values():
            paths.extend([data / lib, data / Path(lib).parent / 'atac_fragments.tsv.gz'])
    elif a.stage == 'features':
        c = config('frozen_borzoi_features_cuda')
        paths = [data / c['inputs'][i] for i in ('peak_manifest', 'head_inputs', 'genome', 'python_packages')]
        ck = data / c['inputs']['checkpoint']
        paths.extend([ck / 'config.json', ck / 'model.safetensors'])
    elif a.stage == 'starting-fit':
        paths = [data / v for key, v in k['inputs'].items() if key not in ('tenx_h5', 'note')]
        paths += [data / x for x in k['inputs']['tenx_h5'].values()]
        paths += [work / 'scooby/sequences_mouse.bed.gz', work / 'neurips/829_features/cpu/assemble.json',
                  work / 'neurips/829/panel_inputs/v1_events/prepared.npz']
    elif a.stage == 'training':
        c = config('hound_rebuild')
        paths = [(data / x[5:] if x.startswith('data:') else work / x) for x in c['inputs'].values()]
    else:
        c = config('scooby_faithful_embedding')
        paths = [data / c['prepared'], data / c['gtf']]
        for folder in c['samples'].values():
            paths.extend(data / folder / name for name in
                         ('filtered_feature_bc_matrix.h5', 'atac_fragments.tsv.gz', 'gex_possorted_bam.bam'))
    missing = [path for path in paths if not path.exists()]
    for path in missing:
        print(f'Missing: {path}')
    print(f'{len(paths) - len(missing)} of {len(paths)} required stage inputs found.')
    raise SystemExit(int(bool(missing)))


if __name__ == '__main__':
    main()
