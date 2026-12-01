"""Expose newly scored rebuild tables under the names consumed by the report plots."""
import argparse
from pathlib import Path
import subprocess
import sys


def link(source, target):
    if not source.exists():
        raise FileNotFoundError(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink() and target.resolve() == source.resolve():
        return
    target.symlink_to(source.resolve(), target_is_directory=source.is_dir())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work', required=True, type=Path)
    a = p.parse_args()
    work = a.work.resolve()
    rebuild = work / 'hound_rebuild'
    code = rebuild / 'code'
    panel = rebuild / 'panel'
    tables = code / 'docs/hound_rebuild'
    caches = code / 'docs/hound_metric_panel_events/per_arm'
    link(panel / 'panel.csv', tables / 'stage12_panel.csv')
    link(panel / 'stage3_summary', tables / 'stage3_summary')
    link(panel / 'stage3', tables / 'stage3_runs')
    link(panel / 'per_arm/stage2_pass2.npz', caches / 'rebuild_stage2_pass2.npz')
    # The bootstrap compares the stored per-draw scores at the best pass for each seed.
    import pandas as pd
    selections = pd.read_csv(tables / 'stage3_summary/checkpoints_vs_stage2_pass2_per_seed.csv')
    for row in selections.query("which == 'dev_best' and recipe in ['gt', 'regB']").itertuples():
        run = f'{row.recipe}_s{row.seed}'
        key = f'{run}_e{row.epoch}.npz'
        link(panel / 'stage3' / run / 'per_arm' / key, caches / ('rebuild_' + key))
    subprocess.run([sys.executable, 'scripts/844_hound_rebuild_regb_vs_gt.py', '--source',
                    str(work / 'neurips/829/panel_inputs')], cwd=code, check=True)


if __name__ == '__main__':
    main()
