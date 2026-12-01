#!/usr/bin/env bash
# Run with the preprocessing, embedding or training Python environment for this stage.
set -euo pipefail
: "${HOUND_WORK:?set HOUND_WORK to the configured workspace}"
cd "$HOUND_WORK/hound_rebuild/code"
py=${PYTHON:-python}
data="$HOUND_WORK/private_data"
config=configs/scooby_faithful
case "${1:-}" in
    data)
        "$py" scripts/762_scooby_faithful_data.py --config "${config}_data.json" --data "$data"
        ;;
    embedding)
        "$py" scripts/763_scooby_faithful_embedding.py --config "${config}_embedding.json" --data "$data" --variant heldout
        ;;
    train|score)
        variant=${2:?supply code or paper}
        case "$variant" in code) transform=false; series=scooby_public_heldout ;; paper) transform=true; series=scooby_exact_heldout ;; *) exit 2 ;; esac
        out="$HOUND_WORK/scooby/$series"
        if [[ $1 == train ]]; then
            "$py" scripts/764_scooby_faithful_launch.py --config "${config}_train.json" --data "$data" --variant heldout --out "$out" --transform "$transform"
            (cd "$out" && accelerate launch --multi_gpu --num_processes 8 --mixed_precision bf16 train_multiome_patched.py)
        else
            for epoch in {1..40}; do
                "$py" scripts/765_scooby_faithful_score.py --config "${config}_score.json" --data "$data" --run "$out" --weights "epoch_${epoch}.pt"
            done
            "$py" scripts/791_training_flops.py --model scooby --transform "$transform" --run "$out" --out "docs/hound_metric_panel/flops/scooby_${variant}.json"
            "$py" - "$out" "$series" <<'PY'
import json, sys
from pathlib import Path
from subprocess import run
out, name = Path(sys.argv[1]), sys.argv[2]
cfg = json.loads(Path('configs/hound_metric_panel_events.json').read_text())
arms = [dict(name=f'{name}_e{i}', rates=str(out / f'epoch_{i}/rates') ) for i in range(1, 41)]
names = {a['name'] for a in arms}
cfg['arms'] = [a for a in cfg['arms'] if a['name'] not in names] + arms
cfg_path = out / 'heldout_panel.json'
cfg_path.write_text(json.dumps(cfg, indent=2))
run([sys.executable, 'scripts/755_hound_metric_panel.py', '--config', str(cfg_path),
     '--only', *[a['name'] for a in arms]], check=True)
for arm in arms:
    path = Path(cfg['output']) / 'per_arm' / (arm['name'] + '.npz')
    if not path.is_file():
        raise FileNotFoundError(path)
PY
        fi
        ;;
    *) echo 'Stages: data, embedding, train code|paper, score code|paper' >&2; exit 2 ;;
esac
