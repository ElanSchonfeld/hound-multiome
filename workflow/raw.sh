#!/usr/bin/env bash
# Replay the raw count and merged-event bridges in a writable private data mirror.
set -euo pipefail
: "${HOUND_WORK:?set HOUND_WORK to the private configured workspace}"
repo="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HOUND_WORK/hound_rebuild/code"
py=${PYTHON:-python}
data="$HOUND_WORK/private_data"
cs="$data/mouse/adult/mcgill_multiome/cleanstart"
base="$cs/baseline_v2"
source_dir="$data/cross_species/hound_local_program_diagnostic/v1"
case "${1:-help}" in
    marker-rna)
        "$py" "$repo/workflow/marker_rna.py" --data "$data" --prepared "$source_dir/prepared.npz" \
            --cells "$base/borzoi_v1/rna_genomic_v1/pooled/cells.csv" --out "$data/cross_species/rna_rebuild/v1"
        ;;
    fragments)
        "$py" scripts/753_rebuild_counts_from_raw.py --data "$data" --out "$cs/rebuild_753"
        if [[ ! -e "$base/da2_42/counts.npz" ]]; then ln -s "$cs/rebuild_753/counts.npz" "$base/da2_42/counts.npz"; fi
        "$py" scripts/759_rebuild_primary_fragments.py --data "$data"
        ;;
    events)
        events="$("$py" -c "import json;print(json.load(open('configs/hound_regions.json'))['inputs']['events_dir'])")"
        "$py" scripts/752_rebuild_development_inputs.py --config configs/rebuild_development_inputs.json
        "$py" scripts/797_events_recount.py --data "$data" --prepared "$source_dir/prepared.npz" --out "$events"
        "$py" scripts/795_fragment_linkage.py --inputs "$source_dir" --fragments "$cs/atac_v1" --out docs/hound_metric_panel/linkage
        "$py" scripts/804_events_panel.py prepare --events-dir "$events"
        # Registered scoring consumes the same panel under shorter names.
        CFG=configs/hound_metric_panel_events.json "$py" - <<'PY'
import json, os
from pathlib import Path
cfg = json.loads(Path(os.environ['CFG']).read_text())
target = Path(os.environ['HOUND_WORK']) / 'neurips/829/panel_inputs'
target.mkdir(parents=True, exist_ok=True)
root = Path(cfg['data_root']).resolve()
for name, src in [('v1_events', root / cfg['source_output']), ('per_peak_gate_events.csv.gz', root / cfg['gate_table'])]:
    dest = target / name
    if not src.exists():
        raise FileNotFoundError(src)
    if dest.is_symlink() and dest.resolve() == src.resolve():
        continue
    dest.symlink_to(src)
PY
        ;;
    *) echo 'Stages: marker-rna, fragments, events' >&2; exit 2 ;;
esac
