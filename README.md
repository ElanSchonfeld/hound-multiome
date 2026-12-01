# HOUND multiome analysis

HOUND predicts chromatin accessibility at a genomic region in an individual mouse dopamine neuron. It combines pretrained Borzoi sequence features with a cell state learned from that nucleus's paired RNA counts. This repository contains the analysis and plotting code for Figures 1 through 8 of the HOUND final report.

**For a lab-data replay, start with the private input manifest.** Cell Ranger ARC outputs are the earliest sequencing inputs used here. Exact reproduction also requires the lab's curated annotations, genotype exclusions, original split assignments, reference whitening transform and historical validation files. Those decisions cannot all be inferred from the reads. For a public, data-free example, the command below fits the same Poisson readout to synthetic counts.

## Try the readout on a CPU

From a fresh clone, with Python 3.11 or later:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install numpy scipy torch
python workflow/smoke.py
```

The example plants a cell-by-region interaction, samples integer counts, fits the model and checks its predictions against the generating rates. It needs neither lab data nor pretrained weights.

## Regenerate the figures from a private analysis

Use the plotting environment in [envs/figures.txt](envs/figures.txt). The paths below can live on different drives. `--inputs` points to the private analysis tree containing the saved tables. `--data` points to the lab data root containing `mouse/` and `cross_species/`. The settings file records manually selected examples and the provenance-sensitive controls that were available when the report was drawn.

```sh
python -m pip install -r envs/figures.txt
python workflow/figures.py \
  --inputs /private/analysis/cleanstart \
  --data /private/study/data \
  --settings /private/study/figure_settings.json \
  --output /private/reproduced/figures
```

This writes eight PNG/PDF pairs. Add `--only 2 5` to render a subset. Supply `--k-panel` and `--label-panel` with freshly regenerated 829 and 850 score tables to replace the archived control values. Use the original archived tables and settings together for the report-cohort replay.

## Start from Cell Ranger outputs

1. Assemble the files in the [private input manifest](docs/inputs.md). It identifies the original lab decisions, public reference revisions, artifact shapes, and inputs specific to each figure.
2. Follow the [reproduction guide](docs/reproduce.md) for the count rebuild, model fitting, comparator runs, scoring and plotting. Each training stage can be run in its own allocation.
3. Use the [figure index](docs/figures.md) to trace a plotted value to its producer and evaluation split.

The numbered scripts retain the identifiers used in run records. The `workflow/` directory supplies the public entry points. `configs/` contains the current model and benchmark settings. `src/` contains the shared model, count, ranking and evaluation implementations. Run training in the private execution tree built by `configure.py`, where study-specific fields and paths have been resolved.

## Verification

Release checks rendered all eight figures from archived private inputs, exercised the three training launchers' exact source edits and fitted the readout to synthetic counts. A recount from indexed primary fragments reproduced the archived counts at 64 training peaks and 64 development peaks. Recomputing the paired window bootstrap from saved scores reproduced the archived checkpoint choices and intervals exactly. Full cohort reconstruction and GPU training were not repeated for this release.
