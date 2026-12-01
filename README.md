# HOUND multiome analysis

HOUND predicts chromatin accessibility at a genomic region in an individual mouse dopamine neuron. It combines pretrained Borzoi sequence features with a cell state learned from that nucleus's paired RNA counts. This repository contains the analysis and plotting code for Figures 1 through 8 of the HOUND final report.

## Find the code for a figure

| Figure | Question | Code |
|---|---|---|
| 1. Model overview | How do DNA sequence and RNA state enter the model? | [Plot](figures/fig1_overview.py) |
| 2. Dataset and markers | Which nuclei were included, and how often was each marker detected? | [Plot](figures/fig2_dataset.py) |
| 3. Training phases | How did the development score change across training stages and seeds? | [Plot](figures/fig3_training_phases.py) |
| 4. Benchmark | How do HOUND and Scooby compare at different training costs? | [Plot](figures/fig4_benchmark.py) |
| 5. Candidate ranking | How well do top-ranked regions distinguish subtypes and families on held-out counts? | [Plot](figures/fig5_family_and_subtype.py) |
| 6. Subtype gallery | What evidence supports each selected subtype-associated region? | [Plot](figures/fig6_subtype_gallery.py) |
| 7. Within-subtype variation | Within a subtype, does fragment detection vary along the model-derived ordering? | [Plot](figures/fig7_within_subtype.py) |
| 8. Programs and labels | How does conditioning on RNA programs compare with using family or subtype labels? | [Plot](figures/fig8_programs_vs_labels.py) |

The [figure index](docs/figures.md) links each plot to the code that produces its inputs and explains what was held out during evaluation. Shared preprocessing and training scripts retain their original run numbers so you can match them to lab records.

## What you can reproduce

With the public clone alone, you can run the CPU example below. With the lab's saved analysis tables and figure settings, you can regenerate all eight figures. To rebuild the analysis from sequencing inputs, you also need the lab's cohort annotations, exclusions, split assignments, historical reference files and GPU resources. See the [private input manifest](docs/inputs.md) and [verification record](#verification).

**Where the analysis starts.** The sequencer produces short reads stored in FASTQ files. The lab used 10x Genomics' Cell Ranger ARC software to align reads to the mouse genome and associate them with individual nuclei. This repository uses two of its outputs throughout the analysis. The file `filtered_feature_bc_matrix.h5` contains the gene-by-nucleus counts used here, and `atac_fragments.tsv.gz` lists the genomic coordinates and nucleus barcode of each ATAC fragment. The counts can be raw integer molecule counts even though the sequencing reads have already been processed. Some branches require additional files listed in the manifest. [10x Genomics output guide](https://www.10xgenomics.com/support/software/cell-ranger-arc/latest/tutorials/outputs/understanding-output)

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
