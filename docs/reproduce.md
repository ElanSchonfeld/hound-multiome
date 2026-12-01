# Reproduce the current report

The commands assume Linux for the full analysis, a writable private study mirror, and sufficient space for checkpoints, fragment caches and per-pass predictions. Run the CPU stages and CUDA allocations separately. Figure rendering and the synthetic readout also run on macOS.

## 1. Configure the execution tree

```bash
export RELEASE="$(pwd)"
export HOUND_WORK=/scratch/hound-replay
export HOUND_CODE="$HOUND_WORK/hound_rebuild/code"
export LAB_DATA=/private/writable-study/data
export LAB_PROTOCOL=/private/study/protocol.json
export FIGURE_SETTINGS=/private/study/figure_settings.json

python workflow/configure.py --work "$HOUND_WORK" --data "$LAB_DATA" --protocol "$LAB_PROTOCOL"
python workflow/references.py --work "$HOUND_WORK"
```

Supply `--bin /path/to/tools/bin` to configure the executables used for the early annotation and demultiplexing scripts. The setup writes source and resolved configs under `$HOUND_CODE` and links the data root. The `/HOUND_*` path tokens in the public numbered scripts are resolved during this step. Edit scientific parameters in the public configs before configuring. A fresh workspace prevents historical per-arm and per-window caches from being reused after a parameter or input change. Restart an interrupted run in its original workspace with the same inputs.

Run `python workflow/preflight.py --work "$HOUND_WORK" --stage counts` to list missing raw inputs. Later checks cover `features`, `starting-fit`, `training` and `scooby`; some inputs in those stages are outputs of earlier steps.

Copy or mount the references listed in the input manifest, including the model `config.json`, `model.safetensors`, indexed genome and GTF. Script 830 records the installed Borzoi implementation files from the private checkpoint's sibling `python_packages` directory. Use the archived installation there, or install the specified Borzoi release into that target. Code that checks exact hashes expects the archived inputs and CPU numerical environment.

## 2. Recover the cohort and integer counts

The annotation history starts at scripts 00 and 01. Script 28 applies the library-specific RNA QC criteria. Scripts 39 and 42 produce the two-library cohort. Scripts 47, 48 and 51 to 55 review clusters, apply the private decisions and annotate the selected nuclei. Scripts 62 and 84 finalize the calls. For these stages install Seurat v5 and its SCT dependencies, supply the dopamine reference in `data/reference` and set up the private HMoE implementation and weights for script 55. The historical RNA embedding uses per-library SCTransform v2, 3,000 variable features, 40 PCs and Seurat integration. The figure renderer joins the saved coordinates by nucleus ID. Changing the annotation changes the population.

Scripts 65 through 74 produce fragment QC, eligibility, peak calls and counts. Use the study's fragtk executable, SnapATAC2, MACS3, bedtools, mm10 blacklist and TSS annotation for this branch. Script 81 finalizes ATAC eligibility. Scripts 309 and 310 turn genotype evidence into animal and doublet calls. The manuscript cohort uses the preserved decisions. Regenerating a different genotype call set would define a new analysis.

For the checked route from Cell Ranger fragments and UMI files, install the [fragment environment](../envs/fragments.yml), then run:

```bash
conda env create -f "$RELEASE/envs/fragments.yml"
conda activate hound-fragments
bash "$RELEASE/workflow/raw.sh" marker-rna
bash "$RELEASE/workflow/raw.sh" fragments
```

Marker reconstruction retains the Gene Expression features in original order, joins sample-prefixed barcodes and checks each nucleus's raw UMI total and number of detected genes. Figure 2 reports detection of at least one UMI. There is no library-size normalization, log transform, HVG selection or batch correction in that marker panel.

The ATAC recount uses fragment overlap on manifest intervals with SnapATAC2. The per-library imports retain integer counts. If the archived count matrix is present, script 753 requires exact agreement before writing the rebuilt matrix. Script 759 selects and indexes eligible barcodes for downstream event recounting.

## 3. Build the scoring inputs and fit HOUND

```bash
conda env create -f "$RELEASE/envs/model.yml"
conda activate hound-model
bash "$RELEASE/workflow/raw.sh" events
bash "$RELEASE/workflow/train.sh" check
set -e
for stage in features programs starting-fit genome-tuning stage12 selection count regions initialize; do
    bash "$RELEASE/workflow/train.sh" "$stage"
done
```

The model environment is an installation specification. GPU drivers and the original private reference checkpoints must be supplied separately. The full environment solve and CUDA training were not tested in this release. Preserve the original software image for bitwise reproduction.

- **Event scoring.** Script 797 recounts the training and development manifest rows. Within a nucleus and peak it sorts fragment intervals and merges neighboring ends separated by at most one base. It checks the unmerged tally against the stored matrix. Scripts 795 and 804 independently check the development event counts and reconstruct the gate. The headline pooled correlation uses all registered development columns. The per-peak readouts use a coverage and reliability gate.
- **RNA state.** Script 829 masks genes overlapping Borzoi folds 3 and 4 and genes without coordinates. On reference fitting nuclei, it retains permitted genes detected in at least 1% of nuclei, with a minimum of three. It fits scHPF to raw UMI counts, selects the lowest training-loss restart and projects other nuclei with the gene parameters frozen. The design comprises 40 usages plus log permitted RNA depth, standardized on the fitting nuclei. This branch uses detection filtering, with no HVG or batch-correction step.
- **Sequence and readout.** Script 830 pools 32 bp feature bins over each peak in its 524,288 bp sequence window. The registered fit uses the saved training-only whitening basis. Script 829 then fits a bilinear Poisson head. Script 831 tunes the DNA adapters for two passes on training windows. Scripts 835 and 832 build the inner partitions and train the peak-total model. Scripts 837 and 834 build the count cache and initialize the cell-specific training stage.
- **Holdouts.** Reference-stage fits use 2,878 nuclei. Cell-specific training uses 2,560. The same 554 nuclei are disjoint from both fit sets and used for checkpoint selection and reporting on genomic fold 4. Fold 3 remains sealed.

Run each recipe and seed in its own allocation if desired. Each scoring invocation gets its own scratch directory. Run the summary after all nine runs are complete.

```bash
set -e
for recipe in gt gtev regB; do
    for seed in 42 43 44; do
        bash "$RELEASE/workflow/train.sh" train "$recipe" "$seed"
        bash "$RELEASE/workflow/train.sh" score "$recipe" "$seed"
    done
done
bash "$RELEASE/workflow/train.sh" summary
python "$RELEASE/workflow/report_tables.py" --work "$HOUND_WORK"
bash "$RELEASE/workflow/train.sh" labels
python "$RELEASE/figures/fig8_extract.py" "$HOUND_CODE/reports/final_report/data"
```

The three recipes use stored fragments, merged events, and merged events plus sparse distal training regions, respectively. Scoring uses merged events for all three. Script 839 chooses the maximum development score separately for each seed, then summarizes across seeds. Script 844 reconstructs the paired window bootstrap at those checkpoints. The same genomic regions and nuclei participate in selection and reporting, so these are development estimates.

For Figure 8, the labels stage also scores the registered 16-program predictions against subtype labels. Its paired genomic-window bootstrap interval is the `k16_vs_subtype` row of `label_arms/frozen/panel/deltas_vs_reference.csv` under the HOUND rebuild directory.

## 4. Fit the matched Scooby benchmark

Run `bash "$RELEASE/workflow/scooby.sh" data` in the Scooby data-builder environment with `samtools` and `pip install snapatac2-scooby`. In a separate environment, install the PoissonMultiVI fork with `pip install 'git+https://github.com/lauradmartens/scvi-tools.git@poissonmultivi'` and run `bash "$RELEASE/workflow/scooby.sh" embedding`. The embedding uses RNA counts and ATAC fragment counts, excludes evaluation regions, fits only on training nuclei and applies the fitted encoder to held-out nuclei. The pinned training version and its dependencies are documented in the [upstream Scooby installation guide](https://github.com/gagneurlab/scooby/blob/061b7a2275a5f8f5ffb53ae6f7f2d34e3622a7ee/README.rst).

Use the pinned Scooby training installation and Accelerate for the following stages. The launcher uses eight processes and bf16. Both variants use the held-out-cell embedding.

```bash
for variant in code paper; do
    bash "$RELEASE/workflow/scooby.sh" train "$variant"
    bash "$RELEASE/workflow/scooby.sh" score "$variant"
done
```

Script 764 checks the upstream training file's digest before applying the matched settings. Script 765 exports each checkpoint's ATAC rates. Script 755 scores those rates with the HOUND event panel. Figure 4 expects every pass in each comparison curve. The compute axis uses operation counts from script 791.

## 5. Rebuild the statistical tables and galleries

These analyses use the earlier 27-program candidate-model branch. Restore its historical pool-only rate matrix, factor-calibration model and spatial cache from the private manifest before running. Within a fresh private execution tree:

```bash
cd "$HOUND_CODE"
python scripts/626_alt3_candidates.py
python scripts/694_alt_benchmark.py
python scripts/704_alt5_candidates.py
python scripts/709_full_metric_suite.py
python scripts/712_family_level_benchmark.py
python scripts/710_alt5_gallery.py wilcoxon all
for stage in prepare verify run; do
    python scripts/735_hound_train_peak_coefficients.py --stage "$stage"
done
python scripts/736_alt3_all_peaks.py
python scripts/737_all_peaks_gallery.py 'ALT3 all peaks' all
```

Script 709 writes the subtype-level summary and pick table. Script 712 writes their family-level counterparts. Script 736 writes the all-peaks candidates and 737 writes per-nucleus views and gallery PNGs. Gallery directory names incorporate source and parameter hashes. Point the private figure settings at the exact regenerated directories. Figures 6 and 7 validate the curated examples against candidate rows and crop their browser tracks at the original gallery geometry. The animal-holdout analysis in the handoff has a separate implementation in scripts 741, 772 and 773. Its resampling unit differs from the count-thinning analysis in Figure 5.

## 6. Render

Use the README plotting command with `--inputs "$HOUND_CODE"`, `--data "$LAB_DATA"`, and the resolved settings file. To use fresh arms, also pass:

```text
--k-panel $HOUND_WORK/neurips/829/registered/panel/panel.csv
--label-panel $HOUND_WORK/hound_rebuild/label_arms/frozen/panel/panel.csv
```

The data-free smoke test exercises the real readout. An archive render tests the figure inputs and presentation. Re-estimating the models requires all of the private upstream artifacts and the compute stages above.
