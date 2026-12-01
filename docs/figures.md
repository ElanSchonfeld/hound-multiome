# Figure and result index

The eight rows follow the numbering of the current report figures. Each figure name opens its plotting script. The last column links to the analyses that produce its inputs. With the private files configured, add `--only N` to the [render command](../README.md#regenerate-the-figures-from-a-private-analysis) to regenerate figure N.

| Figure | What is computed | Producing code and private input | Upstream scripts |
|---|---|---|---|
| [1. Overview](../figures/fig1_overview.py) | Model architecture, cohort partitions, staged scores | The schematic reads the initial/phase-1 panel and the maximum development pass per seed of the adopted recipe. Producers 833 and 839. | [833](../scripts/833_hound_rebuild_panel.py), [839](../scripts/839_hound_rebuild_stage3_summary.py) |
| [2. Dataset](../figures/fig2_dataset.py) | Size by library/subtype, stored embedding and raw marker detection | Per-nucleus UMI matrix from the Cell Ranger files via `workflow/marker_rna.py`. Manifest-ordered cells are joined to the vetted embedding. | [marker_rna](../workflow/marker_rna.py) |
| [3. Training phases](../figures/fig3_training_phases.py) | Stage scores, per-seed best passes, seed range, depth and shuffling controls | 829 supplies the registered depth arm. 833 and 839 produce `stage12_panel.csv`, `curves_per_run.csv` and `shuffled_floor.csv`. | [829](../scripts/829_mouse_k_sensitivity.py), [833](../scripts/833_hound_rebuild_panel.py), [839](../scripts/839_hound_rebuild_stage3_summary.py) |
| [4. Benchmark](../figures/fig4_benchmark.py) | Development performance versus counted training compute | 762 to 765 produce the two held-out Scooby series. 755 scores their rates. 791 counts training-step operations. 839 supplies the HOUND compute and 844 checks the selected passes. | [scooby](../workflow/scooby.sh), [755](../scripts/755_hound_metric_panel.py), [791](../scripts/791_training_flops.py), [839](../scripts/839_hound_rebuild_stage3_summary.py), [844](../scripts/844_hound_rebuild_regb_vs_gt.py) |
| [5. Candidate ranking](../figures/fig5_family_and_subtype.py) | Subtype and family ranking metrics for each method's six picks | 709 and 712 write `runs/ALT_BENCHMARK/{full_suite,family_level}_{summary,picks}.csv`. Picks are selected on half A and scored on half B of the same nuclei. Animal consistency here is measured within the contributing animals. | [709](../scripts/709_full_metric_suite.py), [712](../scripts/712_family_level_benchmark.py) |
| [6. Subtype gallery](../figures/fig6_subtype_gallery.py) | Held-nucleus detection, model scores and coverage tracks for curated examples | 735 to 737 produce `runs/ALT3_ALL_PEAKS/gallery/cache/*`, its ordered candidates and nucleus arrays, and `runs/ALT_BENCHMARK/gallery/alt3_all_peaks/*.png`. Choices and nearest-gene checks live in the private settings. | [735](../scripts/735_hound_train_peak_coefficients.py), [736](../scripts/736_alt3_all_peaks.py), [737](../scripts/737_all_peaks_gallery.py) |
| [7. Within-subtype variation](../figures/fig7_within_subtype.py) | Depth/animal-adjusted ordering, fragment detection by fifth, region-mismatch control | Same cache as Figure 6. A seeded UMAP and nearest-neighbor smoothing visualize within-subtype structure. The ordering statistic uses unsmoothed values. The program annotation excludes the RNA-depth column from the historical design. | [736](../scripts/736_alt3_all_peaks.py), [737](../scripts/737_all_peaks_gallery.py) |
| [8. Programs and labels](../figures/fig8_programs_vs_labels.py) | Embeddings and gain over depth for frozen program, subtype and family heads | 850 refits the heads. `figures/fig8_extract.py` constructs the example from the frozen panel and checks its per-peak correlation. The plot joins it to the saved nucleus coordinates by ID. The 16-program readout has fewer coefficients than the 18-subtype readout. Panel A illustrates one program from the separate 40-program fit. Panel B includes both program models. | [850](../scripts/850_hound_label_arms.py), [fig8_extract](../figures/fig8_extract.py) |

The pooled score is the Pearson correlation between measured and predicted nucleus-by-peak residuals, divided by a split-half reliability ceiling. Per-nucleus depth and per-peak means are removed. Training-curve bands show the range across seeds. Paired score intervals resample genomic windows. Candidate metrics use their own holdouts and denominators.

The report concerns measured or predicted accessibility. Nearest-gene labels are positional annotations. These analyses do not measure reporter activity or validate endogenous enhancer-to-gene regulation.

## Build the illustrated Word report

After rendering all eight figures, place their PNGs under `figures/` beside the lab's private `FINAL_REPORT_with_figures.md`. From that manuscript directory, run the following command with Pandoc. Set `RELEASE` to the absolute path of this clone. The layout filter starts each figure on its own page and scales the image for print.

```sh
pandoc FINAL_REPORT_with_figures.md --from markdown --to docx \
    --lua-filter "$RELEASE/workflow/report_layout.lua" \
    --output HOUND_final_report.docx
```
