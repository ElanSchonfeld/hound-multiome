# Figure and result index

The target set is the eight numbered figures in the final report directory. The older narrative draft points to superseded filenames and includes a sequence-design section that the results handoff marks as cut from the paper.

| Figure | What is computed | Producing code and private input |
|---|---|---|
| 1. Overview | Model architecture, cohort partitions, staged scores | The schematic reads the initial/phase-1 panel and the maximum development pass per seed of the adopted recipe. Producers 833 and 839. |
| 2. Dataset | Size by library/subtype, stored embedding and raw marker detection | Per-nucleus UMI matrix from the Cell Ranger files via `workflow/marker_rna.py`. Manifest-ordered cells are joined to the vetted embedding. |
| 3. Training phases | Stage scores, per-seed best passes, seed range, depth and shuffling controls | 829 supplies the registered depth arm. 833 and 839 produce `stage12_panel.csv`, `curves_per_run.csv` and `shuffled_floor.csv`. |
| 4. Benchmark | Development performance versus counted training compute | 762 to 765 produce the two held-out Scooby series. 755 scores their rates. 791 counts training-step operations. 839 supplies the HOUND compute and 844 checks the selected passes. |
| 5. Candidate ranking | Subtype and family ranking metrics for each method's six picks | 709 and 712 write `runs/ALT_BENCHMARK/{full_suite,family_level}_{summary,picks}.csv`. Picks are selected on half A and scored on half B of the same nuclei. Animal consistency here is measured within the contributing animals. |
| 6. Subtype gallery | Held-nucleus detection, model scores and coverage tracks for curated examples | 735 to 737 produce `runs/ALT3_ALL_PEAKS/gallery/cache/*`, its ordered candidates and nucleus arrays, and `runs/ALT_BENCHMARK/gallery/alt3_all_peaks/*.png`. Choices and nearest-gene checks live in the private settings. |
| 7. Within-subtype variation | Depth/animal-adjusted ordering, fragment detection by fifth, region-mismatch control | Same cache as Figure 6. A seeded UMAP and nearest-neighbor smoothing visualize within-subtype structure. The ordering statistic uses unsmoothed values. The program annotation excludes the RNA-depth column from the historical design. |
| 8. Programs and labels | Embeddings and gain over depth for frozen program, subtype and family heads | 850 refits the heads. `figures/fig8_extract.py` constructs the example from the frozen panel and checks its per-peak correlation. The plot joins it to the saved nucleus coordinates by ID. The arms have different numbers of coefficients. |

The pooled score is the Pearson correlation between measured and predicted nucleus-by-peak residuals, divided by a split-half reliability ceiling. Per-nucleus depth and per-peak means are removed. Training-curve bands show the range across seeds. Paired score intervals resample genomic windows. Candidate metrics use their own holdouts and denominators.

The report concerns measured or predicted accessibility. Nearest-gene labels are positional annotations. These analyses do not measure reporter activity or validate endogenous enhancer-to-gene regulation.
