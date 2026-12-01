# Inputs for a lab replay

Keep the Git clone separate from the writable analysis mirror. Several historical programs write next to their inputs. Use a working copy or writable snapshot of the private study tree. The original FASTQs can remain in the lab archive. The workflow starts with Cell Ranger ARC output in mm10 coordinates.

| Input | Contents and use |
|---|---|
| Cell Ranger ARC libraries | DA2 and DA3 each supply `filtered_feature_bc_matrix.h5` and sorted `atac_fragments.tsv.gz`. The matched Scooby run also needs the GEX BAM. Earlier cohort reconstruction uses the additional files referenced by 00 and 01, and the historical DA1 library during the original QC audit. |
| Approved cohort and cell metadata | `baseline_v2/da2_42/cells.csv` gives the matrix row order, library and barcode. The pooled RNA `cells.csv` holds annotation and RNA totals. Supply the HMoE reference model and its original gene ordering for annotation replay, or use the archived labels. Animal calls and the genotype-doublet exclusion table are private inputs. The original genotype pileup cache was lost. |
| Peak manifest | `baseline_v2/borzoi_v1/rna_genomic_v1/peak_manifest.csv.gz` contains `cache_run, cache_row, peak, chrom, start, end, eligible, genomic_split, window_id`. Use `cache_row` within a cache run to find count columns. Manifest row position has a different meaning. Historical 134, 142, 159, 205 and 206 trace the readout inputs back to the ATAC and split definitions. |
| Reference cohort | `cross_species/hound_v3_stage3/new_qc_coverage/prepared.npz` contains reference cell IDs and reference fitting indices. `head_inputs.npz` supplies the saved whitening basis, initial reference and development features. The historical whitening basis is required for the registered numerical checks. A new eigendecomposition can change the coordinate system. |
| Stage-three cohort and scorecard | `cross_species/hound_local_program_diagnostic/v1/prepared.npz` holds cell order, fitting and held-out row indices, training columns and `development_columns`. The original rule that picked this exact development subset is unavailable. Supply the archived vector. Script 752 also checks the surviving training count matrix, historical exports and the pooled-cell table. |
| Selection and historical references | Restore the reference artifacts listed under `inputs` in `hound_rebuild.json`, `mouse_k_sensitivity.json` and `hound_rebuild_selection.json`. These include previous count and sequence checkpoints used as known answers, inner/audit partitions, the shortened-context sequence cache and saved RNA usages. Stage-three frozen totals come from the newly trained count model. Script 752's historical stand-in is used only in its original evaluation context. |
| Candidate-analysis lineage | Figures 5 to 7 use the historical candidate model, thinning draws, animal assignments and gallery views. Their source configs and private coefficient caches differ from the K=40 rebuilt model. Preserve the ordered region list and the per-nucleus values together. The coverage track crops require the corresponding gallery PNGs or a replay of gallery producer 737 from the fragment/reference inputs. |
| Two private JSON files | `protocol.json` maps the relative config names in `workflow/private_configs.json` to historical settings, including private known answers. `figure_settings.json` holds the manually curated gallery choices and recorded controls. Keep these with the private archive. |

The canonical raw library paths under the data root are:

```text
mouse/adult/gaertner_elife/atac/ATAC/mcgill/2mo8Da-2/
mouse/adult/mcgill_multiome/2mo8Da-3/2mo8Da-3/
mouse/adult/mcgill_multiome/cleanstart/baseline_v2/
cross_species/hound_local_program_diagnostic/v1/
_reference/refetch_20261114/
```

The figure settings schema has five keys. `gallery_cache` is the path of the exact ALT3 gallery cache relative to the private analysis directory. `gallery_picks` maps displayed subtype names, in row order, to a one-based pick rank and nearest gene. `within_example` is a three-item array containing subtype, one-based rank and nearest gene. `label_embedding` names the CSV with `nucleus, subtype, family, UMAP1, UMAP2`. `recorded_scores` maps `depth, k27_permuted, k16, family, subtype, k40` to fractional pooled correlations. The first three scores come from the registered K panel and the last three from the frozen label panel. The plotting code converts them to percentages exactly once.

## Public references

- Mouse Borzoi replicate 0 uses the config and safetensors weights at revision `ca6b2a7645e22dc59fe5fcb4f50bb10c1e4d4a73`. Use `borzoi-pytorch==0.5.1`. Script 831 verifies the weight hash. [Mouse Borzoi model](https://huggingface.co/johahi/borzoi-replicate-0-mouse/tree/ca6b2a7645e22dc59fe5fcb4f50bb10c1e4d4a73)
- The mouse sequence reference is indexed mm10/GRCm38 FASTA and the gene annotation is GENCODE vM25. HOUND uses the BGZF FASTA and index. Scooby uses the same sequence in plain indexed FASTA format. The Borzoi fold BED checksum is in the public reference manifest. [Reference manifest](../workflow/references.json)
- scHPF uses revision `df4cb468b17f62a832e7e2594c8579812ae30566`. K is fixed for the registered fit. The three restarts are selected by training loss. [scHPF source](https://github.com/simslab/scHPF/tree/df4cb468b17f62a832e7e2594c8579812ae30566)
- Scooby uses revision `061b7a2275a5f8f5ffb53ae6f7f2d34e3622a7ee`. Its separate embedding environment needs the PoissonMultiVI fork of scvi-tools; the data builder imports `snapatac2_scooby`. Use the original benchmark environment for exact replay. [Scooby source](https://github.com/gagneurlab/scooby/tree/061b7a2275a5f8f5ffb53ae6f7f2d34e3622a7ee) · [Embedding requirements](https://github.com/gagneurlab/scooby_reproducibility/blob/8f4eefbecf15e2e2a3cef433893086bc18505c40/requirements.txt)
