# Reproducing LUCoS v2

## Protocol

The [TabArena sheet](../datasets/tabarena-v0.1.xlsx) identifies the tasks. Use their supplied
train/test partitions and keep the original training-row order. The main experiment
has 38 classification tasks, 10 repeats and 3 folds (1,140 splits). C is the number
of classes. A 1C budget permits C rows, regardless of how many classes are represented.
LUCoS is `Latent/KCenter` in the statistical scripts. The selectors see training features
only. SSMA and the balanced oracle explicitly use training labels.

The main entry points are [encode](../src/lucos/unsupervised_context_selection/encode.py),
[selection and evaluation](../src/lucos/unsupervised_context_selection/run.py)
and [SSMA search](../src/lucos/SSMA/search.py). The portable launcher accepts
`--datasets`, `--repeats` and `--folds`, so different processes can handle distinct
splits. Run `encode`, then `sample`, then the required evaluation stages. Keep
ZCore's worker count fixed when comparing seeds, as each worker has its own RNG.
Use a separate artifact directory or checkout for changes to model weights or
selection settings. The unmodified YAML files define the published budgets and seeds.

## Supervised SSMA reference

SSMA searches the training pool for repeat 0 and fold 0. Feature scaling and category
codes are fitted on that training fold. The inner validation split is stratified
(20%, split seed 42). Validation is capped at 400 rows when stratification permits.
The supervised fitness is validation AUC with two TabPFN-2.5 estimators. The selector
runs a population of 20 individuals, up to 400 steps, 8 local swap attempts,
patience 60 and seed 0. Budgets are 1C, 2C and 4C. The held-out test fold plays
no role in candidate fitness.

Training-pool positions are mapped back to the full training fold before export.
Keys `1`, `2` and `4` are multipliers of C. A new search writes
`artifacts/ssma/indices.json` by default. Published positions are preserved in
`src/lucos/SSMA/ssma_oracle_indices.json`. The archived driver was edited after
the original sweep and exact subsets can vary across environments. Use the archived
positions for comparisons with the paper. New searches require TabPFN-2.5 weights.

[ssma_recover_indices.py](../scripts/ssma_recover_indices.py) converts the original
reduced-set NPZ exports to fold positions. The converter requires those exports.
It is separate from the direct search, which records row positions as it runs.
The published SSMA metric analysis optionally reads `tabpfn_scores.csv` for an
independent score-recovery cross-check. It reports when this input is absent.

## Collect experiment output

From the repository root, an example for the main study is:

```bash
python scripts/analysis/collect_all.py artifacts/experiments/lucos_tabarena_v3 artifacts/metrics/allmetrics_v3_final.csv.gz
python scripts/analysis/collect_all.py artifacts/experiments/lucos_tabarena_v3 artifacts/metrics/selections_v3_final.csv.gz --selections
```

Use the equivalent per-experiment folders for each evaluator and reference. The
SSMA experiment ID is `tabarena_ssma_oracle`. For outlier diagnostics, run
`scripts/analysis/outlier_h2.py` on each cached split and use
`scripts/analysis/outlier_h2_collect.py` to consolidate the per-split files.
[check_selection_sizes.py](../scripts/analysis/check_selection_sizes.py) audits the
cardinality and uniqueness of the selected training rows in the local cache.

## Archived metrics

[reproduce.py](../scripts/reproduce.py) accepts the input directory containing
these CSV files from the paper package:

```text
allmetrics_balanced_oracle.csv.gz
allmetrics_ssma_oracle.csv.gz
allmetrics_tabfm_final.csv.gz
allmetrics_tabfm_large_final.csv.gz
allmetrics_tabicl_final.csv.gz
allmetrics_tabicl_large_final.csv.gz
allmetrics_v3_final.csv.gz
outlier_h2_selections.csv.gz
outlier_h2_splits.csv.gz
selections_balanced_oracle.csv.gz
selections_v3_final.csv.gz
```

The script rebuilds the main comparisons, the large-budget and cross-model
analyses, the SSMA table, coverage, outlier diagnostics and dataset summaries.
The input directory is read-only throughout the analysis. The output directory
contains `statistics/`, `tables/` and `figures/`. The run produces 15 LaTeX tables and
five PDF figures. Failed fits are handled by [cross_model.py](../scripts/analysis/cross_model.py)
using the study's imputation rules.

[verify_statistics.py](../scripts/analysis/verify_statistics.py) compares regenerated
statistics with matching JSON files in the input archive using absolute tolerance
1e-12. Its report lists unmatched files and optional validation steps. It cannot
establish raw model equivalence from aggregates alone.

## Reproducibility checks

The offline tests validate class budgets, positions in the training fold, isolation
between repeat caches, stage targets and the published indices. Use
`LUCOS_REFERENCE_LIBS` to test against a separate checkout of the reference RDSS
and ZCore implementations. The memory-efficient selectors are tested on CPU.
Record the library versions, device and model revision with any new evaluation.
