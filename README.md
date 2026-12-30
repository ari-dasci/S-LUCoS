# LUCoS: Latent Unsupervised Context Selection for Tabular Foundation Models

[![arXiv](https://img.shields.io/badge/arXiv-2605.27254-b31b1b.svg)](https://arxiv.org/abs/2605.27254)

This repository contains the code for **Class Coverage Drives Low-Budget Label-Free Context Selection for Tabular Foundation Models**.

Which training rows should we label when we can afford only a few examples?
**LUCoS** embeds unlabeled rows with TabClustPFN and uses greedy K-Center to select
a diverse set of examples. The downstream model receives the selected rows with
their original features and newly acquired labels.

[Installation](#installation) · [Run one split](#run-one-split) · [Paper experiments](#reproducing-the-paper-experiments) · [Tables and figures](#statistical-analysis) · [Citation](#citation)

## Method Summary

Let **C** be the number of classes in the task. A budget of **kC** allows up to **k × C**
training rows in the context. For example, a binary task at 1C allows two rows. Both
may belong to the same class because the selector only sees their features.

1. **Encode the training fold.** The [TabClustPFN encoder](src/lucos/unsupervised_context_selection/encoders.py) maps each row to a latent vector using the pretrained column embedder and row interactor.
2. **Select the context.** [Greedy K-Center](src/lucos/unsupervised_context_selection/instance_selection.py) starts from a seeded random row. Each step adds the row whose nearest selected neighbor is farthest away in Euclidean distance.
3. **Acquire labels and predict.** Use the selected positions to retrieve the original rows and their labels. The [evaluator](src/lucos/unsupervised_context_selection/evaluators.py) predicts on the held-out test fold.

In the analysis scripts, **LUCoS corresponds to `Latent/KCenter`**. The main comparison
includes random sampling and six selection strategies in both the preprocessed original
space and the TabClustPFN latent space. The six strategies are K-Medoids (K-Medoids++), greedy
K-Center, MaxHerding, RDSS with fixed bandwidth, RDSS with median bandwidth and ZCore.
Balanced random sampling and SSMA provide supervised reference points.

## Main Results Reported in the Paper

LUCoS achieves the best mean rank among 13 label-free methods at **1C and 2C**.
Its AUC advantage over random sampling is statistically significant at 1C, 2C and
4C after correction for multiple comparisons. At 8C and above, the difference
is no longer significant.

| Budget | Random AUC | LUCoS AUC | LUCoS mean rank | Adjusted p vs. random |
| ---: | ---: | ---: | ---: | ---: |
| 1C | 0.539 | 0.566 | 5.26 | 0.033 |
| 2C | 0.579 | 0.615 | 4.78 | 0.005 |
| 4C | 0.630 | 0.657 | 5.28 | 0.009 |
| 8C | 0.679 | 0.694 | 6.18 | 0.178 |
| 16C | 0.719 | 0.729 | 5.95 | 0.466 |
| 32C | 0.760 | 0.757 | 6.79 | 0.433 |

The table reports mean ROC AUC with **TabPFN-3** across 38 TabArena classification
datasets. Lower ranks are better. The last column reports paired Wilcoxon signed-rank
tests with Benjamini–Hochberg correction within each budget.

**Class coverage accounts for 87–92% of the mean AUC gain at 1C–4C.** On the 30 binary
datasets, LUCoS selects both classes at 1C in 45.9% of cases on average, compared with
30.8% for random sampling. At 2C these rates rise to 72.4% and 53.8%, respectively.
The [coverage analysis](scripts/analysis/coverage_analysis.py) measures how much of
the gain persists when contexts contain the same number of classes.

## Repository Layout

```text
S-LUCoS/
├── config/                         Hydra configurations for each experiment stage
├── datasets/                       TabArena task metadata
├── docs/                           Reproduction protocol and required input files
├── libs/                           TabClustPFN, RDSS and ZCore submodules
├── scripts/
│   ├── get_encoder.py              Download and verify the encoder checkpoint
│   ├── run_stage.py                Launch a stage on all or selected splits
│   ├── reproduce.py                Rebuild the paper from per-split results
│   └── analysis/                   Collect results, compute statistics and plot figures
├── src/lucos/
│   ├── unsupervised_context_selection/
│   │   ├── encode.py               Compute training-fold embeddings
│   │   ├── encoders.py             Original and latent representations
│   │   ├── instance_selection.py   Core selection algorithms
│   │   ├── instance_selection_ext.py  Memory-efficient selectors and oracles
│   │   ├── evaluators.py           Downstream model interfaces
│   │   └── run.py                  Context selection and evaluation loop
│   ├── SSMA/                       Supervised search and published row indices
│   └── utils/                      Data loading, preprocessing, metrics and paths
├── tests/                          Offline checks and selector comparisons
└── pyproject.toml                  Dependencies and command-line entry points
```

## Installation

Use Python 3.12 and Git. A CUDA GPU is recommended for the full benchmark.
Run the commands below from a source checkout.

```bash
git clone --recurse-submodules https://github.com/ari-dasci/S-LUCoS.git
cd S-LUCoS
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[models,analysis,test]"
```

On Windows PowerShell, replace the activation line with `.\.venv\Scripts\Activate.ps1`.
For an existing checkout, run `git submodule update --init --recursive` to initialize
the [submodules](.gitmodules). TabClustPFN provides the encoder implementation.
RDSS and ZCore provide reference implementations for the [offline tests](tests).

The base installation (`python -m pip install -e .`) supports encoding and sampling.
The `models` extra installs the downstream evaluators, `analysis` adds the statistical
and plotting dependencies, and `test` enables `python -m pytest -q`.

### Encoder checkpoint and model access

```bash
python scripts/get_encoder.py
```

The [download script](scripts/get_encoder.py) verifies the SHA-256 checksum and saves
the weights to `checkpoints/TabClustPFN/step-10000.ckpt`. All downstream models can
reuse the same embeddings and selected row positions.

### TabPFN API token

Before running `evaluate_v3`, `evaluate_v25recon` or a new SSMA search, sign in
to [Prior Labs](https://ux.priorlabs.ai), accept the applicable model license
under **Licenses** and copy your API key from [Account](https://ux.priorlabs.ai/account).

Set **`TABPFN_TOKEN`** in the terminal where you will run LUCoS. Run the command
for your shell, then paste the key at the hidden prompt. The token is available to
Python processes started from that session until you close the terminal or clear it.

**Windows PowerShell**

```powershell
$env:TABPFN_TOKEN = [System.Net.NetworkCredential]::new('', (Read-Host 'TabPFN API key' -AsSecureString)).Password
```

**Bash on Linux or macOS**

```bash
read -r -s -p "TabPFN API key: " TABPFN_TOKEN
echo
export TABPFN_TOKEN
```

To check that Python can read the token without printing it, run this in the same terminal.

```bash
python -c "import os; print('TABPFN_TOKEN is set' if os.getenv('TABPFN_TOKEN') else 'TABPFN_TOKEN is missing')"
```

LUCoS passes the environment to TabPFN automatically. Keep the key out of source files,
YAML configurations and command-line overrides. The launcher does not load `.env` files.
To clear the token, run `Remove-Item Env:TABPFN_TOKEN` in PowerShell or `unset TABPFN_TOKEN` in Bash.

Set `HF_TOKEN` for authenticated Hugging Face downloads. The first run also needs
network access to retrieve the task data and any uncached model weights.

## Run One Split

Run these commands in order to encode the training rows, select contexts at all six
budgets and evaluate them with TabICL v2 on repeat 0, fold 0.

```bash
python scripts/run_stage.py encode --datasets blood-transfusion-service-center --repeats 0 --folds 0
python scripts/run_stage.py sample --datasets blood-transfusion-service-center --repeats 0 --folds 0
python scripts/run_stage.py evaluate_tabicl --datasets blood-transfusion-service-center --repeats 0 --folds 0
```

After [setting the TabPFN token](#tabpfn-api-token), run TabPFN-3 on the same selections.

```bash
python scripts/run_stage.py evaluate_v3 --datasets blood-transfusion-service-center --repeats 0 --folds 0
```

For CPU execution, append `--override experiment.device=cpu` to each stage.
The first two stages populate the shared cache. After evaluation, look for the
TabICL records in `artifacts/experiments/lucos_tabarena_tabicl/data/raw/` and the
TabPFN-3 records in `artifacts/experiments/lucos_tabarena_v3/data/raw/`.

## Reproducing the Paper Experiments

### Data and splits

The [TabArena v0.1 task list](datasets/tabarena-v0.1.xlsx) defines the benchmark. The
[data loader](src/lucos/utils/dataset.py) filters it to **38 classification datasets**
with at most ten classes, including 30 binary and eight multiclass tasks.
OpenML supplies the data and the predefined train/test partitions for each task.
The main study uses ten repeats of three folds, giving **1,140 train/test splits**.

Downloaded tasks are cached in `datasets/openml/`. Set `OPENML_CACHE_DIR` to reuse an
existing cache. Preserve the training-fold row order when replaying saved selections.

### Main experiment

Run the following stages without split filters to process the full benchmark.
The six budgets are 1C, 2C, 4C, 8C, 16C and 32C, capped at the training-fold size.

```bash
python scripts/run_stage.py encode
python scripts/run_stage.py sample
python scripts/run_stage.py evaluate_v3
```

### Configuration files

Each stage has a [Hydra configuration](config). After sampling, run the evaluation
stages independently on the cached selections.

| Stage | Purpose | Budgets |
| --- | --- | --- |
| [`encode`](config/encode.yaml) | Compute TabClustPFN embeddings once per training split. | All |
| [`sample`](config/sample.yaml) | Select rows in the original and latent spaces. | 1C–32C |
| [`evaluate_v3`](config/evaluate_v3.yaml) | Evaluate the main comparison with TabPFN-3. | 1C–32C |
| [`evaluate_v25recon`](config/evaluate_v25recon.yaml) | Recheck random sampling, K-Medoids with BUILD initialization and K-Center with TabPFN-2.5. | 1C–32C |
| [`evaluate_tabicl`](config/evaluate_tabicl.yaml) | Evaluate with TabICL v2. | 1C–4C |
| [`evaluate_tabicl_large`](config/evaluate_tabicl_large.yaml) | Extend the TabICL v2 comparison. | 8C–32C |
| [`evaluate_tabfm`](config/evaluate_tabfm.yaml) | Evaluate with TabFM. | 1C–4C |
| [`evaluate_tabfm_large`](config/evaluate_tabfm_large.yaml) | Extend the TabFM comparison. | 8C–32C |
| [`balanced_oracle`](config/balanced_oracle.yaml) | Sample by class using training labels and evaluate with TabPFN-3. | 1C–4C |
| [`ssma_oracle`](config/ssma_oracle.yaml) | Evaluate supervised SSMA contexts on repeat 0, fold 0. | 1C–4C |

Use `--datasets`, `--repeats` and `--folds` to restrict a stage. Each option accepts
multiple space-separated values. For example, the following command evaluates the
first two repeats of fold 0 after their contexts have been sampled.

```bash
python scripts/run_stage.py evaluate_tabicl --repeats 0 1 --folds 0
```

Pass `--override` once per Hydra setting. The benchmark filters live under `benchmark`,
the selectors under `instance_selection` and the models under `evaluation`.
`experiment.subsampler_nclasses_multipliers` sets the budget multipliers.
Keep the budgets and seeds consistent between sampling and evaluation.

### Supervised references

The balanced oracle uses training labels to draw a class-balanced context.
SSMA searches for a subset that maximizes validation AUC with TabPFN-2.5.
Both methods use labels during selection, so the paper reports them separately.

```bash
python scripts/run_stage.py balanced_oracle
python scripts/run_stage.py ssma_oracle
```

The second command replays the [114 published contexts](src/lucos/SSMA/ssma_oracle_indices.json)
across 38 datasets and three budgets on repeat 0, fold 0. By default it evaluates
TabPFN-3, TabICL v2 and TabFM. To run just one evaluator on a single dataset, use
the following command. The launcher gives the run its own experiment ID.

```bash
python scripts/run_stage.py ssma_oracle --datasets blood-transfusion-service-center --evaluator TabICLv2
```

To search for new subsets, run [SSMA](src/lucos/SSMA/search.py) and pass its output
to the evaluator under a new experiment ID. The search uses a stratified validation
split within the training fold. The [reproduction notes](docs/reproduction.md#supervised-ssma-reference)
describe the search parameters and the mapping back to training-row positions.

```bash
lucos-ssma --datasets blood-transfusion-service-center --device cuda --out artifacts/ssma/indices.json
python scripts/run_stage.py ssma_oracle --datasets blood-transfusion-service-center --override instance_selection.0.undersampling_methods.0.params.indices_file=artifacts/ssma/indices.json --override experiment.exp_id=ssma_new
```

## Outputs and Checkpoints

| Location | Contents |
| --- | --- |
| `checkpoints/TabClustPFN/` | Pretrained encoder weights |
| `artifacts/experiments/unsupervised_context_selection/data/checkpoints/` | Shared training-fold embeddings and selected positions |
| `artifacts/experiments/lucos_tabarena_v3/data/raw/` | Main selection and evaluation CSV files |
| `artifacts/ssma/indices.json` | Training-fold positions from a new SSMA search |
| `artifacts/metrics/` | Consolidated CSV files created by the commands below |
| `artifacts/paper/` | Regenerated statistics, tables and figures |

The [experiment loop](src/lucos/unsupervised_context_selection/run.py) reuses completed results when resuming.
Set `--override +experiment.recompute_evaluator=true` to recompute evaluations.
Use a fresh cache when changing encoder weights, preprocessing or selection settings.
The experiment ID controls the results directory. Several stages share the same cache.

## Statistical Analysis

### Collect results from a local run

After the main experiment, merge the per-split evaluation and selection files.
The selection files contain the class counts used in the coverage analysis.

```bash
python scripts/analysis/collect_all.py artifacts/experiments/lucos_tabarena_v3 artifacts/metrics/allmetrics_v3_final.csv.gz
python scripts/analysis/collect_all.py artifacts/experiments/lucos_tabarena_v3 artifacts/metrics/selections_v3_final.csv.gz --selections
```

Repeat collection for the other evaluators and supervised references. The
[reproduction guide](docs/reproduction.md#collect-experiment-output) describes
the additional outlier diagnostics and the complete list of analysis inputs.

### Rebuild the paper from archived metrics

If you already have the [paper metrics and selections](docs/reproduction.md#archived-metrics),
you can skip model inference. Place the eleven compressed CSV files in `artifacts/metrics/`.
These files are distributed separately from the source checkout.

```bash
python scripts/reproduce.py artifacts/metrics --out artifacts/paper
```

This generates 15 LaTeX table fragments in `tables/`, five PDF figures in `figures/` and
machine-readable results in `statistics/` under `artifacts/paper/`. If the input
archive also contains the reference JSON files, compare the regenerated statistics
with the published values using the following command.

```bash
python scripts/analysis/verify_statistics.py artifacts/metrics artifacts/paper/statistics
```

The [main analysis](scripts/analysis/paper_stats.py) averages seeds within each split
and then averages splits within each dataset. Each dataset contributes one paired
observation per method and budget. Friedman and Nemenyi tests compare the selectors.
The [cross-model analysis](scripts/analysis/cross_model.py) repeats the comparisons
with TabICL v2 and TabFM.

## Known Limitations

- A label-free selector can miss a class even when the budget allows one row per class. The benchmark uses the known class count to set the budget.
- SSMA covers one split per dataset. A fresh search can yield different subsets. Use the published row indices to reproduce the paper comparison.
- The paper used TabFM without context caching for 1C–4C on repeats 0–4. To reproduce those splits, append `--override evaluation.0.params.cache_context=false` and `--repeats 0 1 2 3 4` to `evaluate_tabfm`. The 8C–32C runs used caching.
- Some TabFM fits failed with two or four selected rows. The cross-model analysis assigns AUC 0.5 to failed fits and reports a sensitivity analysis.

## Citation

```bibtex
@article{ipas2026lucos,
  title   = {Class Coverage Drives Low-Budget Label-Free Context Selection for Tabular Foundation Models},
  author  = {Ipas, Oroel and Gomez-Trenado, Guillermo and Romero-Zaliz, Rocio and Triguero, Isaac},
  journal = {arXiv preprint arXiv:2605.27254},
  year    = {2026}
}
```

## License

This project is released under the [MIT License](LICENSE).
