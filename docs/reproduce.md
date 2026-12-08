# Reproducing the Smart KPI experiments

Run the commands from the repository root using Bash. To inspect the published results, the CPU setup and the plotting command below are sufficient. To regenerate forecasts from raw records, complete the GPU setup and run the six experiment steps in order.

## Environment setup

Use Bash on x86-64 Linux or WSL2. The reported runs used Python 3.13.18, CPU PyTorch for trees, neural models and pooled increments, and a CUDA 13.2 build of PyTorch on an NVIDIA GPU with 8 GB of memory for foundation models. Run the commands below from the repository root. The checkout includes the original Lenovo records in `data/PCSD_BU_RAW_DATA.csv`.

### 1. Install the CPU environment

```bash
git clone https://github.com/Barnett888/Smart-KPI-Enhancement.git
cd Smart-KPI-Enhancement
python3.13 -m venv .venv
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
.venv/bin/python -m pip install -r requirements-linux-cpu.lock
./run-local -m pip check
```

To reproduce Figure 6.4 directly from the published scores, run `./run-local experiments/plot_issue_age_ranks.py`. This writes both the vector PDF and the README preview. Continue below to regenerate predictions from the original observations.

### 2. Install the GPU environments

Use an NVIDIA driver compatible with CUDA 13.2. Chronos-2 and Chronos-3 use different releases of the same Python package. Create three environments under the ignored project cache. The checks below verify that each interpreter can use the GPU.

```bash
mkdir -p .cache/envs
for family in chronos2 timesfm chronos3; do
  envdir=".cache/envs/$family"
  python3.13 -m venv "$envdir"
  "$envdir/bin/python" -m pip install --index-url https://download.pytorch.org/whl/cu132 torch==2.15.0
  "$envdir/bin/python" -m pip install numpy==2.5.4 pandas==3.1.1 pyarrow==26.0.1
done
.cache/envs/chronos2/bin/python -m pip install 'chronos-forecasting==2.3.2' 'transformers==5.22.2'
.cache/envs/timesfm/bin/python -m pip install 'timesfm[torch]==3.0.2'
.cache/envs/chronos3/bin/python -m pip install 'chronos-forecasting[text]==3.0.0' 'transformers==5.22.2'

for family in chronos2 timesfm chronos3; do
  py=".cache/envs/$family/bin/python"
  "$py" -m pip check
  "$py" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'
done
```

### 3. Download the published model revisions

The experiment runners load weights from the local Hugging Face cache. Run the downloads once with internet access under the same user account. Chronos-3 uses the Small checkpoint and a fixed IFIR description encoded by Qwen. The text comparison runs locally without a translation service.

```bash
hf=.cache/envs/chronos3/bin/hf
"$hf" download amazon/chronos-2 --revision 29ec3766d36d6f73f0696f85560a422f50e8498c --include config.json model.safetensors
"$hf" download google/timesfm-2.5-200m-pytorch --revision 1d952420fba87f3c6dee4f240de0f1a0fbc790e3 --include config.json model.safetensors
"$hf" download amazon/chronos-3-small --revision 807c03969daac1d7048aa2af2b7dadcee11d4747 --include config.json model.safetensors
"$hf" download Qwen/Qwen3-Embedding-0.6B --revision 97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3 --include '*.json' '*.txt' model.safetensors --exclude '*/*'
```

## Reproduce the experiments

### 1. Select hyperparameters and train the final models

Each tree and neural study evaluates 15 configurations using day-120 validation MAE. Final training uses the selected settings and records available through December 2023.

```bash
./run-local experiments/tune_trees.py --optuna --year-end --year 2022 --test-year 2024 --output .cache/year-end/tree.csv
./run-local experiments/tune_neural.py --year-end --year 2022 --test-year 2024 --output-dir .cache/year-end
```

### 2. Build the December 31 endpoint reference

Generate the foundation-model forecasts and combine them with the tuned models and pooled increments. The report checks the recorded outcomes and writes the per-batch day-120 reference used to validate daily forecast paths.

```bash
for family in chronos2 timesfm chronos3; do
  ".cache/envs/$family/bin/python" experiments/year_end_foundations.py "$family"
done
./run-local experiments/year_end_report.py
```

### 3. Score all four forecast horizons

First build the fixed-age endpoint references. Then generate each daily forecast path in `.cache/horizon/`. The scorer checks each path against its saved endpoint, verifies coverage from the next day through day 120, and writes the five scores for each model and issue setup.

```bash
./run-local experiments/fixed_age_comparison.py forecast
for family in chronos2 timesfm chronos3; do
  ".cache/envs/$family/bin/python" experiments/year_end_foundations.py "$family" --fixed-ages
done
./run-local experiments/fixed_age_comparison.py summarize
./run-local experiments/fixed_age_comparison.py horizon-paths
for family in chronos2 timesfm chronos3; do
  ".cache/envs/$family/bin/python" experiments/year_end_foundations.py "$family" --horizon-paths
  ".cache/envs/$family/bin/python" experiments/year_end_foundations.py "$family" --horizon-paths --fixed-ages
done
./run-local experiments/score_horizons.py
./run-local experiments/plot_issue_age_ranks.py
```

The [score file](reference/year_end/horizon_metrics.csv) has 68 rows (17 models × four setups). For a numeric check, the day-30 pooled-increment row rounds to MAE 0.001962 and MAPE 32.11%.

### 4. Draw the example trajectories and prepare the pooling comparison

The trajectory plot uses seed 42 for fitted models. The pooling script prepares the endpoint reference for the three reporting years used in the full-horizon ablation.

```bash
./run-local experiments/fixed_age_comparison.py figure-paths
for family in chronos2 timesfm chronos3; do
  ".cache/envs/$family/bin/python" experiments/year_end_foundations.py "$family" --figure-paths
done
./run-local experiments/plot_year_end_paths.py
./run-local experiments/pooling_ablation.py
```

### 5. Prepare the two-year endpoint comparison

Generate 2023 endpoint references for zero-shot and fully tuned Chronos-2 and TimesFM. The replication uses a common CatBoost configuration in both years and reads the 2024 foundation-model endpoints from the earlier steps.

```bash
for family in chronos2 timesfm; do
  ".cache/envs/$family/bin/python" experiments/year_end_foundations.py "$family" --replicate-2023
  ".cache/envs/$family/bin/python" experiments/year_end_foundations.py "$family" --replicate-2023 --fixed-ages
done
./run-local experiments/replicate_years.py trees
./run-local experiments/replicate_years.py summarize
```

### 6. Score the pooling ablation and two-year replication

Generate the daily paths for fixed-setting CatBoost and the 2023 foundation models. The scorer combines these with the 2024 paths, reconstructs the pooled forecasts, verifies endpoints, and computes paired intervals by resampling whole batches.

```bash
./run-local experiments/replicate_years.py horizon-trees
for family in chronos2 timesfm; do
  ".cache/envs/$family/bin/python" experiments/year_end_foundations.py "$family" --replicate-2023 --horizon-paths
  ".cache/envs/$family/bin/python" experiments/year_end_foundations.py "$family" --replicate-2023 --horizon-paths --fixed-ages
done
./run-local experiments/horizon_replication.py
```

The final outputs are the [ablation scores](reference/pooling_ablation/horizon_scores.csv), [two-year scores](reference/year_replication/horizon_scores.csv) and [paired 95% intervals](reference/year_replication/horizon_intervals.csv). See the [evaluation protocol](year-end.md) for their interpretation.
