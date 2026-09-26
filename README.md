# Did Your LLM Really Forget? Measuring Factual Recall During LLM Post-Training

This repository contains code for the anonymous ICLR 2027 submission number 23742. It includes benchmark inputs, generation and judging programs, analyses for the reported results, and plot programs. The submission does not include result files, model checkpoints, or raw rollout pools. Generate outputs with the commands below. Supply model, cache, and output paths at run time.

## Build the Apptainer image

On a Linux system with Apptainer, internet access, and enough disk space for the CUDA/Python dependencies, run from this directory:

```bash
apptainer build --fakeroot fkr-vllm-0.23.0-cu129.sif apptainer.def
```

On a system that supports privileged builds, `sudo apptainer build fkr-vllm-0.23.0-cu129.sif apptainer.def` is another option. The definition starts from `vllm/vllm-openai:v0.23.0-cu129-ubuntu2404` and installs the locked Python environment from `uv.lock`. A CUDA-capable NVIDIA GPU and a compatible host driver are needed to run model jobs. Check the image with:

```bash
./run_apptainer python -c 'import torch, vllm; print(torch.__version__, vllm.__version__)'
```

`run_apptainer` binds the current directory to `/workspace/fkr`, passes through NVIDIA GPUs, and runs the command in that directory. Set `APPTAINER` if the executable is outside `PATH`, `FKR_IMAGE` to use another image path, and `FKR_CACHE_PARENT` to bind a separate model cache directory. To persist Hugging Face downloads there, also set `HF_HOME` to a directory under `FKR_CACHE_PARENT`. Run the wrapper from the repository root.

## Run jobs

Obtain the model checkpoints listed in Appendix A.1 of the paper from their public model repositories, or supply local checkpoint paths. The evaluation datasets are under `data/`. Pass a checkpoint-family directory to `--output_dir`; the programs append the dataset name and write one file per model or checkpoint. The following example uses one GPU and EntityQuestions:

```bash
./run_apptainer base.py \
  --model allenai/Olmo-3-1025-7B \
  --dataset entity_questions \
  --num_rollouts 128 \
  --num_engines 1 \
  --output_dir results/results_olmo_checkpoints

./run_apptainer post_trained.py \
  --model allenai/Olmo-3-7B-Think \
  --dataset entity_questions \
  --num_rollouts 128 \
  --num_engines 1 \
  --output_dir results/results_olmo_checkpoints
```

Set `--tensor_parallel_size` and `--num_engines` to match the GPUs available to the job. Use `--model` with a local path for intermediate checkpoints, and repeat the post-training command for every selected checkpoint. Run `./run_apptainer base.py --help` or `./run_apptainer post_trained.py --help` for the full options, including generation lengths, judging, and resume controls. The paper uses 128 rollouts for checkpoint trajectories; its recovery experiment increases the rollout pool to 1024. The full paper settings and checkpoint selection are in Appendix A.

On a Slurm cluster, request a GPU allocation using the site's normal resource options and run the same commands within it. For example, within an existing allocation:

```bash
srun ./run_apptainer post_trained.py \
  --model /path/to/checkpoint \
  --dataset simpleqa_verified \
  --num_rollouts 128 \
  --num_engines 1 \
  --output_dir results/results_olmo_checkpoints
```

No scheduler submission scripts or cluster account settings are included. For multi-node Ray jobs, start a Ray cluster in the allocation and pass its address with `--ray_address`; the Python entry points support that option. The job launcher and resource request depend on the site.

## Reproduce the paper figures

Run these commands from the repository root with `./run_apptainer`. Intermediate JSON files, PDFs, and PNGs are written under `results/`. Figure numbers refer to the submitted paper.

### 1. Generate 128-rollout checkpoint trajectories

For Olmo-3-7B, SmolLM3-3B, and K2-Horizon-7B, evaluate the base model and **every** post-training checkpoint listed in Appendix A.1 on each of `entity_questions`, `simpleqa_verified`, and `ikp`. Use `base.py` for the base model and `post_trained.py` for later checkpoints, always with `--num_rollouts 128`. Set `--output_dir` to the family root: `results/results_olmo_checkpoints`, `results/results_smollm3_checkpoints`, or `results/results_k2_horizon_checkpoints`. The programs append the dataset directory and name each JSON file after the model. For example:

```bash
./run_apptainer base.py --model allenai/Olmo-3-1025-7B \
  --dataset entity_questions --num_rollouts 128 --num_engines 1 \
  --output_dir results/results_olmo_checkpoints
./run_apptainer post_trained.py --model /path/to/olmo/checkpoint \
  --dataset entity_questions --num_rollouts 128 --num_engines 1 \
  --output_dir results/results_olmo_checkpoints
```

Repeat the post-training command for every checkpoint, then repeat for the other datasets and model families. A base/final pair alone cannot produce a trajectory figure. If a job was split into rollout blocks, combine its files with `scripts/merge_rollout_blocks.py` before analysis. Once all checkpoint JSON files are complete, create one `trend.json` per family and dataset:

```bash
./run_apptainer analysis/trend.py --directory results --all
```

These nine trend summaries are the inputs for Figures 2–4 and 8–9.

| Plot | After generating `trend.json`, run | PDF output |
| --- | --- | --- |
| Figure 2: individual recall relative to each fact's minimum | `./run_apptainer plots/trend.py --directory results --all --plot delta-from-min` | `results/fact_recall_accuracy_delta_from_min.pdf` |
| Figure 3: aggregate factual accuracy | `./run_apptainer plots/trend.py --directory results --all --plot aggregate` | `results/model_dataset_accuracy_trend.pdf` |
| Figure 4: top ten oblivion trajectories | `./run_apptainer plots/histogram_oblivion_time.py --directory results --all --plot top-oblivion` | `results/top_oblivion_facts_heatmap.pdf` |

### 2. Generate 1024-rollout endpoint pools

Figures 5–7 and 11 require 1024 rollouts for both endpoints of each model–dataset pair. Run `base.py` and `post_trained.py` as above with `--num_rollouts 1024` and `--output_dir results/results_knowledge_recovery_scaling_1024`, for all three datasets. The exact endpoint filenames expected by the analysis are defined in `BOUNDARY_PAIRS` in `analysis/knowledge_recovery_scaling.py`:

| Model | Base JSON filename | Final JSON filename |
| --- | --- | --- |
| Olmo-3-7B | `allenai__Olmo-3-1025-7B.base.json` | `allenai__Olmo-3-7B-Think.post_trained.json` |
| SmolLM3-3B | `lc-4k-to-32k-step-4000.base.json` | `HuggingFaceTB__SmolLM3-3B.post_trained.json` |
| Qwen3.5-35B-A3B | `Qwen__Qwen3.5-35B-A3B-Base.base.json` | `Qwen__Qwen3.5-35B-A3B-Think.post_trained.json` |

Each filename must be under its dataset subdirectory; the base and final files must have the same facts in the same order. For Qwen thinking inference, pass `--enable_thinking true` to `post_trained.py`. The recovery analysis also uses the Olmo and SmolLM3 128-rollout endpoint files from step 1 for curve fitting.

```bash
./run_apptainer analysis/knowledge_recovery_scaling.py
./run_apptainer plots/knowledge_recovery_scaling.py \
  --plot multiplier-recovery --plot certified-pooled
```

The first selected plot is Figure 5 (`results/knowledge_recovery_scaling/knowledge_recovery_scaling_forgetting_recovery_multiplier_average.pdf`); the second is Figure 6b (`results/knowledge_recovery_scaling/knowledge_recovery_scaling_certified_forgetting_all_facts_pooled.pdf`).

Figures 7 and 11 compare labels from two disjoint groups of `k` rollouts, repeated 20 times. They use the same 1024-rollout endpoints:

```bash
./run_apptainer analysis/metric_consistency.py
./run_apptainer plots/metric_consistency.py
```

This writes `results/metric_consistency/metric_consistency_aggregate.pdf` (Figure 7) and `results/metric_consistency/metric_consistency_grid.pdf` (Figure 11). The random split is seeded, and the intermediate `metric_consistency.json` records the settings.

### 3. Simulate the certified-bound figures

Figures 6a, 6c, and 10 use binomial simulation and do not need model rollouts. Generate separate inputs for the bound-tightness and matched-budget yield panels, then draw both:

```bash
./run_apptainer analysis/certified_bound_validation.py
./run_apptainer analysis/certified_bound_validation_matched_yield.py
./run_apptainer plots/certified_bound_validation.py \
  --plot tightness --plot matched-yield
```

Figure 6a is `results/certified_bound_validation/certified_bound_validation_tightness.pdf`; Figure 6c is `results/certified_bound_validation/certified_bound_validation_matched_yield.pdf`. For the independent base/post budget grid in Figure 10:

```bash
./run_apptainer analysis/certified_bound_validation_independent_budget.py
./run_apptainer plots/certified_bound_independent_budget.py
```

This writes `results/certified_bound_validation/certified_bound_independent_budget_heatmap.pdf`.

### 4. Compare checkpoint trajectories with a stationary null

The nine 128-rollout `trend.json` files from step 1 feed the stationary-binomial simulation. The analysis writes the budget artifact consumed by the plotter:

```bash
./run_apptainer analysis/binomial_sampling.py \
  --output-directory results/stationary_null_budget \
  --stationary-budget-output results/stationary_null_budget/stationary_null_budget.json
./run_apptainer plots/stationary_budget.py
```

The plotter writes `results/stationary_null_budget/stationary_null_budget_adjacent_rms.pdf` (Figure 8) and `results/stationary_null_budget/stationary_null_budget_forgotten_reappeared.pdf` (Figure 9).

### Paper tables

The trajectory summaries feed `analysis/binomial_sampling.py` for Tables 3–4 and `analysis/window_certified_loss.py` for Table 5. The latter writes `results/window_certified_loss/table5.json`. The 1024-rollout recovery analysis provides the source data for Table 7; `analysis/certified_removal_table.py` prints its LaTeX rows. These tables have no figure-generation command.

## Repository layout

- `data/`: benchmark inputs used in the paper.
- `base.py`, `post_trained.py`, `fine_tuned.py`, `train.py`: evaluation and math SFT entry points.
- `analysis/`: computations for the paper's main and appendix results.
- `plots/`: figure generation code.
- `results/`: generated locally when evaluation and analysis commands run; excluded from the submission.
- `src/`: shared generation and judging utilities.
