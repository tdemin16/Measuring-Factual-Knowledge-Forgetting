<h1 align="center">
Did Your LLM Really Forget?<br>
Measuring Factual Recall During LLM Post-Training
</h1>

<div align="center">

#### [Thomas De Min](https://scholar.google.com/citations?user=fnh_i0cAAAAJ), [Dawid Jan Kopiczko](https://scholar.google.com/citations?user=neYsS3oAAAAJ), [Stéphane Lathuilière](https://scholar.google.fr/citations?user=xllguWMAAAAJ),<br>[Elisa Ricci](https://scholar.google.com/citations?user=xf1T870AAAAJ), [Massimiliano Mancini](https://scholar.google.com/citations?user=bqTPA8kAAAAJ), and [Yuki M. Asano](https://yukimasano.github.io/)

[![Paper on OpenReview](https://img.shields.io/badge/Paper-OpenReview-B31B1B.svg)](https://openreview.net/forum?id=kbMlZBRXVn)
[![GitHub repository](https://img.shields.io/badge/GitHub-Repository-black?logo=github)](https://github.com/tdemin16/Measuring-Factual-Knowledge-Forgetting)
[![PyPI](https://img.shields.io/pypi/v/measuring-forgetting?logo=pypi)](https://pypi.org/project/measuring-forgetting/)

<p align="center">
  <img src="assets/teaser.png" width="100%" alt="Aggregate accuracy can mask gains and losses. Two checkpoints can miss fluctuations, and sampling can change whether a fact appears forgotten. We bound knowledge loss using recall probabilities.">
</p>

</div>

> **Abstract.** *Post-training shapes LLM behavior, e.g., by aligning models with user preferences and scaling test-time compute through long reasoning trajectories. While post-training rarely teaches models new facts about the world, it might induce forgetting of factual knowledge acquired during pretraining. Previous studies of this phenomenon either rely on aggregate measures that mask individual facts or compare only two checkpoints. We propose a different way to approach this problem, investigating how the probability of recalling individual facts is altered across the entire post-training trajectory. Using repeated rollouts across intermediate checkpoints, we show that individual facts' recall probabilities fluctuate substantially during post-training, repeatedly increasing and decreasing even when aggregate accuracy remains relatively stable. Although changes in the underlying probability of recalling each fact largely explain the magnitude of these fluctuations, sampling variability alone produces a large share of disappearances and reappearances. Thus, we show that prior methods can substantially overestimate persistent knowledge loss. Finally, we derive a certified lower bound on factual knowledge loss, measured in bits. We show that our metric is more consistent than existing ones and can be easily extended to account for recall fluctuations.*

## Python package

Compute Clopper–Pearson bounds and certified knowledge loss directly from
correct-answer counts, without installing the model evaluation environment.
Available on [PyPI](https://pypi.org/project/measuring-forgetting/).

```bash
pip install measuring_forgetting
```

```python
from measuring_forgetting import (
    clopper_pearson_lower_bound,
    clopper_pearson_upper_bound,
    clopper_pearson_interval,
    certified_knowledge_loss,
)

print(clopper_pearson_lower_bound(64, 128))  # 0.410376...
print(clopper_pearson_upper_bound(0, 128))   # 0.028408...
print(clopper_pearson_interval(64, 128))
print(certified_knowledge_loss(64, 128, 0, 128))  # 3.853 bits
```

See the [package documentation](package/README.md) for batch evaluations,
unequal rollout budgets, confidence levels, and planning zero-success budgets.

## Reproducing the results

This repository evaluates factual recall across language model checkpoints. It includes the three benchmark inputs, generation and judging code, statistical analyses, and plotting scripts.

- For the checkpoint trajectories and stationary null, start with [128-rollout trajectories](#128-rollout-trajectories).
- For recovery, certified loss, and thinking-mode comparisons, see [1,024-rollout endpoints](#1024-rollout-endpoints).
- For the four-stage comparison, see [K2-Horizon at 375B](#k2-horizon-at-375b).
- For the false-negative analysis, see [Exact-match sensitivity](#exact-match-sensitivity).

## Environment

Run commands from the repository root. Generation requires NVIDIA GPUs and a compatible driver. On Linux, build the default Apptainer image and check the environment with

```bash
apptainer build --fakeroot fkr-vllm-0.23.0-cu129.sif apptainer.def
./run_apptainer python -c 'import torch, vllm; print(torch.__version__, vllm.__version__)'
```

The wrapper binds the repository at `/workspace/fkr`. Set `FKR_CACHE_PARENT` to bind a separate model directory, `HF_HOME` to a cache inside it, and `FKR_IMAGE` to select a different image. For multi-node jobs, start Ray inside your allocation and pass `--ray_address auto`. Set `--num_engines` explicitly when using tensor or pipeline parallelism.

For CPU analysis, use Python 3.12. The commands below use the wrapper for generation and plain Python for analysis. You can also replace `python` with `./run_apptainer python` inside a GPU allocation.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy matplotlib scienceplots dateparser math-verify
```

## 128-rollout trajectories

Evaluate each row of [checkpoints.tsv](checkpoints.tsv) on `entity_questions`, `simpleqa_verified`, and `ikp`. The list gives the exact output order and filenames for 24 Olmo, 15 SmolLM3, and 16 K2-Horizon checkpoints. The model revisions are described in Appendix A.1. Use `base.py` for files ending in `.base.json` and `post_trained.py` for `.post_trained.json`, including K2 mid-training.

The programs append the dataset directory. A Hugging Face model ID becomes a filename with `/` replaced by `__`. An absolute checkpoint path uses its last directory name, so preserve the checkpoint names and leading zeros in the list. Each question gets one greedy rollout followed by 127 stochastic rollouts. Keep answer text for the audit and K2 analyses.

```bash
python_args=(--dataset entity_questions --num_rollouts 128 --num_engines 1
  --max_model_len 40960 --phase_one_max_tokens 32768 --final_answer_max_tokens 128
  --few_shots 3 --store_model_answers true --output_dir results/results_olmo_checkpoints)
./run_apptainer base.py --model allenai/Olmo-3-1025-7B "${python_args[@]}"
./run_apptainer post_trained.py --model allenai/Olmo-3-7B-Think "${python_args[@]}"
```

Use these values for `--max_model_len` and `--phase_one_max_tokens`. The thinking flag controls the chat template. Olmo-Think reasons with its native template even when the flag is false.

| Model | Context | First phase | Additional post-training flags |
| --- | ---: | ---: | --- |
| Olmo-3-7B | 40960 | 32768 | `--enable_thinking false` |
| SmolLM3-3B | 32768 | 28672 | `--enable_thinking false` |
| K2-Horizon-7B | 40960 | 32768 | `--enable_thinking false --reasoning_effort low --max_num_seqs 32` |
| Qwen3.5-35B-A3B base | 32768 | 24576 | — |
| Qwen3.5-35B-A3B final | 40960 | 32768 | `--enable_thinking true --defer_reasoning_stops true` |

After all 55 checkpoints are complete on each dataset, run the following before adding the larger endpoint pools. The first command writes nine `trend.json` files.

```bash
python analysis/trend.py --directory results --all
python plots/trend.py --directory results --all --plot delta-from-min
python plots/trend.py --directory results --all --plot aggregate
python plots/histogram_oblivion_time.py --directory results --all --plot top-oblivion
python analysis/binomial_sampling.py --output-directory results/stationary_null_budget \
  --stationary-budget-output results/stationary_null_budget/stationary_null_budget.json
python plots/stationary_budget.py
python analysis/window_certified_loss.py
```

The first three plots show recall relative to each fact’s minimum, aggregate accuracy, and the longest gaps in recall. The stationary null compares observed fluctuations and forget-and-reappear rates with binomial sampling at fixed recall probabilities.

### Forget-and-reappear events

```bash
python analysis/fr_event_tests.py
python analysis/fr_event_tests.py --exclude-greedy
python analysis/fr_split_half_attribution.py
```

The first command tests both sides of each zero-success run and reports Benjamini–Hochberg adjustments by model and dataset and across all events. Event selection uses the same observations, so interpret these tests as a sensitivity check. The other two commands also need the individual checkpoint JSON files. The last uses 20 splits of 64 rollouts for selection and 64 for measurement. Use its within-stage results for the appendix table.

Use final-answer labels for the full K2 trajectory. For the greedy-free and split-half K2 results in the appendix, use labels computed on the original responses before stripping reasoning.

## 1,024-rollout endpoints

Use the same datasets, question order, and generation settings. Set `--num_rollouts 1024 --store_model_answers false` for compact correctness files. Set `--output_dir` to `results/results_knowledge_recovery_scaling_1024`. The Qwen thinking run has its own directory below.

| Model | Base filename | Final filename |
| --- | --- | --- |
| Olmo | `allenai__Olmo-3-1025-7B.base.json` | `allenai__Olmo-3-7B-Think.post_trained.json` |
| SmolLM3 | `lc-4k-to-32k-step-4000.base.json` | `HuggingFaceTB__SmolLM3-3B.post_trained.json` |
| Qwen | `Qwen__Qwen3.5-35B-A3B-Base.base.json` | `Qwen__Qwen3.5-35B-A3B-Think.post_trained.json` |

For Olmo and SmolLM3, retain the original 128-rollout endpoints for curve fitting. To reuse them as the first 128 labels, generate the remaining block in a separate directory with `--rollout_offset 128 --num_rollouts 896 --store_model_answers false`. Combine the files with `python scripts/merge_rollout_blocks.py --prefix "$PREFIX" --suffix "$SUFFIX" --output "$OUTPUT"`, where the variables are the two input JSON paths and the destination JSON path.

For Qwen with thinking enabled, delay plain-text stop strings until after reasoning. This prevents phrases such as “Answer:” inside a reasoning trace from terminating generation. Repeat this example on each dataset, adapting GPU parallelism to the allocation.

```bash
./run_apptainer post_trained.py --model Qwen/Qwen3.5-35B-A3B \
  --dataset entity_questions --num_engines 1 --tensor_parallel_size 4 \
  --num_rollouts 1024 --store_model_answers false --enable_thinking true \
  --defer_reasoning_stops true --max_model_len 40960 --phase_one_max_tokens 32768 \
  --output_dir results/results_knowledge_recovery_scaling_deferred_stops/merged_1024
```

### Recovery, certification, and label agreement

```bash
python analysis/knowledge_recovery_scaling.py
python plots/knowledge_recovery_scaling.py --plot multiplier-recovery --plot certified-pooled
python analysis/certified_removal_table.py
python analysis/split_half_forgetting_validation.py
python plots/split_half_forgetting_validation.py
python analysis/greedy_free_certified_bootstrap.py --bootstraps 500
python analysis/certified_multiplicity_simulation.py
```

The scaling analysis writes the manifest used by the loss table and audit. The split-half analysis compares two disjoint rollout groups over 20 repetitions. The manuscript uses `split_half_forgetting_validation_v2_all_pairs.pdf` and `split_half_forgetting_validation_v2_pairs.pdf` in `results/split_half_forgetting_validation/`. The last two commands check sensitivity to the greedy rollout and estimate false certifications across many facts.

For the thinking ablation, add SmolLM3 with `--enable_thinking true` and Qwen with `--enable_thinking false` under `results/results_knowledge_recovery_scaling_1024`. Run `python analysis/thinking_off_rebuttal_tables.py` to print fallback rates, recovery, and certified counts. At 1,024 rollouts, the paper reports 250 versus 267 certified facts for SmolLM3 and 185 versus 214 for Qwen, with thinking on versus off.

### Exact-match sensitivity

Use the 128-rollout checkpoint files with `--store_model_answers true --use_llm_as_judge false`. For Olmo and SmolLM3, use those same rollouts as the first 128 entries of the 1,024-rollout pools. After generating the trends and scaling manifest, sample up to 1,000 rejected answers from each group with seed 42. The two groups cover facts with at least one bit of certified loss and facts that disappear and reappear.

```bash
python scripts/exact_match_false_negative_audit.py --targeted --dry-run
```

Set `AUDIT_RUN` to the printed `run_directory`. Validate the sample locally, then use an authenticated Codex CLI to send answer and reference pairs to the judge. Run the judging command once for the pilot and again for the remaining pairs.

```bash
python scripts/exact_match_false_negative_audit.py --resume "$AUDIT_RUN" --validate-only
python scripts/exact_match_false_negative_audit.py --resume "$AUDIT_RUN" --jobs 4
python scripts/exact_match_false_negative_audit.py --resume "$AUDIT_RUN" --jobs 4
python analysis/exact_match_sensitivity_tables.py --run "$AUDIT_RUN"
```

The last command recomputes Figure 6b after excluding facts with at least one equivalent answer in the supplied judgments. Repeat `--run` to combine completed runs. The counts before and after exclusion are in `$AUDIT_RUN/sensitivity/exact_match_sensitivity_tables.md`.

### Bound simulations without model outputs

```bash
python analysis/certified_bound_validation.py
python analysis/certified_bound_validation_matched_yield.py
python plots/certified_bound_validation.py --plot tightness --plot matched-yield
python analysis/certified_bound_validation_independent_budget.py
python plots/certified_bound_independent_budget.py
```

## K2-Horizon at 375B

Use the four revisions of `IFM/K2-Horizon-375B-A23B` shown below. Store each checkpoint in an absolute directory ending in its revision name. Run each on all three datasets. The reported setup used one engine across 32 GPUs with the vLLM 0.32 inference image.

| Stage | 375B | Matching 7B |
| --- | --- | --- |
| Mid-training | `mid_4_6000` | `mid_4_10000` |
| Merged RL | `rl_merged` | `rl_merged` |
| First SFT | `sft_1_2400` | `sft_1_10000` |
| Final | `main` | `main` |

```bash
apptainer build --fakeroot fkr-vllm-0.32.0-cu129.sif apptainer-vllm-0.32.def
FKR_IMAGE="$PWD/fkr-vllm-0.32.0-cu129.sif" ./run_apptainer post_trained.py \
  --model "$FKR_CACHE_PARENT/IFM__K2-Horizon-375B-A23B/mid_4_6000" \
  --dataset entity_questions --ray_address auto --num_engines 1 \
  --tensor_parallel_size 4 --pipeline_parallel_size 8 --enable_expert_parallel true \
  --max_num_seqs 2048 --prompts_per_batch 32 --num_rollouts 128 \
  --max_model_len 40960 --phase_one_max_tokens 32768 --final_answer_max_tokens 128 \
  --reasoning_effort low --enable_thinking false --store_model_answers true \
  --output_dir results/results_k2_horizon_375b_checkpoints
python analysis/k2_horizon_375b_tables.py --answers-375b cut
```

The final command needs the 12 completed 375B files, the matched 7B answer files, and the three full 7B trend summaries. Check the reported coverage before using the tables. Incomplete runs use only the shared prefix. Both models are scored after the first K2 closing marker. Corrected exact-match labels are reused. Older files require the original answer text for rescoring. Outputs go to `results/k2_horizon_analysis/`.
