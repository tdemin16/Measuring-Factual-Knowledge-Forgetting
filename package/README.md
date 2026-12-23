# measuring_forgetting

A lightweight Python implementation of the Clopper–Pearson (CP) bounds and
certified factual knowledge loss estimator from
[Did Your LLM Really Forget? Measuring Factual Recall During LLM Post-Training](https://openreview.net/forum?id=kbMlZBRXVn).

## Installation

Install from [PyPI](https://pypi.org/project/measuring-forgetting/):

```bash
pip install measuring_forgetting
```

For a local source checkout, run `pip install ./package` from the paper repository root.

Only NumPy and SciPy are required at runtime; no model, GPU, or generation
framework is needed.

## Worked example

A fact is answered correctly 64 times in 128 base-model rollouts, and zero
times in 128 post-trained-model rollouts.

```python
from measuring_forgetting import (
    clopper_pearson_interval,
    clopper_pearson_lower_bound,
    clopper_pearson_upper_bound,
    certified_knowledge_loss,
    minimum_zero_success_rollouts,
)

# Compute individual one-sided bounds, each at 97.5% confidence.
lower = clopper_pearson_lower_bound(64, 128, alpha=0.025)
upper = clopper_pearson_upper_bound(64, 128, alpha=0.025)

# Or compute both together at 95% confidence.
base = clopper_pearson_interval(64, 128, alpha=0.05)
post = clopper_pearson_interval(0, 128)
loss = certified_knowledge_loss(64, 128, 0, 128)

print(base)                    # (0.410376..., 0.589624...)
print(post)                    # (0.0, 0.028408...)
print(f"{loss:.3f} bits")      # 3.853 bits

# Plan a post-training budget to certify at least 4 bits if all
# post-training rollouts are incorrect.
print(minimum_zero_success_rollouts(64, 128, bits=4))  # 142
```

At the 95% pointwise confidence level, the base recall probability is at
least 0.4104 and the post-trained recall probability is at most 0.0284
jointly. This yields a certified loss of 3.853 bits (at least a 14.45-fold
decrease in recall probability).

## API

| Function | Returns |
| --- | --- |
| `clopper_pearson_lower_bound(successes, trials, alpha=0.025)` | One-sided lower bound (coverage at least 1 − alpha) |
| `clopper_pearson_upper_bound(successes, trials, alpha=0.025)` | One-sided upper bound (coverage at least 1 − alpha) |
| `clopper_pearson_interval(successes, trials, alpha=0.05)` | Equal-tailed two-sided interval |
| `certified_knowledge_loss(base_successes, base_trials, post_successes, post_trials, alpha=0.05)` | Lower bound on knowledge loss in bits |
| `certified_knowledge_loss_lower_bound(base_successes, base_trials, post_successes, post_trials, alpha=0.05)` | Explicit alias of the paper's one-sided loss estimator |
| `minimum_zero_success_rollouts(base_successes, base_trials, bits=1.0, alpha=0.05)` | Minimum post-training rollout count to certify the requested loss if all rollouts are incorrect |

All count inputs must be integers with positive rollout totals and success
counts between zero and the total. All functions except the budget-planning helper accept scalars
or NumPy-compatible arrays. For paired facts, success arrays must have the
same shape and order; totals may be scalars or arrays broadcastable to the
success counts. Unequal rollout budgets are supported.

```python
loss = certified_knowledge_loss(
    base_successes=[64, 4, 0],
    base_trials=128,
    post_successes=[0, 3, 0],
    post_trials=[128, 256, 512],
)
# array([3.85257476, -1.98085128, -inf])
certified_one_bit = loss >= 1
```

## Interpretation

Let p_b and p_p denote the recall probabilities of the same fact under
the base and post-trained checkpoints. The loss is defined as
log₂(p_b / p_p). The certified lower bound is

```text
log2(CP_lower(x_b, n_b, alpha/2) / CP_upper(x_p, n_p, alpha/2))
```

where x is the number of correct rollouts and n the total rollout budget.
The union bound gives pointwise coverage of at least 1 − alpha.
Positive results certify a decrease in recall probability; a negative
result means the data do not establish a loss, not that they establish a
gain. Zero base successes produce negative infinity, since the base lower
bound is zero. Zero post successes still produce a positive upper bound.

The coverage guarantee assumes independent, identically distributed
Bernoulli rollouts within each checkpoint and fixed rollout budgets. It does
not require independence between checkpoints. Bounds are pointwise, not
simultaneous over multiple facts, checkpoints or budgets; adjust the error
rate if simultaneous coverage is required. Do not repeatedly sample until
a desired certificate appears and interpret it as a fixed-budget result.
Use consistent questions and correctness criteria across checkpoints.

This estimator certifies reduced factual recall under the evaluated
generation policy, not permanent erasure from the model weights.

The budget helper implements the paper's zero-success budget formula. It
does not guarantee that the planned rollouts will actually all be
incorrect; if zero base successes are observed it returns infinity (no
finite budget can certify positive loss). Extremely large budgets may raise
an overflow error.
