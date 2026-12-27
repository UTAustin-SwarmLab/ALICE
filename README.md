<h1 align="center">ALICE</h1>

<h2 align="center"><ins>A</ins>mortized <ins>L</ins>earning for <ins>I</ins>nvariance-aware <ins>C</ins>ausal <ins>E</ins>stimation (ICLR 2027)</h2>

<p align="center">
  📄 <a href="https://openreview.net/forum?id=5O06exJifK">Paper</a> &nbsp;|&nbsp;
  <a href="https://github.com/UTAustin-SwarmLab/ALICE"><img src="https://github.githubassets.com/favicons/favicon.svg" width="18" height="18" alt="GitHub logo"> GitHub</a> &nbsp;|&nbsp;
  🤗 <a href="https://huggingface.co/collections/SWARM-Lab/alice-6b303db3d933f0dccb28ae7e">Hugging Face</a>
</p>

ALICE estimates causal graphs directly from numeric tables using a pretrained
5.85-million-parameter model. It predicts directed edge scores without fitting
a separate model to each dataset. Predictions can be aggregated across target
choices and variable subsets.

This repository provides inference, the paper's fitted graph decoder, and
benchmark evaluation. The default inference mode averages predictions over
64 random subsets of up to 30 variables. Model weights and evaluation datasets
are downloaded from Hugging Face when needed.

<p align="center">
  <img src="media/intro_v2.png" alt="ALICE overview" width="100%">
</p>

ALICE uses auxiliary invariance losses to reduce prediction variability across equivalent views, supporting more stable causal graph estimation through subgraph voting.

## Installation

```bash
git clone https://github.com/UTAustin-SwarmLab/ALICE.git
cd ALICE
pip install -e .
```

Python 3.10 or later is required. CPU and CUDA are supported. CUDA is recommended
for subgraph voting.

## Quick start

Run the included example:

```bash
python examples/predict.py
```

Or predict directly from Python:

```python
import numpy as np
from alice import ALICE

model = ALICE.from_pretrained()
X = np.random.default_rng(0).normal(size=(500, 20)).astype(np.float32)
result = model.predict(X)

print(result.scores)     # directed score[i, j] for i -> j
print(result.adjacency)  # decoded binary graph
```

Inputs are finite numeric arrays or numeric pandas DataFrames, with observations
in rows and variables in columns. Output matrices preserve the input column
order and have zero diagonals. The model loads once per instance.

## Inference modes

| Mode | Prediction | Default passes |
|---|---|---|
| `null_target` | Full table with a learned null target | 1 |
| `target` | Full table with a specified target column | 1 |
| `target_permutation` | Average probabilities across distinct target choices | Up to 10 |
| `subgraph_null_permutation` | Average logits across random subsets with a null target | 64 |
| `subgraph_target_permutation` | Average logits across random subsets with varying targets | 64 |

The default is target-aware subgraph voting:

```python
result = model.predict(X, n_permutations=64, subgraph_size=30, seed=0)
# Equivalent: mode="subgraph_target_permutation"
```

Other modes use the same API:

```python
result = model.predict(X, mode="null_target")
result = model.predict(X, mode="target", target=3)
result = model.predict(X, mode="target_permutation", n_permutations=10)
result = model.predict(X, mode="subgraph_null_permutation",
                       n_permutations=64, subgraph_size=30)
```

`target` selects a column's role in the model; it does not require external labels.
`result.coverage` counts the passes contributing to each variable pair. Tables
with fewer than 30 variables retain all variables in each subgraph pass.
See [inference details](docs/inference.md) for aggregation and coverage behavior.

## Graph decoder

The paper decoder is applied by default after aggregation. It selects an adaptive
threshold from the score matrix and retains the stronger direction when both
directions pass the threshold. It does not impose global acyclicity.

```python
print(result.threshold)
result = model.predict(X, decoder=None)  # scores without a decoded graph
```

## Model checkpoint

The paper checkpoint is available at [SWARM-Lab/ALICE](https://huggingface.co/SWARM-Lab/ALICE).
`ALICE.from_pretrained()` downloads its weights, architecture configuration, and
fitted decoder. To select a device explicitly:

```python
model = ALICE.from_pretrained(device="cuda:0")
```

The checkpoint processes at most 2,048 rows per pass, using deterministic row
selection for longer tables.

## Benchmarks

[SWARM-Lab/ALICE-Eval](https://huggingface.co/datasets/SWARM-Lab/ALICE-Eval)
contains the frozen synthetic suite and the seven invariance settings from the
paper, totaling 2,725 episodes.

| Benchmark | Dataset name | Episodes |
|---|---|---:|
| ALICE Synthetic Suite | `alice_synthetic_suite` | 2,025 |
| Realization (Tabular) | `realization_tabular` | 100 |
| Realization (Time Series) | `realization_time_series` | 100 |
| Mechanism (Homogeneous) | `mechanism_homogeneous` | 100 |
| Mechanism (Heterogeneous) | `mechanism_heterogeneous` | 100 |
| Mechanism (Time Series) | `mechanism_time_series` | 100 |
| Width (Noise) | `width_noise` | 100 |
| Width (Structured) | `width_structured` | 100 |

Load an individual benchmark:

```python
from alice.datasets import load_dataset

dataset = load_dataset("alice_synthetic_suite")
episode = next(iter(dataset))
X, A = episode.arrays["table"], episode.arrays["A"]
```

Run evaluation with the released model and decoder:

```bash
alice-evaluate alice_synthetic_suite \
  --mode subgraph_target_permutation --output results/synthetic

alice-evaluate realization_tabular \
  --mode target_permutation --n-permutations 10 --output results/realization
```

## Citation

```bibtex
@inproceedings{narasimhan2027alice,
  title={{ALICE}: Amortized Learning for Invariance-aware Causal Estimation},
  author={Sai Shankar Narasimhan and Hemanth Ram and Raghav Mallampalli and Sandeep Chinchali},
  booktitle={The Fifteenth International Conference on Learning Representations},
  year={2027},
  url={https://openreview.net/forum?id=5O06exJifK}
}
```
