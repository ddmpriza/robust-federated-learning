# Byzantine-Robust Federated Learning

An experimental PyTorch implementation of federated learning with a focus on **robust gradient aggregation** in the presence of Byzantine clients and heterogeneous (non-IID) data.

The project is being developed as part of a master's thesis. The main reference is *A Huber Loss Minimization Approach to Byzantine Robust Federated Learning* (Zhao, Yu, Wan, [arXiv:2308.12581](https://arxiv.org/abs/2308.12581)); the geometric median aggregator follows *Robust Aggregation for Federated Learning* (Pillutla, Kakade, Harchaoui, [arXiv:1912.13445](https://arxiv.org/abs/1912.13445)).

## Idea

In each round every client sends a vector (here: its full local gradient) to the server. The server has to combine them into a single update. Plain (weighted) averaging is sensitive to malicious clients, so we study robust location estimators for this step.

The Huber aggregator minimizes `sum_i n_i * Huber_T(||s - g_i||)` over `s`, where `g_i` is the gradient of client `i` and `n_i` its number of samples. The threshold `T` interpolates between two known aggregators:

- `T -> infinity`: the weighted mean (FedAvg-style averaging).
- `T -> 0`: the (size-weighted) geometric median.

## Repository structure

```
src/
  data.py                  MNIST loading, IID and Dirichlet non-IID splits, to_tensor_dataset
  model.py                 MLP for MNIST (784-128-10, 101,770 parameters)
  client.py                local training (train_client) and full local gradient (compute_client_gradient)
  aggregation.py           FedAvg over model weights
  gradient_aggregation.py  gradient aggregators and apply_gradient
  evaluate.py              test accuracy
tests/                     pytest tests for gradients, aggregation, geometric median, Huber, experiment helpers
train.py                   FedAvg baseline (local training, weight averaging)
train_gradients.py         gradient-based training loop (weighted mean aggregation)
run_experiment.py          compares aggregators with and without an attack (single seed)
run_huber_sweep.py         sweep of the Huber threshold constant huber_c
run_seeds.py               several seeds: new split, new Byzantine clients, new initial model per seed
run_by_size.py             Byzantine clients chosen by dataset size (the 2 largest vs the 2 smallest)
```

## Setting

`run_experiment.py` and the scripts built on it follow Algorithm 1 of Zhao et al.: each client computes its **full local gradient** at the current global model, the server aggregates the gradients and takes one step `w <- w - lr * g`. This is different from `train.py`, where clients train locally for several epochs and the server averages model weights.

Default configuration (see `CONFIG` in `run_experiment.py`): MNIST, 10 clients, Dirichlet split with alpha = 0.5 (client sizes between roughly 1,800 and 10,400 samples), learning rate 0.5, 2 Byzantine clients that send `-5 * gradient` (sign-flip attack).

## Aggregators

| Name in the experiments | Function | Description |
|---|---|---|
| `mean` | `gradient_mean` | Mean weighted by client dataset size |
| `geometric_median` | `geometric_median` | Modified Weiszfeld iteration; unweighted |
| `geometric_median_weighted` | `huber_aggregation` with a tiny threshold | Approximation of the size-weighted geometric median (Huber with `T -> 0`) |
| `huber` | `huber_aggregation` | Huber aggregation weighted by client sizes, iteratively reweighted |
| `huber_unweighted` | `huber_aggregation_paper` | Unweighted Huber update as written in Section 5 of Zhao et al. |

**Huber threshold.** The threshold is set per round as `T = huber_c * median distance of the client gradients from their coordinate-wise median`. This is a heuristic of this project, not taken from the paper; the paper uses a fixed `T` (and `T_i = T_0 + M / sqrt(n_i)` for unbalanced data).

## Running the experiments

```bash
pip install -r requirements.txt

python run_experiment.py                    # one seed, all methods, with and without attack
python run_huber_sweep.py --rounds 50       # sweep of huber_c
python run_seeds.py --seeds 10 --rounds 50  # mean +/- std over seeds
python run_by_size.py --seeds 5 --rounds 50 # Byzantine = largest vs smallest clients
```

Each script writes a CSV with its results. Use `--seeds 1 --rounds 1` as a quick check that everything runs. Tests: `python -m pytest`.

## Results (preliminary)

All numbers are final test accuracy (%) after 50 rounds, sign-flip attack with 2 of 10 Byzantine clients.

**Random Byzantine clients, 10 seeds** (`run_seeds.py`; mean +/- std; the Byzantine clients hold between 11% and 37% of all samples depending on the seed):

| | no attack | sign-flip |
|---|---|---|
| mean | 88.20 +/- 0.88 | 14.18 +/- 13.96 |
| geometric median | 87.63 +/- 2.16 | 82.30 +/- 3.83 |
| geometric median, size-weighted | 87.84 +/- 2.63 | 78.78 +/- 9.95 |
| Huber (`huber_c = 1`) | 88.74 +/- 0.87 | 78.28 +/- 10.54 |

**Byzantine clients chosen by size, 5 seeds** (`run_by_size.py`; same data, only the identity of the Byzantine clients changes):

| | 2 largest clients (about 32% of the samples) | 2 smallest clients (about 10% of the samples) |
|---|---|---|
| mean | 9.80 +/- 0.00 | 24.98 +/- 19.01 |
| geometric median | 82.16 +/- 3.29 | 85.02 +/- 2.58 |
| geometric median, size-weighted | 74.97 +/- 4.48 | 87.98 +/- 0.73 |
| Huber (`huber_c = 1`) | 72.16 +/- 4.19 | 88.89 +/- 0.54 |

**What the data supports so far**

- With the sign-flip attack, the weighted mean fails in most runs, while the geometric median and Huber keep a good accuracy. Without an attack, all four methods are within noise of each other.
- The size-weighted methods depend on how many samples the Byzantine clients hold: they lose several points to the unweighted geometric median when the Byzantine clients are large, and match or beat it when they are small. This is consistent with the definition of `epsilon` in Zhao et al. (the maximum of the client fraction and the sample fraction).
- With `huber_c = 1` the Huber aggregator behaves very similarly to the size-weighted geometric median.

**Limitations.** One dataset (MNIST), one model, one attack, a fixed 2 of 10 Byzantine clients, 50 rounds, and 5 to 10 seeds. Client size and the label composition of the clients are not separated yet (the largest and smallest clients also have different labels). The threshold rule for Huber is a heuristic of this project.

## Planned work

- Baselines: coordinate-wise median and trimmed mean (and later Krum).
- Separate the effect of client size from label composition (for example IID data with unequal client sizes).
- Fixed threshold `T` and per-client thresholds `T_i = T_0 + M / sqrt(n_i)` as in the paper; a proper size-weighted geometric median with tests.
- More attacks, different fractions of Byzantine clients, IID versus non-IID data.
- Investigate capping the client weights so that the benefits of size weighting are kept without the vulnerability to large Byzantine clients (needs a literature check first).

## Status

Under active development. Implementations and the experimental setup may change as the research progresses.