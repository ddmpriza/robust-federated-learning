# Byzantine-Robust Federated Learning

Code for my MSc thesis on robust gradient aggregation in federated learning, when some clients are malicious (Byzantine) and the data is non-IID. The starting point is the Huber loss aggregator of Zhao et al. [1].

## Setup

In every round each client computes the gradient on all of its local data, the server combines the gradients and takes one step. There are 10 clients with a Dirichlet split (alpha = 0.5). In the attack scenarios, 2 of them send `-5 * gradient` (sign flip).

- **Datasets:** MNIST, Fashion-MNIST
- **Models:** MLP (784-128-10), small CNN
- **Aggregators:** mean, geometric median [2], Huber (the last two with and without client size weights), coordinate-wise median, trimmed mean
- **Scenarios:** no attack, or Byzantine clients chosen at random / the 2 largest / the 2 smallest

The Huber threshold is set in every round to the median distance of the gradients from their coordinate-wise median. This rule is ours, not from [1].

## Usage

```bash
pip install -r requirements.txt
python run_all.py --seeds 5
python run_all.py --seeds 5 --dataset fashion_mnist --lr 0.2
python run_all.py --seeds 3 --model cnn --lr 0.02 --methods mean huber
python -m pytest
```

Results are saved as CSV files. The aggregators are in `src/gradient_aggregation.py` and the training loop is in `run_experiment.py`.

## Results so far

Test accuracy (%) of the MLP after 50 rounds, mean ± std over 5 seeds.

| | MNIST, no attack | MNIST, 2 largest | MNIST, 2 smallest | Fashion, no attack | Fashion, 2 largest | Fashion, 2 smallest |
|---|---|---|---|---|---|---|
| Mean | 87.7 ± 0.9 | 9.8 ± 0.0 | 25.0 ± 19.0 | 68.9 ± 0.7 | 10.0 ± 0.0 | 24.1 ± 14.2 |
| Geometric median | 88.5 ± 0.8 | 82.2 ± 3.3 | 85.0 ± 2.6 | 68.3 ± 4.1 | 64.0 ± 4.0 | 65.8 ± 5.4 |
| Geometric median, weighted | 87.2 ± 3.6 | 75.0 ± 4.5 | 88.0 ± 0.7 | 68.3 ± 1.3 | 55.6 ± 4.6 | 69.3 ± 1.4 |
| Huber, weighted | 88.5 ± 1.0 | 72.2 ± 4.2 | 88.9 ± 0.5 | 68.9 ± 1.5 | 56.5 ± 6.7 | 67.0 ± 0.8 |
| Huber, unweighted | 88.4 ± 1.3 | 79.8 ± 3.8 | 86.9 ± 1.0 | 67.2 ± 2.7 | 62.1 ± 5.3 | 66.8 ± 3.7 |

Weighting by client size hurts when the Byzantine clients hold a lot of data (about 32%) and tends to help when they hold little (about 10%). We cannot yet say whether this comes from the size itself or from the different labels of the large clients.

## Next steps

- Results for the CNN, coordinate-wise median and trimmed mean
- IID data with unequal client sizes, to separate size from label composition
- More attacks and Krum

## References

[1] Zhao, Yu, Wan. *A Huber Loss Minimization Approach to Byzantine Robust Federated Learning*. [arXiv:2308.12581](https://arxiv.org/abs/2308.12581)
[2] Pillutla, Kakade, Harchaoui. *Robust Aggregation for Federated Learning*. [arXiv:1912.13445](https://arxiv.org/abs/1912.13445)