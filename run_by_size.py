"""
Controlled test: does the SIZE of the Byzantine clients decide how well each aggregator copes?

For every seed we draw one Dirichlet split (the same seeds as run_seeds.py, so the splits are
identical), and then run the sign-flip attack twice on the SAME data:
  - "largest":  the 2 clients with the most samples are Byzantine,
  - "smallest": the 2 clients with the fewest samples are Byzantine.
Only the identity of the Byzantine clients changes, so the sample share they hold is
controlled instead of left to chance.

Run from the repository root (next to run_experiment.py):
    python run_by_size.py                      # 5 seeds, 50 rounds per run
    python run_by_size.py --seeds 10 --rounds 50
    python run_by_size.py --seeds 1 --rounds 1 # quick check that everything works

Output: by_size_results.csv (rewritten after every seed).
"""
import argparse
import csv
import random
import time

import numpy as np
import torch

from run_experiment import CONFIG, run_training
from src.data import load_mnist, split_iid, split_non_iid, to_tensor_dataset


METHODS = ["mean", "geometric_median", "geometric_median_weighted", "huber"]
GROUPS = ["largest", "smallest"]
SHORT = {"mean": "mean", "geometric_median": "gm", "geometric_median_weighted": "gm_weighted", "huber": "huber"}
ATTACK = "sign_flip"


def save_csv(rows, path="by_size_results.csv"):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "group", "byzantine", "byzantine_share", "method",
                         "final_accuracy", "mean_last_10_rounds"])
        for r in rows:
            writer.writerow([r["seed"], r["group"], r["byzantine"], r["byz_share"], r["method"],
                             r["final_accuracy"], r["mean_last_10"]])


def summarize(rows):
    print("\n=== Final accuracy (%), mean +/- std across seeds, attack: sign_flip ===")
    for group in GROUPS:
        group_rows = [r for r in rows if r["group"] == group]
        if not group_rows:
            continue
        shares = sorted({(r["seed"], r["byz_share"]) for r in group_rows})
        mean_share = np.mean([s for _, s in shares]) * 100
        print(f"  Byzantine = the 2 {group.upper()} clients (average sample share {mean_share:.1f}%)")
        for method in METHODS:
            values = [r["final_accuracy"] * 100 for r in group_rows if r["method"] == method]
            if not values:
                continue
            std = np.std(values, ddof=1) if len(values) > 1 else 0.0
            print(f"    {method:<26} {np.mean(values):6.2f} +/- {std:5.2f}   (n = {len(values)})")


def per_seed_table(rows):
    print("\n=== Per seed, final accuracy (%) ===")
    header = " ".join(f"{SHORT[m]:>12}" for m in METHODS)
    print(f"  {'seed':<5} {'group':<9} {'Byzantine':<10} {'share':>6}  {header}")
    for seed in sorted({r["seed"] for r in rows}):
        for group in GROUPS:
            sel = [r for r in rows if r["seed"] == seed and r["group"] == group]
            if not sel:
                continue
            accuracy = {r["method"]: r["final_accuracy"] * 100 for r in sel}
            cells = " ".join(f"{accuracy.get(m, float('nan')):>12.2f}" for m in METHODS)
            print(f"  {seed:<5} {group:<9} {sel[0]['byzantine']:<10} {sel[0]['byz_share'] * 100:>5.1f}%  {cells}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=5, help="number of seeds (CONFIG seed, +1, +2, ...)")
    parser.add_argument("--rounds", type=int, default=50, help="training rounds per run")
    args = parser.parse_args()

    base_seed = CONFIG["seed"]
    train_dataset, test_dataset_raw = load_mnist()
    test_dataset = to_tensor_dataset(test_dataset_raw)

    rows = []
    runs_per_seed = len(GROUPS) * len(METHODS)

    for k in range(args.seeds):
        seed = base_seed + k
        cfg = dict(CONFIG, seed=seed, num_rounds=args.rounds)

        # Same seeding as run_seeds.py -> same Dirichlet split for the same seed.
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        if cfg["data_distribution"] == "non_iid":
            subsets = split_non_iid(train_dataset, num_clients=cfg["num_clients"], alpha=cfg["dirichlet_alpha"])
        else:
            subsets = split_iid(train_dataset, num_clients=cfg["num_clients"])

        client_datasets = [to_tensor_dataset(train_dataset, s) for s in subsets]
        client_sizes = [len(d) for d in client_datasets]

        order = sorted(range(cfg["num_clients"]), key=lambda i: client_sizes[i])   # smallest -> largest
        byzantine_by_group = {
            "smallest": order[:cfg["num_byzantine"]],
            "largest": order[-cfg["num_byzantine"]:],
        }

        print(f"\n##### seed {seed} ({k + 1}/{args.seeds}); client sizes: {client_sizes} #####")

        run_number = 0
        for group in GROUPS:
            byzantine_ids = byzantine_by_group[group]
            byz_share = sum(client_sizes[i] for i in byzantine_ids) / sum(client_sizes)
            byzantine_label = ",".join(str(i + 1) for i in sorted(byzantine_ids))
            print(f"\n--- Byzantine = {group}: clients {byzantine_label}, {byz_share * 100:.1f}% of the samples ---")

            for method in METHODS:
                run_number += 1
                print(f"\n=== seed {seed} [{run_number}/{runs_per_seed}] {group} | {method} ===")
                start = time.time()
                history = run_training(method, ATTACK, cfg, client_datasets, client_sizes,
                                       test_dataset, byzantine_ids)
                print(f"    done in {time.time() - start:.0f}s")
                rows.append(dict(seed=seed, group=group, byzantine=byzantine_label, byz_share=byz_share,
                                 method=method, final_accuracy=history[-1],
                                 mean_last_10=float(np.mean(history[-10:]))))

        save_csv(rows)   # keep partial results if the run is interrupted

    summarize(rows)
    per_seed_table(rows)
    print("\nSaved by_size_results.csv")


if __name__ == "__main__":
    main()