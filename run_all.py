"""
Unified experiment: every aggregator, every scenario, the same seeds and the same data.

For every seed we draw ONE Dirichlet split and ONE initial model, and then run all
aggregators in all scenarios on exactly that data:

  scenario "none"      : no attack
  scenario "random"    : sign-flip, the 2 Byzantine clients are drawn at random from the seed
  scenario "largest"   : sign-flip, the 2 clients with the MOST samples are Byzantine
  scenario "smallest"  : sign-flip, the 2 clients with the FEWEST samples are Byzantine

Seeds are CONFIG["seed"], +1, +2, ... so the first seeds reproduce the earlier experiments.

Run from the repository root (next to run_experiment.py):
    python run_all.py --seeds 1 --rounds 1     # quick check that everything works
    python run_all.py --seeds 5 --rounds 50    # 5 seeds x 20 runs
    python run_all.py --seeds 5 --start 5      # seeds 47..51 (continue later; writes all_results_from5.csv)

Output: all_results.csv (rewritten after every seed, so partial results are kept).
"""
import argparse
import csv
import random
import time

import numpy as np
import torch

from run_experiment import CONFIG, run_training
from src.data import DATASETS, get_normalization, load_dataset, split_iid, split_non_iid, to_tensor_dataset
from src.model import MODELS

METHODS = ["mean", "geometric_median", "geometric_median_weighted", "huber", "huber_unweighted",
           "coordinate_median", "trimmed_mean"]
SCENARIOS = ["none", "random", "largest", "smallest"]
SHORT = {"mean": "mean", "geometric_median": "gm", "geometric_median_weighted": "gm_weighted",
         "huber": "huber", "huber_unweighted": "huber_unw",
         "coordinate_median": "coord_med", "trimmed_mean": "trimmed"}


def save_csv(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "scenario", "byzantine", "byzantine_share", "method",
                         "final_accuracy", "mean_last_10_rounds"])
        for r in rows:
            writer.writerow([r["seed"], r["scenario"], r["byzantine"], r["byz_share"], r["method"],
                             r["final_accuracy"], r["mean_last_10"]])


def summarize(rows):
    print("\n=== Final accuracy (%), mean +/- std across seeds ===")
    for scenario in SCENARIOS:
        sel = [r for r in rows if r["scenario"] == scenario]
        if not sel:
            continue
        shares = {r["seed"]: r["byz_share"] for r in sel}
        share_text = "" if scenario == "none" else f" (average Byzantine sample share {np.mean(list(shares.values())) * 100:.1f}%)"
        print(f"  scenario: {scenario}{share_text}")
        for method in METHODS:
            values = [r["final_accuracy"] * 100 for r in sel if r["method"] == method]
            if not values:
                continue
            std = np.std(values, ddof=1) if len(values) > 1 else 0.0
            print(f"    {method:<26} {np.mean(values):6.2f} +/- {std:5.2f}   (n = {len(values)})")


def per_seed_tables(rows):
    header = " ".join(f"{SHORT[m]:>12}" for m in METHODS)
    for scenario in SCENARIOS:
        sel_all = [r for r in rows if r["scenario"] == scenario]
        if not sel_all:
            continue
        print(f"\n=== Per seed, scenario: {scenario}, final accuracy (%) ===")
        print(f"  {'seed':<5} {'Byzantine':<10} {'share':>6}  {header}")
        for seed in sorted({r["seed"] for r in sel_all}):
            sel = [r for r in sel_all if r["seed"] == seed]
            accuracy = {r["method"]: r["final_accuracy"] * 100 for r in sel}
            cells = " ".join(f"{accuracy.get(m, float('nan')):>12.2f}" for m in METHODS)
            print(f"  {seed:<5} {sel[0]['byzantine']:<10} {sel[0]['byz_share'] * 100:>5.1f}%  {cells}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=5, help="number of seeds to run")
    parser.add_argument("--start", type=int, default=0, help="first seed offset (seed = CONFIG seed + start + k)")
    parser.add_argument("--rounds", type=int, default=50, help="training rounds per run")
    parser.add_argument("--dataset", choices=list(DATASETS), default=CONFIG["dataset"])
    parser.add_argument("--model", choices=list(MODELS), default=CONFIG["model"])
    parser.add_argument("--lr", type=float, default=CONFIG["learning_rate"], help="server learning rate")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS, help="run only these methods")
    args = parser.parse_args()

    # out_path = "all_results.csv" if args.start == 0 else f"all_results_from{args.start}.csv"
    name = "all_results"
    if (args.dataset, args.model) != ("mnist", "mlp"):
        name += f"_{args.dataset}_{args.model}"
    if args.methods != METHODS:
        name += "_" + "_".join(SHORT[m] for m in args.methods)
    if args.start != 0:
        name += f"_from{args.start}"
    out_path = f"{name}.csv"
    print(f"dataset={args.dataset}, model={args.model}, lr={args.lr}, rounds={args.rounds}, seeds={args.seeds} -> {out_path}")

    base_seed = CONFIG["seed"]
    train_dataset, test_dataset_raw = load_dataset(args.dataset)
    normalization = get_normalization(args.dataset, args.model)
    test_dataset = to_tensor_dataset(test_dataset_raw, normalization=normalization)

    rows = []
    runs_per_seed = len(SCENARIOS) * len(args.methods)

    for k in range(args.seeds):
        seed = base_seed + args.start + k
        cfg = dict(CONFIG, seed=seed, num_rounds=args.rounds,
                    dataset=args.dataset, model=args.model, learning_rate=args.lr)

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        if cfg["data_distribution"] == "non_iid":
            subsets = split_non_iid(train_dataset, num_clients=cfg["num_clients"], alpha=cfg["dirichlet_alpha"])
        else:
            subsets = split_iid(train_dataset, num_clients=cfg["num_clients"])

        client_datasets = [to_tensor_dataset(train_dataset, s, normalization) for s in subsets]
        client_sizes = [len(d) for d in client_datasets]

        order = sorted(range(cfg["num_clients"]), key=lambda i: client_sizes[i])   # smallest -> largest
        n_byz = cfg["num_byzantine"]
        byzantine_by_scenario = {
            "none": [],
            "random": random.Random(seed).sample(range(cfg["num_clients"]), n_byz),
            "largest": order[-n_byz:],
            "smallest": order[:n_byz],
        }

        print(f"\n##### seed {seed} ({k + 1}/{args.seeds}); client sizes: {client_sizes} #####")

        run_number = 0
        for scenario in SCENARIOS:
            byzantine_ids = byzantine_by_scenario[scenario]
            attack = "none" if scenario == "none" else "sign_flip"
            byz_share = sum(client_sizes[i] for i in byzantine_ids) / sum(client_sizes)
            byzantine_label = "-" if not byzantine_ids else ",".join(str(i + 1) for i in sorted(byzantine_ids))
            print(f"\n--- scenario {scenario}: Byzantine {byzantine_label}, {byz_share * 100:.1f}% of the samples ---")

            for method in args.methods:
                run_number += 1
                print(f"\n=== seed {seed} [{run_number}/{runs_per_seed}] {scenario} | {method} ===")
                start = time.time()
                history = run_training(method, attack, cfg, client_datasets, client_sizes,
                                       test_dataset, byzantine_ids)
                print(f"    done in {time.time() - start:.0f}s")
                rows.append(dict(seed=seed, scenario=scenario, byzantine=byzantine_label, byz_share=byz_share,
                                 method=method, final_accuracy=history[-1],
                                 mean_last_10=float(np.mean(history[-10:]))))

        save_csv(rows, out_path)   # keep partial results if the run is interrupted

    summarize(rows)
    per_seed_tables(rows)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()