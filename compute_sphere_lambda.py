# compute_sphere_lambda.py -- probe-run lambda'' calculator for
# --bv_mode sphere_scatter_no_r2 (Ablation 4 of the sphere_scatter branch,
# see writing/feddap_theory_sphere_scatter_section3.md Sec 3.6).
#
# WHY THIS EXISTS
# ----------------
# sphere_scatter_no_r2 drops the 1/R_{k,c}^2 delta-method correction from
# V_{k,c}, replacing it with a single global constant scatter_lambda:
#   V_{k,c}(scatter)      = s^2_{k,c,tan} / (R_{k,c}^2 + eps_r)
#   V_{k,c}(scatter_no_r2) = scatter_lambda * s^2_{k,c,tan}
# For the operating point to be comparable to the main sphere_scatter run
# (same B_k scale, so the SAME lambda in alpha=B/(B+lambda*V) still makes
# sense), scatter_lambda should approximate mean(1/R_{k,c}^2) so that
# scatter_lambda * s2_tan sits at roughly the same scale as s2_tan/R^2 on
# average.
#
# UNLIKE legacy's lambda' (compute_lambda_prime.py), THIS CANNOT BE
# COMPUTED A PRIORI
# ------------------------------------------------------------------------
# Legacy's n_{k,c} is fixed by the Dirichlet partition alone, before any
# training happens. R_{k,c} depends on the TRAINED model's features (it is
# the resultant length of this client's per-sample feature directions for
# class c), so it can only be measured by actually running a few rounds of
# training and reading R_{k,c} off the resulting features. This script
# runs a SHORT, ACCURACY-BLIND probe (a handful of rounds, --bv_mode
# sphere_scatter, no accuracy evaluation) purely to harvest R_{k,c} values
# across clients/classes/rounds, then reports mean(1/R^2) as the
# recommended scatter_lambda -- analogous in spirit to legacy's a priori
# lambda' but requiring a short run instead of zero training.
#
# This script does NOT look at personal_acc_local or any accuracy metric
# at any point -- it only reads R_{k,c} from the per-client sphere stats,
# so there is no "selection leakage" of the kind legacy's OLD lambda'
# procedure had (picking lambda' to match the main run's reported
# accuracy). The probe run's own accuracy is irrelevant and never
# inspected.
#
# Usage:
#   python compute_sphere_lambda.py --dataset cifar10 --num_clients 10 \
#       --delta 0.1 --seed 42 --probe_rounds 15 --device cuda
#
#   # Repeat per delta (R_{k,c} distribution differs by heterogeneity level,
#   # analogous to why legacy's lambda' is computed per delta):
#   for d in 0.1 0.3 0.5 0.7 1.0; do
#       python compute_sphere_lambda.py --delta $d --format shell
#   done > sphere_lambdas.sh
#   cat sphere_lambdas.sh   # SCATTER_LAMBDA_0_1="...", etc.

import argparse
import copy
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.dataset import get_client_train_val_loaders, get_client_class_counts
from models.cnn import get_model
from strategy.feddap import (
    compute_local_prototype_stats_v2,
    feddap_aggregate,
)


def _delta_to_var_name(delta: float) -> str:
    return f"{delta:g}".replace(".", "_").replace("-", "neg")


def resolve_device(pref: str):
    if pref == "cpu":
        return torch.device("cpu")
    if pref == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested but no GPU visible.")
        return torch.device("cuda")
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def main():
    parser = argparse.ArgumentParser(
        description="Probe-run scatter_lambda calculator for --bv_mode "
                    "sphere_scatter_no_r2 (Ablation 4). Runs a SHORT, "
                    "accuracy-blind training probe purely to harvest "
                    "R_{k,c} and report mean(1/R^2) as the recommended "
                    "scatter_lambda -- see this file's header for why this "
                    "cannot be computed a priori like legacy's lambda'.")
    parser.add_argument("--dataset", type=str, default="cifar10")
    parser.add_argument("--num_clients", type=int, default=10)
    parser.add_argument("--delta", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--probe_rounds", type=int, default=15,
                        help="Number of FedAvg-style rounds to run before "
                             "harvesting R_{k,c}. Should be enough for "
                             "features to move past random initialization "
                             "but does not need to reach convergence -- "
                             "R_{k,c} is read every round from probe_start "
                             "onward and the values are pooled.")
    parser.add_argument("--probe_start_round", type=int, default=8,
                        help="Only pool R_{k,c} from this round onward "
                             "(skips the earliest, least-informative "
                             "rounds where features are still close to "
                             "random init).")
    parser.add_argument("--local_epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--val_fraction", type=float, default=0.2)
    parser.add_argument("--device", type=str, default="auto",
                        choices=["auto", "cuda", "cpu"])
    parser.add_argument("--format", type=str, default="table",
                        choices=["table", "shell"])
    args = parser.parse_args()

    device = resolve_device(args.device)

    train_loaders, val_loaders, test_loader, num_classes = \
        get_client_train_val_loaders(
            dataset_name=args.dataset, num_clients=args.num_clients,
            alpha=args.delta, batch_size=args.batch_size,
            data_dir=args.data_dir, seed=args.seed,
            val_fraction=args.val_fraction)
    class_counts_list = get_client_class_counts(
        dataset_name=args.dataset, num_clients=args.num_clients,
        alpha=args.delta, data_dir=args.data_dir, seed=args.seed)

    global_model = get_model(args.dataset, num_classes).to(device)
    global_params = copy.deepcopy(global_model.state_dict())

    all_R2 = []

    for rnd in range(1, args.probe_rounds + 1):
        round_params = []
        round_protos = []
        client_sample_counts = [sum(cc.values()) for cc in class_counts_list]

        for k in range(args.num_clients):
            local_model = copy.deepcopy(global_model)
            local_model.load_state_dict(global_params)
            local_model.to(device)
            local_model.train()
            optimizer = torch.optim.SGD(local_model.parameters(), lr=args.lr,
                                        momentum=0.9, weight_decay=1e-4)
            criterion = torch.nn.CrossEntropyLoss()
            for _ in range(args.local_epochs):
                for x, y in train_loaders[k]:
                    x, y = x.to(device), y.to(device)
                    optimizer.zero_grad()
                    out = local_model(x)
                    loss = criterion(out, y)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(local_model.parameters(),
                                                   max_norm=10.0)
                    optimizer.step()

            stats = compute_local_prototype_stats_v2(
                local_model, train_loaders[k], num_classes, device)
            if rnd >= args.probe_start_round:
                for c, s in stats.items():
                    if s["R"] is not None:
                        all_R2.append(s["R"] ** 2)

            local_protos = {c: s["prototype"] for c, s in stats.items()}
            round_params.append(local_model.state_dict())
            round_protos.append(local_protos)

        new_params, _ = feddap_aggregate(
            client_params=round_params, client_divergences=[0.0] * args.num_clients,
            global_protos={}, all_local_protos=round_protos,
            num_classes=num_classes, client_sample_counts=client_sample_counts)
        global_params = new_params
        global_model.load_state_dict(global_params)
        print(f"[probe] round {rnd}/{args.probe_rounds} done "
              f"({'pooling' if rnd >= args.probe_start_round else 'warmup'})",
              file=sys.stderr)

    all_R2 = np.array(all_R2, dtype=np.float64)
    all_R2 = np.clip(all_R2, 1e-6, 1.0)  # guard against R=0 outliers
    scatter_lambda = float(np.mean(1.0 / all_R2))

    if args.format == "table":
        print(f"delta={args.delta}  n(R^2 samples)={len(all_R2)}  "
              f"R^2 min={all_R2.min():.4f} median={np.median(all_R2):.4f} "
              f"max={all_R2.max():.4f}")
        print(f"recommended scatter_lambda = mean(1/R^2) = {scatter_lambda:.6f}")
    else:
        var_name = f"SCATTER_LAMBDA_{_delta_to_var_name(args.delta)}"
        print(f'{var_name}="{scatter_lambda:.8f}"')


if __name__ == "__main__":
    main()

# File contains AI-generated response based on internal company sources
