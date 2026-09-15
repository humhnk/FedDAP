# Ditto baseline for comparison with FedDAP.
# Ditto (Li et al., "Ditto: Fair and Robust Federated Learning Through
# Personalization", ICML 2021).
#
# Ditto is a genuine personalized-FL (pFL) method, so unlike FedAvg it produces
# a per-client personalized model that is evaluated on that client's own local
# test set (the same protocol as FedDAP's main metric). It is therefore a real
# same-protocol competitor, not just a "no personalization" floor.
#
# This is a same-protocol re-implementation from the paper's update rule inside
# this project's framework (same backbone, same Dirichlet Non-IID partition,
# same per-client local-test protocol). It is NOT copied from any official
# repository. The proximal strength lambda MUST be swept and selected on the
# per-client VALIDATION split (see --ditto_lambda and RUN_ON_GPU.md).
#
# Algorithm (per communication round):
#   1. Global model w is trained exactly like FedAvg: each client trains a local
#      copy of w on its data by plain SGD, the server averages the copies
#      (size-weighted) to produce the next w.
#   2. Each client ALSO maintains a persistent personalized model v_k. After the
#      global step, v_k is updated by minimizing the local loss plus a proximal
#      term (lambda/2) * ||v_k - w||^2 that pulls v_k toward the fresh global w.
#      v_k is what is deployed to (and evaluated on) client k.
#
# The proximal strength lambda trades off personalization vs. global sharing:
#   lambda -> 0    : v_k becomes a purely local model (no global knowledge)
#   lambda -> large: v_k is pulled to the global model (recovers FedAvg)
#
# Usage:
#   python baselines/ditto.py --dataset cifar10 --num_clients 10 \
#     --rounds 200 --alpha 0.1 --local_epochs 2 --lr 0.01 --ditto_lambda 1.0

import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset import (
    get_client_train_val_loaders,
    get_client_class_counts,
    get_client_test_loaders,
)
from models.cnn import get_model


# -------------------------------------------------------------------------
# Device handling (GPU first)
# -------------------------------------------------------------------------

def resolve_device(pref: str = "auto") -> torch.device:
    """
    Resolve the compute device with a GPU-first policy.

    pref = "auto" (default) picks CUDA when available and otherwise falls back
    to CPU. pref = "cuda" forces CUDA (and errors out if no GPU is visible, so a
    misconfigured GPU host fails loudly instead of silently running on CPU).
    pref = "cpu" forces CPU. When CUDA is selected, cudnn.benchmark is enabled
    to autotune convolution kernels for the fixed input sizes used here.
    """
    if pref == "cpu":
        return torch.device("cpu")
    if pref == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested but no CUDA GPU is "
                               "visible to PyTorch.")
        torch.backends.cudnn.benchmark = True
        return torch.device("cuda")
    # auto: prefer GPU, fall back to CPU
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        return torch.device("cuda")
    return torch.device("cpu")


# -------------------------------------------------------------------------
# Utilities
# -------------------------------------------------------------------------

def evaluate(model: nn.Module, loader, device: torch.device) -> float:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(dim=1)
            correct += (pred == y).sum().item()
            total += len(y)
    return 100.0 * correct / max(total, 1)


def evaluate_personalized(personal_models, loaders, device):
    """
    Evaluate each client's personalized model v_k on that client's OWN loader
    (local test set for the reported metric, or local validation set for
    hyperparameter selection), then average across clients. Same protocol as
    FedDAP's Personal(local).
    """
    accs = []
    for model, loader in zip(personal_models, loaders):
        accs.append(evaluate(model, loader, device))
    return float(np.mean(accs))


def fedavg_local_train(model, loader, local_epochs, lr, device):
    """Plain SGD local training for the global (shared) model, as in FedAvg."""
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9,
                                weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    for _ in range(local_epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
    return model.state_dict()


def ditto_personal_train(personal_model, global_params, loader, local_epochs,
                         lr, ditto_lambda, device):
    """
    Update a client's personalized model v_k by minimizing the local loss plus
    the Ditto proximal term (lambda/2) * ||v_k - w||^2, where w is the current
    global model (held fixed here). The proximal gradient lambda * (v_k - w) is
    added manually so that v_k is pulled toward the global model.
    """
    global_tensors = {k: v.detach().to(device) for k, v in global_params.items()}

    personal_model.train()
    optimizer = torch.optim.SGD(personal_model.parameters(), lr=lr,
                                momentum=0.9, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    for _ in range(local_epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = personal_model(x)
            loss = criterion(out, y)
            loss.backward()
            # Add the Ditto proximal gradient: lambda * (v_k - w) on each param.
            with torch.no_grad():
                for name, p in personal_model.named_parameters():
                    if name in global_tensors and p.grad is not None:
                        p.grad.add_(ditto_lambda * (p.data - global_tensors[name]))
            torch.nn.utils.clip_grad_norm_(personal_model.parameters(), max_norm=5.0)
            optimizer.step()
    return personal_model


def fedavg_aggregate(client_params, client_sizes):
    """Weighted average proportional to dataset size (standard FedAvg)."""
    total = sum(client_sizes)
    weights = [s / total for s in client_sizes]
    new_params = {}
    for key in client_params[0].keys():
        stacked = torch.stack([client_params[k][key].float()
                               for k in range(len(client_params))])
        w = torch.tensor(weights, dtype=torch.float32).view(
            len(client_params), *([1] * (stacked.dim() - 1)))
        new_params[key] = (stacked * w).sum(dim=0)
    return new_params


# -------------------------------------------------------------------------
# Main
# -------------------------------------------------------------------------

def main(args):
    # GPU-first device selection (see resolve_device). The same script runs
    # unchanged on a GPU host and on a CPU-only machine.
    device = resolve_device(args.device)
    os.makedirs(args.results_dir, exist_ok=True)

    print(f"[Ditto] Device: {device}"
          + (f" ({torch.cuda.get_device_name(0)})"
             if device.type == "cuda" else ""))
    print(f"[Ditto] Dataset: {args.dataset} | Clients: {args.num_clients} | "
          f"Rounds: {args.rounds} | alpha={args.alpha} | "
          f"lambda={args.ditto_lambda} | val_fraction={args.val_fraction}")

    # Per-client train / validation loaders. Training uses the reduced train
    # split; the held-out validation split (disjoint from train and from the
    # local test set) is what drives hyperparameter SELECTION (lambda).
    train_loaders, val_loaders, test_loader, num_classes = \
        get_client_train_val_loaders(
            dataset_name=args.dataset,
            num_clients=args.num_clients,
            alpha=args.alpha,
            batch_size=args.batch_size,
            data_dir=args.data_dir,
            seed=args.seed,
            val_fraction=args.val_fraction,
        )
    class_counts_list = get_client_class_counts(
        dataset_name=args.dataset,
        num_clients=args.num_clients,
        alpha=args.alpha,
        data_dir=args.data_dir,
        seed=args.seed,
    )
    client_sizes = [sum(cc.values()) for cc in class_counts_list]
    print(f"Train samples per client: "
          f"{[len(ld.dataset) for ld in train_loaders]}")
    print(f"Val samples per client:   "
          f"{[len(ld.dataset) for ld in val_loaders]}")

    # Per-client local test loaders (same protocol as FedDAP's main metric).
    client_test_loaders, _ = get_client_test_loaders(
        dataset_name=args.dataset,
        num_clients=args.num_clients,
        alpha=args.alpha,
        batch_size=256,
        data_dir=args.data_dir,
        seed=args.seed,
    )
    print(f"Local test samples per client: "
          f"{[len(ld.dataset) for ld in client_test_loaders]}")

    global_model = get_model(args.dataset, num_classes).to(device)
    global_params = copy.deepcopy(global_model.state_dict())

    # Persistent per-client personalized models v_k (initialized from the global
    # model). These are the models that get personalized and evaluated locally.
    personal_models = []
    for _ in range(args.num_clients):
        m = get_model(args.dataset, num_classes).to(device)
        m.load_state_dict(copy.deepcopy(global_params))
        personal_models.append(m)

    #   global_acc         : shared global model on the balanced global test set
    #   personal_acc_local : per-client v_k on their own local TEST sets,
    #                        averaged (MAIN pFL metric; REPORTED number)
    #   personal_acc_val   : per-client v_k on their own local VALIDATION sets,
    #                        averaged (used ONLY to select lambda)
    history = {"round": [], "global_acc": [],
               "personal_acc_local": [], "personal_acc_val": []}
    t_start = time.time()

    for rnd in range(1, args.rounds + 1):
        round_params = []

        for k in range(args.num_clients):
            # --- Global (shared) model step: plain FedAvg local training ---
            local_model = copy.deepcopy(global_model)
            local_model.load_state_dict(global_params)
            local_model.to(device)
            lp = fedavg_local_train(local_model, train_loaders[k],
                                    args.local_epochs, args.lr, device)
            round_params.append(lp)

            # --- Personalized model step: local loss + proximal to global w ---
            personal_models[k] = ditto_personal_train(
                personal_models[k], global_params, train_loaders[k],
                args.local_epochs, args.lr, args.ditto_lambda, device)

        # Aggregate the shared global model (standard FedAvg).
        global_params = fedavg_aggregate(round_params, client_sizes)
        global_model.load_state_dict(global_params)

        if rnd % args.eval_every == 0 or rnd == args.rounds:
            acc = evaluate(global_model, test_loader, device)
            personal_local = evaluate_personalized(
                personal_models, client_test_loaders, device)
            personal_val = evaluate_personalized(
                personal_models, val_loaders, device)
            fresh_eval = True
        else:
            acc = history["global_acc"][-1] if history["global_acc"] else 0.0
            personal_local = (history["personal_acc_local"][-1]
                              if history["personal_acc_local"] else 0.0)
            personal_val = (history["personal_acc_val"][-1]
                            if history["personal_acc_val"] else 0.0)
            fresh_eval = False

        elapsed = time.time() - t_start
        tag = f"{acc:.2f}%" if fresh_eval else f"~{acc:.2f}%"
        local_tag = (f"{personal_local:.2f}%" if fresh_eval
                     else f"~{personal_local:.2f}%")
        val_tag = (f"{personal_val:.2f}%" if fresh_eval
                   else f"~{personal_val:.2f}%")
        print(f"Round {rnd:3d}/{args.rounds} | Global Acc: {tag} | "
              f"Personal(local): {local_tag} | Val: {val_tag} | "
              f"Elapsed: {elapsed:.1f}s", flush=True)

        history["round"].append(rnd)
        history["global_acc"].append(acc)
        history["personal_acc_local"].append(personal_local)
        history["personal_acc_val"].append(personal_val)

        if rnd % 10 == 0:
            partial = os.path.join(args.results_dir, "partial_history.json")
            with open(partial, "w") as f:
                json.dump(history, f, indent=2)

    hist_path = os.path.join(
        args.results_dir,
        f"ditto_{args.dataset}_n{args.num_clients}_a{args.alpha}_history.json"
    )
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nDitto done. Final Global Acc: {history['global_acc'][-1]:.2f}%")
    print(f"Final Personal Acc (local): "
          f"{history['personal_acc_local'][-1]:.2f}%")
    print(f"Final Personal Acc (val):   "
          f"{history['personal_acc_val'][-1]:.2f}%")
    print(f"Saved: {hist_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ditto pFL baseline")
    parser.add_argument("--dataset", type=str, default="cifar10")
    parser.add_argument("--num_clients", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--local_epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--ditto_lambda", type=float, default=1.0,
                        help="Ditto proximal strength: pull of v_k toward the "
                             "global model (0 = purely local, large = FedAvg). "
                             "Sweep this and select on the validation split.")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--val_fraction", type=float, default=0.2,
                        help="Fraction of each client's training data held out "
                             "as a local validation set for hyperparameter "
                             "selection (disjoint from train and local test)")
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--results_dir", type=str, default="./results/ditto")
    parser.add_argument("--eval_every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto",
                        choices=["auto", "cuda", "cpu"],
                        help="Compute device policy: auto prefers GPU and falls "
                             "back to CPU; cuda forces GPU (errors if none); cpu "
                             "forces CPU")
    args = parser.parse_args()
    main(args)
