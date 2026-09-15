# Per-FedAvg baseline for comparison with FedDAP.
# Per-FedAvg (Fallah et al., "Personalized Federated Learning: A Meta-Learning
# Approach", NeurIPS 2020).
#
# This is a same-protocol re-implementation: the ALGORITHM is from the paper,
# but the code is rewritten from the paper's update rule inside this project's
# own framework (same CNN backbone, same Dirichlet Non-IID partition, same
# get_client_test_loaders local-test protocol). It is NOT copied from any
# official repository. Re-implementing every baseline in one shared framework is
# what makes the Personal(local) comparison against FedDAP fair.
#
# Per-FedAvg is a genuine personalized-FL (pFL) method. Instead of shipping a
# single global model, it meta-learns a global initialization w such that, after
# a FEW local gradient steps on a client's own data, the adapted model performs
# well on that client. The deployed/evaluated model for client k is therefore
# the global initialization AFTER local adaptation, tested on client k's own
# local test set (the same protocol as FedDAP's Personal(local)).
#
# First-order (FO) variant used here (per communication round, per client):
#   Meta-training of the shared initialization w:
#     repeat over local batches (in pairs D, D'):
#       1. inner step : w' = w - inner_lr * grad_{L_D}(w)
#       2. outer grad : g  = grad_{L_{D'}}(w')          (evaluated at w')
#       3. meta update: w <- w - outer_lr * g           (FO: ignore Hessian term)
#   Server averages the clients' updated w (size-weighted, as in FedAvg).
#   Evaluation: adapt w with `adapt_steps` SGD steps on the client's train data,
#   then score the adapted model on the client's local test set.
#
# The FO approximation drops the second-order (Hessian-vector) term of the exact
# Per-FedAvg meta-gradient. It is the standard cheap variant (Per-FedAvg (FO) in
# the paper) and is markedly more stable/faster than the Hessian variant, which
# matters for the GPU sweep. inner_lr (and adapt_steps) MUST be swept and
# selected on the per-client VALIDATION split. This is documented in
# RUN_ON_GPU.md.
#
# Usage:
#   python baselines/perfedavg.py --dataset cifar10 --num_clients 10 \
#     --rounds 200 --alpha 0.1 --local_epochs 2 \
#     --inner_lr 0.01 --outer_lr 0.01 --adapt_steps 5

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
# Per-FedAvg meta-training (first-order)
# -------------------------------------------------------------------------

def _meta_step(model, criterion, x1, y1, x2, y2, inner_lr, outer_lr, device):
    """
    One first-order Per-FedAvg meta update on a pair of batches.

      1. snapshot w0
      2. inner step in place: w' = w0 - inner_lr * grad_{L(x1,y1)}(w0)
      3. outer grad g = grad_{L(x2,y2)}(w')  (first-order meta-gradient)
      4. restore w0, then w0 <- w0 - outer_lr * g
    """
    x1, y1 = x1.to(device), y1.to(device)
    x2, y2 = x2.to(device), y2.to(device)

    # 1. snapshot the current parameters w0
    orig = {n: p.detach().clone() for n, p in model.named_parameters()}

    # 2. inner step: move to w' = w0 - inner_lr * g1 (in place)
    model.zero_grad()
    loss1 = criterion(model(x1), y1)
    loss1.backward()
    with torch.no_grad():
        for _, p in model.named_parameters():
            if p.grad is not None:
                p.sub_(inner_lr * p.grad)

    # 3. outer gradient: g = grad of loss on batch2 evaluated at w'
    model.zero_grad()
    loss2 = criterion(model(x2), y2)
    loss2.backward()
    g2 = {n: p.grad.detach().clone()
          for n, p in model.named_parameters() if p.grad is not None}

    # 4. restore w0 and apply the outer (meta) update
    with torch.no_grad():
        for n, p in model.named_parameters():
            p.copy_(orig[n])
            if n in g2:
                p.sub_(outer_lr * g2[n])
    model.zero_grad()


def perfedavg_local_train(model, loader, local_epochs, inner_lr, outer_lr,
                          device):
    """
    Meta-train the shared initialization on one client for one round using the
    first-order Per-FedAvg update. Batches are consumed in pairs (D, D'); a lone
    trailing batch (odd count) reuses itself for both the inner and outer step.
    """
    model.train()
    criterion = nn.CrossEntropyLoss()
    for _ in range(local_epochs):
        buffer = []
        for x, y in loader:
            buffer.append((x, y))
            if len(buffer) < 2:
                continue
            (x1, y1), (x2, y2) = buffer[0], buffer[1]
            buffer = []
            _meta_step(model, criterion, x1, y1, x2, y2,
                       inner_lr, outer_lr, device)
        if len(buffer) == 1:
            (x1, y1) = buffer[0]
            _meta_step(model, criterion, x1, y1, x1, y1,
                       inner_lr, outer_lr, device)
    return model.state_dict()


def personalize_and_eval(global_model, global_params, train_loader, eval_loader,
                         adapt_steps, inner_lr, device):
    """
    Per-FedAvg deployment/evaluation for one client: start from the shared
    initialization, take `adapt_steps` plain-SGD gradient steps on the client's
    OWN training data, then score the adapted model on the given eval_loader
    (the client's local TEST set for the reported metric, or its local
    VALIDATION set for hyperparameter selection). The adaptation procedure is
    identical either way, so val and test measure the same personalized model.
    """
    m = copy.deepcopy(global_model)
    m.load_state_dict(global_params)
    m.to(device)
    m.train()
    # Plain SGD (no momentum) for the few-shot adaptation, matching the inner
    # adaptation assumed by the meta-objective.
    optimizer = torch.optim.SGD(m.parameters(), lr=inner_lr)
    criterion = nn.CrossEntropyLoss()

    steps = 0
    done = False
    while not done:
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(m(x), y)
            loss.backward()
            optimizer.step()
            steps += 1
            if steps >= adapt_steps:
                done = True
                break
        if len(train_loader) == 0:
            break

    return evaluate(m, eval_loader, device)


def evaluate_personalized(global_model, global_params, train_loaders,
                          eval_loaders, adapt_steps, inner_lr, device):
    """
    pFL metric for Per-FedAvg: for each client, adapt the shared initialization
    on its own train data (`adapt_steps` steps), evaluate on the given
    eval_loader (local test set = reported Personal(local); local val set =
    selection metric), then average across clients. Same protocol as FedDAP's
    Personal(local).
    """
    accs = []
    for train_loader, eval_loader in zip(train_loaders, eval_loaders):
        accs.append(personalize_and_eval(
            global_model, global_params, train_loader, eval_loader,
            adapt_steps, inner_lr, device))
    return float(np.mean(accs))


# -------------------------------------------------------------------------
# Main
# -------------------------------------------------------------------------

def main(args):
    # GPU-first device selection (see resolve_device). The same script runs
    # unchanged on a GPU host and on a CPU-only machine.
    device = resolve_device(args.device)
    os.makedirs(args.results_dir, exist_ok=True)

    print(f"[Per-FedAvg] Device: {device}"
          + (f" ({torch.cuda.get_device_name(0)})"
             if device.type == "cuda" else ""))
    print(f"[Per-FedAvg] Dataset: {args.dataset} | Clients: {args.num_clients} "
          f"| Rounds: {args.rounds} | alpha={args.alpha} | "
          f"inner_lr={args.inner_lr} | outer_lr={args.outer_lr} | "
          f"adapt_steps={args.adapt_steps} | val_fraction={args.val_fraction}")

    # Per-client train / validation loaders. Meta-training uses the reduced
    # train split; the held-out validation split (disjoint from train and from
    # the local test set) drives hyperparameter SELECTION (inner_lr/adapt_steps).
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

    #   global_acc         : shared initialization on the balanced global test
    #                        set (NOT the deployed model; reported for reference)
    #   personal_acc_local : per-client adapted models on their own local TEST
    #                        sets, averaged (MAIN pFL metric; REPORTED number)
    #   personal_acc_val   : per-client adapted models on their own local
    #                        VALIDATION sets, averaged (used ONLY to select
    #                        inner_lr / adapt_steps)
    history = {"round": [], "global_acc": [],
               "personal_acc_local": [], "personal_acc_val": []}
    t_start = time.time()

    for rnd in range(1, args.rounds + 1):
        round_params = []
        for k in range(args.num_clients):
            local_model = copy.deepcopy(global_model)
            local_model.load_state_dict(global_params)
            local_model.to(device)
            lp = perfedavg_local_train(
                local_model, train_loaders[k], args.local_epochs,
                args.inner_lr, args.outer_lr, device)
            round_params.append(lp)

        # Server averages the meta-updated initializations (size-weighted).
        global_params = fedavg_aggregate(round_params, client_sizes)
        global_model.load_state_dict(global_params)

        if rnd % args.eval_every == 0 or rnd == args.rounds:
            acc = evaluate(global_model, test_loader, device)
            personal_local = evaluate_personalized(
                global_model, global_params, train_loaders,
                client_test_loaders, args.adapt_steps, args.inner_lr, device)
            personal_val = evaluate_personalized(
                global_model, global_params, train_loaders,
                val_loaders, args.adapt_steps, args.inner_lr, device)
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
        f"perfedavg_{args.dataset}_n{args.num_clients}_a{args.alpha}_history.json"
    )
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nPer-FedAvg done. Final Global Acc: "
          f"{history['global_acc'][-1]:.2f}%")
    print(f"Final Personal Acc (local): "
          f"{history['personal_acc_local'][-1]:.2f}%")
    print(f"Final Personal Acc (val):   "
          f"{history['personal_acc_val'][-1]:.2f}%")
    print(f"Saved: {hist_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Per-FedAvg (FO) pFL baseline")
    parser.add_argument("--dataset", type=str, default="cifar10")
    parser.add_argument("--num_clients", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--local_epochs", type=int, default=2)
    parser.add_argument("--inner_lr", type=float, default=0.01,
                        help="Per-FedAvg inner-loop (adaptation) step size; also "
                             "used for the few-shot adaptation at evaluation. "
                             "Sweep this and select on the validation split.")
    parser.add_argument("--outer_lr", type=float, default=0.01,
                        help="Per-FedAvg outer-loop (meta) step size")
    parser.add_argument("--adapt_steps", type=int, default=5,
                        help="Number of SGD adaptation steps applied to the "
                             "shared initialization before local evaluation")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--val_fraction", type=float, default=0.2,
                        help="Fraction of each client's training data held out "
                             "as a local validation set for hyperparameter "
                             "selection (disjoint from train and local test)")
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--results_dir", type=str, default="./results/perfedavg")
    parser.add_argument("--eval_every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto",
                        choices=["auto", "cuda", "cpu"],
                        help="Compute device policy: auto prefers GPU and falls "
                             "back to CPU; cuda forces GPU (errors if none); cpu "
                             "forces CPU")
    args = parser.parse_args()
    main(args)
