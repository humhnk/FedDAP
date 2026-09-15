# APFL baseline for comparison with FedDAP.
# APFL (Deng, Kamani, and Mahdavi, "Adaptive Personalized Federated
# Learning", 2020).
#
# APFL shares FedDAP's personalization CARRIER: the deployed personalized
# model is a convex combination of a local model and the global model,
#   theta_k^pers = alpha_k * theta_k^local + (1 - alpha_k) * theta_global .
# The two methods differ entirely in HOW alpha_k is obtained. FedDAP computes
# a closed-form, tuning-free alpha_k from bias/variance prototype statistics
# (see strategy/feddap.py). APFL instead treats alpha_k as a per-client
# LEARNABLE scalar and updates it with online gradient descent on the
# client's own local loss, using the analytic gradient of the mixed model's
# loss with respect to alpha. This makes APFL the direct "online-learned
# alpha" counterpart to FedDAP's "closed-form alpha" in the same
# local-global-interpolation family, which is why this project's paper draft
# singles it out for direct comparison alongside FedProto.
#
# This is a same-protocol re-implementation from the paper's update rule
# inside this project's framework (same backbone, same Dirichlet Non-IID
# partition, same per-client local-test protocol). It is NOT copied from any
# official repository. The alpha learning rate eta_alpha is fixed to the
# paper's reported default order of magnitude (eta_alpha=0.1) and is used
# UNCHANGED across every dataset and heterogeneity level, per this project's
# stated hyperparameter policy for FedProto/APFL: use published recommended
# defaults, do NOT sweep them on the validation split.
#
# Algorithm (per communication round, per client k):
#   1. Global (shared) model step: identical to plain FedAvg -- start a local
#      copy from the current global weights w, run local SGD on the client's
#      data, producing an updated local copy w_k. The server aggregates the
#      w_k's with standard sample-count weights, exactly like FedAvg/Ditto.
#   2. Local personalized model step: the client also maintains a persistent
#      local model v_k. It is updated by local SGD on the MIXED prediction
#          f_mix(x) = alpha_k * v_k(x) + (1 - alpha_k) * w_k(x)
#      i.e. the cross-entropy loss is computed on the convex combination of
#      the two models' logits, and gradients flow into v_k's parameters only
#      (w_k is treated as a fixed teacher signal for this step, mirroring the
#      original paper's block-coordinate update: v_k is the only weight
#      updated by this step; w is updated only by step 1).
#   3. Alpha update: after the mixed-loss backward pass, alpha_k is updated by
#      one step of gradient descent on the SAME mixed loss with respect to
#      alpha_k itself:
#          alpha_k <- alpha_k - eta_alpha * dL_mix/dalpha_k
#      where dL_mix/dalpha_k is obtained autograd-style from the same forward
#      pass (alpha_k enters the computational graph as a leaf scalar
#      requiring grad), then clipped to [0, 1] to stay a valid convex-mixing
#      coefficient. alpha_k persists across rounds for client k, exactly the
#      APFL "adaptive" mechanism, in contrast to FedDAP's alpha_k which is
#      RECOMPUTED from bias/variance statistics every round with no memory.
#
# Deployment / evaluation: client k's mixed model
#   f_mix(x) = alpha_k * v_k(x) + (1 - alpha_k) * w(x)
# (using the CURRENT global w after this round's aggregation), scored on the
# client's own local test set -- Personal(local), the same protocol as
# FedDAP, Ditto, Per-FedAvg, and FedProto. "Global Acc" reports the shared
# aggregated model w alone (the FedAvg-style component), for parity with the
# other baselines' global-model column.
#
# Usage:
#   python baselines/apfl.py --dataset cifar10 --num_clients 10 \
#     --rounds 200 --alpha 0.1 --local_epochs 2 --lr 0.01 --eta_alpha 0.1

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


def evaluate_mixed(local_model, global_model, alpha, loader, device):
    """
    Score the APFL mixed model f_mix(x) = alpha*v_k(x) + (1-alpha)*w(x) on the
    given loader. alpha is a plain float here (evaluation does not need grad).
    """
    local_model.eval()
    global_model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = alpha * local_model(x) + (1.0 - alpha) * global_model(x)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += len(y)
    return 100.0 * correct / max(total, 1)


def evaluate_personalized_mixed(local_models, global_model, alphas, loaders,
                                device):
    """
    Per-client APFL mixed-model accuracy on that client's OWN loader (local
    test set for the reported metric, or local validation set), averaged
    across clients. Same protocol as FedDAP's Personal(local).
    """
    accs = []
    for local_model, alpha, loader in zip(local_models, alphas, loaders):
        accs.append(evaluate_mixed(local_model, global_model, alpha, loader,
                                   device))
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


def apfl_personal_train(local_model, global_model, alpha, loader,
                        local_epochs, lr, eta_alpha, device):
    """
    Update client k's persistent local model v_k AND its scalar alpha_k for
    one communication round.

    global_model is used as a FIXED teacher this round (its parameters are
    frozen for this step; only v_k and alpha_k receive gradient updates).
    alpha_k is a plain Python float carried across rounds; each step it is
    wrapped as a leaf tensor with requires_grad=True so autograd gives the
    exact gradient of the mixed cross-entropy loss with respect to alpha,
    then the updated float is unwrapped and clipped back into [0, 1].

    Returns
    -------
    local_model : the client's updated persistent local model (in place)
    alpha       : the updated scalar alpha_k (python float, clipped to [0,1])
    """
    local_model.train()
    global_model.eval()  # frozen teacher this round
    optimizer = torch.optim.SGD(local_model.parameters(), lr=lr, momentum=0.9,
                                weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    for _ in range(local_epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)

            alpha_t = torch.tensor(alpha, device=device, requires_grad=True)

            with torch.no_grad():
                global_logits = global_model(x)  # frozen teacher, no grad path
            local_logits = local_model(x)
            mixed_logits = alpha_t * local_logits + (1.0 - alpha_t) * global_logits
            loss = criterion(mixed_logits, y)

            optimizer.zero_grad()
            loss.backward()
            # v_k parameter step (global_model got no gradient: its logits
            # were computed under no_grad, so only local_model.parameters()
            # and alpha_t are in the graph).
            torch.nn.utils.clip_grad_norm_(local_model.parameters(), max_norm=5.0)
            optimizer.step()

            # Manual alpha step: alpha_t.grad holds dL/dalpha from this batch.
            if alpha_t.grad is not None:
                alpha = alpha - eta_alpha * float(alpha_t.grad.item())
                alpha = min(max(alpha, 0.0), 1.0)

    return local_model, alpha


# -------------------------------------------------------------------------
# Main
# -------------------------------------------------------------------------

def main(args):
    device = resolve_device(args.device)
    os.makedirs(args.results_dir, exist_ok=True)

    print(f"[APFL] Device: {device}"
          + (f" ({torch.cuda.get_device_name(0)})"
             if device.type == "cuda" else ""))
    print(f"[APFL] Dataset: {args.dataset} | Clients: {args.num_clients} | "
          f"Rounds: {args.rounds} | alpha(Dirichlet)={args.alpha} | "
          f"eta_alpha={args.eta_alpha} (fixed, not tuned) | "
          f"alpha_init={args.alpha_init} | val_fraction={args.val_fraction}")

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

    # Persistent per-client local models v_k, initialized from the global
    # model (same start as Ditto's personal models, for a fair comparison).
    local_models = []
    for _ in range(args.num_clients):
        m = get_model(args.dataset, num_classes).to(device)
        m.load_state_dict(copy.deepcopy(global_params))
        local_models.append(m)

    # Persistent per-client scalar alpha_k, all starting at the same
    # no-prior-preference initial value (0.5 by default).
    alphas = [args.alpha_init for _ in range(args.num_clients)]

    #   global_acc         : the shared aggregated model w on the balanced
    #                        global test set (FedAvg-style component only)
    #   personal_acc_local : per-client APFL MIXED model on its own local TEST
    #                        set, averaged (MAIN pFL metric; REPORTED number)
    #   personal_acc_val   : per-client APFL MIXED model on its own local
    #                        VALIDATION set, averaged (kept for history-format
    #                        parity; NOT used to select eta_alpha, which is
    #                        fixed by policy)
    #   mean_alpha          : mean of the learned alpha_k across clients this
    #                        round (diagnostic, mirrors FedDAP's mean_alpha)
    history = {"round": [], "global_acc": [],
               "personal_acc_local": [], "personal_acc_val": [],
               "mean_alpha": []}
    t_start = time.time()

    for rnd in range(1, args.rounds + 1):
        round_params = []

        for k in range(args.num_clients):
            # --- Global (shared) model step: plain FedAvg local training ---
            local_copy = copy.deepcopy(global_model)
            local_copy.load_state_dict(global_params)
            local_copy.to(device)
            lp = fedavg_local_train(local_copy, train_loaders[k],
                                    args.local_epochs, args.lr, device)
            round_params.append(lp)

            # --- Personalized model + alpha step: mixed loss vs frozen w ---
            local_models[k].to(device)
            local_models[k], alphas[k] = apfl_personal_train(
                local_models[k], global_model, alphas[k], train_loaders[k],
                args.local_epochs, args.lr, args.eta_alpha, device)

        # Aggregate the shared global model (standard FedAvg).
        global_params = fedavg_aggregate(round_params, client_sizes)
        global_model.load_state_dict(global_params)

        if rnd % args.eval_every == 0 or rnd == args.rounds:
            acc = evaluate(global_model, test_loader, device)
            personal_local = evaluate_personalized_mixed(
                local_models, global_model, alphas, client_test_loaders,
                device)
            personal_val = evaluate_personalized_mixed(
                local_models, global_model, alphas, val_loaders, device)
            fresh_eval = True
        else:
            acc = history["global_acc"][-1] if history["global_acc"] else 0.0
            personal_local = (history["personal_acc_local"][-1]
                              if history["personal_acc_local"] else 0.0)
            personal_val = (history["personal_acc_val"][-1]
                            if history["personal_acc_val"] else 0.0)
            fresh_eval = False

        mean_alpha = float(np.mean(alphas))

        elapsed = time.time() - t_start
        tag = f"{acc:.2f}%" if fresh_eval else f"~{acc:.2f}%"
        local_tag = (f"{personal_local:.2f}%" if fresh_eval
                     else f"~{personal_local:.2f}%")
        val_tag = (f"{personal_val:.2f}%" if fresh_eval
                   else f"~{personal_val:.2f}%")
        print(f"Round {rnd:3d}/{args.rounds} | Global Acc: {tag} | "
              f"Personal(local): {local_tag} | Val: {val_tag} | "
              f"mean_alpha: {mean_alpha:.3f} | Elapsed: {elapsed:.1f}s",
              flush=True)

        history["round"].append(rnd)
        history["global_acc"].append(acc)
        history["personal_acc_local"].append(personal_local)
        history["personal_acc_val"].append(personal_val)
        history["mean_alpha"].append(mean_alpha)

        if rnd % 10 == 0:
            partial = os.path.join(args.results_dir, "partial_history.json")
            with open(partial, "w") as f:
                json.dump(history, f, indent=2)

    hist_path = os.path.join(
        args.results_dir,
        f"apfl_{args.dataset}_n{args.num_clients}_a{args.alpha}_history.json"
    )
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nAPFL done. Final Global Acc: {history['global_acc'][-1]:.2f}%")
    print(f"Final Personal Acc (local): "
          f"{history['personal_acc_local'][-1]:.2f}%")
    print(f"Final Personal Acc (val):   "
          f"{history['personal_acc_val'][-1]:.2f}%")
    print(f"Final mean_alpha: {history['mean_alpha'][-1]:.3f}")
    print(f"Saved: {hist_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="APFL pFL baseline")
    parser.add_argument("--dataset", type=str, default="cifar10")
    parser.add_argument("--num_clients", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--alpha", type=float, default=0.1,
                        help="Dirichlet concentration parameter for the "
                             "Non-IID partition (NOT the APFL mixing "
                             "coefficient; that per-client scalar is "
                             "--alpha_init / the learned alpha_k).")
    parser.add_argument("--local_epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--eta_alpha", type=float, default=0.1,
                        help="Online gradient-descent learning rate for the "
                             "per-client APFL mixing coefficient alpha_k. "
                             "Fixed to the published recommended default and "
                             "held UNCHANGED across every dataset and "
                             "heterogeneity level (not swept on validation), "
                             "per this project's baseline hyperparameter "
                             "policy for FedProto/APFL.")
    parser.add_argument("--alpha_init", type=float, default=0.5,
                        help="Initial value of each client's learnable "
                             "mixing coefficient alpha_k (no prior "
                             "preference between local and global).")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--val_fraction", type=float, default=0.2,
                        help="Fraction of each client's training data held out "
                             "as a local validation set (disjoint from train "
                             "and local test); kept for history-format parity "
                             "with the other baselines.")
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--results_dir", type=str, default="./results/apfl")
    parser.add_argument("--eval_every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto",
                        choices=["auto", "cuda", "cpu"],
                        help="Compute device policy: auto prefers GPU and falls "
                             "back to CPU; cuda forces GPU (errors if none); cpu "
                             "forces CPU")
    args = parser.parse_args()
    main(args)

# File contains AI-generated response based on internal company sources
