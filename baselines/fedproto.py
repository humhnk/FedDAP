# FedProto baseline for comparison with FedDAP.
# FedProto (Tan et al., "FedProto: Federated Prototype Learning across
# Heterogeneous Clients", AAAI 2022).
#
# FedProto is a genuine personalized-FL (pFL) method that does NOT aggregate
# model PARAMETERS at all. Each client keeps its own persistent local model
# across communication rounds; the only information exchanged with the server
# is compact per-class prototype vectors (class-mean feature embeddings). The
# server averages the uploaded local prototypes (sample-count weighted) into
# global prototypes and broadcasts them back; each client then regularizes its
# local training so that same-class features stay close to the corresponding
# global prototype. FedDAP and FedProto both use class prototypes, but FedProto
# uses them as a training-time regularizer on a fully local model, whereas
# FedDAP uses prototype DIVERGENCE as a bias proxy inside a closed-form
# model-interpolation coefficient while still aggregating a shared backbone.
# This makes FedProto one of the two baselines this project's paper draft
# singles out for direct comparison (the other being APFL).
#
# This is a same-protocol re-implementation from the paper's update rule inside
# this project's framework (same backbone, same Dirichlet Non-IID partition,
# same per-client local-test protocol). It is NOT copied from any official
# repository. The prototype regularization weight lambda_proto is fixed to the
# paper's reported default order of magnitude (lambda_proto=1.0) and is used
# UNCHANGED across every dataset and every heterogeneity level, per this
# project's stated hyperparameter policy for FedProto and APFL: use published
# recommended defaults, do NOT sweep them on the validation split (unlike
# Ditto's ditto_lambda and Per-FedAvg's inner_lr, which ARE swept and selected).
#
# Algorithm (per communication round):
#   1. Each client trains its OWN persistent local model w_k by minimizing
#        L_k = CE(w_k) + lambda_proto * mean_i || f_k(x_i) - q^{y_i} ||_2^2
#      where f_k(x_i) is the (L2-normalized) feature embedding of sample i and
#      q^{y_i} is the CURRENT global prototype for that sample's class, held
#      fixed during the local epoch. On round 1 (no global prototype exists
#      yet), the regularizer is simply skipped for every class (CE-only
#      warm-up), which is the natural degenerate case of the rule above.
#   2. After local training, each client recomputes its local prototypes
#      (per-class L2-normalized mean feature embeddings) and reports them to
#      the server together with its per-class sample counts.
#   3. Server aggregates: q^c = sum_k n_{k,c} * p_k^c / sum_k n_{k,c} for every
#      class c seen by at least one client this round; classes unseen this
#      round keep their previous global-prototype value (no model parameters
#      are touched by this step).
#   4. There is NO model-parameter aggregation of any kind: w_k persists
#      across rounds for client k and is never averaged with any other
#      client's model.
#
# Deployment / evaluation: client k's own persistent model w_k, evaluated on
# its own local test set -- Personal(local), the same protocol as FedDAP,
# Ditto, and Per-FedAvg. FedProto has no single shared "global model" by
# design. As a reference number only (explicitly NOT a claim that FedProto
# produces or needs a global model), this script reports "global_acc" as the
# sample-count-weighted average of every client's own persistent local model
# scored on the shared BALANCED global test set -- a purely diagnostic measure
# of how well the local models generalize off their own distribution.
#
# Usage:
#   python baselines/fedproto.py --dataset cifar10 --num_clients 10 \
#     --rounds 200 --alpha 0.1 --local_epochs 2 --lr 0.01 --lambda_proto 1.0

import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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
    Evaluate each client's own persistent local model on that client's OWN
    loader (local test set for the reported metric, or local validation set
    for hyperparameter bookkeeping), then average across clients. Same
    protocol as FedDAP's Personal(local).
    """
    accs = []
    for model, loader in zip(personal_models, loaders):
        accs.append(evaluate(model, loader, device))
    return float(np.mean(accs))


def evaluate_global_reference(personal_models, client_sizes, test_loader,
                              device):
    """
    Diagnostic-only reference number: sample-count-weighted average of every
    client's own persistent local model scored on the shared BALANCED global
    test set. FedProto has no aggregated shared model, so this is NOT the
    method's deployed model; it exists only so the results table has a
    "Global Acc" column comparable in spirit to the other baselines' number.
    """
    total = sum(client_sizes)
    weights = [s / total for s in client_sizes]
    accs = [evaluate(m, test_loader, device) for m in personal_models]
    return float(np.dot(accs, weights))


def compute_local_prototypes(model: nn.Module, loader, num_classes: int,
                              device: torch.device):
    """
    Per-class L2-normalized mean feature embedding, computed on the client's
    own local data with the client's OWN (persistent) model. Mirrors
    strategy/feddap.py's compute_local_prototypes but is kept self-contained
    here so this baseline has no dependency on the FedDAP-specific strategy
    module.
    """
    model.eval()
    class_feats = {}
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            feats = model.extract_features(x)  # (B, D), L2-normalized
            for label, feat in zip(y.tolist(), feats):
                class_feats.setdefault(label, []).append(feat.cpu())

    proto_dict = {}
    for c, feat_list in class_feats.items():
        stacked = torch.stack(feat_list, dim=0)
        proto = stacked.mean(dim=0)
        proto_dict[c] = F.normalize(proto, dim=0)
    return proto_dict


def aggregate_prototypes(local_protos_list, class_counts_list, global_protos):
    """
    Sample-count-weighted average of the local prototypes reported this round.
    Classes absent from every client this round keep their previous global
    value untouched (no model parameters are involved in this step).
    """
    proto_sum = {}
    weight_sum = {}
    for protos, counts in zip(local_protos_list, class_counts_list):
        for c, p in protos.items():
            n_c = counts.get(c, 0)
            if n_c <= 0:
                continue
            if c not in proto_sum:
                proto_sum[c] = torch.zeros_like(p)
                weight_sum[c] = 0.0
            proto_sum[c] = proto_sum[c] + n_c * p
            weight_sum[c] += n_c

    new_global = dict(global_protos)  # keep stale entries for unseen classes
    for c, s in proto_sum.items():
        new_global[c] = F.normalize(s / max(weight_sum[c], 1e-8), dim=0)
    return new_global


def fedproto_local_train(model, loader, local_epochs, lr, lambda_proto,
                         global_protos, device):
    """
    Train ONE client's own persistent local model for one communication round:
    cross-entropy plus a prototype-alignment regularizer that pulls each
    sample's feature toward the current global prototype of its own class.
    global_protos may be empty on round 1 (regularizer skipped that round).
    """
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9,
                                weight_decay=1e-4)
    ce = nn.CrossEntropyLoss()
    proto_tensors = {c: p.detach().to(device) for c, p in global_protos.items()}

    for _ in range(local_epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()

            # Single encoder pass feeds both the classifier (unnormalized
            # features, matching how the model is normally trained/evaluated
            # via forward()) and the prototype regularizer (L2-normalized
            # features, matching compute_local_prototypes / the uploaded
            # prototypes so the regularizer compares like with like).
            feat = model.encoder(x)
            out = model.classifier(feat)
            loss = ce(out, y)

            if proto_tensors:
                feat_n = F.normalize(feat, dim=1)
                reg_terms = []
                for c in torch.unique(y).tolist():
                    if c in proto_tensors:
                        mask = (y == c)
                        diff = feat_n[mask] - proto_tensors[c].unsqueeze(0)
                        reg_terms.append((diff ** 2).sum(dim=1).mean())
                if reg_terms:
                    loss = loss + lambda_proto * torch.stack(reg_terms).mean()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

    return model.state_dict()


# -------------------------------------------------------------------------
# Main
# -------------------------------------------------------------------------

def main(args):
    device = resolve_device(args.device)
    os.makedirs(args.results_dir, exist_ok=True)

    print(f"[FedProto] Device: {device}"
          + (f" ({torch.cuda.get_device_name(0)})"
             if device.type == "cuda" else ""))
    print(f"[FedProto] Dataset: {args.dataset} | Clients: {args.num_clients} | "
          f"Rounds: {args.rounds} | alpha={args.alpha} | "
          f"lambda_proto={args.lambda_proto} (fixed, not tuned) | "
          f"val_fraction={args.val_fraction}")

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

    # Each client keeps its OWN persistent local model across rounds. All
    # clients start from the same random initialization for a fair comparison
    # with the other baselines, but they diverge immediately since there is no
    # parameter aggregation.
    init_model = get_model(args.dataset, num_classes).to(device)
    init_params = copy.deepcopy(init_model.state_dict())
    personal_models = []
    for _ in range(args.num_clients):
        m = get_model(args.dataset, num_classes).to(device)
        m.load_state_dict(copy.deepcopy(init_params))
        personal_models.append(m)

    global_protos = {}  # {class_id: L2-normalized prototype tensor}

    #   global_acc         : diagnostic-only weighted average of the clients'
    #                        own local models on the balanced global test set
    #                        (FedProto has no aggregated shared model)
    #   personal_acc_local : per-client own local model on its own local TEST
    #                        set, averaged (MAIN pFL metric; REPORTED number)
    #   personal_acc_val   : per-client own local model on its own local
    #                        VALIDATION set, averaged (kept for parity with
    #                        the other baselines' history format; NOT used to
    #                        select lambda_proto, which is fixed by policy)
    history = {"round": [], "global_acc": [],
               "personal_acc_local": [], "personal_acc_val": []}
    t_start = time.time()

    for rnd in range(1, args.rounds + 1):
        local_protos_list = []

        for k in range(args.num_clients):
            personal_models[k].to(device)
            new_params = fedproto_local_train(
                personal_models[k], train_loaders[k], args.local_epochs,
                args.lr, args.lambda_proto, global_protos, device)
            personal_models[k].load_state_dict(new_params)

            local_protos_list.append(
                compute_local_prototypes(personal_models[k], train_loaders[k],
                                         num_classes, device))

        # Server-side step: aggregate prototypes ONLY. No model parameters are
        # touched here -- this is the defining property of FedProto.
        global_protos = aggregate_prototypes(
            local_protos_list, class_counts_list, global_protos)

        if rnd % args.eval_every == 0 or rnd == args.rounds:
            acc = evaluate_global_reference(
                personal_models, client_sizes, test_loader, device)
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
        print(f"Round {rnd:3d}/{args.rounds} | Global Acc(ref): {tag} | "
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
        f"fedproto_{args.dataset}_n{args.num_clients}_a{args.alpha}_history.json"
    )
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nFedProto done. Final Global Acc(ref): "
          f"{history['global_acc'][-1]:.2f}%")
    print(f"Final Personal Acc (local): "
          f"{history['personal_acc_local'][-1]:.2f}%")
    print(f"Final Personal Acc (val):   "
          f"{history['personal_acc_val'][-1]:.2f}%")
    print(f"Saved: {hist_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FedProto pFL baseline")
    parser.add_argument("--dataset", type=str, default="cifar10")
    parser.add_argument("--num_clients", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--local_epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--lambda_proto", type=float, default=1.0,
                        help="Prototype-alignment regularization weight. "
                             "Fixed to the published recommended default and "
                             "held UNCHANGED across every dataset and "
                             "heterogeneity level (not swept on validation), "
                             "per this project's baseline hyperparameter "
                             "policy for FedProto/APFL.")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--val_fraction", type=float, default=0.2,
                        help="Fraction of each client's training data held out "
                             "as a local validation set (disjoint from train "
                             "and local test); kept for history-format parity "
                             "with the other baselines.")
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--results_dir", type=str, default="./results/fedproto")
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
