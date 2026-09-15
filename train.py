# FedDAP main training loop (simulation mode, no network overhead).
# Runs all clients sequentially on a single machine for reproducible experiments.
#
# Usage:
#   python train.py --dataset mnist --num_clients 10 --rounds 50 --alpha 0.1
#   python train.py --dataset cifar10 --num_clients 10 --rounds 200 --alpha 0.5

import argparse
import copy
import csv
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.dataset import (
    get_client_train_val_loaders,
    get_client_class_counts,
    get_client_test_loaders,
)

from models.cnn import get_model
from strategy.feddap import (
    feddap_local_train,
    feddap_aggregate,
    compute_alpha_k,
    compute_alpha_biasvar,
    compute_biasvar_ratio,
    blend_models,
    apply_prototype_padding,
)

import statistics as _statistics


# -------------------------------------------------------------------------
# Spearman rank correlation (numpy-only, no scipy dependency)
# -------------------------------------------------------------------------

def _rank_with_ties(a: np.ndarray) -> np.ndarray:
    """Average ranks (1..n scale via 0..n-1 here), tied values get the mean
    rank of their block. Used by _spearman_corr; kept dependency-free
    (no scipy) since requirements_gpu.txt only lists torch/torchvision/numpy.
    """
    n = len(a)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(n, dtype=np.float64)
    sorted_a = a[order]
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        if j > i:
            avg = ranks[order[i:j + 1]].mean()
            ranks[order[i:j + 1]] = avg
        i = j + 1
    return ranks


def _spearman_corr(x, y) -> float:
    """
    Spearman rank correlation between two equal-length sequences, implemented
    with numpy only. Used as the置换强度 self-check for --ablation_alpha_permute:
    correlating each client's ORIGINAL alpha_k against the alpha value it is
    ASSIGNED after random permutation should be ~0 (no residual ordering
    leaking through the permutation). Returns 0.0 for degenerate inputs
    (n < 2, or either side constant) rather than raising.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(x)
    if n < 2:
        return 0.0
    rx = _rank_with_ties(x)
    ry = _rank_with_ties(y)
    if rx.std() == 0.0 or ry.std() == 0.0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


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
# Evaluation
# -------------------------------------------------------------------------

def evaluate(model: nn.Module, loader, device: torch.device) -> float:
    """Return top-1 accuracy (%) on the given loader."""
    model.eval()

    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(dim=1)
            correct += (pred == y).sum().item()
            total += len(y)
    return 100.0 * correct / max(total, 1)


def evaluate_personalized(
    models_params,
    global_model: nn.Module,
    test_loader,
    device: torch.device,
) -> float:
    """
    Legacy metric: average personalized accuracy across all clients on the
    full, balanced global test set.

    NOTE: This metric UNDER-reports personalized performance under label-skew
    Non-IID, because a personalized (specialized) model is scored on classes it
    was never meant to serve. Kept only as a reference/diagnostic; the main
    personalized metric is evaluate_personalized_local below.
    """
    accs = []
    for params in models_params:
        m = copy.deepcopy(global_model)
        m.load_state_dict(params)
        m.to(device)
        accs.append(evaluate(m, test_loader, device))
    return float(np.mean(accs))


def evaluate_personalized_local(
    models_params,
    global_model: nn.Module,
    client_test_loaders,
    device: torch.device,
) -> float:
    """
    Main personalized metric: evaluate each client's personalized model on that
    client's OWN local test set (whose label distribution matches the client's
    training distribution), then average across clients.

    This is the standard personalized-FL evaluation protocol. A personalized
    model is meant to serve its client's local data distribution, so it is
    tested on that same distribution rather than on the balanced global test
    set. This is the metric that reflects the actual value of personalization.
    """
    accs = []
    for params, loader in zip(models_params, client_test_loaders):
        m = copy.deepcopy(global_model)
        m.load_state_dict(params)
        m.to(device)
        accs.append(evaluate(m, loader, device))
    return float(np.mean(accs))


def evaluate_personalized_local_per_client(
    models_params,
    global_model: nn.Module,
    client_test_loaders,
    device: torch.device,
):
    """
    Same protocol as evaluate_personalized_local, but return the PER-CLIENT
    accuracy list (one float per client) instead of collapsing to the mean.

    The aggregate mean hides the fact that the data-quantity-aware term
    (1/n_{k,c}) concentrates its benefit on a few small-sample clients, so a
    tail / worst-client analysis needs the individual client accuracies rather
    than the K-client average. Recording this list (at least at the final
    round) makes that analysis possible directly from the history file, without
    re-running training.
    """
    accs = []
    for params, loader in zip(models_params, client_test_loaders):
        m = copy.deepcopy(global_model)
        m.load_state_dict(params)
        m.to(device)
        accs.append(evaluate(m, loader, device))
    return [float(a) for a in accs]


# -------------------------------------------------------------------------
# Main training loop
# -------------------------------------------------------------------------

def main(args):
    # GPU-first device selection (see resolve_device). The same script runs
    # unchanged on a GPU host and on a CPU-only machine.
    device = resolve_device(args.device)
    os.makedirs(args.results_dir, exist_ok=True)

    print(f"Device       : {device}"
          + (f" ({torch.cuda.get_device_name(0)})"
             if device.type == "cuda" else ""))


    print(f"Dataset      : {args.dataset}")
    print(f"Clients      : {args.num_clients}")
    print(f"Rounds       : {args.rounds}")
    print(f"Dirichlet-a  : {args.alpha}")
    print(f"Local epochs : {args.local_epochs}")
    print(f"LR           : {args.lr}")
    print(f"Beta (alpha) : {args.beta}")
    print(f"Gamma (agg)  : {args.gamma}")
    # Alpha-map scale mode: Version B (relative, s = mean_d) by default, or a
    # fixed scale (ablation-2) when --fixed_scale is given.
    if args.fixed_scale is not None:
        print(f"Alpha scale  : FIXED scale = {args.fixed_scale} (ablation-2, Version A)")
    else:
        print(f"Alpha scale  : RELATIVE s = mean_d (Version B, EMA decay "
              f"{args.alpha_ema_decay})")
    # Print active ablation flags so logs are self-documenting
    if args.ablation_static_proto:
        print("ABLATION     : static proto (prototypes frozen after round 1)")
    if args.ablation_fixed_alpha is not None:
        print(f"ABLATION     : fixed alpha = {args.ablation_fixed_alpha} (no adaptive coeff)")
    if args.ablation_uniform_agg:
        print("ABLATION     : uniform aggregation weights (1/K averaging)")
    if args.var_no_count:
        print("ABLATION B'  : variance proxy WITHOUT /n_c (data-quantity-aware removed)")
    # Aggregation policy (main = decoupled FedAvg sample-count weights).
    if args.divergence_agg:
        print("AGGREGATION  : DIAGNOSTIC divergence-weighted softmax(-gamma*z(d_k))")
    elif not args.ablation_uniform_agg:
        print("AGGREGATION  : FedAvg sample-count weights (decoupled; d_k -> alpha_k only)")
    if args.ablation_alpha_permute:
        print("ABLATION-3   : alpha_k randomly permuted across clients each round "
              "(null-model control; see feddap_section6_review_notes.md 5.3)")
    print()


    # Data. Each client's training data is split into a reduced train set and a
    # held-out, class-stratified VALIDATION set (val_loaders). Validation drives
    # hyperparameter SELECTION only; the reported number is the local-TEST
    # Personal(local). This is the SAME selection protocol used by every
    # baseline, so FedDAP is not given any selection advantage.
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
    # Per-client local test loaders (label distribution matches each client's
    # training distribution). Used for the main personalized-FL metric.
    client_test_loaders, _ = get_client_test_loaders(
        dataset_name=args.dataset,
        num_clients=args.num_clients,
        alpha=args.alpha,
        batch_size=256,
        data_dir=args.data_dir,
        seed=args.seed,
    )
    print(f"Data loaded. Samples per client: "
          f"{[sum(cc.values()) for cc in class_counts_list]}")
    print(f"Local test samples per client: "
          f"{[len(ld.dataset) for ld in client_test_loaders]}")


    # Global model
    global_model = get_model(args.dataset, num_classes).to(device)
    global_params = copy.deepcopy(global_model.state_dict())

    # Initialize global prototypes as empty dicts (filled after round 1)
    global_protos = {}

    # EMA-smoothed mean divergence used as the Version-B temperature s = mean_d.
    # mean_d can be tiny/noisy in the first rounds before prototypes have formed;
    # smoothing it with an exponential moving average keeps the alpha map stable.
    # None until the first round populates it.
    ema_mean_div = None

    # Independent RNG stream for --ablation_alpha_permute. Offset far from
    # --seed so it can never collide with (and therefore cannot perturb) the
    # main torch/numpy RNG streams that drive data augmentation and dropout
    # sampling order -- the permutation draw must be a pure relabeling of the
    # alpha_k -> client_id assignment, nothing else.
    permute_rng = np.random.RandomState(args.seed + 9000)

    # Per-client EMA of per-class V_{k,c} (sphere_se / sphere_scatter only).
    # Used as fallback tier 2 for single-sample classes in
    # compute_sphere_bias_variance_round (see that function's docstring):
    # var_history[k] = {class: EMA V_{k,c}}, updated after every round from
    # whatever per_class_variance that round's call actually used (so the EMA
    # tracks the SAME quantity -- se or scatter -- as --bv_mode selects, never
    # a stale value from a different mode). Unused (stays empty) for
    # --bv_mode legacy.
    client_var_history = [dict() for _ in range(args.num_clients)]
    var_history_decay = 0.9
    # Running global median V_{k,c} for fallback tier 3, carried across
    # rounds so round 1 (with no client-level history yet) still has a
    # reasonable fallback once at least one (client, class) pair anywhere in
    # a PRIOR round produced a direct estimate. None until the first such
    # value is observed.
    global_var_history = None

    # Cadence for the per-client diagnostic CSV snapshot; defaults to
    # --eval_every so it lines up with the accuracy evaluation cadence unless
    # explicitly overridden.
    per_client_log_every = (args.per_client_log_every
                            if args.per_client_log_every is not None
                            else args.eval_every)
    per_client_log_path = os.path.join(args.results_dir, "per_client_log.csv")
    per_client_log_fields = [
        "round", "ablation_arm", "dataset", "delta", "seed", "client_id",
        "bv_mode", "n_k", "B_k", "V_k", "biasvar_ratio", "clipped_to_alpha_max",
        "lambda_used", "alpha_k", "global_acc", "acc_local_k",
    ]
    # Open in write mode once (truncates any stale CSV from a previous run in
    # the same results_dir) and write the header immediately so a crashed run
    # still leaves a readable, if incomplete, CSV.
    per_client_log_file = open(per_client_log_path, "w", newline="")
    per_client_log_writer = csv.DictWriter(per_client_log_file,
                                           fieldnames=per_client_log_fields)
    per_client_log_writer.writeheader()
    per_client_log_file.flush()

    # History
    #   global_acc          : global model on the balanced global test set
    #   personal_acc_global : personalized models on the balanced global test
    #                         set (legacy/diagnostic metric; under-reports pFL)
    #   personal_acc_local  : personalized models on their own local test sets
    #                         (MAIN personalized-FL metric; the REPORTED number)
    #   personal_acc_val    : personalized models on their own local VALIDATION
    #                         sets (used ONLY to select hyperparameters; never
    #                         reported as the result). Same selection protocol
    #                         as the baselines, so the comparison is fair.
    #   mean_alpha / std_alpha / min_alpha / max_alpha : per-round summary of the
    #                         adaptive personalization coefficients across
    #                         clients. std_alpha > 0 (and a mean free to move off
    #                         0.5) is the direct evidence that innovation (3)
    #                         actually differentiates clients rather than
    #                         collapsing to a fixed blend.
    history = {"round": [], "global_acc": [],
               "personal_acc_local": [], "personal_acc_val": [],
               "personal_acc_global": [],
               "mean_alpha": [], "std_alpha": [], "min_alpha": [],
               "max_alpha": [], "mean_divergence": [], "ema_divergence": [],
               "mean_variance": [],
               # Saturation / distribution-shape diagnostics for alpha_k
               # (see feddap_section6_review_notes.md B2/D1). frac_clipped_
               # alpha_max is the fraction of clients this round whose RAW
               # bias-variance ratio B_k/(B_k+lam*V_k) is >= 0.99, i.e.
               # effectively pinned at alpha_max regardless of the exact
               # alpha_min/alpha_max choice -- these clients contribute
               # (near-)zero to std_alpha's spread, turning "std_alpha
               # collapsed" from a correlational read into a directly
               # observed mechanism. alpha_p25/median/p75 give the
               # distribution SHAPE that mean/std/min/max alone cannot
               # (e.g. a bimodal collapse looks very different from a
               # uniform narrowing despite identical mean/std).
               "frac_clipped_alpha_max": [],
               "alpha_p25": [], "alpha_median": [], "alpha_p75": [],
               # Spearman(original alpha_k, permuted-assignment alpha_k) per
               # round, populated ONLY when --ablation_alpha_permute is set;
               # left as an empty list otherwise. Should be ~0 -- a sanity
               # check on the permutation's strength, not a result in itself.
               "permute_spearman": [],
               # Per-client final-round diagnostics (populated once, at the last
               # round). The K-client MEAN in personal_acc_local hides how the
               # data-quantity-aware term (1/n) concentrates its benefit on a
               # few small-sample clients, so a tail / worst-client analysis
               # needs these per-client arrays. Stored here so the analysis can
               # be done from the history file without re-running training.
               #   final_per_client_acc_local : list[float], one acc per client
               #   final_per_client_alpha      : list[float], each client's
               #                                 personalization coefficient
               #   final_per_client_samples    : list[int], training samples
               #                                 per client (for sorting by size)
               "final_per_client_acc_local": [],
               "final_per_client_alpha": [],
               "final_per_client_samples": []}





    t_start = time.time()

    for rnd in range(1, args.rounds + 1):
        round_params = []
        round_protos = []
        round_divs = []
        round_vars = []
        personal_params = []
        # This round's (client, class) -> V_{k,c} values actually used, ONLY
        # populated for --bv_mode sphere_se / sphere_scatter (empty dicts from
        # feddap_local_train otherwise). Collected across all clients THIS
        # round so the running global median (global_var_history, fallback
        # tier 3) can be updated once per round from a full round's worth of
        # direct estimates, and so each client's own EMA (client_var_history)
        # can be updated per class right after that client's local_train call.
        round_all_Vc = []

        # --- Client local training ---
        for k in range(args.num_clients):
            # Load global model into a fresh copy for this client
            local_model = copy.deepcopy(global_model)
            local_model.load_state_dict(global_params)
            local_model.to(device)

            lp, lprotos, div, var, per_class_var = feddap_local_train(

                model=local_model,
                global_params=global_params,
                global_protos=global_protos,
                loader=train_loaders[k],
                num_classes=num_classes,
                local_epochs=args.local_epochs,
                lr=args.lr,
                beta=args.beta,
                device=device,
                client_class_counts=class_counts_list[k],
                warmup_rounds=args.warmup_rounds,
                current_round=rnd,
                var_use_count=(not args.var_no_count),
                bv_mode=args.bv_mode,
                var_history=client_var_history[k],
                global_var_history=global_var_history,
                scatter_lambda=args.scatter_lambda,
            )

            # Prototype Padding: fill missing classes from global prototypes
            # (borrowed from FedAPA, prevents d_k bias in label-skew Non-IID)
            if global_protos:
                lprotos = apply_prototype_padding(lprotos, global_protos, num_classes)
            round_params.append(lp)
            round_protos.append(lprotos)
            round_divs.append(div)
            round_vars.append(var)

            # Update this client's per-class V_{k,c} EMA (sphere modes only;
            # per_class_var is {} for --bv_mode legacy, so this loop is a
            # no-op there). EMA-smooth rather than overwrite so a single
            # noisy round does not destabilize the tier-2 fallback for a
            # class that goes single-sample in a LATER round.
            for c, v_c in per_class_var.items():
                round_all_Vc.append(v_c)
                if c in client_var_history[k]:
                    client_var_history[k][c] = (
                        var_history_decay * client_var_history[k][c]
                        + (1.0 - var_history_decay) * v_c)
                else:
                    client_var_history[k][c] = v_c

        # Update the running global median V_{k,c} (fallback tier 3) from
        # every direct estimate observed THIS round, across all clients and
        # classes. Only meaningful for the sphere modes (round_all_Vc stays
        # empty under --bv_mode legacy, leaving global_var_history at None
        # forever, which is fine since legacy never consults it).
        if round_all_Vc:
            global_var_history = float(_statistics.median(round_all_Vc))



        # --- Server aggregation ---
        # MAIN method: decoupled aggregation. The shared backbone is averaged
        # with standard FedAvg sample-count weights n_k / sum_j n_j; the
        # prototype divergence d_k is NOT used to weight the backbone (it only
        # feeds the personalization coefficient alpha_k and the prototype
        # update). This avoids down-weighting rare-class clients and keeps the
        # global model healthy. --divergence_agg re-enables the legacy
        # divergence-weighted aggregation for the diagnostic ablation only.
        client_sample_counts = [sum(cc.values()) for cc in class_counts_list]
        new_global_params, new_global_protos = feddap_aggregate(
            client_params=round_params,
            client_divergences=round_divs,
            global_protos=global_protos,
            all_local_protos=round_protos,
            gamma=args.gamma,
            num_classes=num_classes,
            uniform_agg=args.ablation_uniform_agg,
            client_sample_counts=client_sample_counts,
            divergence_agg=args.divergence_agg,
        )

        global_params = new_global_params
        # Ablation: freeze prototypes after round 1.
        # global_protos is empty ({}) at the start; the first aggregation fills it.
        # From round 2 onward, if ablation_static_proto is set, skip the update
        # so the round-1 prototypes remain fixed for the rest of training.
        if not (args.ablation_static_proto and global_protos):
            global_protos = new_global_protos
        global_model.load_state_dict(global_params)

        # --- Update the EMA-smoothed mean divergence (Version-B temperature) ---
        # s = mean_d is noisy/tiny in early rounds; smooth it before feeding it
        # to the alpha map. ema = decay * ema + (1 - decay) * mean_d_this_round.
        round_mean_div = float(np.mean(round_divs))
        # Per-round mean estimation-variance proxy V_k across clients. Logged so
        # the bias-variance coefficient can be audited (alpha ~ B/(B+V)); at
        # higher heterogeneity the mean divergence (bias) rises while V_k stays
        # governed by local sampling, which is what drives cross-level
        # monotonicity of E[alpha] (Proposition 2).
        round_mean_var = float(np.mean(round_vars))
        if ema_mean_div is None:
            ema_mean_div = round_mean_div
        else:
            ema_mean_div = (args.alpha_ema_decay * ema_mean_div
                            + (1.0 - args.alpha_ema_decay) * round_mean_div)


        # --- Compute personalized models (with warm-up) ---
        # During warm-up rounds, alpha=0 means pure global model (like FedAvg)
        # After warm-up, alpha_k adapts based on heterogeneity.
        #
        # alpha_mode dispatch (see --alpha_mode):
        #   'biasvar' (MAIN): closed-form bias-variance optimum
        #       alpha_k = B_k/(B_k + lambda*V_k), B_k = d_k (divergence),
        #       V_k = round_vars[k]. Tuning-free, data-quantity-aware, and
        #       provably cross-level monotone (Proposition 2).
        #   'relscale_mean' (negative-control ablation C): the legacy Version B
        #       saturating map with relative scale s = mean_d. Its
        #       self-normalization pins E[alpha] to a constant across
        #       heterogeneity levels (Proposition 3).
        #   'fixed' (Version A ablation): saturating map with a constant scale.
        #
        # --ablation_fixed_alpha still overrides everything (ablation-1: a single
        # constant coefficient for all clients).
        alphas = []
        # biasvar_ratios[k] / clipped_flags[k] are populated ONLY when the
        # main biasvar mode actually runs (effective_mode == "biasvar" and no
        # --ablation_fixed_alpha override); they stay None for the other
        # alpha_mode branches, since the raw B/(B+lam*V) ratio / saturation
        # concept only applies to the biasvar coefficient.
        biasvar_ratios = [None] * args.num_clients
        clipped_flags = [None] * args.num_clients
        warmup_factor = min(1.0, (rnd - 1) / max(args.warmup_rounds, 1))
        # When --fixed_scale is explicitly given, force the 'fixed' scale mode
        # regardless of --alpha_mode, for backward compatibility with the
        # Version-A fixed-scale sweep scripts.
        effective_mode = "fixed" if args.fixed_scale is not None else args.alpha_mode
        fixed_scale_val = (args.fixed_scale if args.fixed_scale is not None
                           else args.alpha_scale)
        for k in range(args.num_clients):
            if args.ablation_fixed_alpha is not None:
                # Ablation-1 (fixed-alpha grid): all clients share one
                # constant coefficient. Now warmup-scaled like the main
                # method (0 at round 1, full at warmup_rounds) so this arm
                # starts from the SAME early-training operating point as the
                # main method rather than getting a head start (see
                # feddap_section6_review_notes.md pending-tasks note on
                # warmup fairness).
                alpha_k = warmup_factor * float(args.ablation_fixed_alpha)
            else:
                if effective_mode == "biasvar":
                    # MAIN method: closed-form bias-variance optimal coefficient.
                    raw_alpha = compute_alpha_biasvar(
                        round_divs[k], round_vars[k],
                        lam=args.biasvar_lambda,
                        alpha_min=args.alpha_min, alpha_max=args.alpha_max)
                    biasvar_ratios[k] = compute_biasvar_ratio(
                        round_divs[k], round_vars[k], lam=args.biasvar_lambda)
                    clipped_flags[k] = bool(biasvar_ratios[k] >= 0.99)
                elif effective_mode == "relscale_mean":
                    # Negative-control ablation C: legacy Version B, s = mean_d
                    # (EMA-smoothed relative divergence scale).
                    raw_alpha = compute_alpha_k(
                        round_divs[k], round_divs, beta=args.beta,
                        scale=fixed_scale_val, alpha_min=args.alpha_min,
                        alpha_max=args.alpha_max,
                        use_relative_scale=True,
                        mean_divergence=ema_mean_div)
                else:  # effective_mode == "fixed"
                    # Version A ablation: saturating map with a constant scale.
                    raw_alpha = compute_alpha_k(
                        round_divs[k], round_divs, beta=args.beta,
                        scale=fixed_scale_val, alpha_min=args.alpha_min,
                        alpha_max=args.alpha_max,
                        use_relative_scale=False,
                        mean_divergence=ema_mean_div)
                # Scale alpha by warmup_factor: 0 at round 1, full at warmup_rounds
                alpha_k = warmup_factor * raw_alpha + (1.0 - warmup_factor) * 0.0
            alphas.append(alpha_k)

        # --- Ablation-3: random client<->alpha reassignment ---
        # Draw a fresh permutation every round from the INDEPENDENT
        # permute_rng stream (never the main numpy/torch RNG), so this ablation
        # cannot perturb data augmentation / dropout sampling order. The alpha
        # MULTISET is untouched (same values, same mean/std/distribution by
        # construction) -- only the client<->value assignment changes. The
        # Spearman correlation between the pre- and post-permutation
        # assignments is recorded as a strength self-check (should be ~0).
        round_permute_spearman = None
        if args.ablation_alpha_permute:
            original_alphas = list(alphas)
            perm = permute_rng.permutation(args.num_clients)
            alphas = [original_alphas[i] for i in perm]
            round_permute_spearman = _spearman_corr(original_alphas, alphas)

        for k in range(args.num_clients):
            p_params = blend_models(round_params[k], global_params, alphas[k])
            personal_params.append(p_params)



        # --- Evaluate ---
        # Global model is evaluated every round (cheap, single forward pass).
        global_acc = evaluate(global_model, test_loader, device)

        # Personalized evaluation is expensive (N_clients forward passes).
        # Only run every eval_every rounds to save time. We compute THREE:
        #   personal_local  : main pFL metric (each client's own local test set;
        #                     the REPORTED number)
        #   personal_val    : same personalized models on each client's own
        #                     local VALIDATION set (SELECTION metric only)
        #   personal_global : legacy diagnostic (balanced global test set)
        # personal_val reuses evaluate_personalized_local: the exact same
        # personalized models, scored on the val loaders instead of the test
        # loaders. Selecting FedDAP's hyperparameters on personal_val (never on
        # the test set) matches the baselines' selection protocol.
        # per_client_local holds the per-client accuracy list computed at the
        # FINAL round only (see below); initialized to None here so the
        # per-client CSV writer later can cleanly detect "not available on
        # this round" without relying on dir()/locals() introspection.
        per_client_local = None
        if rnd % args.eval_every == 0 or rnd == args.rounds:
            personal_local = evaluate_personalized_local(
                personal_params, global_model, client_test_loaders, device)
            personal_val = evaluate_personalized_local(
                personal_params, global_model, val_loaders, device)
            personal_global = evaluate_personalized(
                personal_params, global_model, test_loader, device)
            fresh_eval = True
            # At the FINAL round, also record the per-client accuracy / alpha /
            # sample-count arrays so a tail / worst-client analysis (which the
            # K-client mean hides) can be done straight from the history file.
            if rnd == args.rounds:
                per_client_local = evaluate_personalized_local_per_client(
                    personal_params, global_model, client_test_loaders, device)
                history["final_per_client_acc_local"] = per_client_local
                history["final_per_client_alpha"] = [float(a) for a in alphas]
                history["final_per_client_samples"] = [
                    int(sum(cc.values())) for cc in class_counts_list]
        else:
            personal_local = (history["personal_acc_local"][-1]
                              if history["personal_acc_local"] else 0.0)
            personal_val = (history["personal_acc_val"][-1]
                            if history["personal_acc_val"] else 0.0)
            personal_global = (history["personal_acc_global"][-1]
                               if history["personal_acc_global"] else 0.0)
            fresh_eval = False


        # Summarize the per-client alpha spread. std_alpha > 0 (and min != max)
        # is the direct evidence that the adaptive coefficient differentiates
        # clients rather than collapsing to a single fixed value.
        alpha_arr = np.array(alphas, dtype=np.float64)
        mean_alpha = float(alpha_arr.mean())
        std_alpha = float(alpha_arr.std())
        min_alpha = float(alpha_arr.min())
        max_alpha = float(alpha_arr.max())
        alpha_p25 = float(np.percentile(alpha_arr, 25))
        alpha_median = float(np.percentile(alpha_arr, 50))
        alpha_p75 = float(np.percentile(alpha_arr, 75))
        # Fraction of clients whose RAW biasvar ratio (pre-affine-mapping) is
        # >= 0.99, i.e. pinned at alpha_max regardless of alpha_min/alpha_max.
        # None (not computed) for alpha_mode != 'biasvar' or when
        # --ablation_fixed_alpha overrides everything; reported as 0.0 in
        # that case rather than NaN, since "not applicable" and "0% clipped"
        # are both legitimately writable as 0 for this diagnostic's purpose
        # (downstream consumers should instead check alpha_mode in the run's
        # printed header if they need to distinguish the two).
        valid_clip_flags = [c for c in clipped_flags if c is not None]
        frac_clipped = (float(np.mean(valid_clip_flags))
                        if valid_clip_flags else 0.0)

        elapsed = time.time() - t_start
        local_tag = f"{personal_local:.2f}%" if fresh_eval else f"~{personal_local:.2f}%"
        val_tag = f"{personal_val:.2f}%" if fresh_eval else f"~{personal_val:.2f}%"
        global_tag = f"{personal_global:.2f}%" if fresh_eval else f"~{personal_global:.2f}%"
        print(f"Round {rnd:3d}/{args.rounds} | "
              f"Global Acc: {global_acc:.2f}% | "
              f"Personal(local): {local_tag} | "
              f"Val: {val_tag} | "
              f"Personal(global): {global_tag} | "
              f"alpha mean/std/min/max: "
              f"{mean_alpha:.3f}/{std_alpha:.3f}/{min_alpha:.3f}/{max_alpha:.3f} | "
              f"Mean div: {round_mean_div:.4f} (EMA {ema_mean_div:.4f}) | "
              f"Mean var: {round_mean_var:.4f} | "
              f"Elapsed: {elapsed:.1f}s", flush=True)


        history["round"].append(rnd)
        history["global_acc"].append(global_acc)
        history["personal_acc_local"].append(personal_local)
        history["personal_acc_val"].append(personal_val)
        history["personal_acc_global"].append(personal_global)

        history["mean_alpha"].append(mean_alpha)
        history["std_alpha"].append(std_alpha)
        history["min_alpha"].append(min_alpha)
        history["max_alpha"].append(max_alpha)
        history["mean_divergence"].append(round_mean_div)
        history["ema_divergence"].append(float(ema_mean_div))
        history["mean_variance"].append(round_mean_var)
        history["frac_clipped_alpha_max"].append(frac_clipped)
        history["alpha_p25"].append(alpha_p25)
        history["alpha_median"].append(alpha_median)
        history["alpha_p75"].append(alpha_p75)
        if args.ablation_alpha_permute:
            history["permute_spearman"].append(round_permute_spearman)

        # --- Per-client diagnostic CSV snapshot ---
        # Written every per_client_log_every rounds (defaults to eval_every)
        # plus always at the final round, so a tail/worst-client analysis and
        # the ablation-3 permutation check both have a complete final-round
        # record even if per_client_log_every > 1. acc_local_k is only
        # available on evaluation rounds (fresh_eval); left blank ("") on
        # off-cadence rounds rather than fabricating a stale/interpolated
        # value.
        if rnd % per_client_log_every == 0 or rnd == args.rounds:
            # evaluate_personalized_local_per_client is only actually called
            # above at the FINAL round (per_client_local is None on every
            # other round); on non-final logged rounds acc_local_k is left
            # blank rather than re-running N_clients forward passes just for
            # the CSV snapshot.
            per_client_accs = per_client_local
            # lambda_used: the actual biasvar_lambda value in effect this
            # round, but only meaningful when the biasvar ratio itself was
            # computed (effective_mode == "biasvar" and no
            # --ablation_fixed_alpha override) -- left blank otherwise, same
            # convention as biasvar_ratio/clipped_to_alpha_max, so a reader
            # can tell "not applicable" apart from "lambda=0".
            lambda_used_val = (args.biasvar_lambda
                               if biasvar_ratios[0] is not None else "")
            for k in range(args.num_clients):
                row = {
                    "round": rnd,
                    "ablation_arm": args.ablation_arm_tag,
                    "dataset": args.dataset,
                    "delta": args.alpha,
                    "seed": args.seed,
                    "client_id": k,
                    "bv_mode": args.bv_mode,
                    "n_k": int(sum(class_counts_list[k].values())),
                    "B_k": round_divs[k],
                    "V_k": round_vars[k],
                    "biasvar_ratio": (biasvar_ratios[k]
                                      if biasvar_ratios[k] is not None
                                      else ""),
                    "clipped_to_alpha_max": (clipped_flags[k]
                                             if clipped_flags[k] is not None
                                             else ""),
                    "lambda_used": lambda_used_val,
                    "alpha_k": alphas[k],
                    "global_acc": global_acc,
                    "acc_local_k": (per_client_accs[k]
                                    if per_client_accs is not None else ""),
                }
                per_client_log_writer.writerow(row)
            per_client_log_file.flush()

        # Save checkpoint and partial results every 10 rounds
        if rnd % 10 == 0:
            ckpt_path = os.path.join(args.results_dir,
                                     f"feddap_{args.dataset}_r{rnd}.pt")
            torch.save(global_params, ckpt_path)
            # Also save partial history so we can monitor progress
            partial_path = os.path.join(args.results_dir, "partial_history.json")
            with open(partial_path, "w") as f:
                json.dump(history, f, indent=2)

    # Save full history
    hist_path = os.path.join(
        args.results_dir,
        f"feddap_{args.dataset}_n{args.num_clients}_a{args.alpha}_history.json"
    )
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nTraining done. History saved to: {hist_path}")
    print(f"Final Global Acc          : {history['global_acc'][-1]:.2f}%")
    print(f"Final Personal Acc (local) : {history['personal_acc_local'][-1]:.2f}%")
    print(f"Final Personal Acc (val)   : {history['personal_acc_val'][-1]:.2f}%")
    print(f"Final Personal Acc (global): {history['personal_acc_global'][-1]:.2f}%")



# -------------------------------------------------------------------------
# CLI
# -------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FedDAP training script")
    parser.add_argument("--dataset", type=str, default="mnist",
                        choices=["mnist", "fmnist", "femnist", "cifar10",
                                 "cifar100"],
                        help="Dataset to use ('femnist' = Dirichlet-"
                             "partitioned 62-class EMNIST ByClass, the third "
                             "main delta-sweep dataset; NOT the original "
                             "LEAF FEMNIST per-writer benchmark)")
    parser.add_argument("--num_clients", type=int, default=10,
                        help="Number of federated clients")
    parser.add_argument("--rounds", type=int, default=50,
                        help="Number of communication rounds")
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="Dirichlet alpha for Non-IID partitioning")
    parser.add_argument("--local_epochs", type=int, default=5,
                        help="Local training epochs per round")
    parser.add_argument("--lr", type=float, default=0.01,
                        help="SGD learning rate")
    parser.add_argument("--beta", type=float, default=1.0,
                        help="FedDAP beta: sensitivity of personalization coeff")
    parser.add_argument("--alpha_mode", type=str, default="biasvar",
                        choices=["biasvar", "relscale_mean", "fixed"],
                        help="How to compute the adaptive personalization "
                             "coefficient alpha_k. 'biasvar' (MAIN method): "
                             "closed-form bias-variance optimum "
                             "alpha=B_k/(B_k+lambda*V_k), tuning-free and "
                             "data-quantity-aware. 'relscale_mean' "
                             "(negative-control ablation C): the legacy Version "
                             "B saturating map with relative scale s=mean_d, "
                             "whose self-normalization pins E[alpha] to a "
                             "constant across heterogeneity levels. 'fixed' "
                             "(Version A ablation): saturating map with a "
                             "constant scale (--fixed_scale / --alpha_scale).")
    parser.add_argument("--biasvar_lambda", type=float, default=1.0,
                        help="Global weight lambda on the variance term V_k in "
                             "the bias-variance coefficient "
                             "alpha=B_k/(B_k+lambda*V_k). A single global "
                             "constant (NOT a per-dataset shape hyperparameter); "
                             "lambda=1.0 is the plain optimum. Used only when "
                             "--alpha_mode biasvar.")
    parser.add_argument("--bv_mode", type=str, default="legacy",
                        choices=["legacy", "sphere_se", "sphere_scatter", "sphere_scatter_no_r2"],
                        help="How B_k (divergence) and V_k (variance) are "
                             "computed for the --alpha_mode biasvar "
                             "coefficient (see strategy/feddap.py, 'Sphere "
                             "bias-variance modes'). 'legacy' (default): "
                             "byte-identical to all prior runs -- B_k in the "
                             "normalized prototype space but V_k around the "
                             "UN-normalized prototype mean, a genuine scale "
                             "mismatch that saturates alpha near alpha_max. "
                             "'sphere_se': geometry-corrected (both B_k and "
                             "V_k on the unit sphere via a 1/R^2 delta-method "
                             "factor) but keeps the /n_{k,c} sample-count "
                             "division, so it still saturates at realistic "
                             "CIFAR-10/100 sample counts -- kept as an "
                             "ablation. 'sphere_scatter' (RECOMMENDED): same "
                             "sphere geometry but DROPS /n_{k,c}, so B_k and "
                             "V_k land on the same order of magnitude and "
                             "alpha actually responds to heterogeneity "
                             "instead of saturating; trades away the "
                             "1/n data-quantity-awareness claim for a "
                             "mismatch-to-dispersion ratio.")

    parser.add_argument("--scatter_lambda", type=float, default=1.0,
                        help="Dimension-aligner constant for --bv_mode "
                             "sphere_scatter_no_r2 (the sphere-theory "
                             "ablation that drops the 1/R^2 delta-method "
                             "correction from V_k, isolating that factor's "
                             "contribution the same way --var_no_count + "
                             "--biasvar_lambda isolates the legacy 1/n_c "
                             "factor). Unlike legacy's lambda' (computable "
                             "a priori from the Dirichlet partition alone), "
                             "this constant depends on the trained model's "
                             "features (via R_{k,c}), so it must be derived "
                             "from a short probe run -- see "
                             "compute_sphere_lambda.py. Ignored for all "
                             "other --bv_mode values.")
    parser.add_argument("--alpha_scale", type=float, default=0.1,
                        help="Fallback fixed alpha scale (temperature) used only "
                             "when --fixed_scale is given without an explicit "
                             "value context; see --fixed_scale")
    parser.add_argument("--fixed_scale", type=float, default=None,
                        metavar="SCALE",
                        help="Ablation-2 / Version A: use this CONSTANT scale as "
                             "the alpha-map temperature instead of the relative "
                             "s = mean_d (Version B). Sweep across heterogeneity "
                             "levels to expose fixed-scale mis-calibration. When "
                             "omitted, Version B (s = mean_d) is used.")
    parser.add_argument("--alpha_ema_decay", type=float, default=0.9,
                        help="EMA decay for the Version-B relative scale s = "
                             "mean_d. ema = decay*ema + (1-decay)*mean_d. Higher "
                             "= smoother/slower. Ignored when --fixed_scale set.")
    parser.add_argument("--alpha_min", type=float, default=0.1,
                        help="FedDAP lower bound of the personalization coeff")
    parser.add_argument("--alpha_max", type=float, default=0.9,
                        help="FedDAP upper bound of the personalization coeff")
    parser.add_argument("--gamma", type=float, default=1.0,
                        help="FedDAP gamma: temperature for aggregation weights")

    parser.add_argument("--batch_size", type=int, default=64,
                        help="Local mini-batch size")
    parser.add_argument("--data_dir", type=str, default="./data",
                        help="Directory to download/cache datasets")
    parser.add_argument("--results_dir", type=str, default="./results",
                        help="Directory to save results and checkpoints")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for data partitioning")
    parser.add_argument("--val_fraction", type=float, default=0.2,
                        help="Fraction of each client's training data held out "
                             "as a local validation set for hyperparameter "
                             "selection (disjoint from train and local test)")
    parser.add_argument("--eval_every", type=int, default=5,

                        help="Evaluate personalized models every N rounds "
                             "(global model evaluated every round)")
    parser.add_argument("--warmup_rounds", type=int, default=10,
                        help="Warm-up rounds: alpha_k scales from 0 to full "
                             "over this many rounds (reduces early instability)")
    parser.add_argument("--device", type=str, default="auto",
                        choices=["auto", "cuda", "cpu"],
                        help="Compute device policy: auto prefers GPU and falls "
                             "back to CPU; cuda forces GPU (errors if none); cpu "
                             "forces CPU")

    # ------------------------------------------------------------------
    # Ablation flags.
    #
    # --ablation_fixed_alpha V : replace adaptive alpha_k with the constant
    #                            value V for all clients every round (removes
    #                            Adaptive Personalization -- ablation-1).
    # --fixed_scale S          : use a fixed scale S instead of s = mean_d
    #                            (removes the relative/adaptive scale --
    #                            ablation-2; see the --fixed_scale arg above).
    # --ablation_static_proto  : freeze global prototypes after round 1
    #                            (removes dynamic prototype updates; diagnostic).
    # --ablation_uniform_agg   : use equal aggregation weights 1/K (removes the
    #                            divergence-weighted aggregation; diagnostic).
    # ------------------------------------------------------------------
    parser.add_argument("--ablation_static_proto", action="store_true",
                        default=False,
                        help="Ablation: freeze global prototypes after round 1 "
                             "(removes the dynamic prototype update mechanism)")
    parser.add_argument("--ablation_fixed_alpha", type=float, default=None,
                        metavar="ALPHA",
                        help="Ablation-1: fix all clients' personalization "
                             "coefficient to this constant value instead of "
                             "computing the adaptive alpha_k (e.g. 0.5). "
                             "Removes the adaptive alpha mechanism.")
    parser.add_argument("--ablation_uniform_agg", action="store_true",
                        default=False,
                        help="Ablation: use uniform aggregation weights (1/K) "
                             "instead of divergence-weighted softmax. "
                             "Removes the divergence-weighted aggregation.")
    parser.add_argument("--var_no_count", action="store_true", default=False,
                        help="Ablation B': compute the variance proxy WITHOUT "
                             "dividing by the per-class sample count n_c, i.e. "
                             "V_k = mean_c s^2_{k,c} instead of "
                             "mean_c s^2_{k,c}/n_c. This removes the standard-"
                             "error 1/n term, deleting the data-quantity-"
                             "awareness of alpha_k while keeping the adaptive "
                             "B/(B+lambda*V) structure. Removing /n changes the "
                             "numeric scale of V_k by orders of magnitude, so "
                             "pass a matched --biasvar_lambda (lambda', a "
                             "dimension aligner) to keep the operating point "
                             "comparable to the main method (controlled "
                             "comparison).")
    parser.add_argument("--divergence_agg", action="store_true", default=False,
                        help="Diagnostic ablation: re-enable the legacy "
                             "divergence-weighted aggregation "
                             "softmax(-gamma*z(d_k)) for the shared backbone. "
                             "The MAIN method (default) DECOUPLES aggregation "
                             "from d_k and uses standard FedAvg sample-count "
                             "weights; d_k only feeds alpha_k and the prototype "
                             "update. This flag is for the appendix diagnostic "
                             "that shows divergence-weighted aggregation hurts "
                             "the global model at high heterogeneity.")
    parser.add_argument("--ablation_alpha_permute", action="store_true",
                        default=False,
                        help="Ablation-3: keep the FULL biasvar alpha_k "
                             "computation exactly as in the main method (same "
                             "mean/std/distribution of alpha across clients, "
                             "by construction), but RANDOMLY REASSIGN which "
                             "client receives which alpha value, independently "
                             "every round. This is a null-model / label-"
                             "permutation control that removes ONLY the "
                             "client<->alpha matching while leaving the alpha "
                             "multiset untouched. Uses an INDEPENDENT RNG "
                             "stream (seeded from --seed, offset so it never "
                             "overlaps the main seed) so the permutation draw "
                             "cannot perturb data augmentation / dropout "
                             "sampling order. Also records, per round, the "
                             "Spearman rank correlation between each client's "
                             "original alpha_k and the alpha value it ends up "
                             "assigned after permutation (history["
                             "'permute_spearman']); this should be ~0 and is a "
                             "sanity check on the permutation strength itself. "
                             "Because the alpha multiset is identical to the "
                             "main method, the DECOUPLED aggregation design "
                             "(Sec 3.7) predicts global_acc should also be "
                             "statistically indistinguishable from the main "
                             "method; any systematic drift is evidence of an "
                             "alpha_k -> aggregation leak (see "
                             "feddap_section6_review_notes.md, D2).")
    parser.add_argument("--per_client_log_every", type=int, default=None,
                        metavar="N",
                        help="Write a per-client diagnostic snapshot (n_k, "
                             "B_k, V_k, alpha_k, whether this client's raw "
                             "biasvar ratio is clipped to alpha_max, and, on "
                             "evaluation rounds, per-client personal accuracy) "
                             "to <results_dir>/per_client_log.csv every N "
                             "rounds. Defaults to --eval_every when omitted, "
                             "so the snapshot cadence matches the accuracy "
                             "evaluation cadence unless overridden.")
    parser.add_argument("--ablation_arm_tag", type=str, default="main",
                        help="Free-form label written into the 'ablation_arm' "
                             "column of per_client_log.csv (e.g. 'main', "
                             "'static_proto', 'fixed_alpha_0.5', 'permuted'). "
                             "Purely descriptive -- does not change any "
                             "training behavior; lets all ablation-run CSVs "
                             "share one column schema for downstream "
                             "aggregation/plotting.")

    args = parser.parse_args()


    main(args)

# File contains AI-generated response based on internal company sources
