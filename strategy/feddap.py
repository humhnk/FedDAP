# FedDAP: Federated learning with Dynamic Adaptive Personalization.
#
# Core algorithm (main method = bias-variance optimal coefficient):
#   1. Server maintains dynamic global prototypes (class mean feature vectors).
#   2. Each client computes local prototypes AND per-class intra-class feature
#      variance, and uploads them with gradients.
#   3. Server computes per-client prototype divergence d_k (a bias proxy B_k)
#      and aggregation weights w_k = softmax(-gamma * d_k).
#   4. Client computes the adaptive personalization coefficient as the
#      bias-variance optimal interpolation weight between the local estimator
#      (theta_local, low bias / high variance under scarce non-IID data) and the
#      global estimator (theta_global, higher bias / low variance):
#         alpha_k = alpha_min + (alpha_max - alpha_min) * B_k / (B_k + lam*V_k + eps)
#      where B_k = d_k (prototype divergence, the squared bias of the global
#      model for this client) and V_k = per-round estimation variance
#      (intra-class feature variance / sample count). This is the closed-form
#      minimizer of E||theta_k^pers - theta_k*||^2 ~ alpha^2 V_k + (1-alpha)^2 B_k,
#      i.e. the signal-to-noise form alpha = SNR/(1+SNR), SNR = B_k/V_k. It is
#      tuning-free (no per-dataset shape hyperparameter), monotone in
#      heterogeneity, and data-quantity-aware (fewer samples -> larger V_k ->
#      smaller alpha -> lean more on the global model).
#   5. Final client model = alpha_k * local_model + (1 - alpha_k) * global_model.
#
# Legacy saturating maps (kept as ablations / negative controls):
#   - Version B (relative scale s = mean_d): alpha_k = alpha_min +
#     (alpha_max-alpha_min)*(1-exp(-beta*d_k/mean_d)). Self-normalization by
#     mean_d makes the per-round average client map to a constant response, so
#     E[alpha | heterogeneity] is constant across heterogeneity levels. This is
#     the negative control (ablation C) that motivates the bias-variance design.
#   - Version A / fixed scale: same saturating map with a constant scale.
#
# Sphere bias-variance modes (--bv_mode sphere_se / sphere_scatter, 2026-08-27)
# ------------------------------------------------------------------------------
# The LEGACY bias-variance coefficient above computes B_k (divergence) in the
# NORMALIZED prototype space (unit sphere) but V_k (variance) around the
# UN-normalized prototype mean, in the RAW feature space. This is a genuine
# scale mismatch: B_k ~ O(0.01-0.1) (a squared distance between two unit
# vectors) while V_k ~ O(1e-4-1e-3) (a per-sample feature variance divided by
# a per-class sample count that is often in the hundreds to thousands for
# CIFAR-10/100). The ratio B_k/(B_k+V_k) is therefore driven far closer to 1
# than the bias-variance derivation intends, and alpha saturates near
# alpha_max for most clients regardless of heterogeneity -- exactly the
# "alpha stuck near 0.9, B_k and V_k wildly different scales" symptom this
# module's --bv_mode option addresses.
#
# Both new modes put B_k and V_k on the SAME unit-sphere scale:
#   - B_k (unchanged geometry, but the redundant /|C_k| class-count division
#     is REMOVED -- see compute_sphere_bias_variance_round):
#         B_k = sum_{c in valid} w_{k,c} * ||p_k^c - p_g^c(t-1)||_2^2
#   - V_k (sphere_se, "standard-error" variant -- keeps the /n_{k,c} sample-
#     count division, so it is data-quantity-aware exactly like the legacy
#     mode, but now scaled by 1/R_{k,c}^2, the delta-method correction that
#     converts a variance around the UN-normalized mean into a variance of
#     the RE-normalized (unit) prototype direction):
#         V_k = sum_{c in valid} w_{k,c} * s^2_{k,c,tan} / (n_{k,c} * R_{k,c}^2)
#   - V_k (sphere_scatter, "dispersion" variant -- the RECOMMENDED main
#     configuration for actually fixing the saturation: drops the /n_{k,c}
#     division, since with n_{k,c} in the hundreds-to-thousands range for
#     CIFAR-10/100 the /n_{k,c} term keeps V_k three orders of magnitude
#     below B_k even after the 1/R^2 correction, which still saturates alpha
#     near alpha_max -- see FedDAP_BK_VK_code_review_summary discussion):
#         V_k = sum_{c in valid} w_{k,c} * s^2_{k,c,tan} / R_{k,c}^2
#   where w_{k,c} = n_{k,c} / sum_{j in valid} n_{k,j} (identical weights and
#   identical valid-class set for B_k and V_k -- the legacy mode does not
#   guarantee this: its B_k weights are only renormalized over the classes
#   common to local+global prototypes, while its V_k is a plain unweighted
#   per-class average).
#
# sphere_se keeps the data-quantity-aware bias-variance story fully intact
# (only the geometry is corrected) but is documented to still saturate alpha
# near alpha_max at realistic CIFAR-10/100 sample counts; it is kept as an
# ablation that isolates "geometry-only" correction. sphere_scatter is the
# recommended configuration when the goal is to actually de-saturate alpha:
# it reinterprets V_k as the class's intrinsic angular DISPERSION on the unit
# sphere (a mismatch-to-dispersion ratio, not a strict estimator-variance
# proxy) rather than a per-round estimation variance, trading away the
# 1/n_{k,c} data-quantity-awareness claim for a coefficient that is actually
# responsive to heterogeneity instead of pinned at the ceiling. See
# compute_sphere_bias_variance_round for the full derivation and the exact
# valid-class / fallback rules; --bv_mode legacy (the default) is untouched
# and continues to reproduce all prior byte-identical results.



import copy
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


# -------------------------------------------------------------------------
# Prototype utilities
# -------------------------------------------------------------------------

def compute_local_prototypes(
    model: nn.Module,
    loader: DataLoader,
    num_classes: int,
    device: torch.device,
) -> Dict[int, torch.Tensor]:
    """
    Compute per-class mean feature vectors (prototypes) on the local dataset.

    Returns
    -------
    proto_dict : {class_id: tensor of shape (feature_dim,)}
                 Only classes present in the local data are included.
    """
    model.eval()
    class_feats: Dict[int, List[torch.Tensor]] = {}

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            feats = model.extract_features(x)   # (B, feature_dim), L2-normalized
            for label, feat in zip(y.tolist(), feats):
                class_feats.setdefault(label, []).append(feat.cpu())

    proto_dict: Dict[int, torch.Tensor] = {}
    for c, feat_list in class_feats.items():
        stacked = torch.stack(feat_list, dim=0)  # (N_c, D)
        proto = stacked.mean(dim=0)              # (D,)
        proto = F.normalize(proto, dim=0)        # keep on unit sphere
        proto_dict[c] = proto

    return proto_dict


def compute_class_sphere_stats(
    features: torch.Tensor,
    eps_r: float = 1e-6,
) -> Dict[str, object]:
    """
    Per-class sphere statistics for one client's samples of one class, given
    the (n_c, D) stack of PER-SAMPLE feature vectors. model.extract_features
    already L2-normalizes each sample (dim=1), so z_i = h_i / ||h_i|| holds
    on the input; this function re-normalizes defensively so it is also
    correct when unit-tested on synthetic tensors independent of the
    model/loader.

    Computes, in one pass:
      - the mean direction m = mean_i(z_i) and its resultant length
        R = ||m||_2 (R in [0,1]; R -> 1 means this class's per-sample feature
        directions are tightly concentrated at this client, R -> 0 means they
        are spread out or even cancel),
      - the unit class prototype p = m / R (the SAME quantity as the legacy
        prototype: both are the L2-normalized mean of the per-sample
        normalized features),
      - the total scatter s^2_total = (1/n_c) * sum_i ||z_i - m||^2 (biased,
        matches the legacy intra-class variance formula exactly -- see
        compute_local_prototype_stats), and
      - its decomposition into a RADIAL component (along the prototype
        direction p) and a TANGENTIAL component (orthogonal to p), each as an
        UNBIASED trace estimate (divided by n_c - 1). Because every z_i lives
        on the unit sphere, only the tangential scatter reflects uncertainty
        in the prototype's DIRECTION; the radial scatter mostly reflects
        random fluctuation of ||z_i|| around R and is excluded from the
        sphere_se / sphere_scatter variance proxies (see
        compute_sphere_bias_variance_round) precisely because a fluctuation
        along the prototype's own direction does not move the prototype's
        direction after re-normalization.

    Self-consistency identity (checked in theory_selfcheck.py, not enforced
    at runtime): since every z_i is a unit vector, expanding the square gives
    the EXACT identity
        s^2_total = (1/n_c) * sum_i ||z_i - m||^2 = 1 - R^2 .
    s2_tan + s2_rad, after converting the unbiased n_c-1 estimates back to
    the biased n_c scale, should reproduce this same total to within floating
    point tolerance; a mismatch would indicate a bug in the radial/tangential
    split.

    Parameters
    ----------
    features : (n_c, D) tensor of per-sample feature vectors for one class
               (assumed already unit-norm; re-normalized here defensively)
    eps_r    : floor to avoid division blow-up when R ~ 0

    Returns
    -------
    dict with keys:
      prototype : unit tensor (D,), p = m/R (falls back to the raw mean
                  vector, un-normalized, if R <= eps_r -- direction is
                  undefined when the per-sample directions cancel exactly)
      count     : n_c (int)
      R         : resultant length ||m||_2 (float in [0,1])
      s2_total  : biased total scatter (1/n_c) * sum ||z_i-m||^2 (float)
      s2_tan    : unbiased tangential scatter, or None if n_c < 2 or R <= eps_r
      s2_rad    : unbiased radial scatter, or None if n_c < 2 or R <= eps_r
    """
    z = F.normalize(features, p=2, dim=1, eps=1e-12)
    n_c = z.shape[0]
    mean_vec = z.mean(dim=0)
    R = float(torch.linalg.vector_norm(mean_vec))
    if R > eps_r:
        proto = F.normalize(mean_vec, dim=0)
    else:
        proto = mean_vec.clone()

    diffs = z - mean_vec.unsqueeze(0)
    s2_total = float((diffs ** 2).sum(dim=1).mean())

    if n_c >= 2 and R > eps_r:
        u = proto
        radial_scalar = diffs @ u                       # (n_c,)
        radial = radial_scalar.unsqueeze(1) * u.unsqueeze(0)
        tangent = diffs - radial
        s2_tan = float((tangent ** 2).sum() / (n_c - 1))
        s2_rad = float((radial ** 2).sum() / (n_c - 1))
    else:
        s2_tan = None
        s2_rad = None

    return {
        "prototype": proto,
        "count": n_c,
        "R": R,
        "s2_total": s2_total,
        "s2_tan": s2_tan,
        "s2_rad": s2_rad,
    }


def compute_local_prototype_stats_v2(
    model: nn.Module,
    loader: DataLoader,
    num_classes: int,
    device: torch.device,
) -> Dict[int, Dict[str, object]]:
    """
    Single-pass computation of full per-class sphere statistics (see
    compute_class_sphere_stats) for every class present in the local data.
    This is the ONE feature-extraction pass shared by both the legacy
    bias-variance path and the sphere_se / sphere_scatter modes: the legacy
    proto/var/count dicts consumed by compute_prototype_divergence /
    compute_client_variance can be trivially re-derived from this dict's
    "prototype" / "s2_total" / "count" fields (byte-identical to calling
    compute_local_prototype_stats directly), so switching --bv_mode never
    costs an extra forward pass over the data. feddap_local_train calls
    this ONCE per round and derives whichever (B_k, V_k) pair --bv_mode asks
    for from the same stats dict.

    Returns
    -------
    {class_id: {prototype, count, R, s2_total, s2_tan, s2_rad}}
    """
    model.eval()
    class_feats: Dict[int, List[torch.Tensor]] = {}

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            feats = model.extract_features(x)   # (B, feature_dim), L2-normalized
            for label, feat in zip(y.tolist(), feats):
                class_feats.setdefault(label, []).append(feat.cpu())

    stats: Dict[int, Dict[str, object]] = {}
    for c, feat_list in class_feats.items():
        stacked = torch.stack(feat_list, dim=0)   # (N_c, D)
        stats[c] = compute_class_sphere_stats(stacked)
    return stats


def compute_local_prototype_stats(
    model: nn.Module,
    loader: DataLoader,
    num_classes: int,
    device: torch.device,
) -> Tuple[Dict[int, torch.Tensor], Dict[int, float], Dict[int, int]]:
    """
    Single-pass computation of, for each locally present class c:
      - the prototype p_k^c (L2-normalized mean feature), and
      - the intra-class feature variance s^2_{k,c} = (1/n_{k,c}) *
        sum_x ||f(x) - mean_x f(x)||_2^2  (summed over feature dims, i.e. the
        trace of the empirical feature covariance for that class), and
      - the per-class sample count n_{k,c}.

    The intra-class variance is the raw material for the LEGACY
    estimation-variance proxy V_k used by compute_client_variance /
    compute_alpha_biasvar (--bv_mode legacy, the default). It is computed
    around the mean of the PER-SAMPLE-normalized features m = mean_i(z_i)
    BEFORE m itself is projected onto the unit sphere (the prototype
    returned for divergence is still L2-normalized, matching
    compute_local_prototypes).

    NOTE on scale (see the "Sphere bias-variance modes" note at the top of
    this file): because m is not re-normalized before the variance is taken,
    this legacy variance is missing the 1/R^2 delta-method factor that
    relates Var(m) to Var(m/||m||), where R = ||m||_2 is the resultant
    length. This is exactly the correction the sphere_se / sphere_scatter
    modes apply (see compute_class_sphere_stats / compute_sphere_bias_variance
    _round) -- this function is kept byte-for-byte unchanged, and used only
    for --bv_mode legacy, so prior results remain exactly reproducible.

    Returns
    -------
    proto_dict : {c: L2-normalized prototype tensor (D,)}
    var_dict   : {c: intra-class feature variance s^2_{k,c} (float scalar)}
    count_dict : {c: n_{k,c} sample count for class c}
    """
    model.eval()
    class_feats: Dict[int, List[torch.Tensor]] = {}

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            feats = model.extract_features(x)   # (B, feature_dim)
            for label, feat in zip(y.tolist(), feats):
                class_feats.setdefault(label, []).append(feat.cpu())

    proto_dict: Dict[int, torch.Tensor] = {}
    var_dict: Dict[int, float] = {}
    count_dict: Dict[int, int] = {}

    for c, feat_list in class_feats.items():
        stacked = torch.stack(feat_list, dim=0)     # (N_c, D)
        mean_vec = stacked.mean(dim=0)              # (D,)
        # Intra-class variance = mean over samples of squared distance to the
        # class mean, summed over feature dimensions (trace of covariance).
        diffs = stacked - mean_vec.unsqueeze(0)     # (N_c, D)
        var_c = float((diffs ** 2).sum(dim=1).mean())
        proto_dict[c] = F.normalize(mean_vec, dim=0)
        var_dict[c] = var_c
        count_dict[c] = stacked.shape[0]

    return proto_dict, var_dict, count_dict


def compute_client_variance(
    var_dict: Dict[int, float],
    count_dict: Dict[int, int],
    use_count: bool = True,
    eps: float = 1e-8,
) -> float:
    """
    Aggregate the per-class intra-class variance into a single client-level
    estimation-variance proxy V_k for the bias-variance coefficient.

    Main method (use_count=True):

        V_k = (1/|C_k|) * sum_{c in C_k} s^2_{k,c} / n_{k,c}

    Dividing by n_{k,c} turns the intra-class feature spread into the variance
    of the class-mean ESTIMATOR (standard error squared): classes with few
    samples contribute more variance. Averaging over the client's classes gives
    a scalar V_k. This is what makes the resulting alpha_k data-quantity-aware:
    a client with scarce data has a large V_k, hence a smaller alpha_k, hence
    leans more on the global model.

    Ablation B' (use_count=False, the --var_no_count switch):

        V_k^{noN} = (1/|C_k|) * sum_{c in C_k} s^2_{k,c}

    The 1/n_{k,c} factor is removed, so V_k reflects only how spread the
    intra-class features are (an estimate of the population intra-class variance
    sigma^2_c), NOT how well the class mean is estimated. This deletes exactly
    the data-quantity-awareness of alpha_k while keeping the coefficient's
    adaptive B/(B+lam*V) structure intact -- a single-knob ablation that
    isolates the contribution of the standard-error 1/n term. NOTE: removing /n
    changes the numeric scale of V_k by orders of magnitude, so the caller must
    re-match the operating point with a variance weight lam' (a dimension
    aligner, NOT a tuned hyperparameter) for a controlled comparison; see
    train.py --biasvar_lambda used together with --var_no_count.

    Parameters
    ----------
    var_dict   : {c: intra-class feature variance s^2_{k,c}}
    count_dict : {c: sample count n_{k,c}}
    use_count  : True -> divide by n_{k,c} (main method, standard-error^2);
                 False -> do NOT divide (ablation B', population-variance proxy)
    eps        : floor on n_{k,c} to avoid division by zero

    Returns
    -------
    V_k : float scalar (>= 0)
    """
    classes = list(var_dict.keys())
    if not classes:
        return 0.0
    total = 0.0
    for c in classes:
        if use_count:
            n_c = max(count_dict.get(c, 0), 1)
            total += var_dict[c] / max(n_c, eps)
        else:
            # Ablation B': population intra-class variance, no 1/n factor.
            total += var_dict[c]
    return total / max(len(classes), 1)


def compute_prototype_divergence(
    local_protos: Dict[int, torch.Tensor],
    global_protos: Dict[int, torch.Tensor],
    client_class_counts: Dict[int, int],
) -> float:

    """
    Compute weighted L2 divergence between local and global prototypes.

    d_k = (1/|C_k|) * sum_{c in C_k} (n_{k,c}/n_k) * ||p_k^c - p_g^c||_2^2

    NOTE on the weighting (see the "Sphere bias-variance modes" note at the
    top of this file): the (n_{k,c}/n_k) weights use n_k = TOTAL local sample
    count (sum over ALL of the client's classes), but the sum only runs over
    common_classes = local_protos.keys() & global_protos.keys(). If some
    local class is absent from global_protos (only possible before
    apply_prototype_padding backfills it, or in a synthetic/unit-test call
    that skips padding), the weights here do not sum to 1 over
    common_classes. This function is kept unchanged for --bv_mode legacy;
    compute_sphere_bias_variance_round below re-normalizes weights over its
    OWN valid-class set instead, closing this gap for the sphere_se /
    sphere_scatter modes.

    Parameters
    ----------
    local_protos        : {c: local prototype for class c}
    global_protos       : {c: global prototype for class c}
    client_class_counts : {c: number of samples of class c at this client}

    Returns
    -------
    divergence : float scalar
    """
    total_samples = sum(client_class_counts.values())
    common_classes = set(local_protos.keys()) & set(global_protos.keys())

    if not common_classes:
        return 0.0

    weighted_div = 0.0
    for c in common_classes:
        weight = client_class_counts.get(c, 0) / max(total_samples, 1)
        diff = local_protos[c] - global_protos[c]
        weighted_div += weight * float((diff ** 2).sum())

    # Average over number of local classes (not just common classes)
    divergence = weighted_div / max(len(local_protos), 1)
    return divergence


def compute_sphere_bias_variance_round(
    local_stats: Dict[int, Dict[str, object]],
    global_protos: Dict[int, torch.Tensor],
    count_dict: Dict[int, int],
    mode: str = "scatter",
    var_history: Optional[Dict[int, float]] = None,
    global_var_history: Optional[float] = None,
    eps_r: float = 1e-6,
    scatter_lambda: float = 1.0,
) -> Tuple[float, float, Dict[int, float]]:
    """
    Sphere-aligned (B_k, V_k) for --bv_mode in {"se", "scatter", "scatter_no_r2"}.
    All three put B_k on the SAME unit-sphere squared-distance scale, using
    the SAME valid-class set and the SAME sample-proportional class weights
    for both terms (unlike the legacy compute_prototype_divergence /
    compute_client_variance pair, which use different weighting/averaging
    conventions -- see the notes on each of those functions).

        valid classes C_k^valid = {c : c in global_protos, n_{k,c} > 0}
        w_{k,c} = n_{k,c} / sum_{j in C_k^valid} n_{k,j}

        B_k = sum_{c in C_k^valid} w_{k,c} * ||p_k^c - p_g^c||_2^2

        mode == "se"           : V_k = sum_c w_{k,c} * s^2_{k,c,tan} / (n_{k,c} * (R_{k,c}^2 + eps_r))
        mode == "scatter"      : V_k = sum_c w_{k,c} * s^2_{k,c,tan} / (R_{k,c}^2 + eps_r)
        mode == "scatter_no_r2": V_k = scatter_lambda * sum_c w_{k,c} * s^2_{k,c,tan}
                                  (2026-08-27 ablation, isolates the 1/R^2
                                  delta-method correction: drops it entirely,
                                  keeping the /n_{k,c}-free "scatter"
                                  structure otherwise identical. This is the
                                  sphere-theory analogue of the legacy
                                  --var_no_count ablation B' -- same "delete
                                  one factor from V_k's denominator, then
                                  rescale by a single global constant to
                                  re-match the operating point" pattern, but
                                  isolating the GEOMETRIC 1/R^2 correction
                                  instead of the sample-count 1/n_{k,c}
                                  factor. scatter_lambda plays the same role
                                  as legacy's lambda' -- see
                                  compute_sphere_lambda.py for how to derive
                                  it a priori from a short, accuracy-blind
                                  probe run (R_{k,c} depends on the trained
                                  model's features, so unlike legacy's
                                  lambda' it cannot be computed from the
                                  Dirichlet partition alone before any
                                  training).

    p_g^c here is taken from `global_protos` as passed in by the caller --
    train.py passes the PREVIOUS round's global prototypes (global_protos is
    only reassigned to new_global_protos AFTER feddap_local_train returns for
    every client this round), so this already uses p_g^{t-1} and avoids the
    self-inclusion effect where a client's own local prototype leaks into the
    global prototype it is being compared against.

    Single-sample classes (n_{k,c} == 1): s2_tan is None from
    compute_class_sphere_stats (no within-class spread can be measured from
    one sample), so V_{k,c} cannot be computed directly. Per the review
    discussion, such classes are NOT dropped from B_k (dropping rare-class
    signal would defeat the point of a Non-IID-aware coefficient); instead
    V_{k,c} is filled in with this priority order:
        1. median of this client's OTHER valid classes' V_{k,c} this round;
        2. this class's EMA-smoothed V_{k,c} from a previous round
           (var_history[c], maintained by the caller in train.py);
        3. this round's GLOBAL median V_{k,c} across all (client, class)
           pairs with a valid s2_tan (global_var_history, computed by the
           caller from the OTHER clients already processed this round, or a
           previous round's global median if this is the very first round);
    a class that still has no fallback (e.g. round 1, single client, single
    sample, nothing to fall back on anywhere) is dropped from B_k/V_k rather
    than inventing a value with no basis.

    Parameters
    ----------
    local_stats         : this client's {class: sphere-stats dict} from
                          compute_local_prototype_stats_v2
    global_protos       : {class: unit prototype tensor} -- PREVIOUS round's
                          global prototypes (p_g^{t-1})
    count_dict          : {class: n_{k,c}} for THIS client (same n_{k,c}
                          source as local_stats -- both come from the same
                          feature-extraction pass, so B_k and V_k are
                          guaranteed to use identical counts)
    mode                : "se" or "scatter" (see formulas above)
    var_history         : optional {class: EMA V_{k,c}} for single-sample
                          fallback tier 2 (maintained per-client by the
                          caller; not mutated by this function)
    global_var_history  : optional float, this round's running global median
                          V_{k,c} for single-sample fallback tier 3
    eps_r               : floor added to R^2 to avoid division blow-up

    Returns
    -------
    B_k          : float
    V_k          : float
    per_class_Vc : {class: V_{k,c}} actually used (post-fallback), for the
                  caller to fold into var_history's EMA update and into
                  global_var_history's running median for later clients /
                  later rounds
    """
    valid = [c for c in local_stats.keys()
             if c in global_protos and count_dict.get(c, 0) > 0]
    if not valid:
        return 0.0, 0.0, {}

    total_n = sum(count_dict[c] for c in valid)
    if total_n <= 0:
        return 0.0, 0.0, {}

    # First pass: collect the classes with a directly measurable s2_tan
    # (n_{k,c} >= 2 and R_{k,c} > eps_r) so the tier-1 fallback (this
    # client's own median) can be computed before the second pass fills in
    # single-sample classes.
    direct_Vc: Dict[int, float] = {}
    for c in valid:
        s2_tan = local_stats[c]["s2_tan"]
        R = local_stats[c]["R"]
        if s2_tan is None:
            continue
        r2 = R * R + eps_r
        n_c = count_dict[c]
        if mode == "se":
            direct_Vc[c] = s2_tan / (n_c * r2)
        elif mode == "scatter":
            direct_Vc[c] = s2_tan / r2
        elif mode == "scatter_no_r2":
            # Ablation: drop the 1/R^2 delta-method correction entirely,
            # keeping the /n_{k,c}-free "scatter" structure. scatter_lambda
            # is the dimension-aligner constant (see docstring) applied
            # uniformly so the operating point can be re-matched to the main
            # sphere_scatter run without per-class/per-client tuning.
            direct_Vc[c] = scatter_lambda * s2_tan
        else:
            raise ValueError(f"Unknown mode: {mode!r} "
                             f"(expected 'se', 'scatter', or 'scatter_no_r2')")

    client_median = float(np.median(list(direct_Vc.values()))) if direct_Vc else None

    per_class_Vc: Dict[int, float] = {}
    B_k = 0.0
    V_k = 0.0
    for c in valid:
        w = count_dict[c] / total_n
        proto_local = local_stats[c]["prototype"]
        proto_global = global_protos[c]
        d2 = float((proto_local - proto_global).pow(2).sum())
        B_k += w * d2

        if c in direct_Vc:
            v_c = direct_Vc[c]
        elif client_median is not None:
            v_c = client_median
        elif var_history is not None and c in var_history:
            v_c = var_history[c]
        elif global_var_history is not None:
            v_c = global_var_history
        else:
            # No fallback available anywhere: exclude this class from V_k
            # (and, to keep B_k/V_k on the same valid set as documented,
            # from B_k too) rather than inventing a value with no basis.
            B_k -= w * d2
            continue

        per_class_Vc[c] = v_c
        V_k += w * v_c

    return float(max(B_k, 0.0)), float(max(V_k, 0.0)), per_class_Vc


# -------------------------------------------------------------------------
# FedDAP server-side aggregation
# -------------------------------------------------------------------------

def feddap_aggregate(
    client_params: List[Dict[str, torch.Tensor]],
    client_divergences: List[float],
    global_protos: Dict[int, torch.Tensor],
    all_local_protos: List[Dict[int, torch.Tensor]],
    gamma: float = 1.0,
    num_classes: int = 10,
    uniform_agg: bool = False,
    client_sample_counts: Optional[List[int]] = None,
    divergence_agg: bool = False,
) -> Tuple[Dict[str, torch.Tensor], Dict[int, torch.Tensor]]:
    """
    Aggregate model parameters and update global prototypes.

    Aggregation weighting (DECOUPLED design, 2026-08-11)
    ----------------------------------------------------
    The MAIN method uses standard FedAvg sample-count weights
    w_k = n_k / sum_j n_j (client_sample_counts). The prototype divergence d_k
    is deliberately NOT used to weight the shared backbone anymore: it only
    feeds the personalization coefficient alpha_k (see compute_alpha_biasvar)
    and the prototype update. Rationale: under label-skew Non-IID, the clients
    holding rare classes have the LARGEST d_k, so the old divergence-weighted
    scheme softmax(-gamma*d_k) DOWN-weighted exactly the only information source
    for those rare classes and starved the global model on the long tail
    (Global Acc collapsed at high heterogeneity, e.g. 48.98% at Dirichlet
    a=0.1). Decoupling aggregation from d_k restores a healthy shared backbone
    (Global Acc >= FedAvg) while leaving the bias-variance personalization
    theory untouched.

    divergence_agg=True re-enables the legacy softmax(-gamma*standardized(d_k))
    weighting as a DIAGNOSTIC / appendix ablation only (it is documented to hurt
    the global model at high heterogeneity). uniform_agg=True forces plain 1/K
    averaging.

    Parameters
    ----------
    client_params        : list of state_dicts from each client
    client_divergences   : prototype divergence d_k for each client (used for
                           the prototype update weights, and for aggregation
                           weights only if divergence_agg=True)
    global_protos        : current global prototypes
    all_local_protos     : list of local proto dicts from each client
    gamma                : temperature for the legacy divergence softmax
                           (only used when divergence_agg=True)
    num_classes          : total number of classes
    uniform_agg          : force uniform 1/K aggregation weights
    client_sample_counts : per-client total sample counts n_k; when provided
                           (and divergence_agg=False, uniform_agg=False) the
                           MAIN FedAvg sample-count weighting is used
    divergence_agg       : diagnostic ablation -- re-enable the legacy
                           divergence-weighted aggregation softmax(-gamma*z(d_k))

    Returns
    -------
    new_params  : aggregated global model state_dict
    new_protos  : updated global prototypes
    """
    n = len(client_params)
    divs = np.array(client_divergences, dtype=np.float64)

    if uniform_agg:
        # Ablation: uniform aggregation weights (plain 1/K averaging).
        weights = np.ones(n) / n
    elif divergence_agg:
        # Diagnostic / appendix ablation ONLY: legacy divergence-weighted
        # aggregation softmax(-gamma * standardized(d_k)). Standardizing d_k
        # makes gamma a scale-invariant temperature (raw d_k ~ 0.05 would
        # otherwise collapse the softmax to uniform). This scheme is documented
        # to DEGRADE the global model at high heterogeneity because it
        # down-weights the rare-class clients; it is NOT the main method.
        mean_d = divs.mean()
        std_d = divs.std() + 1e-8
        z_divs = (divs - mean_d) / std_d
        log_weights = -gamma * z_divs
        log_weights -= log_weights.max()   # numerical stability
        weights = np.exp(log_weights)
        weights = weights / weights.sum()
    elif client_sample_counts is not None:
        # MAIN method: standard FedAvg sample-count weights w_k = n_k / sum n_j.
        counts = np.array(client_sample_counts, dtype=np.float64)
        total = counts.sum()
        weights = (counts / total) if total > 0 else (np.ones(n) / n)
    else:
        # Fallback when no sample counts are supplied: uniform average.
        weights = np.ones(n) / n


    # Weighted average of model parameters.
    #
    # Build the weight tensor on the same device as the client parameters so
    # CUDA runs do not hit a device-mismatch error. Using an incremental
    # weighted sum (accum.add_) instead of torch.stack avoids allocating a
    # temporary (K x param_shape) tensor, which reduces peak VRAM from
    # O(K * P) to O(P) per parameter key.
    ref_device = client_params[0][next(iter(client_params[0]))].device
    w_tensor = torch.tensor(weights, dtype=torch.float32, device=ref_device)  # (K,)

    new_params: Dict[str, torch.Tensor] = {}
    for key in client_params[0].keys():
        accum = torch.zeros_like(client_params[0][key], dtype=torch.float32)
        for k in range(n):
            accum.add_(client_params[k][key].to(dtype=torch.float32,
                                                 device=ref_device) * w_tensor[k])
        new_params[key] = accum

    # Update global prototypes: weighted average of local prototypes
    proto_sum: Dict[int, torch.Tensor] = {}
    proto_weight_sum: Dict[int, float] = {}

    for k, local_protos in enumerate(all_local_protos):
        for c, proto in local_protos.items():
            if c not in proto_sum:
                proto_sum[c] = torch.zeros_like(proto)
                proto_weight_sum[c] = 0.0
            proto_sum[c] += weights[k] * proto
            proto_weight_sum[c] += weights[k]

    new_protos: Dict[int, torch.Tensor] = {}
    for c in range(num_classes):
        if c in proto_sum:
            raw = proto_sum[c] / max(proto_weight_sum[c], 1e-8)
            new_protos[c] = F.normalize(raw, dim=0)
        elif c in global_protos:
            # Keep old prototype if no client has this class this round
            new_protos[c] = global_protos[c]

    return new_params, new_protos


# -------------------------------------------------------------------------
# FedDAP client local training
# -------------------------------------------------------------------------

def apply_prototype_padding(
    local_protos: Dict[int, torch.Tensor],
    global_protos: Dict[int, torch.Tensor],
    num_classes: int,
) -> Dict[int, torch.Tensor]:
    """
    Prototype Padding (borrowed from FedAPA): for any class absent in
    local_protos but present in global_protos, fill with the global prototype.
    This prevents missing classes from biasing d_k computation and ensures
    a complete prototype set for contrastive alignment.
    """
    padded = dict(local_protos)
    for c in range(num_classes):
        if c not in padded and c in global_protos:
            padded[c] = global_protos[c]
    return padded


def feddap_local_train(
    model: nn.Module,
    global_params: Dict[str, torch.Tensor],
    global_protos: Dict[int, torch.Tensor],
    loader: DataLoader,
    num_classes: int,
    local_epochs: int,
    lr: float,
    beta: float,
    device: torch.device,
    client_class_counts: Dict[int, int],
    warmup_rounds: int = 10,
    current_round: int = 1,
    var_use_count: bool = True,
    bv_mode: str = "legacy",
    var_history: Optional[Dict[int, float]] = None,
    global_var_history: Optional[float] = None,
    scatter_lambda: float = 1.0,
) -> Tuple[Dict[str, torch.Tensor], Dict[int, torch.Tensor], float, float, Dict[int, float]]:
    """
    Run local training for one communication round (FedDAP v3).


    Key changes vs v2:
    - No proximal term (mu=0): alpha_k blending is the personalization mechanism
    - Prototype Padding: fill missing classes from global prototypes (from FedAPA)
    - Warm-up schedule: standard SGD for first warmup_rounds, then alpha kicks in

    bv_mode selects how (divergence, variance) = (B_k, V_k) are computed from
    the SAME post-training feature-extraction pass (see the "Sphere
    bias-variance modes" note at the top of this file):
      "legacy"          (default) : byte-identical to all prior runs --
                                    compute_local_prototype_stats +
                                    compute_prototype_divergence +
                                    compute_client_variance(use_count=
                                    var_use_count).
      "sphere_se"                : compute_sphere_bias_variance_round(mode=
                                    "se") -- geometry-corrected (1/R^2) but
                                    still divides by n_{k,c}; documented to
                                    still saturate alpha near alpha_max at
                                    realistic CIFAR-10/100 sample counts.
      "sphere_scatter"           : compute_sphere_bias_variance_round(mode=
                                    "scatter") -- RECOMMENDED main
                                    configuration for de-saturating alpha;
                                    drops the /n_{k,c} division so B_k and
                                    V_k land on the same order of magnitude.

    Returns
    -------
    local_params      : updated local model state_dict
    local_protos      : computed local prototypes (with padding) after training
    divergence        : prototype divergence d_k (the bias proxy B_k)
    variance          : client-level estimation-variance proxy V_k (intra-class
                        feature variance / sample count, averaged over classes);
                        consumed by the bias-variance optimal alpha_k
    per_class_variance : {class: V_{k,c} used this round} -- empty dict for
                        bv_mode="legacy" (per-class values are not exposed by
                        the legacy path); populated for the sphere modes so
                        the caller (train.py) can maintain var_history's EMA
                        and the running global_var_history median for the
                        single-sample fallback.
    """
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9,
                                weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    # Standard SGD - no proximal term; personalization via alpha blending only
    for _ in range(local_epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()

    per_class_variance: Dict[int, float] = {}

    if bv_mode == "legacy":
        # Compute local prototypes AND intra-class variance in a single pass
        # after training. The prototypes drive divergence (bias proxy B_k);
        # the intra-class variance / sample count gives the estimation-
        # variance proxy V_k used by the bias-variance optimal alpha
        # (compute_alpha_biasvar). Byte-identical to all prior runs.
        local_protos, var_dict, count_dict = compute_local_prototype_stats(
            model, loader, num_classes, device
        )

        # Compute prototype divergence (bias proxy B_k)
        divergence = compute_prototype_divergence(
            local_protos, global_protos, client_class_counts
        )

        # Aggregate per-class intra-class variance into the client-level V_k.
        # var_use_count=True is the main method (V_k = s^2 / n_c, standard-error^2,
        # data-quantity-aware). var_use_count=False is ablation B' (--var_no_count):
        # drop the 1/n_c factor to remove data-quantity-awareness.
        variance = compute_client_variance(var_dict, count_dict,
                                            use_count=var_use_count)
    elif bv_mode in ("sphere_se", "sphere_scatter", "sphere_scatter_no_r2"):
        # ONE feature-extraction pass gives full per-class sphere statistics
        # (prototype, R, s2_tan, s2_rad, count); both B_k and V_k are derived
        # from this same dict with identical valid-class sets and weights.
        local_stats = compute_local_prototype_stats_v2(
            model, loader, num_classes, device
        )
        # local_protos in the legacy {class: prototype tensor} shape, for
        # apply_prototype_padding / feddap_aggregate (which are unchanged and
        # operate purely on prototype tensors regardless of bv_mode).
        local_protos = {c: s["prototype"] for c, s in local_stats.items()}
        count_dict = {c: s["count"] for c, s in local_stats.items()}

        _sphere_mode_map = {"sphere_se": "se", "sphere_scatter": "scatter",
                           "sphere_scatter_no_r2": "scatter_no_r2"}
        sphere_mode = _sphere_mode_map[bv_mode]
        divergence, variance, per_class_variance = compute_sphere_bias_variance_round(
            local_stats=local_stats,
            global_protos=global_protos,
            count_dict=count_dict,
            mode=sphere_mode,
            var_history=var_history,
            global_var_history=global_var_history,
            scatter_lambda=scatter_lambda,
        )
    else:
        raise ValueError(f"Unknown bv_mode: {bv_mode!r} "
                         f"(expected 'legacy', 'sphere_se', 'sphere_scatter', "
                         f"or 'sphere_scatter_no_r2')")

    return model.state_dict(), local_protos, divergence, variance, per_class_variance



def blend_models(
    local_params: Dict[str, torch.Tensor],
    global_params: Dict[str, torch.Tensor],
    alpha: float,
) -> Dict[str, torch.Tensor]:
    """
    Blend local and global model parameters.
    theta_personalized = alpha * theta_local + (1 - alpha) * theta_global
    """
    blended = {}
    for key in local_params:
        blended[key] = alpha * local_params[key].float() + \
                       (1.0 - alpha) * global_params[key].float()
    return blended


# -------------------------------------------------------------------------
# Adaptive personalization coefficient
# -------------------------------------------------------------------------

def compute_alpha_k(
    divergence: float,
    all_divergences: Optional[List[float]] = None,
    beta: float = 1.0,
    scale: float = 0.1,
    alpha_min: float = 0.1,
    alpha_max: float = 0.9,
    use_relative_scale: bool = True,
    mean_divergence: Optional[float] = None,
    eps: float = 1e-3,
) -> float:
    """
    Compute adaptive personalization coefficient for one client from the
    prototype divergence d_k.

        alpha_k = alpha_min + (alpha_max - alpha_min) * (1 - exp(-beta * d_k / s))

    where the temperature s is either the per-round mean divergence (Version B,
    the default) or a FIXED scale (Version A / ablation-2).

    Version B: relative-divergence scale (default, use_relative_scale=True)
    ----------------------------------------------------------------------
    Setting s = mean_d (the mean of d_k across clients this round) makes the
    ratio d_k / s a RELATIVE heterogeneity: how divergent this client is versus
    the current round's average. This removes the only real shape hyperparameter
    (the fixed scale) because:
      - The map auto-rescales to the absolute divergence magnitude, which varies
        by ~5x across heterogeneity levels (mean_d ~ 0.066 at Dirichlet a=0.1 vs
        ~0.013 at a=1.0). A single FIXED scale is well-calibrated at only one
        heterogeneity level and mis-calibrates (alpha collapses to alpha_min at
        low heterogeneity, or saturates at alpha_max at high heterogeneity)
        elsewhere. s = mean_d stays calibrated at every level automatically.
      - beta is left at 1.0: with s = mean_d, an average-divergence client
        (d_k = mean_d) always maps to the same response 1 - e^-beta, so beta no
        longer needs tuning per dataset/heterogeneity.
    Numerical safety: mean_d can be tiny (even ~0) in the first rounds before
    prototypes have formed, which would blow up d_k / s. Guards:
      - the denominator is floored by eps,
      - the caller (train.py) passes an EMA-smoothed mean_d for stability,
      - the caller applies a warm-up schedule so alpha ramps in gradually.

    Version A / ablation-2: fixed scale (use_relative_scale=False)
    --------------------------------------------------------------
    Uses the constant `scale` argument as the temperature. This is the
    non-adaptive-scale baseline: it is well-calibrated only at the heterogeneity
    level whose mean_d ~ scale, and mis-calibrates at the others. The
    cross-heterogeneity sweep of this mode versus Version B is exactly what
    demonstrates the value of the relative (mean_d) scale.

    General properties of the saturating map (both versions):
      - Monotonic increasing in d_k: more heterogeneous clients rely more on
        their local model.
      - Bounded in [alpha_min, alpha_max]: alpha_max caps how "local" a client
        can go; alpha_min keeps a personalization floor after warm-up.
      - Clean IID degeneracy: d_k -> 0 gives alpha_k -> alpha_min (near-global).

    Parameters
    ----------
    divergence         : d_k for this client (absolute prototype divergence)
    all_divergences    : list of d_k across clients this round; used to derive
                         mean_d in Version B when mean_divergence is not given
    beta               : sensitivity of the saturating response (default 1.0)
    scale              : FIXED temperature; used only when use_relative_scale
                         is False (Version A / ablation-2)
    alpha_min          : lower bound of alpha (personalization floor)
    alpha_max          : upper bound of alpha (personalization cap)
    use_relative_scale : True -> Version B (s = mean_d); False -> fixed scale
    mean_divergence    : the (EMA-smoothed) mean divergence to use as s in
                         Version B; if None, falls back to mean(all_divergences)
    eps                : floor on the denominator to avoid division blow-up

    Returns
    -------
    alpha_k : float in [alpha_min, alpha_max]
    """
    d = max(float(divergence), 0.0)

    if use_relative_scale:
        # Version B: temperature = per-round (EMA-smoothed) mean divergence.
        if mean_divergence is not None:
            ref = float(mean_divergence)
        elif all_divergences is not None and len(all_divergences) > 0:
            ref = float(np.mean(all_divergences))
        else:
            ref = eps
        eff_scale = max(ref, eps)
    else:
        # Version A / ablation-2: fixed scale.
        fixed = scale if scale is not None else 0.1
        eff_scale = max(float(fixed), eps)

    response = 1.0 - math.exp(-beta * d / eff_scale)
    alpha_k = alpha_min + (alpha_max - alpha_min) * response
    return float(alpha_k)


def compute_biasvar_ratio(
    bias: float,
    variance: float,
    lam: float = 1.0,
    eps: float = 1e-8,
) -> float:
    """
    Raw bias-variance ratio B_k / (B_k + lam*V_k), BEFORE the affine mapping
    into [alpha_min, alpha_max] performed by compute_alpha_biasvar. Exposed
    separately so callers can diagnose SATURATION (ratio ~= 1, i.e. this
    client's alpha_k is being pinned at alpha_max regardless of the exact
    alpha_min/alpha_max choice) without duplicating compute_alpha_biasvar's
    internal logic.

    A ratio >= ~0.99 means alpha_k for this client is within ~1% of alpha_max
    for essentially any alpha_min/alpha_max choice -- this client contributes
    (near-)zero to std_alpha's spread because it is pinned at the ceiling.
    Tracking the fraction of clients with ratio >= 0.99 each round
    (frac_clipped_alpha_max in train.py's history) turns "std_alpha
    collapsed" from a correlational observation into a directly observed
    mechanism (see feddap_section6_review_notes.md, B2 / D1).

    Parameters
    ----------
    bias     : B_k, the squared-bias proxy (prototype divergence d_k)
    variance : V_k, the estimation-variance proxy
    lam      : global weight on the variance term (matches
               compute_alpha_biasvar's lam / --biasvar_lambda)
    eps      : floor on the denominator to avoid 0/0 when B_k = V_k = 0

    Returns
    -------
    ratio : float in [0, 1]
    """
    b = max(float(bias), 0.0)
    v = max(float(variance), 0.0)
    denom = b + lam * v
    if denom <= eps:
        return 0.0
    ratio = b / (denom + eps)
    return float(min(max(ratio, 0.0), 1.0))


def compute_alpha_biasvar(
    bias: float,
    variance: float,
    lam: float = 1.0,
    alpha_min: float = 0.1,
    alpha_max: float = 0.9,
    eps: float = 1e-8,
) -> float:
    """
    Bias-variance optimal personalization coefficient (FedDAP main method).

        alpha_k = alpha_min + (alpha_max - alpha_min) * B_k / (B_k + lam*V_k + eps)

    Derivation
    ----------
    The personalized model theta_k^pers = alpha*theta_local + (1-alpha)*theta_glob
    interpolates two estimators of the client optimum theta_k*:
      - theta_local: (approximately) unbiased for theta_k* but high variance V_k
        under scarce, non-IID local data;
      - theta_global: lower variance but biased for theta_k* by B_k (the global
        model does not match this client's distribution).
    Treating the two estimators as independent, the expected squared error of the
    blend is
        E||theta_k^pers - theta_k*||^2 ~ alpha^2 * V_k + (1 - alpha)^2 * B_k .
    Minimizing over alpha (setting the derivative to zero) gives the closed form
        alpha* = B_k / (B_k + V_k),
    i.e. the signal-to-noise ratio form alpha* = SNR/(1+SNR) with SNR = B_k/V_k.
    lam re-weights the variance term (lam=1 is the plain optimum; lam is a single
    global constant, NOT a per-dataset shape hyperparameter). The result is then
    affinely mapped into [alpha_min, alpha_max] to keep a global-regularization
    ceiling and a personalization floor, matching compute_alpha_k's bounds.

    NOTE (--bv_mode): this closed form and its "tuning-free" / "cross-level
    monotone" / "data-quantity-aware" properties below describe the LEGACY
    and sphere_se configurations, where V_k is genuinely an estimator
    variance (of the class mean / of the re-normalized prototype direction).
    Under --bv_mode sphere_scatter, V_k is reinterpreted as the class's
    intrinsic angular DISPERSION rather than a per-round estimation variance
    (see the "Sphere bias-variance modes" note at the top of this file); the
    resulting ratio B_k/(B_k+V_k) is then better described as a mismatch-to-
    dispersion ratio (an effect-size-like quantity) than a strict bias-
    variance-optimal estimator blend, and it trades away the 1/n_{k,c}
    data-quantity-awareness claim in exchange for actually being responsive
    to heterogeneity instead of saturating near alpha_max.

    Properties
    ----------
    - Tuning-free: B_k and V_k are both estimated from prototype statistics that
      are already uploaded; there is no scale/temperature to calibrate per
      dataset or per heterogeneity level.
    - Cross-level monotone: at higher heterogeneity B_k grows while V_k is
      governed by local sampling, so E[alpha_k | heterogeneity] increases with
      heterogeneity (Proposition 2) -- unlike the relative-scale Version B whose
      self-normalization pins E[alpha] to a constant (Proposition 3 / ablation C).
    - Data-quantity-aware: V_k ~ intra-class variance / sample count, so a client
      with few samples has large V_k, hence smaller alpha_k, leaning global.
    - Clean degeneracies: B_k -> 0 (client matches global) gives alpha -> alpha_min;
      V_k -> 0 (abundant, clean local data) gives alpha -> alpha_max.

    Parameters
    ----------
    bias      : B_k, the squared-bias proxy (prototype divergence d_k)
    variance  : V_k, the estimation-variance proxy (see compute_client_variance)
    lam       : global weight on the variance term (default 1.0)
    alpha_min : lower bound (personalization floor)
    alpha_max : upper bound (global-regularization ceiling)
    eps       : floor on the denominator to avoid 0/0 when B_k = V_k = 0

    Returns
    -------
    alpha_k : float in [alpha_min, alpha_max]
    """
    b = max(float(bias), 0.0)
    v = max(float(variance), 0.0)
    denom = b + lam * v
    if denom <= eps:
        # Both bias and variance ~0: no information to personalize. Fall back to
        # the personalization floor (behave like the near-global regime).
        ratio = 0.0
    else:
        ratio = b / (denom + eps)
    ratio = min(max(ratio, 0.0), 1.0)
    alpha_k = alpha_min + (alpha_max - alpha_min) * ratio
    return float(alpha_k)

# File contains AI-generated response based on internal company sources
