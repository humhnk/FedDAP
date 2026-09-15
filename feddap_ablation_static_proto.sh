#!/usr/bin/env bash
#
# feddap_ablation_static_proto.sh -- FedDAP Ablation 3: frozen global
# prototypes (isolates the mismatch term B_k only, per the paper).
#
# --ablation_static_proto freezes global_protos after round 1, so it only
# ever touches B_k (via d^2_{k,c} = ||p_k^c - p_g^c||^2 using a stale
# p_g^c); the dispersion term V_k (this client's own tangential feature
# scatter) is computed purely from THIS client's own features and does
# not read global_protos at all, so it is untouched by this ablation --
# this orthogonality is the main sanity check to run first.
#
# Results land in:
#   ./results_sphere/ablation_static_proto_alpha<DA>/
#
# Usage:
#   bash feddap_ablation_static_proto.sh
#   DEVICE=cuda bash feddap_ablation_static_proto.sh

set -euo pipefail

DATASET="${DATASET:-cifar10}"
NUM_CLIENTS="${NUM_CLIENTS:-10}"
ROUNDS="${ROUNDS:-200}"
LOCAL_EPOCHS="${LOCAL_EPOCHS:-2}"
LR="${LR:-0.01}"
BATCH_SIZE="${BATCH_SIZE:-128}"
EVAL_EVERY="${EVAL_EVERY:-5}"
SEED="${SEED:-42}"
DEVICE="${DEVICE:-auto}"
VAL_FRACTION="${VAL_FRACTION:-0.2}"
DATA_DIR="${DATA_DIR:-./data}"

BIASVAR_LAMBDA="${BIASVAR_LAMBDA:-1.0}"
WARMUP_ROUNDS="${WARMUP_ROUNDS:-10}"
ALPHA_MIN="${ALPHA_MIN:-0.1}"
ALPHA_MAX="${ALPHA_MAX:-0.9}"

RESULTS_BASE="${RESULTS_BASE:-./results_sphere}"
DIRICHLET_ALPHAS="${DIRICHLET_ALPHAS:-0.1 0.3 0.5 0.7 1.0}"
PER_CLIENT_LOG_EVERY="${PER_CLIENT_LOG_EVERY:-10}"

for DA in $DIRICHLET_ALPHAS; do
    OUT_DIR="$RESULTS_BASE/ablation_static_proto_alpha${DA}"
    LOG_DIR="$RESULTS_BASE/logs"
    mkdir -p "$LOG_DIR"

    echo ""
    echo "============================================================"
    echo ">> [FedDAP] ABLATION-3: static proto (frozen after round 1)"
    echo ">> Dirichlet_alpha=$DA  seed=$SEED"
    echo ">> results -> $OUT_DIR"
    echo "============================================================"

    python train.py \
        --dataset              "$DATASET" \
        --num_clients          "$NUM_CLIENTS" \
        --rounds               "$ROUNDS" \
        --alpha                "$DA" \
        --alpha_mode           biasvar \
        --bv_mode              sphere_scatter \
        --biasvar_lambda       "$BIASVAR_LAMBDA" \
        --local_epochs         "$LOCAL_EPOCHS" \
        --lr                   "$LR" \
        --warmup_rounds        "$WARMUP_ROUNDS" \
        --alpha_min            "$ALPHA_MIN" \
        --alpha_max            "$ALPHA_MAX" \
        --batch_size           "$BATCH_SIZE" \
        --eval_every           "$EVAL_EVERY" \
        --seed                 "$SEED" \
        --val_fraction         "$VAL_FRACTION" \
        --device               "$DEVICE" \
        --data_dir             "$DATA_DIR" \
        --results_dir          "$OUT_DIR" \
        --ablation_static_proto \
        --per_client_log_every "$PER_CLIENT_LOG_EVERY" \
        --ablation_arm_tag     "static_proto" \
        2>&1 | tee "$LOG_DIR/ablation_static_proto_alpha${DA}.log"
done

echo ""
echo "FedDAP Ablation-3 (static proto) done."
echo ""
echo "Expected: B_k systematically INFLATED at every delta (frozen"
echo "prototypes go stale); V_k ~UNCHANGED (computed purely from this"
echo "client's own features, never reads global_protos)."

# File contains AI-generated response based on internal company sources
