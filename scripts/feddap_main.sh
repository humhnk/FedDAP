#!/usr/bin/env bash
#
# feddap_main.sh -- main experiment for FedDAP.
#
# Runs the FedDAP method (--bv_mode sphere_scatter) across the full
# Dirichlet heterogeneity sweep. See the paper for the full derivation of
# the mismatch/dispersion-based personalization coefficient this script
# instantiates.
#
# Results land in:
#   ./results_sphere/main_sphere_alpha0.1/  ... alpha1.0/
#
# Usage:
#   bash feddap_main.sh
#   DEVICE=cuda bash feddap_main.sh
#   DIRICHLET_ALPHAS="0.1 0.5" bash feddap_main.sh   # subset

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
    OUT_DIR="$RESULTS_BASE/main_sphere_alpha${DA}"
    LOG_DIR="$RESULTS_BASE/logs"
    mkdir -p "$LOG_DIR"

    echo ""
    echo "============================================================"
    echo ">> [FedDAP] MAIN  Dirichlet_alpha=$DA  seed=$SEED"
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
        --eval_every            "$EVAL_EVERY" \
        --seed                 "$SEED" \
        --val_fraction         "$VAL_FRACTION" \
        --device               "$DEVICE" \
        --data_dir             "$DATA_DIR" \
        --results_dir          "$OUT_DIR" \
        --per_client_log_every "$PER_CLIENT_LOG_EVERY" \
        --ablation_arm_tag     "main_sphere" \
        2>&1 | tee "$LOG_DIR/main_sphere_alpha${DA}.log"
done

echo ""
echo "FedDAP MAIN sweep done."
echo "Results under: $RESULTS_BASE/main_sphere_alpha{0.1,0.3,0.5,0.7,1.0}/"

# File contains AI-generated response based on internal company sources
