#!/usr/bin/env bash
#
# feddap_ablation_no_r2_correction.sh -- FedDAP Ablation 4: drop the
# 1/R^2 delta-method concentration correction from the dispersion term
# V_{k,c}, keeping the tangential-only structure otherwise identical
# (--bv_mode sphere_scatter_no_r2). See the paper for the full rationale:
# this isolates the contribution of the geometric 1/R^2 correction alone.
#
# This ablation's scatter_lambda depends on R_{k,c}, which depends on the
# TRAINED model's features, so it must be derived from a short,
# accuracy-blind probe run via compute_sphere_lambda.py FIRST. This
# script calls that probe automatically (one probe per delta) before
# launching the actual 200-round runs. The probe costs a handful of
# GPU-minutes since it requires real training to expose R_{k,c}.
#
# Results land in:
#   ./results_sphere/ablation_no_r2_delta<DA>/
#
# Usage:
#   bash feddap_ablation_no_r2_correction.sh
#   DEVICE=cuda bash feddap_ablation_no_r2_correction.sh
#   PROBE_ROUNDS=20 bash feddap_ablation_no_r2_correction.sh   # longer probe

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

WARMUP_ROUNDS="${WARMUP_ROUNDS:-10}"
ALPHA_MIN="${ALPHA_MIN:-0.1}"
ALPHA_MAX="${ALPHA_MAX:-0.9}"

PER_CLIENT_LOG_EVERY="${PER_CLIENT_LOG_EVERY:-10}"
RESULTS_BASE="${RESULTS_BASE:-./results_sphere}"
DIRICHLET_ALPHAS="${DIRICHLET_ALPHAS:-0.1 0.3 0.5 0.7 1.0}"

PROBE_ROUNDS="${PROBE_ROUNDS:-15}"
PROBE_START_ROUND="${PROBE_START_ROUND:-8}"


# ------------------------------------------------------------------ step 1:
# probe each delta for R_{k,c}, derive scatter_lambda (requires real training).
echo "============================================================"
echo ">> Probing scatter_lambda(delta) per delta (compute_sphere_lambda.py)"
echo ">> probe_rounds=$PROBE_ROUNDS  probe_start_round=$PROBE_START_ROUND"
echo "============================================================"

_delta_var_suffix() {
    python -c "print(f'{float('$1'):g}'.replace('.', '_').replace('-', 'neg'))"
}

for DA in $DIRICHLET_ALPHAS; do
    VAR_SUFFIX="$(_delta_var_suffix "$DA")"
    VAR_NAME="SCATTER_LAMBDA_${VAR_SUFFIX}"
    echo ""
    echo ">> probing delta=$DA ..."
    python compute_sphere_lambda.py \
        --dataset "$DATASET" --num_clients "$NUM_CLIENTS" \
        --delta "$DA" --seed "$SEED" --data_dir "$DATA_DIR" \
        --probe_rounds "$PROBE_ROUNDS" \
        --probe_start_round "$PROBE_START_ROUND" \
        --device "$DEVICE" --format table
    LP="$(python compute_sphere_lambda.py \
        --dataset "$DATASET" --num_clients "$NUM_CLIENTS" \
        --delta "$DA" --seed "$SEED" --data_dir "$DATA_DIR" \
        --probe_rounds "$PROBE_ROUNDS" \
        --probe_start_round "$PROBE_START_ROUND" \
        --device "$DEVICE" --format shell 2>/dev/null | grep "^$VAR_NAME=" \
        | sed -E 's/^[A-Z0-9_]+="([^"]*)"$/\1/')"
    export "$VAR_NAME=$LP"
    echo ">> resolved $VAR_NAME=$LP"
done


# ------------------------------------------------------------------ step 2:
# one run per delta, using that delta's probed scatter_lambda.
TOTAL=0
for DA in $DIRICHLET_ALPHAS; do
    TOTAL=$((TOTAL + 1))
done
echo ""
echo "Planned runs: $TOTAL (one per delta; scatter_lambda probed per delta)"

RUN_IDX=0
for DA in $DIRICHLET_ALPHAS; do
    RUN_IDX=$((RUN_IDX + 1))
    VAR_SUFFIX="$(_delta_var_suffix "$DA")"
    VAR_NAME="SCATTER_LAMBDA_${VAR_SUFFIX}"
    LP="${!VAR_NAME:-}"
    if [ -z "$LP" ]; then
        echo "ERROR: could not resolve $VAR_NAME for delta=$DA -- aborting." >&2
        exit 1
    fi

    OUT_DIR="$RESULTS_BASE/ablation_no_r2_delta${DA}"
    LOG_DIR="$RESULTS_BASE/logs"
    mkdir -p "$LOG_DIR"

    echo ""
    echo "============================================================"
    echo ">> [$RUN_IDX/$TOTAL] [FedDAP] ABLATION-4: drop 1/R^2 correction  scatter_lambda=$LP  Dirichlet_alpha=$DA  seed=$SEED"
    echo ">> results -> $OUT_DIR"
    echo "============================================================"

    python train.py \
        --dataset              "$DATASET" \
        --num_clients          "$NUM_CLIENTS" \
        --rounds               "$ROUNDS" \
        --alpha                "$DA" \
        --alpha_mode           biasvar \
        --bv_mode              sphere_scatter_no_r2 \
        --scatter_lambda       "$LP" \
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
        --ablation_arm_tag     "no_r2" \
        2>&1 | tee "$LOG_DIR/ablation_no_r2_delta${DA}.log"
done

echo ""
echo "FedDAP Ablation-4 (drop 1/R^2) done: $TOTAL runs."
echo "Results under: $RESULTS_BASE/ablation_no_r2_delta<DA>/"
echo ""
echo "Expected: B_k identical to the main run at the same delta/seed"
echo "(only V_k's formula differs). Compare (n_k, alpha_k) Spearman"
echo "correlation and personal_acc_local against the matching main run"
echo "to assess whether the 1/R^2 correction itself contributes beyond"
echo "the tangential/radial split alone."

# File contains AI-generated response based on internal company sources
