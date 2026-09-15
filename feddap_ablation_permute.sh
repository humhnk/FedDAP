#!/usr/bin/env bash
#
# feddap_ablation_permute.sh -- FedDAP Ablation 2: random alpha<->client
# reassignment (--ablation_alpha_permute). The permutation happens AFTER
# alpha_k is computed, using an independent RNG stream, so it isolates
# whether alpha needs to be matched to the RIGHT client, or whether any
# alpha value of roughly the right SIZE would do just as well. See the
# paper for the full rationale.
#
# Runs DIRICHLET_ALPHAS x SEEDS (5 x 3 = 15 runs by default).
#
# Results land in:
#   ./results_sphere/ablation_alpha_permute_delta<DA>_seed<SEED>/
#
# Usage:
#   bash feddap_ablation_permute.sh
#   DEVICE=cuda bash feddap_ablation_permute.sh

set -euo pipefail

DATASET="${DATASET:-cifar10}"
NUM_CLIENTS="${NUM_CLIENTS:-10}"
ROUNDS="${ROUNDS:-200}"
LOCAL_EPOCHS="${LOCAL_EPOCHS:-2}"
LR="${LR:-0.01}"
BATCH_SIZE="${BATCH_SIZE:-128}"
EVAL_EVERY="${EVAL_EVERY:-5}"
DEVICE="${DEVICE:-auto}"
VAL_FRACTION="${VAL_FRACTION:-0.2}"
DATA_DIR="${DATA_DIR:-./data}"

BIASVAR_LAMBDA="${BIASVAR_LAMBDA:-1.0}"
WARMUP_ROUNDS="${WARMUP_ROUNDS:-10}"
ALPHA_MIN="${ALPHA_MIN:-0.1}"
ALPHA_MAX="${ALPHA_MAX:-0.9}"

PER_CLIENT_LOG_EVERY="${PER_CLIENT_LOG_EVERY:-10}"
RESULTS_BASE="${RESULTS_BASE:-./results_sphere}"

DIRICHLET_ALPHAS="${DIRICHLET_ALPHAS:-0.1 0.3 0.5 0.7 1.0}"
SEEDS="${SEEDS:-42 0 1}"

TOTAL=0
for DA in $DIRICHLET_ALPHAS; do
    for SEED in $SEEDS; do
        TOTAL=$((TOTAL + 1))
    done
done
echo "Planned runs: $TOTAL (DIRICHLET_ALPHAS x SEEDS)"

RUN_IDX=0
for DA in $DIRICHLET_ALPHAS; do
    for SEED in $SEEDS; do
        RUN_IDX=$((RUN_IDX + 1))
        OUT_DIR="$RESULTS_BASE/ablation_alpha_permute_delta${DA}_seed${SEED}"
        LOG_DIR="$RESULTS_BASE/logs"
        mkdir -p "$LOG_DIR"

        echo ""
        echo "============================================================"
        echo ">> [$RUN_IDX/$TOTAL] [FedDAP] ABLATION-2: alpha<->client permutation"
        echo ">> Dirichlet_alpha=$DA  seed=$SEED"
        echo ">> results -> $OUT_DIR"
        echo "============================================================"

        python train.py \
            --dataset                 "$DATASET" \
            --num_clients              "$NUM_CLIENTS" \
            --rounds                   "$ROUNDS" \
            --alpha                    "$DA" \
            --alpha_mode               biasvar \
            --bv_mode                  sphere_scatter \
            --biasvar_lambda           "$BIASVAR_LAMBDA" \
            --local_epochs             "$LOCAL_EPOCHS" \
            --lr                       "$LR" \
            --warmup_rounds            "$WARMUP_ROUNDS" \
            --alpha_min                "$ALPHA_MIN" \
            --alpha_max                "$ALPHA_MAX" \
            --batch_size               "$BATCH_SIZE" \
            --eval_every               "$EVAL_EVERY" \
            --seed                     "$SEED" \
            --val_fraction             "$VAL_FRACTION" \
            --device                   "$DEVICE" \
            --data_dir                 "$DATA_DIR" \
            --results_dir              "$OUT_DIR" \
            --ablation_alpha_permute \
            --per_client_log_every     "$PER_CLIENT_LOG_EVERY" \
            --ablation_arm_tag         "permuted" \
            2>&1 | tee "$LOG_DIR/ablation_alpha_permute_delta${DA}_seed${SEED}.log"
    done
done

echo ""
echo "FedDAP Ablation-2 (alpha permutation) done: $TOTAL runs."

# File contains AI-generated response based on internal company sources
