#!/usr/bin/env bash
#
# feddap_ablation_fixed_alpha.sh -- FedDAP Ablation 1: fixed-coefficient
# grid sweep. Replaces the adaptive personalization coefficient alpha_k
# with a constant (via --ablation_fixed_alpha), sweeping a grid of
# candidate constants against every heterogeneity level. This answers
# "does alpha need to be adaptive, or would one tuned constant do just as
# well" -- see the paper for the full rationale.
#
# --ablation_fixed_alpha overrides alpha_k BEFORE any --bv_mode-specific
# computation happens, so --bv_mode sphere_scatter here is kept only for
# bookkeeping-consistent results_dir naming and so the per_client_log.csv
# self-documents the run, even though it has no effect on this ablation's
# actual behavior.
#
# Results land in:
#   ./results_sphere/ablation_fixed_alpha_a<ALPHA>_delta<DA>/
#
# Usage:
#   bash feddap_ablation_fixed_alpha.sh
#   DEVICE=cuda bash feddap_ablation_fixed_alpha.sh
#   ALPHA_GRID="0.3 0.5 0.7" DIRICHLET_ALPHAS="0.1 1.0" bash feddap_ablation_fixed_alpha.sh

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

ALPHA_GRID="${ALPHA_GRID:-0.1 0.3 0.5 0.7 0.9}"
DIRICHLET_ALPHAS="${DIRICHLET_ALPHAS:-0.1 0.3 0.5 0.7 1.0}"

TOTAL=0
for DA in $DIRICHLET_ALPHAS; do
    for A in $ALPHA_GRID; do
        TOTAL=$((TOTAL + 1))
    done
done
echo "Planned runs: $TOTAL (ALPHA_GRID x DIRICHLET_ALPHAS)"

RUN_IDX=0
for DA in $DIRICHLET_ALPHAS; do
    for A in $ALPHA_GRID; do
        RUN_IDX=$((RUN_IDX + 1))
        OUT_DIR="$RESULTS_BASE/ablation_fixed_alpha_a${A}_delta${DA}"
        LOG_DIR="$RESULTS_BASE/logs"
        mkdir -p "$LOG_DIR"

        echo ""
        echo "============================================================"
        echo ">> [$RUN_IDX/$TOTAL] [FedDAP] ABLATION-1: fixed alpha=$A  Dirichlet_alpha=$DA  seed=$SEED"
        echo ">> results -> $OUT_DIR"
        echo "============================================================"

        python train.py \
            --dataset              "$DATASET" \
            --num_clients          "$NUM_CLIENTS" \
            --rounds               "$ROUNDS" \
            --alpha                "$DA" \
            --alpha_mode           biasvar \
            --bv_mode              sphere_scatter \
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
            --ablation_fixed_alpha "$A" \
            --per_client_log_every "$PER_CLIENT_LOG_EVERY" \
            --ablation_arm_tag     "fixed_alpha_${A}" \
            2>&1 | tee "$LOG_DIR/ablation_fixed_alpha_a${A}_delta${DA}.log"
    done
done

echo ""
echo "FedDAP Ablation-1 (fixed alpha grid) done: $TOTAL runs."

# File contains AI-generated response based on internal company sources
