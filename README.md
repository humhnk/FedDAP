# FedDAP: Federated Dynamic Adaptive Personalization

This repository contains the reference implementation of **FedDAP**, a
personalized federated learning method that computes a per-client mixing
coefficient between the global and local model based on two per-class,
per-round geometric quantities measured on the unit sphere of feature
directions:

- **Mismatch** `B_k`: squared-chord distance between a client's local class
  prototypes and the previous round's global class prototypes.
- **Dispersion** `V_k`: concentration-corrected tangential scatter of a
  client's within-class feature directions.

The ratio `r_k = B_k / (B_k + V_k)` is affinely mapped to a bounded range
`[alpha_min, alpha_max]` to obtain the personalization coefficient `alpha_k`,
which controls how much each client relies on the global model versus its
own local model in a given round.

The corresponding derivation and experimental results are presented in the
paper (see the `latex/` sources for the full writeup).

## Repository contents

```
train.py                       Main training entry point (FedAvg-style federated
                                loop with pluggable strategies/baselines)
strategy/feddap.py              Core FedDAP method: prototype statistics,
                                mismatch/dispersion computation, alpha_k
models/cnn.py                   CNN backbone used across all methods
baselines/                      Baseline personalization methods for comparison
                                (FedAvg, Ditto, APFL, FedProto, Per-FedAvg)
compute_sphere_lambda.py        Probe script for Ablation 4's scatter_lambda
scripts/                        Experiment launch scripts (see below)
  feddap_main.sh                  Main experiment sweep across Dirichlet-alpha
  feddap_ablation_fixed_alpha.sh  Ablation 1: fixed (non-adaptive) alpha grid
  feddap_ablation_permute.sh      Ablation 2: alpha<->client random reassignment
  feddap_ablation_static_proto.sh Ablation 3: frozen global prototypes
  feddap_ablation_no_r2_correction.sh Ablation 4: drop the 1/R^2 correction
plotting/                       Figure-generation scripts (see below)
  plot_fig_sphere_*.py            Plotting scripts for the ablation/mechanism figures
requirements_gpu.txt            Python dependencies for GPU training
```

## Installation

```bash
python -m venv venv
source venv/bin/activate

# Install a CUDA-enabled torch build matching your GPU host's driver, e.g.:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install numpy

# Or simply:
pip install -r requirements_gpu.txt
```

Verify the GPU is visible:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## Data

The scripts expect a `./data` directory (CIFAR-10 by default, via
`torchvision.datasets`) which will be downloaded automatically on first run.
Data splits are partitioned across clients using a Dirichlet distribution
controlled by the `--alpha` (heterogeneity) flag.

All commands below should be run from the repository root, since the
scripts under `scripts/` invoke `python train.py` (and `compute_sphere_lambda.py`)
using paths relative to the current working directory.

## Running the main method

```bash
bash scripts/feddap_main.sh
```

This sweeps FedDAP across Dirichlet heterogeneity levels
`{0.1, 0.3, 0.5, 0.7, 1.0}`. Key environment variables (all optional, with
sensible defaults baked into the script):

```bash
DATASET=cifar10 NUM_CLIENTS=10 ROUNDS=200 DEVICE=cuda \
DIRICHLET_ALPHAS="0.1 0.5" bash scripts/feddap_main.sh
```

Internally, `train.py` is invoked with `--bv_mode sphere_scatter`, which
selects the geometric mismatch/dispersion computation described in the
paper. (`--bv_mode legacy`, `train.py`'s default when the flag is omitted,
implements an earlier internal bias-variance formulation that was
superseded during development and is not the method reported in the paper;
it is kept in the codebase only for backward-compatible reproducibility of
early internal experiments, and is not exercised by any script in this
repository.)

## Running the ablations

```bash
bash scripts/feddap_ablation_fixed_alpha.sh        # Ablation 1: fixed alpha grid
bash scripts/feddap_ablation_permute.sh            # Ablation 2: alpha<->client permutation
bash scripts/feddap_ablation_static_proto.sh       # Ablation 3: frozen global prototypes
bash scripts/feddap_ablation_no_r2_correction.sh   # Ablation 4: drop 1/R^2 correction
```

Each script documents its own experimental design and expected outcome in
its header comment. Results are written under `./results_sphere/<...>/`,
with per-run logs under `./results_sphere/logs/`.

## Generating figures

The `plotting/plot_fig_sphere_*.py` scripts consume the aggregated
CSV/Excel outputs produced by post-processing the `results_sphere/` run
logs (aggregation utilities are not included in this repository) and
render the ablation and mechanism figures used in the paper. Run them
from the repository root, e.g.:

```bash
python plotting/plot_fig_sphere_mechanism_legacy.py \
    --xlsx ./aggregated_results/all_per_client_log_merged.xlsx \
    --out_dir ./figures
```

## Baselines

`baselines/` contains reference implementations of FedAvg, Ditto, APFL,
FedProto, and Per-FedAvg, used as comparison points in the paper's main
results table. These are invoked via the same `train.py` entry point using
the `--strategy` flag.

## License

Released under the MIT License. See `LICENSE`.

## Citation

If you use this code, please cite the associated paper (citation details to
be added upon publication).
