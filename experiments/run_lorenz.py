"""Experiment: AL-RNN regime detection on switching Lorenz-63.

The Lorenz (1963) system:

    dx/dt = σ(y − x)
    dy/dt = x(ρ − z) − y
    dz/dt = xy − βz

ρ switches between segments; σ and β are fixed.  Interesting pairs:

    [28, 35]   — both chaotic but different attractor geometry (default)
    [14, 28]   — stable C± fixed points  →  classic strange attractor
    [28, 99.96]— chaos → period-3 window (intermittency near the window)

Because the Lorenz attractor is chaotic, the marginal statistics of each
variable differ substantially between ρ regimes (unlike the VAR scenarios),
so even univariate tests will detect the shift.  The challenge for AL-RNN
is to identify the *timing* of the switch and maintain consistent bitcodes
within each regime despite the sensitive dependence on initial conditions.

Edit CONFIG, then run:

    python experiments/run_lorenz.py

from the repository root.
"""

import os
import sys
import mlflow
import subprocess
import hydra
from omegaconf import DictConfig, OmegaConf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from data.switching_ode import generate_switching_ode, generate_params
from experiments.runner import run_experiment

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
@hydra.main(version_base=None, config_path="conf", config_name="lorenz")
def main(config: DictConfig):

    #mlflow.set_tracking_uri("file:////gs/home/wernery/nonstationarity_al_rnn/experiments/mlruns")
    #mlflow.set_experiment("Lorenz63")

    parent_run_id = os.getenv("MLFLOW_PARENT_RUN_ID")
    run_name = os.environ.get("MLFLOW_RUN_NAME")
    tags = {"mlflow.parentRunId": parent_run_id} if parent_run_id else {}

    cfg = OmegaConf.to_container(config, resolve=True)
    with mlflow.start_run(run_name=run_name, nested=bool(parent_run_id), tags=tags):

        mlflow.log_params(cfg)
        mlflow.set_tag("git_sha", subprocess.check_output(["git", "rev-parse", "--short", "HEAD"]).decode().strip())

        switching_mode = cfg.get("switching_mode", None)
        if switching_mode == None:
            rho_vals = cfg["param_values"]
            segment_lengths = cfg["segment_lengths"]
        elif switching_mode == "continuous":
            rho_range = cfg["param_values"]
            if len(rho_range)!=2:
                raise ValueError("With switching_mode=continuous, param_values must contain exactly 2 elements.")
            length = cfg["segment_lengths"]
            segment_lengths = np.ones(length, dtype=int)
            if len(length)!=1:
                raise ValueError("With switching_mode=continuous, segmend_lengths must contain exactly one element.")
            functional_form = cfg["functional_form"]
            param_kwargs = cfg.get("param_kwargs", {})
            rho_vals = generate_params(rho_range, length[0], functional_form, **param_kwargs)
        else:
            raise ValueError("Not a valid switching mode.")
        sigma    = cfg.get("sigma", 10.0)
        beta     = eval(cfg.get("beta",  8.0 / 3.0))

        # ------------------------------------------------------------------
        # 1. Generate data
        # ------------------------------------------------------------------
        
        print(f"Generating Lorenz-63  ρ={rho_vals}, σ={sigma}, β={beta:.4f}")
        time_series, switch_times, segment_ids = generate_switching_ode(
            system="lorenz63",
            param_values=rho_vals,
            segment_lengths=segment_lengths,
            dt=cfg["dt"],
            warmup=cfg["warmup"],
            noise_std=cfg["noise_std"],
            random_seed=cfg["random_seed"],
            sigma=sigma,
            beta=beta,
        )
        T, N = time_series.shape
        print(f"  T={T}, N={N}, switch_times={switch_times.tolist()}")
        _describe_lorenz(rho_vals, time_series, segment_ids)

        # ------------------------------------------------------------------
        # 2. Hand off to shared runner
        # ------------------------------------------------------------------
        run_experiment(
            cfg, time_series, switch_times, segment_ids,
            extra_checkpoint={"rho_vals": rho_vals},
            summary_lines=[
                f"  System                   : Lorenz-63",
                f"  ρ per segment            : {rho_vals}",
            ],
        )


# ---------------------------------------------------------------------------
# Diagnostic helper
# ---------------------------------------------------------------------------

def _describe_lorenz(rho_vals, time_series, segment_ids):
    """Print per-segment attractor statistics."""
    for i, rho in enumerate(rho_vals):
        seg   = time_series[segment_ids == i]
        means = seg.mean(axis=0)
        stds  = seg.std(axis=0)
        print(f"  Segment {i}  ρ={rho:6.2f}  "
              f"mean=({means[0]:+.2f}, {means[1]:+.2f}, {means[2]:+.2f})  "
              f"std=({stds[0]:.2f}, {stds[1]:.2f}, {stds[2]:.2f})")


if __name__ == "__main__":
    main()
