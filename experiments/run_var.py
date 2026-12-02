"""Experiment: AL-RNN regime detection on switching VAR(1) processes.

Three structured scenarios are available via CONFIG["scenario"]:

    "modular_to_hub"   — connectivity topology changes while marginal statistics
                         stay nearly constant.  Segment 1: two weakly-coupled
                         clusters.  Segment 2: node 0 becomes a hub that drives
                         all others.  Same spectral radius across both segments →
                         similar autocorrelation and variance; only the coupling
                         geometry changes.

    "critical_slowing" — same eigenvector structure but eigenvalues scaled from
                         sr_low to sr_high.  Mimics critical slowing down:
                         dynamics become more persistent without a change in
                         oscillation character.  Noise is auto-rescaled to match
                         stationary variance.

    "sign_flip"        — cross-cluster coupling reverses sign between segments
                         (inhibitory → excitatory).  Marginal autocorrelation is
                         unchanged; cross-covariance structure flips.

    "random"           — original random-matrix approach (any number of segments).

Edit CONFIG, then run:

    python experiments/run_var.py

from the repository root.
"""

import os
import sys
import mlflow
import hydra
import subprocess
from omegaconf import OmegaConf, DictConfig

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from data.switching_var import generate_switching_var
from experiments.runner import run_experiment

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

@hydra.main(version_base=None, config_path="conf", config_name="var")
def main(config: DictConfig) -> None:

    mlflow.set_tracking_uri("file:////gs/home/wernery/nonstationarity_al_rnn/experiments/mlruns")
    mlflow.set_experiment("VAR")

    parent_run_id = os.getenv("MLFLOW_PARENT_RUN_ID")
    run_name = os.environ.get("MLFLOW_RUN_NAME")

    tags = {"mlflow.parentRunId": parent_run_id} if parent_run_id else {}

    cfg = OmegaConf.to_container(config, resolve=True)
    
    with mlflow.start_run(run_name=run_name, nested=bool(parent_run_id), tags=tags):
    
        mlflow.log_params(cfg)
        mlflow.set_tag("git_sha", subprocess.check_output(["git", "rev-parse", "--short", "HEAD"]).decode().strip())


        mlflow.log_params(cfg)

        scenario = cfg["scenario"]

        # ------------------------------------------------------------------
        # 1. Generate dataset
        # ------------------------------------------------------------------
        print(f"Generating switching VAR(1) data  scenario={scenario!r} …")
        time_series, switch_times, matrices, segment_ids = generate_switching_var(
            scenario=scenario,
            n_nodes=cfg["n_nodes"],
            segment_lengths=cfg["segment_lengths"],
            noise_std=cfg["noise_std"],
            spectral_radius=cfg.get("spectral_radius", 0.9),
            sr_low=cfg.get("sr_low", 0.70),
            sr_high=cfg.get("sr_high", 0.97),
            hub_strength=cfg.get("hub_strength", 0.4),
            cross_coupling=cfg.get("cross_coupling", 0.05),
            n_oscillation_modes=cfg.get("n_oscillation_modes"),
            random_seed=cfg["random_seed"],
            switch_strength=cfg.get("switch_strength", 0.5),
        )
        T, N = time_series.shape
        print(f"  T={T}, N={N}, switch_times={switch_times.tolist()}")
        _describe_scenario(scenario, matrices, cfg)

        # ------------------------------------------------------------------
        # 2. Hand off to shared runner
        # ------------------------------------------------------------------

        run_experiment(
            cfg, time_series, switch_times, segment_ids,
            extra_checkpoint={"scenario": scenario},
            summary_lines=[f"  Scenario                 : {scenario}"],
        )


# ---------------------------------------------------------------------------
# Diagnostic helper
# ---------------------------------------------------------------------------

def _describe_scenario(scenario: str, matrices: list, cfg: dict) -> None:
    """Print a brief description of what changed between regimes."""
    A0, A1 = matrices[0], matrices[1]
    sr0 = np.max(np.abs(np.linalg.eigvals(A0)))
    sr1 = np.max(np.abs(np.linalg.eigvals(A1)))
    half = cfg["n_nodes"] // 2

    print(f"  Spectral radii           : seg0={sr0:.3f}, seg1={sr1:.3f}")

    if scenario == "modular_to_hub":
        cross0 = np.abs(A0[:half, half:]).mean()
        cross1 = np.abs(A1[:half, half:]).mean()
        hub0   = np.abs(A0[1:, 0]).mean()
        hub1   = np.abs(A1[1:, 0]).mean()
        print(f"  Cross-cluster coupling   : seg0={cross0:.3f}, seg1={cross1:.3f}")
        print(f"  Hub outgoing (node 0)    : seg0={hub0:.3f}, seg1={hub1:.3f}")

    elif scenario == "sign_flip":
        cross0 = A0[:half, half:].mean()
        cross1 = A1[:half, half:].mean()
        print(f"  Cross-cluster mean       : seg0={cross0:+.3f}, seg1={cross1:+.3f}  (sign flip)")

    elif scenario == "critical_slowing":
        print(f"  (sr_low={cfg['sr_low']}, sr_high={cfg['sr_high']}  — same eigenvectors)")


if __name__ == "__main__":
    main()
