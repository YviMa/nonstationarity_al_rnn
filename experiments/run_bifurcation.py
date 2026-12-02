"""Experiment: AL-RNN regime detection on switching bifurcation ODEs.

Three low-dimensional systems are available via CONFIG["system"]:

    "hopf"            — Stuart-Landau normal form.
                        param = μ: negative → stable fixed point,
                                   positive → stable limit cycle (radius √μ).
                        Clean Hopf bifurcation; easiest for the model to detect.

    "van_der_pol"     — Van der Pol oscillator.
                        param = μ: must be > 0 for oscillations (μ ≤ 0 is a
                                   stable fixed point, same as Hopf with μ < 0).
                                   small μ → near-harmonic (amplitude ≈ 2),
                                   large μ → relaxation oscillation (spiky).
                        Recommended: [0.5, 3.0]

    "fitzhugh_nagumo" — FitzHugh-Nagumo neural model.
                        param = I_ext: below ~0.34 → quiescent,
                                       above ~0.34 → spiking limit cycle.

Set param_values to one value per segment; segment_lengths controls the
number of samples in each segment (at the chosen dt).

Edit CONFIG, then run:

    python experiments/run_bifurcation.py

from the repository root.
"""

import os
import sys
import mlflow
import hydra
import subprocess
from omegaconf import OmegaConf, DictConfig

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data.switching_ode import generate_switching_ode
from experiments.runner import run_experiment

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

@hydra.main(version_base=None, config_path="conf", config_name="bifurcation")
def main(config: DictConfig):

    mlflow.set_tracking_uri("file:////gs/home/wernery/nonstationarity_al_rnn/experiments/mlruns")
    mlflow.set_experiment("Bifurcation")

    parent_run_id = os.getenv("MLFLOW_PARENT_RUN_ID")
    run_name = os.environ.get("MLFLOW_RUN_NAME")

    tags = {"mlflow.parentRunId": parent_run_id} if parent_run_id else {}

    cfg = OmegaConf.to_container(config, resolve=True)

    with mlflow.start_run(run_name=run_name, nested=bool(parent_run_id), tags=tags):

        mlflow.log_params(cfg)
        mlflow.set_tag("git_sha", subprocess.check_output(["git", "rev-parse", "--short", "HEAD"]).decode().strip())

        system = cfg["system"]

        # ------------------------------------------------------------------
        # 1. Generate data
        # ------------------------------------------------------------------
        system_kwargs = {}
        if system == "hopf" and "omega" in cfg:
            system_kwargs["omega"] = cfg["omega"]

        time_series, switch_times, segment_ids = generate_switching_ode(
            system=system,
            param_values=cfg["param_values"],
            segment_lengths=cfg["segment_lengths"],
            dt=cfg["dt"],
            warmup=cfg["warmup"],
            noise_std=cfg["noise_std"],
            random_seed=cfg["random_seed"],
            **system_kwargs,
        )
        T, N = time_series.shape
        print(f"Data: system={system!r}, T={T}, N={N}, "
            f"params={cfg['param_values']}, switches at {switch_times.tolist()}")

        # ------------------------------------------------------------------
        # 2. Hand off to shared runner
        # ------------------------------------------------------------------
        run_experiment(
            cfg, time_series, switch_times, segment_ids,
            extra_checkpoint={"system": system, "param_values": cfg["param_values"]},
            summary_lines=[
                f"  System                   : {system}",
                f"  Params per segment       : {cfg['param_values']}",
            ],
        )


if __name__ == "__main__":
    main()
