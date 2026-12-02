"""Experiment: AL-RNN regime detection on switching multi-frequency sinusoids.

Each node is a superposition of sinusoidal components; at each regime switch
the per-node frequencies shift by an amount controlled by switch_strength.

Edit CONFIG, then run:

    python experiments/run_sinusoid.py

from the repository root.
"""

import os
import sys
import mlflow
import hydra
import subprocess
from omegaconf import DictConfig, OmegaConf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data.switching_sinusoid import generate_switching_sinusoid
from experiments.runner import run_experiment

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
@hydra.main(version_base=None, config_path="conf", config_name="sinusoid")
def main(config: DictConfig) -> None:

    mlflow.set_tracking_uri("file:////gs/home/wernery/nonstationarity_al_rnn/experiments/mlruns")
    mlflow.set_experiment("Sinusoid")

    parent_run_id = os.getenv("MLFLOW_PARENT_RUN_ID")
    run_name = os.environ.get("MLFLOW_RUN_NAME")
    tags = {"mlflow.parentRunId": parent_run_id} if parent_run_id else {}

    cfg = OmegaConf.to_container(config, resolve=True)
    
    with mlflow.start_run(run_name=run_name, nested=bool(parent_run_id), tags=tags):
    
        mlflow.log_params(cfg)
        mlflow.set_tag("git_sha", subprocess.check_output(["git", "rev-parse", "--short", "HEAD"]).decode().strip())

        # ------------------------------------------------------------------
        # 1. Generate dataset
        # ------------------------------------------------------------------
        print("Generating switching sinusoid data …")
        time_series, switch_times, _, segment_ids = generate_switching_sinusoid(
            n_nodes=cfg["n_nodes"],
            n_switches=cfg["n_switches"],
            switch_strength=cfg["switch_strength"],
            segment_lengths=cfg["segment_lengths"],
            n_components=cfg["n_components"],
            freq_range=tuple(cfg["freq_range"]),
            noise_std=cfg["noise_std"],
            random_seed=cfg["random_seed"],
        )
        T, N = time_series.shape
        n_segments = cfg["n_switches"] + 1
        print(f"  T={T}, N={N}, segments={n_segments}, switch_times={switch_times.tolist()}")

        # ------------------------------------------------------------------
        # 2. Build model path (encodes key hypers to avoid overwriting)
        # ------------------------------------------------------------------
        fr = cfg["freq_range"]
        ss = cfg["switch_strength"]
        
        run_experiment(
            cfg, time_series, switch_times, segment_ids,
            extra_checkpoint={"switch_strength": ss, "freq_range": fr},
            summary_lines=[f"  Segments                 : {n_segments}"],
        )


if __name__ == "__main__":
    main()
