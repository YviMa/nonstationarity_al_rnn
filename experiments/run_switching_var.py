"""Experiment: AL-RNN regime detection on switching dynamical systems.

Two data types are supported via CONFIG["data_type"]:

    "sinusoid" – superposition of sinusoids whose frequencies shift at each
                 switch (simple, stable, fully controlled).
    "var"       – switching VAR(1) with structured eigenspectrum.

Edit CONFIG at the top of this file, then run:

    python experiments/run_switching_var.py

from the repository root.
"""

import os
import sys
import mlflow
import tempfile
import hydra
from pathlib import Path
from omegaconf import OmegaConf, DictConfig

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
import subprocess

from models.temporal_input import TemporalInput
from alrnn import train_alrnn
from alrnn.training import predict_sequence_using_gtf
from analysis.regime_logger import log_bitcodes, bitcodes_from_pwl_states, count_unique_regimes, regime_change_times
from analysis.alignment import temporal_alignment_score, plot_alignment, plot_bitcode_distributions
from analysis.consistency import bitcode_consistency

def _generate_data(cfg: dict):
    """Dispatch to the configured data generator."""
    common = dict(
        n_nodes=cfg["n_nodes"],
        n_switches=cfg["n_switches"],
        switch_strength=cfg["switch_strength"],
        segment_lengths=cfg["segment_lengths"],
        noise_std=cfg["noise_std"],
        random_seed=cfg["random_seed"],
    )
    if cfg["data_type"] == "sinusoid":
        from data.switching_sinusoid import generate_switching_sinusoid
        return generate_switching_sinusoid(
            **common,
            n_components=cfg["n_components"],
            freq_range=tuple(cfg["freq_range"]),
        )
    elif cfg["data_type"] == "var":
        from data.switching_var import generate_switching_var
        return generate_switching_var(
            **common,
            spectral_radius=cfg["spectral_radius"],
            n_oscillation_modes=cfg["n_oscillation_modes"],
        )
    else:
        raise ValueError(f"Unknown data_type: {cfg['data_type']!r}")

@hydra.main(version_base=None, config_path="conf", config_name="switching_var")
def main(config: DictConfig) -> None:

    mlflow.set_tracking_uri("sqlite:////gs/home/wernery/nonstationarity_al_rnn/mlflow.db")
    mlflow.set_experiment("SwitchingVAR")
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
        print(f"Generating switching {cfg['data_type']} data …")
        time_series, switch_times, _, segment_ids = _generate_data(cfg)
        T, N = time_series.shape
        n_segments = cfg["n_switches"] + 1
        print(f"  T={T}, N={N}, segments={n_segments}, switch_times={switch_times.tolist()}")

        # ------------------------------------------------------------------
        # 2. Dimension-wise standardisation (zero mean, unit variance per node)
        # ------------------------------------------------------------------
        mean = time_series.mean(axis=0)
        std  = time_series.std(axis=0)
        std[std == 0] = 1.0
        train_series = (time_series - mean) / std

        # ------------------------------------------------------------------
        # 3. Compute temporal external inputs (not part of observations)
        # ------------------------------------------------------------------
        ti_target = cfg.get("temporal_input_target", "all")
        temporal_module = TemporalInput(
            mode=cfg["temporal_input_mode"] if cfg["use_temporal_input"] else "none"
        )
        external_inputs = temporal_module.compute_features(T)  # (T, d_input) or None
        d_input = temporal_module.output_dim
        print(f"  temporal_input_mode={temporal_module.mode!r}, d_input={d_input}")

        # ------------------------------------------------------------------
        # 4b. Helper: run one forward pass and return trajectory + bitcodes
        # ------------------------------------------------------------------
        from alrnn.training import predict_sequence_using_itf

        x_full           = torch.tensor(train_series, dtype=torch.float32).unsqueeze(0)
        u_full           = (torch.tensor(external_inputs, dtype=torch.float32).unsqueeze(0)
                            if external_inputs is not None else None)
        vis_alpha        = cfg.get("end_alpha") if cfg.get("end_alpha") is not None else cfg["alpha"]
        vis_n_interleave = cfg.get("n_interleave", 1)
        collect_pwl      = cfg["P"] > 0
        base_stem        = ""

        def _run_trajectory(mdl):
            with torch.no_grad():
                if cfg["forcing_mode"] == "itf":
                    res = predict_sequence_using_itf(
                        mdl, x_full, vis_alpha, u=u_full,
                        n_interleave=vis_n_interleave, return_pwl_states=collect_pwl)
                else:
                    res = predict_sequence_using_gtf(
                        mdl, x_full, vis_alpha, u=u_full,
                        n_interleave=vis_n_interleave, return_pwl_states=collect_pwl)
            if collect_pwl:
                gen_t, pwl_t = res
                pwl_traj = pwl_t[0].cpu().numpy()
            else:
                gen_t, pwl_traj = res, None
            gen_obs = gen_t[0].cpu().numpy() * std + mean
            codes   = (bitcodes_from_pwl_states(pwl_traj) if pwl_traj is not None
                    else log_bitcodes(mdl, train_series, forcing_mode=cfg["forcing_mode"]))
            return gen_obs, pwl_traj, codes

        # ------------------------------------------------------------------
        # 4c. Build mid-training alignment-plot callback
        # ------------------------------------------------------------------
        def _make_callback(stem):
            def _alignment_callback(mdl, epoch):
                is_final  = (epoch >= cfg["num_epochs"])
                tag       = "_final" if is_final else f"_epoch{epoch:04d}"
                gen_obs, pwl_traj, codes = _run_trajectory(mdl)
                n_trans = len(regime_change_times(codes))
                with tempfile.TemporaryDirectory() as tmp_dir:
                    save_path = Path(tmp_dir) / f"{stem}{tag}.png"
                    plot_alignment(
                        time_series=time_series,
                        generated_trajectory=gen_obs,
                        switch_times=switch_times,
                        bitcodes=codes,
                        n_pwl_units=cfg["P"],
                        pwl_states=pwl_traj,
                        save_path=save_path,
                        show=False,   # never block training
                    )
                    print(f"    [epoch {epoch}] → {save_path}  (transitions: {n_trans})")
            return _alignment_callback

        plot_every     = cfg.get("plot_every")

        # ------------------------------------------------------------------
        # 4. Train AL-RNN with GTF / ITF
        # ------------------------------------------------------------------
        n_runs       = max(1, cfg.get("n_runs", 1))
        all_bitcodes = []
        
        for run_idx in range(n_runs):
            run_tag  = f"run {run_idx + 1}/{n_runs} " if n_runs > 1 else ""
            run_stem = base_stem + (f"_run{run_idx + 1:02d}" if n_runs > 1 else "")
            cb       = _make_callback(run_stem) if plot_every is not None else None
            print(f"\nTraining AL-RNN run={run_tag}, M={cfg['M']}, P={cfg['P']}, d_input={d_input}, "
                f"epochs={cfg['num_epochs']} …")
            model, losses = train_alrnn(
                train_data=train_series,
                M=cfg["M"],
                P=cfg["P"],
                num_epochs=cfg["num_epochs"],
                batch_size=cfg["batch_size"],
                sequence_length=cfg["sequence_length"],
                alpha=cfg["alpha"],
                end_alpha=cfg.get("end_alpha"),
                n_interleave=cfg.get("n_interleave", 1),
                start_lr=cfg["start_lr"],
                end_lr=cfg["end_lr"],
                batches_per_epoch=cfg["batches_per_epoch"],
                forcing_mode=cfg["forcing_mode"],
                device=cfg["device"],
                verbose=cfg["verbose"],
                external_inputs=external_inputs,
                switch_lambda=cfg.get("switch_lambda", 0.0),
                pwl_timescale=cfg.get("pwl_timescale"),
                timescale_lambda=cfg.get("timescale_lambda", 0.0),
                epoch_callback=cb,
                callback_every=plot_every if plot_every is not None else 100,
            )
            print(f"  Final training loss: {losses[-1]:.6f}")
            mlflow.log_metric("final_training_loss", losses[-1])

            _, _, bitcodes = _run_trajectory(model) # we are letting the trained model run through the training trajectory again with teacher forcing for analysis
            all_bitcodes.append(bitcodes)

        # ------------------------------------------------------------------
        # 5 + 6. Final trajectory, regime logging, summary
        # ------------------------------------------------------------------
        generated_trajectory, pwl_trajectory, bitcodes = _run_trajectory(model)
        n_unique      = count_unique_regimes(bitcodes)
        change_times  = regime_change_times(bitcodes)
        n_transitions = len(change_times)

        mlflow.log_metric("n_unique", n_unique)
        mlflow.log_metric("n_transitions", n_transitions)
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_bitcodes = Path(tmp_dir) / "bitcodes.npy"
            np.save(output_bitcodes, bitcodes)
            output_changetimes = Path(tmp_dir) / "changetimes.npy"
            np.save(output_changetimes, bitcodes)
            output_gen_traj = Path(tmp_dir) / "generated_trajectory.npy"
            np.save(output_gen_traj, generated_trajectory)
            output_pwl_traj = Path(tmp_dir) / "pwl_trajectory.npy"
            np.save(output_pwl_traj, pwl_trajectory)
            mlflow.log_artifacts(str(Path(tmp_dir)))
        
        # ------------------------------------------------------------------
        # 7. Alignment evaluation + summary
        # ------------------------------------------------------------------
        alignment = temporal_alignment_score(switch_times, change_times)
        mlflow.log_metric("temporal_alignment_score/mean_distance", alignment.get("mean_distance"))
        mlflow.log_metric("temporal_alignment_score/mean_distance", alignment.get("max_distance"))
        print("\n" + "=" * 50)
        print("SUMMARY")
        print("=" * 50)
        print(f"  Ground-truth switches    : {n_segments - 1}")
        print(f"  Inferred transitions     : {n_transitions}  (ideal = {n_segments - 1})")
        print(f"  Unique regimes           : {n_unique}")
        print(f"  Alignment mean / max     : {alignment['mean_distance']:.1f} / {alignment['max_distance']:.1f} steps")
        if ti_target == "monotone_gate" and hasattr(model, "alpha_gate"):
                αs = [f"{v:.3f}" for v in model.alpha_gate.detach().tolist()]
                τs = [f"{v:.3f}" for v in model.tau_gate.detach().tolist()]
                print(f"  Gate α / τ (final)       : α={αs}  τ={τs}")
        if n_runs > 1:
                consistency = bitcode_consistency(all_bitcodes)
                print(f"  Consistency (ARI)        : {consistency['mean_ari']:.3f} ± "
                      f"{consistency['std_ari']:.3f}  (n_runs={n_runs})")
                mlflow.log_metric("consistency", consistency)
        print("=" * 50)

        # ------------------------------------------------------------------
        # 8. Final alignment figure + bitcode-distribution plot
        # ------------------------------------------------------------------
        # If callbacks were used, the final alignment plot was already saved with
        # tag "_final"; otherwise save now with the configured figure_path.
        if plot_every is None and n_runs == 1: 
            with tempfile.TemporaryDirectory() as tmp_dir:
                save_path = Path(tmp_dir) / f"alignment_final.png"
                plot_alignment(
                    time_series=time_series,
                    generated_trajectory=generated_trajectory,
                    switch_times=switch_times,
                    bitcodes=bitcodes,
                    n_pwl_units=cfg["P"],
                    pwl_states=pwl_trajectory,
                    save_path=save_path,
                    show=True,
                )
                mlflow.log_artifact(save_path)

        with tempfile.TemporaryDirectory() as tmp_dir:
            dist_path = Path(tmp_dir) / "alignment_bitcode_dist.png"
            plot_bitcode_distributions(
                bitcodes=bitcodes,
                segment_ids=segment_ids,
                n_pwl_units=cfg["P"],
                save_path=dist_path,
                show=True,
            )

        checkpoint = {
            "model_state_dict": model.state_dict(),
            "M": model.M, "P": model.P, "N": model.N, "d_input": model.d_input,
            "config":          cfg,
            "mean":            mean.tolist(),
            "std":             std.tolist(),
            "switch_times":    switch_times.tolist(),
            "segment_ids":     segment_ids.tolist(),
            "train_series":    train_series,
            "time_series":     time_series,
            "external_inputs": external_inputs,
        }

        with tempfile.TemporaryDirectory() as tmp_dir:
            model_path = Path(tmp_dir) / "model.pt"
            torch.save(checkpoint, model_path)
            mlflow.log_artifact(model_path)
            print(f"\n  Model saved ")


if __name__ == "__main__":
    main()
