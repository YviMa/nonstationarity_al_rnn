"""Experiment: AL-RNN seizure detection on CHB-MIT EEG (patients chb03 / chb15).

chb03: sessions 1, 2, 3, 4.
chb15: sessions 10, 15, 17, 20, 22, 28.
Each .npz file contains a window of
60 s pre-seizure + ictal period + 60 s post-seizure at 256 Hz across 23
EEG channels that have already been bandpass-filtered, notch-filtered,
common-average re-referenced, clipped, and z-scored per channel.

Ground-truth regime boundaries:
    interictal (0) → ictal (1)    at onset_sample
    ictal (1) → postictal (2)     at offset_sample

Because the raw sampling rate is 256 Hz, individual windows can exceed
10 000 samples.  `subsample_factor` downsamples the time axis before
training so the model focuses on slower regime dynamics rather than
individual EEG cycles.

Edit CONFIG, then run:

    python experiments/run_eeg.py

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

from experiments.runner import run_experiment


_EEG_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "eeg", "processed")


# ---------------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------------
_PATIENT_SESSIONS = {
    "chb03": (1, 2, 3, 4),
    "chb15": (10, 15, 17, 20, 22, 28),
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

@hydra.main(version_base=None, config_path="conf", config_name="eeg")
def main(config: DictConfig):

    mlflow.set_tracking_uri("sqlite:////gs/home/wernery/nonstationarity_al_rnn/mlflow.db")
    mlflow.set_experiment("EEG")
    
    parent_run_id = os.getenv("MLFLOW_PARENT_RUN_ID")
    run_name = os.environ.get("MLFLOW_RUN_NAME")

    tags = {"mlflow.parentRunId": parent_run_id} if parent_run_id else {}

    cfg = OmegaConf.to_container(config, resolve=True)
    
    with mlflow.start_run(run_name=run_name, nested=bool(parent_run_id), tags=tags):
    
        mlflow.log_params(cfg)
        mlflow.set_tag("git_sha", subprocess.check_output(["git", "rev-parse", "--short", "HEAD"]).decode().strip())
    
        mlflow.log_params(cfg)
        
        patient = cfg.get("patient", "chb03")
        if patient not in _PATIENT_SESSIONS:
            raise ValueError(f"patient must be one of {list(_PATIENT_SESSIONS)}, got {patient!r}")
        session = cfg["session"]
        if session not in _PATIENT_SESSIONS[patient]:
            raise ValueError(f"session must be one of {_PATIENT_SESSIONS[patient]} for {patient}, got {session}")

        fname = os.path.join(_EEG_DIR, f"{patient}_{session:02d}_processed.npz")
        d     = np.load(fname, allow_pickle=True)

        # (23, n_samples) → (n_samples, 23); already z-scored per channel
        x_raw         = d["x_window"].T.astype(np.float32)
        onset_sample  = int(d["onset_sample"])
        offset_sample = int(d["offset_sample"])
        sfreq         = float(d["sfreq"])
        ch_names      = d["ch_names"].tolist()

        T_raw, N = x_raw.shape
        print(f"Loaded: {patient} session {session}  |  T={T_raw}, N={N} channels, "
            f"sfreq={sfreq:.0f} Hz")
        print(f"  onset_sample={onset_sample}  offset_sample={offset_sample}  "
            f"seizure duration: {(offset_sample - onset_sample) / sfreq:.1f} s")
        print(f"  total window: {T_raw / sfreq:.1f} s")

        # ------------------------------------------------------------------
        # Subsampling
        # ------------------------------------------------------------------
        sf = max(1, int(cfg.get("subsample_factor", 1)))
        if sf > 1:
            x_ds          = x_raw[::sf]
            onset_ds      = onset_sample  // sf
            offset_ds     = offset_sample // sf
            T             = len(x_ds)
            eff_sfreq     = sfreq / sf
            print(f"  Subsampled ×{sf}: T={T}, effective sfreq={eff_sfreq:.1f} Hz")
        else:
            x_ds      = x_raw
            onset_ds  = onset_sample
            offset_ds = offset_sample
            T         = T_raw
            eff_sfreq = sfreq
        mlflow.log_metric("sf", sf)
        mlflow.log_metric("T", T)
        mlflow.log_metric("sfreq", sfreq)
        mlflow.log_metric("eff_sfreq", eff_sfreq)
        # ------------------------------------------------------------------
        # Ground-truth segmentation
        # 3 regimes: interictal (0) → ictal (1) → postictal (2)
        # ------------------------------------------------------------------
        switch_times = np.array([onset_ds, offset_ds], dtype=int)
        segment_ids  = np.zeros(T, dtype=int)
        segment_ids[onset_ds:offset_ds] = 1
        segment_ids[offset_ds:]         = 2

        # ------------------------------------------------------------------
        # Hand off to shared runner
        # ------------------------------------------------------------------
        run_experiment(
            cfg, x_ds, switch_times, segment_ids,
            extra_checkpoint={
                "session":          session,
                "onset_sample":     onset_ds,
                "offset_sample":    offset_ds,
                "subsample_factor": sf,
                "sfreq_original":   sfreq,
                "sfreq_effective":  eff_sfreq,
                "ch_names":         ch_names,
            },
            summary_lines=[
                f"  System                   : CHB-MIT EEG  patient {patient}",
                f"  Session                  : {session}",
                f"  Channels (N)             : {N}",
                f"  Subsample factor         : {sf}  (effective {eff_sfreq:.1f} Hz)",
                f"  Seizure onset / offset   : t={onset_ds} / {offset_ds}  "
                f"({onset_ds / eff_sfreq:.1f} s / {offset_ds / eff_sfreq:.1f} s)",
            ],
        )


if __name__ == "__main__":
    main()
