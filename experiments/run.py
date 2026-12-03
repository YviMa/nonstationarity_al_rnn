import os
import subprocess
import sys
import mlflow 
import argparse

EXPERIMENT_REGISTRY ={
    "run_bifurcation.py": "Bifurcation",
    "run_eeg.py": "EEG",
    "run_ema.py": "EMA",
    "run_lorenz.py": "Lorenz63",
    "run_sinusoid.py": "Sinusoid",
    "run_switching_var.py": "SwitchingVAR",
    "run_var.py": "VAR",
}

def main():

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--run-name", type=str, default=None, help="Name for the MLflow parent run")
    
    # parse_known_args splits known args (like --run-name) from unknown ones (like train.py, -m, lr=...)
    wrapper_args, remaining_args = parser.parse_known_args()
    args = sys.argv[1:]

    if not remaining_args:
        print("Usage: python3 run.py [--run-name <name>] <experiment>.py [hydra arguments]")
        return

    script = remaining_args[0]      # e.g., 'train.py'
    hydra_args = remaining_args[1:] # e.g., ['-m', 'lr=0.001,0.01']

    is_sweep = "-m" in hydra_args or "--multirun" in hydra_args

    mlflow.set_tracking_uri("file:////gs/home/wernery/nonstationarity_al_rnn/experiments/mlruns")
    exp_name = EXPERIMENT_REGISTRY[script]
    mlflow.set_experiment(exp_name)

    if is_sweep:
        parent_name = wrapper_args.run_name or "unnamed_sweep"
        print("Launching Sweep (Creating Parent Run)...")

        with mlflow.start_run(run_name=parent_name) as parent:
            mlflow.set_tag("stage", "sweep: automated")
            
            # Pass parent ID to child subprocesses
            os.environ["MLFLOW_PARENT_RUN_ID"] = parent.info.run_id
            
            result = subprocess.run([sys.executable, script] + hydra_args)
            sys.exit(result.returncode)
    else:
        single_name = wrapper_args.run_name or "unnamed_single_run"
        print("Launching Single Run...")
        os.environ.pop("MLFLOW_PARENT_RUN_ID", None)

        env = os.environ.copy()
        env["MLFLOW_RUN_NAME"] = single_name
        
        result = subprocess.run([sys.executable, script] + hydra_args, env=env)
        sys.exit(result.returncode)

if __name__ == "__main__":
    main()