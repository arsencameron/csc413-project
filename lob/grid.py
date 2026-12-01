"""Learning-rate sweep at T=100, k=10, then the T x k grid at each model's best rate. Jobs run in parallel."""
import argparse
import json
import subprocess
import sys
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "runs.jsonl"
LOGS = ROOT / "logs"
MODELS = ("deeplob", "transformer")
RATES = (3e-5, 1e-4, 3e-4, 1e-3)
WINDOWS = (50, 100, 200)
HORIZONS = (10, 100)
SWEEP = (100, 10)  # T and k the rates are compared at
SWEEP_SEED = 42
EPOCHS, BATCH_SIZE = 50, 64


def run_all(jobs, args):
    """Start every (model, T, k, lr) job at once and wait for all of them."""
    LOGS.mkdir(exist_ok=True)
    procs = [subprocess.Popen(
        [sys.executable, "-m", "lob.train", "--model", model, "--T", str(T), "--k", str(k), "--lr", str(lr),
         "--epochs", str(EPOCHS), "--batch-size", str(BATCH_SIZE), "--seed", str(args.seed), "--device", args.device],
        cwd=ROOT, stdout=open(LOGS / f"{model}_T{T}_k{k}_lr{lr}_s{args.seed}.log", "w"), stderr=subprocess.STDOUT)
        for model, T, k, lr in jobs]
    print(f"started {len(procs)} runs", flush=True)
    print("failed:", [p.args[3:11] for p in procs if p.wait()], flush=True)


def best_rate(model):
    """The sweep rate with the highest validation macro-F1 for this model."""
    runs = [json.loads(line) for line in RESULTS.read_text().splitlines()]
    sweep = [r for r in runs if r["lr"] in RATES and
             (r["model"], r["T"], r["k"], r["seed"], r["epochs"]) == (model, *SWEEP, SWEEP_SEED, EPOCHS)]
    return max(sweep, key=lambda r: r["val"]["macro_f1"])["lr"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--seed", type=int, default=SWEEP_SEED, help="other seeds reuse the rates chosen at seed 42")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    sweeping = args.seed == SWEEP_SEED
    if sweeping:
        run_all([(m, *SWEEP, lr) for m in args.models for lr in RATES], args)
    rates = {m: best_rate(m) for m in args.models}
    print("chosen rates:", rates, flush=True)
    run_all([(m, T, k, rates[m]) for m in args.models for T, k in product(WINDOWS, HORIZONS)
             if not (sweeping and (T, k) == SWEEP)], args)


if __name__ == "__main__":
    main()
