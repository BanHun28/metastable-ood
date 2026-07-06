"""STEP3 large-scale re-extraction orchestrator (v2_run_extract.py pattern).

Runs v2_extract_fast.py (STEP2 fast extractor, exact+F1 grading) over trivia=5000/hotpot=3000
asymmetric jobs for Qwen2.5-3B and -1.5B. Each job is resumable: v2_extract_fast.py self-skips
when its v2featfastN_{model}_{ds}.parquet already exists. All stdout/stderr is teed to
results/v2_step3_all.log. hotpot-3B is the long pole, run last so the rest finish early."""
import subprocess, sys, time, os
from pathlib import Path

PY = sys.executable
BASE = "/Users/banhun/banhun28/lab/metastable-ood"
LOG = Path(BASE) / "results" / "v2_step3_all.log"

jobs = [
    ("Qwen/Qwen2.5-1.5B", "trivia", 5000),
    ("Qwen/Qwen2.5-1.5B", "hotpot", 3000),
    ("Qwen/Qwen2.5-3B", "trivia", 5000),
    ("Qwen/Qwen2.5-3B", "hotpot", 3000),
]

env = dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="1")


def log(s):
    line = s + "\n"
    sys.stdout.write(line); sys.stdout.flush()
    with open(LOG, "a") as fh:
        fh.write(line)


def main():
    log("==== STEP3 START " + time.strftime("%Y-%m-%d %H:%M:%S") + " ====")
    for model, ds, n in jobs:
        t0 = time.time()
        log("=== RUN " + model + " " + ds + " N=" + str(n) + " " + time.strftime("%H:%M:%S") + " ===")
        with open(LOG, "a") as fh:
            r = subprocess.run(
                [PY, BASE + "/experiments/v2_extract_fast.py",
                 "--model", model, "--dataset", ds, "--n", str(n)],
                stdout=fh, stderr=subprocess.STDOUT, env=env)
        log("=== EXIT " + str(r.returncode) + " " + model + " " + ds
            + " in " + str(int(time.time() - t0)) + "s ===")
    log("==== STEP3 ALL DONE " + time.strftime("%Y-%m-%d %H:%M:%S") + " ====")


if __name__ == "__main__":
    main()
