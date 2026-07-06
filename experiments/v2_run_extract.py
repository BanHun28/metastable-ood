import subprocess, sys
PY = sys.executable
base = "/Users/banhun/banhun28/lab/metastable-ood"
jobs = [
    ("Qwen/Qwen2.5-3B", "trivia"),
    ("Qwen/Qwen2.5-3B", "hotpot"),
    ("Qwen/Qwen2.5-3B", "medmcqa"),
    ("Qwen/Qwen2.5-1.5B", "trivia"),
    ("Qwen/Qwen2.5-1.5B", "hotpot"),
    ("Qwen/Qwen2.5-1.5B", "medmcqa"),
]
for model, ds in jobs:
    print("=== RUN", model, ds, "===", flush=True)
    r = subprocess.run([PY, base + "/experiments/v2_extract.py", "--model", model, "--dataset", ds, "--n", "600"])
    print("=== EXIT", r.returncode, model, ds, "===", flush=True)
print("ALL EXTRACT DONE", flush=True)
