"""Verify the frozen two-step replay, the diagnostics and the new timed comparison."""
import os
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so validation is enabled")
    root = Path(__file__).resolve().parent
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    for step in (["sealed17/portable.py"], ["audit/test_ablation18.py"],
                 ["audit/paired18.py"], ["code/cost18.py"],
                 ["code/holdout18.py", "verify"], ["audit/verify_holdout.py"]):
        print("Running", *step, flush=True)
        subprocess.run([sys.executable, "-B", "-X", "utf8", *step], cwd=root,
                       env=env, check=True)
    print("PASS. Archived replay, paired diagnostics and fresh 32-layout test verified.")
