"""Execute the synthetic reserve case and print main.py's actual return code."""
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[2]
completed = subprocess.run([
    sys.executable,
    str(root / "main.py"),
    "pipeline churn CSV classification",
    "--data", str(root / "runs" / "holdout_reserve_check" / "data.csv"),
    "--store-dir", str(root / "runs" / "holdout_reserve_check"),
])
print(f"MAIN_PY_EXIT_CODE={completed.returncode}")
