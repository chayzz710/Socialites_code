"""Run the whole pipeline: python run_all.py [--skip-parse] [--config path]
(Cross-platform replacement for a shell script.)"""
import subprocess
import sys
from pathlib import Path

here = Path(__file__).parent
steps = ["01_parse.py", "02_build_split.py", "03_build_features.py", "04_heuristics.py",
         "05_gnn_link_prediction.py", "06_evaluate.py", "07_visualize.py", "08_neo4j_export.py"]
args = sys.argv[1:]
skip_parse = "--skip-parse" in args
extra = [a for a in args if a != "--skip-parse"]
for s in steps:
    if s == "01_parse.py" and skip_parse:
        continue
    print(f"\n=== {s} ===", flush=True)
    r = subprocess.run([sys.executable, str(here / s)] + extra)
    if r.returncode:
        sys.exit(f"{s} failed")
