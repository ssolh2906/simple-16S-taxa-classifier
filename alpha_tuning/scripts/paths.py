"""
Path resolution shared by the alpha-tuning scripts. They run in two layouts:

  1. Stand-alone copy   : <base>/scripts, <base>/src, <base>/data/processed, results -> <base>/data/results
  2. Inside the v0 repo : <repo>/alpha_tuning/scripts, <repo>/src, <repo>/data/processed,
                          results -> <repo>/alpha_tuning/results   (data/ is git-ignored in the repo)
"""
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
CODE_ROOT = BASE if (BASE / "src").exists() else BASE.parent           # folder that contains src/
PROC = next((p for p in (BASE / "data" / "processed", BASE.parent / "data" / "processed") if p.exists()),
            BASE / "data" / "processed")
RES = BASE / "data" / "results" if (BASE / "data").exists() else BASE / "results"
RES.mkdir(parents=True, exist_ok=True)


def add_src_to_path():
    """v0's src/nb_stages.py does `import nb_core`, so src/ itself must be on sys.path too."""
    for p in (CODE_ROOT, CODE_ROOT / "src"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
