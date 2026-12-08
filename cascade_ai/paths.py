"""Repository-relative paths; generated runs never replace bundled checkpoints."""
from pathlib import Path
import os
ROOT = Path(os.environ.get("CASCADE_AI_ROOT", Path(__file__).resolve().parents[1])).expanduser().resolve()
CHECKPOINTS = ROOT / "checkpoints"
DATA = ROOT / "data"
RUNS = ROOT / "runs"
FIGURES = ROOT / "figures"
METADATA = ROOT / "metadata"
