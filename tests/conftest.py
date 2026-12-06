"""Run from a fresh checkout without importing a stdlib-shadowing code package."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'code'))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.packed_artifacts import unpack  # noqa: E402

unpack()  # a fresh checkout holds the per-pilot checkpoints only as <folder>.zip
