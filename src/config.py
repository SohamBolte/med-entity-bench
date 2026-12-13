"""Shared settings so every experiment uses the same paths, seeds and subset sizes."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SUBSET_DIR = DATA_DIR / "subsets"
RESULTS_DIR = ROOT / "results"

SEEDS = [13, 42, 87]
SUBSET_SIZES = [50, 100, 500, 1000]   # plus the full training set
ENTITY_TYPES = ["Chemical", "Disease"]
