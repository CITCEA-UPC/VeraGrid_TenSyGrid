"""Shared paths for standalone RMS benchmarks and their helper imports."""
import sys
from pathlib import Path

BENCHMARK_DIR = Path(__file__).resolve().parent
DATA_DIR = BENCHMARK_DIR / "data"
CACHE_DIR = DATA_DIR / "cache"
RESULTS_DIR = BENCHMARK_DIR / "results"
for directory in ("helpers", "primary_benchmarks", "experiments"):
    sys.path.append(str(BENCHMARK_DIR / directory))
CACHE_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)
