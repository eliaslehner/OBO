"""Interacting silicon control on the literature-rate backend."""
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parents[2]
OUT = ROOT / "results/experiment8"
SEEDS = (8101, 8209, 8311, 8419, 8521)
TASKS = ("compact_si_dimer_v1", "compact_si_trimer_v1", "silicon_chevron_v1")
SCENARIOS = ("favorable", "nominal", "conservative")
VOLTS = (55, 57, 58, 59, 60)
