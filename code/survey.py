"""Read the survey table (dataset_sizes.csv in the repository root)."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TABLE = ROOT / "dataset_sizes.csv"
FIGURES = ROOT / "figures"

_NUMBERS = ("dataset_size", "dataset_size_low", "dataset_size_high", "feature_dim")
_FLAGS = ("dataset_size_estimated", "feature_dim_estimated", "simulated_data",
          "self_driving_lab", "in_scope")


def load_studies():
    """One dict per study, in table order. Numbers become float (None if blank),
    yes/no columns become bool, year becomes int."""
    with open(TABLE, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["year"] = int(r["year"])
        for k in _NUMBERS:
            r[k] = float(r[k]) if r[k] else None
        for k in _FLAGS:
            r[k] = r[k] == "yes"
    return rows
