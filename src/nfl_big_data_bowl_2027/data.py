"""Locate and load the NFL Big Data Bowl 2027 competition files.

Works the same locally and on Google Colab: kagglehub downloads the
competition once and caches it (~/.cache/kagglehub), so later calls are fast.
"""

from functools import cache
from pathlib import Path

import kagglehub
import pandas as pd

COMPETITION = "nfl-big-data-bowl-2027"


@cache
def data_dir() -> Path:
    """Return the folder that holds the competition CSVs, downloading if needed."""
    root = Path(kagglehub.competition_download(COMPETITION))
    # kagglehub sometimes extracts into a nested subfolder; find the real one.
    hits = sorted(root.rglob("players.csv"))
    return hits[0].parent if hits else root


def list_files() -> list[str]:
    return sorted(p.name for p in data_dir().iterdir() if p.is_file())


def load_csv(name: str, **kwargs) -> pd.DataFrame:
    """Load one competition file, e.g. load_csv("players") or load_csv("games.csv")."""
    if not name.endswith(".csv"):
        name += ".csv"
    return pd.read_csv(data_dir() / name, **kwargs)
