from pathlib import Path
import pandas as pd

EMOTIONS = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]

# Project root = 2 levels above this file (src/data_pipeline/load_dataset.py)
ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "ary"


def load_split(split: str, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load one split ('train', 'dev' or 'test') and keep only Moroccan examples."""
    df = pd.read_csv(raw_dir / f"{split}.csv")
    df = df[df["id"].str.startswith("ary")].reset_index(drop=True)
    return df


def load_all(raw_dir: Path = RAW_DIR) -> dict:
    """Return {'train': df, 'dev': df, 'test': df}."""
    return {s: load_split(s, raw_dir) for s in ("train", "dev", "test")}