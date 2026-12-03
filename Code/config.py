"""Local paths. The data location comes from MUSHROOM_DATA_DIR in the .env file."""
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

REPO = Path(__file__).resolve().parents[1]
load_dotenv(REPO / ".env")

if "MUSHROOM_DATA_DIR" not in os.environ:
    raise RuntimeError("Set MUSHROOM_DATA_DIR in .env (see .env.example)")

CLASSES_DIR = Path(os.environ["MUSHROOM_DATA_DIR"]) / "mushroom_dataset" / "Classes"
FILE_LIST = REPO / "Dataset" / "mushroom_file_list.csv"


def load_file_list():
    """The file list with its Colab paths remapped to the local Classes folder."""
    df = pd.read_csv(FILE_LIST)
    relative = df["filepath"].str.split("/Classes/", n=1).str[1]
    df["filepath"] = [str(CLASSES_DIR / r) for r in relative]
    return df
