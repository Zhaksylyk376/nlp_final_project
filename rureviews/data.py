import re
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "raw" / "rureviews.csv"
OUT = ROOT / "results" / "rureviews"
PROBA = OUT / "proba"
URL = "https://raw.githubusercontent.com/sismetanin/rureviews/master/women-clothing-accessories.3-class.balanced.csv"
LABELS = ["negative", "neutral", "positive"]
SPLIT_SEED = 42


def normalise(text):
    return re.sub(r"[\W_]+", " ", text.lower()).strip()


def load():
    if not CSV.exists():
        CSV.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, CSV)
    df = pd.read_csv(CSV, sep="\t")
    df["label"] = df["sentiment"].replace({"neautral": "neutral"}).map(LABELS.index)
    df["group"] = df["review"].map(normalise)
    return df


def split(df):
    groups = df.drop_duplicates("group").set_index("group")["label"]
    rng = np.random.default_rng(SPLIT_SEED)
    fold_of = pd.Series(0, index=groups.index)
    for label in range(len(LABELS)):
        members = groups.index[groups == label]
        fold_of[members] = rng.permutation(len(members)) % 20
    folds = df["group"].map(fold_of).to_numpy()
    return {
        "train": df[folds >= 6].reset_index(drop=True),
        "val": df[folds < 3].reset_index(drop=True),
        "test": df[(folds >= 3) & (folds < 6)].reset_index(drop=True),
    }


def load_splits():
    return split(load())


def save_proba(name, val, test):
    PROBA.mkdir(parents=True, exist_ok=True)
    np.save(PROBA / f"{name}_val.npy", np.asarray(val, dtype=np.float32))
    np.save(PROBA / f"{name}_test.npy", np.asarray(test, dtype=np.float32))
