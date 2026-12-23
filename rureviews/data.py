import os
import re
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "raw" / "rureviews.csv"
SPLIT = os.environ.get("RUREVIEWS_SPLIT", "grouped")
OUT = ROOT / "results" / {"grouped": "rureviews", "reference": "rureviews_reference"}[SPLIT]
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


def reference_split(df):
    rest, test = train_test_split(np.arange(len(df)), test_size=0.15, random_state=42)
    train, val = train_test_split(rest, test_size=len(test), random_state=42)
    return {name: df.iloc[np.sort(rows)].reset_index(drop=True) for name, rows in (("train", train), ("val", val), ("test", test))}


def load_splits():
    return {"grouped": split, "reference": reference_split}[SPLIT](load())


def save_proba(name, val, test):
    PROBA.mkdir(parents=True, exist_ok=True)
    np.save(PROBA / f"{name}_val.npy", np.asarray(val, dtype=np.float32))
    np.save(PROBA / f"{name}_test.npy", np.asarray(test, dtype=np.float32))
