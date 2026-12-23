import json

import numpy as np
from sklearn.metrics import f1_score

from .data import LABELS, OUT, PROBA, SPLIT, load_splits
from .evaluate import blend, compare, fit_weights


def macro(y, pred):
    return float(f1_score(y, pred, average="macro"))


def main():
    assert SPLIT == "reference", "set RUREVIEWS_SPLIT=reference"
    parts = load_splits()
    y_val, y = (parts[p]["label"].to_numpy() for p in ("val", "test"))
    names = sorted(p.name.removesuffix("_val.npy") for p in PROBA.glob("*_val.npy"))
    unfinished = [n for n in names if not n.startswith("tfidf") and not (OUT / f"train_{n}.json").exists()]
    val, test = ({n: np.load(PROBA / f"{n}_{p}.npy").astype(float) for n in names} for p in ("val", "test"))
    theirs = np.load(OUT / "published" / "xlmr_large_smetanin_test.npy").argmax(1)

    def ours(members):
        weights = fit_weights(np.stack([val[n] for n in members]), y_val)
        return blend(np.stack([test[n] for n in members]), weights).argmax(1)

    known = set(parts["train"]["group"]) | set(parts["val"]["group"])
    fresh = ~parts["test"]["group"].isin(known).to_numpy()
    full = ours(names)
    cases = {
        "all": (full, np.ones(len(y), bool)),
        "finished_only": (ours([n for n in names if n not in unfinished]), np.ones(len(y), bool)),
        "no_copies": (full, fresh),
    }
    report = {"unfinished": unfinished, "models": len(names)}
    for name, (pred, rows) in cases.items():
        report[name] = {"reviews": int(rows.sum()), "blend": macro(y[rows], pred[rows]), "published": macro(y[rows], theirs[rows]),
                        **compare(y[rows], pred[rows], theirs[rows])}
    report["class_f1"] = {k: dict(zip(LABELS, f1_score(y, p, average=None).tolist())) for k, p in (("blend", full), ("published", theirs))}
    (OUT / "comparison.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
