import json

import numpy as np
from scipy.optimize import minimize
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from .data import OUT, PROBA, load_splits

PUBLISHED = {
    "Word2Vec + CNN (Smetanin & Komarov, 2019)": 0.7545,
    "RuBERT (Smetanin & Komarov, 2021)": 0.7744,
    "XLM-RoBERTa-Large (sismetanin model card)": 0.7881,
}


def blend(stack, weights):
    return np.tensordot(weights, stack, axes=1)


def fit_weights(stack, y):
    rows = np.arange(len(y))

    def objective(z):
        w = np.exp(z - z.max())
        return -np.log(blend(stack, w / w.sum())[rows, y] + 1e-9).mean()

    z = minimize(objective, np.zeros(len(stack)), method="L-BFGS-B", bounds=[(-8, 8)] * len(stack)).x
    w = np.exp(z - z.max())
    return w / w.sum()


def bootstrap_interval(y, pred, rounds=1000):
    rng = np.random.default_rng(0)
    scores = []
    for _ in range(rounds):
        idx = rng.integers(0, len(y), len(y))
        cm = np.bincount(y[idx] * 3 + pred[idx], minlength=9).reshape(3, 3)
        scores.append(np.mean(2 * np.diag(cm) / (cm.sum(0) + cm.sum(1))))
    return [float(v) for v in np.percentile(scores, [2.5, 97.5])]


def score(y, proba):
    pred = proba.argmax(1)
    return {
        "precision": float(precision_score(y, pred, average="macro")),
        "recall": float(recall_score(y, pred, average="macro")),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "accuracy": float(accuracy_score(y, pred)),
        "ci95": bootstrap_interval(y, pred),
        "class_f1": [float(v) for v in f1_score(y, pred, average=None)],
    }


def compare(y, ours, other, rounds=1000):
    a, b = ours == y, other == y
    wins, losses = int((a & ~b).sum()), int((~a & b).sum())
    rng = np.random.default_rng(0)
    gains = []
    for _ in range(rounds):
        idx = rng.integers(0, len(y), len(y))
        gains.append(f1_score(y[idx], ours[idx], average="macro") - f1_score(y[idx], other[idx], average="macro"))
    return {"wins": wins, "losses": losses, "p": float(binomtest(wins, wins + losses).pvalue),
            "gain_ci95": [float(v) for v in np.percentile(gains, [2.5, 97.5])]}


def main():
    parts = load_splits()
    y_val, y_test = (parts[p]["label"].to_numpy() for p in ("val", "test"))
    names = sorted(p.name.removesuffix("_val.npy") for p in PROBA.glob("*_val.npy"))
    val, test = (np.stack([np.load(PROBA / f"{n}_{p}.npy") for n in names]).astype(float) for p in ("val", "test"))

    val_f1 = {n: f1_score(y_val, val[i].argmax(1), average="macro") for i, n in enumerate(names)}
    weights = fit_weights(val, y_val)
    blended = blend(test, weights)
    results = {n: {"val_macro_f1": val_f1[n], **score(y_test, test[i])} for i, n in enumerate(names)}
    results["blend"] = {"val_macro_f1": f1_score(y_val, blend(val, weights).argmax(1), average="macro"), **score(y_test, blended)}

    ablation = {}
    if len(names) > 2:
        for i, n in enumerate(names):
            keep = [j for j in range(len(names)) if j != i]
            w = fit_weights(val[keep], y_val)
            ablation[f"without {n}"] = float(f1_score(y_test, blend(test[keep], w).argmax(1), average="macro"))

    best = max(val_f1, key=val_f1.get)
    rivals = {best} | ({"xlmr_large_s0"} & set(names))
    comparisons = {n: compare(y_test, blended.argmax(1), test[names.index(n)].argmax(1)) for n in rivals}
    report = {
        "sizes": {p: len(parts[p]) for p in parts},
        "weights": dict(zip(names, weights.tolist())),
        "results": results,
        "ablation": ablation,
        "best_single": best,
        "comparisons": comparisons,
        "confusion": confusion_matrix(y_test, blended.argmax(1)).tolist(),
        "published": PUBLISHED,
    }
    (OUT / "final.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    for n, r in results.items():
        print(f"{n:28s} val={r['val_macro_f1']:.4f} test={r['macro_f1']:.4f} ci={r['ci95'][0]:.4f}-{r['ci95'][1]:.4f}")
    print(json.dumps({k: report[k] for k in ("sizes", "weights", "ablation", "best_single", "comparisons", "confusion")}, indent=1))


if __name__ == "__main__":
    main()
