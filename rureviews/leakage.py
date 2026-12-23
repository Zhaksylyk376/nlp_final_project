import json

import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from .data import OUT, PROBA, load, reference_split, split
from .evaluate import blend, compare

SEEDS = [*range(101), 123, 777, 1234, 1337, 2018, 2019, 2020, 2021, 3407, 12345]


def membership_z(residual, member):
    a, b = residual[member], residual[~member]
    return float((a.mean() - b.mean()) / np.sqrt(a.var() / len(a) + b.var() / len(b)))


def main():
    df = load()
    df["row"] = np.arange(len(df))
    test = split(df)["test"]
    rows, y = test["row"].to_numpy(), test["label"].to_numpy()
    index = np.arange(len(y))

    weights = json.loads((OUT / "final.json").read_text())["weights"]
    stack = np.stack([np.load(PROBA / f"{n}_test.npy") for n in weights]).astype(float)
    ours = blend(stack, np.array(list(weights.values()))).argmax(1)
    proba = np.load(OUT / "published" / "xlmr_large_smetanin_test.npy").astype(float)
    theirs = proba.argmax(1)

    difficulty = np.log(stack.mean(0)[index, y] + 1e-6)
    confidence = np.log(proba[index, y] + 1e-6)
    residual = confidence - np.polyval(np.polyfit(difficulty, confidence, 3), difficulty)

    candidates = []
    for seed in SEEDS:
        for size in (0.1, 0.15, 0.2, 0.25, 0.3):
            for stratified in (False, True):
                train, _ = train_test_split(np.arange(len(df)), test_size=size, random_state=seed, stratify=df["label"] if stratified else None)
                member = np.isin(rows, train)
                candidates.append({"seed": seed, "test_size": size, "stratified": stratified, "z": membership_z(residual, member)})
    candidates.sort(key=lambda c: -abs(c["z"]))
    other_seeds = max(abs(c["z"]) for c in candidates if c["seed"] != candidates[0]["seed"])

    reference = reference_split(df)
    seen = np.isin(rows, reference["train"]["row"])
    held_out = np.isin(rows, reference["test"]["row"])
    macro = lambda mask, pred: float(f1_score(y[mask], pred[mask], average="macro"))
    report = {
        "hypotheses": len(candidates), "best": candidates[:3], "best_other_seed_z": other_seeds, "train_z": membership_z(residual, seen),
        "all": {"reviews": len(y), "published": macro(seen | ~seen, theirs), "blend": macro(seen | ~seen, ours)},
    }
    for name, mask in (("seen", seen), ("unseen", ~seen), ("held_out", held_out)):
        report[name] = {"reviews": int(mask.sum()), "published": macro(mask, theirs), "blend": macro(mask, ours),
                        **compare(y[mask], ours[mask], theirs[mask])}
    (OUT / "leakage.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
