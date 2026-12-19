import json
import re

import numpy as np

from .data import LABELS, OUT, load, split


def tokens(text):
    return re.findall(r"\w+", text.lower())


def main():
    df = load()
    parts = split(df)
    words = {p: [tokens(t) for t in parts[p]["review"]] for p in parts}
    vocabulary = {w for text in words["train"] for w in text}
    table = {}
    for p, texts in words.items():
        flat = [w for text in texts for w in text]
        table[p] = {
            "reviews": len(texts),
            "tokens": len(flat),
            "mean_tokens": float(np.mean([len(t) for t in texts])),
            "oov": float(np.mean([w not in vocabulary for w in flat])),
            "labels": parts[p]["label"].value_counts().sort_index().tolist(),
        }
    sizes = df.groupby("group")["label"].agg(["size", "nunique"])
    counts = df.groupby(["group", "label"]).size().groupby(level=0).max()
    repeated = sizes["size"] > 1
    report = {
        "splits": table,
        "vocabulary": len(vocabulary),
        "labels": LABELS,
        "repeated_rows": int(sizes.loc[repeated, "size"].sum()),
        "conflicting_rows": int(sizes.loc[sizes["nunique"] > 1, "size"].sum()),
        "majority_agreement_on_repeated": float(counts[repeated].sum() / sizes.loc[repeated, "size"].sum()),
        "chars": df["review"].str.len().describe(percentiles=[0.5, 0.95]).to_dict(),
    }
    (OUT / "stats.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
