import argparse

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from .data import load_splits, save_proba

VECTORISERS = {
    "word": dict(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\w+|[!?)(]+"),
    "char": dict(analyzer="char_wb", ngram_range=(2, 5), min_df=5, sublinear_tf=True, max_features=300_000),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=VECTORISERS)
    parser.add_argument("--grid", type=float, nargs="+", default=[0.5, 1.0, 2.0, 4.0])
    args = parser.parse_args()

    parts = load_splits()
    vectoriser = TfidfVectorizer(lowercase=True, **VECTORISERS[args.kind])
    x = {"train": vectoriser.fit_transform(parts["train"]["review"])}
    x |= {p: vectoriser.transform(parts[p]["review"]) for p in ("val", "test")}

    best_score, best_model = -1.0, None
    for c in args.grid:
        model = LogisticRegression(C=c, max_iter=300, tol=1e-3).fit(x["train"], parts["train"]["label"])
        score = f1_score(parts["val"]["label"], model.predict(x["val"]), average="macro")
        print(f"{args.kind} C={c} val_macro_f1={score:.4f}", flush=True)
        if score > best_score:
            best_score, best_model = score, model
    save_proba(f"tfidf_{args.kind}", best_model.predict_proba(x["val"]), best_model.predict_proba(x["test"]))


if __name__ == "__main__":
    main()
