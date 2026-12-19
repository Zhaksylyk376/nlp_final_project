import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .data import LABELS, OUT, PROBA, ROOT, load_splits
from .evaluate import blend

GENERATED = ROOT / "report" / "generated"
TITLES = {
    "tfidf_word": "Word TF--IDF + LR",
    "tfidf_char": "Char TF--IDF + LR",
    "rubert_tiny2": "rubert-tiny2",
    "ruroberta_large_s0": "ruRoBERTa-large, seed 0",
    "ruroberta_large_s1": "ruRoBERTa-large, seed 1",
    "xlmr_large_s0": "XLM-RoBERTa-large",
    "rubert_large_s0": "ruBERT-large",
    "rumodernbert_base_s0": "RuModernBERT-base",
    "blend": "Our blend",
}
ESCAPES = {"\\": " ", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": " ", "^": " "}


def pct(value):
    return f"{100 * value:.2f}"


def lr_text(value):
    mantissa, exponent = f"{value:.0e}".split("e")
    return rf"${mantissa} \cdot 10^{{{int(exponent)}}}$"


def title(name):
    return TITLES.get(name, name.replace("_", " "))


def write(name, text):
    (GENERATED / name).write_text(text + "\n")


def clean(text):
    allowed = "".join(c for c in text if c.isascii() and c.isprintable() or "а" <= c.lower() <= "я" or c in "ёЁ")
    return "".join(ESCAPES.get(c, c) for c in allowed)


def main():
    GENERATED.mkdir(parents=True, exist_ok=True)
    final = json.loads((OUT / "final.json").read_text())
    stats = json.loads((OUT / "stats.json").read_text())
    results, published = final["results"], final["published"]
    order = sorted((n for n in results if n != "blend"), key=lambda n: results[n]["macro_f1"])

    sources = [r"Word2Vec + CNN \cite{smetanin2019cnn}", r"RuBERT \cite{smetanin2021deep}",
               r"XLM-RoBERTa-large \cite{smetanin2021card}"]
    rows = [f"{s} & -- & -- & {pct(v)} & -- \\\\" for s, v in zip(sources, published.values())]
    rows.append(r"\hline")
    for n in [*order, "blend"]:
        r = results[n]
        ci = f"{100 * r['ci95'][0]:.1f}--{100 * r['ci95'][1]:.1f}"
        cells = [title(n), pct(r["precision"]), pct(r["recall"]), pct(r["macro_f1"]), ci]
        if n == "blend":
            rows.append(r"\hline")
            cells = [rf"\textbf{{{c}}}" for c in cells]
        rows.append(" & ".join(cells) + r" \\")
    write("results.tex", "\n".join(rows))

    write("classes.tex", "\n".join(
        f"{title(n)} & " + " & ".join(pct(v) for v in results[n]["class_f1"]) + r" \\" for n in [*order, "blend"]))
    write("weights.tex", "\n".join(
        f"{title(n)} & {final['weights'][n]:.2f} & {pct(final['ablation'][f'without {n}'])} \\\\" for n in order))

    runs = [json.loads(p.read_text()) for p in sorted(OUT.glob("train_*.json"))]
    write("runs.tex", "\n".join(
        f"{title(r['name'])} & {r['parameters'] / 1e6:.0f}M & {r['epochs']} & {r['batch']} & {lr_text(r['lr'])} & {r['max_len']} & {r['device'].upper().replace('CUDA', 'GPU')} \\\\"
        for r in runs))

    s = stats["splits"]
    count = lambda key, form: " & ".join(form(s[p][key]) for p in ("train", "val", "test"))
    write("dataset.tex", "\n".join([
        f"Reviews & {count('reviews', '{:,}'.format)} \\\\",
        f"Tokens & {count('tokens', '{:,}'.format)} \\\\",
        f"Tokens per review & {count('mean_tokens', '{:.1f}'.format)} \\\\",
        *[f"{label.capitalize()} & " + " & ".join(f"{s[p]['labels'][i]:,}" for p in s) + r" \\" for i, label in enumerate(LABELS)],
        rf"Out of vocabulary rate & -- & {100 * s['val']['oov']:.1f}\% & {100 * s['test']['oov']:.1f}\% \\",
        rf"Vocabulary size & \multicolumn{{3}}{{c|}}{{{stats['vocabulary']:,}}} \\",
    ]))

    ours, top = results["blend"], max(published.values())
    lo, hi = ours["ci95"]
    if lo > top:
        verdict = "This is above 78.81\\%, the best published score we found, and the whole confidence interval lies above it."
    elif ours["macro_f1"] > top:
        verdict = "This is above the best published score, but that score lies inside our confidence interval."
    else:
        verdict = f"This is {100 * (top - ours['macro_f1']):.2f} points below the best published score, so we do not claim the state of the art."
    best = final["best_single"]
    mc, xl = final["comparisons"][best], final["comparisons"]["xlmr_large_s0"]
    p_text = lambda c: f"= {c['p']:.3f}" if c["p"] >= 0.001 else "< 0.001"
    macros = {
        "BlendF": pct(ours["macro_f1"]), "BlendLow": pct(lo), "BlendHigh": pct(hi), "Verdict": verdict,
        "BestSingle": title(best), "BestSingleF": pct(results[best]["macro_f1"]),
        "Wins": str(mc["wins"]), "Losses": str(mc["losses"]), "PText": p_text(mc),
        "XlmrF": pct(results["xlmr_large_s0"]["macro_f1"]), "XlmrWins": str(xl["wins"]), "XlmrLosses": str(xl["losses"]), "XlmrPText": p_text(xl),
        "XlmrGain": pct(ours["macro_f1"] - results["xlmr_large_s0"]["macro_f1"]),
        "XlmrGainLow": pct(xl["gain_ci95"][0]), "XlmrGainHigh": pct(xl["gain_ci95"][1]),
        "RepeatedRows": f"{stats['repeated_rows']:,}", "ConflictRows": f"{stats['conflicting_rows']:,}",
        "MajorityAgreement": f"{100 * stats['majority_agreement_on_repeated']:.1f}",
    }

    test = load_splits()["test"]
    names = list(final["weights"])
    stack = np.stack([np.load(PROBA / f"{n}_test.npy") for n in names]).astype(float)
    proba = blend(stack, np.array([final["weights"][n] for n in names]))
    y, pred = test["label"].to_numpy(), proba.argmax(1)
    words = test["group"].str.split().str.len().to_numpy()
    bins = [(0, 5), (5, 15), (15, 30), (30, 10_000)]
    accuracy = [float((pred == y)[(words >= a) & (words < b)].mean()) for a, b in bins]
    macros |= {"AccShort": pct(accuracy[0]), "AccLong": pct(accuracy[-1])}
    write("macros.tex", "\n".join(rf"\newcommand{{\{k}}}{{{v}}}" for k, v in macros.items()))

    confident = proba.max(1)
    readable = test["review"].str.len().between(25, 75).to_numpy()
    samples = []
    for correct in (True, False):
        pool = np.flatnonzero(readable & ((pred == y) == correct))
        samples += list(np.random.default_rng(0).choice(pool, 4, replace=False))
    write("samples.tex", "\n".join(
        f"{clean(test['review'][i])} & {LABELS[y[i]]} & {LABELS[pred[i]]} & {confident[i]:.2f} \\\\" for i in samples))

    cm = np.array(final["confusion"])
    share = cm / cm.sum(1, keepdims=True)
    fig, (left, right) = plt.subplots(1, 2, figsize=(8, 3.2))
    left.imshow(share, cmap="Blues", vmin=0, vmax=1)
    left.set_xticks(range(3), LABELS)
    left.set_yticks(range(3), LABELS)
    left.set_xlabel("Predicted")
    left.set_ylabel("True")
    for i in range(3):
        for j in range(3):
            left.text(j, i, f"{share[i, j]:.2f}", ha="center", va="center", color="white" if share[i, j] > 0.5 else "black")
    right.bar(["<5", "5-14", "15-29", "30+"], [100 * a for a in accuracy], color="#2f6db3", width=0.6)
    right.set_xlabel("Words in review")
    right.set_ylabel("Accuracy, %")
    right.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(GENERATED / "errors.pdf")
    print(json.dumps(macros, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
