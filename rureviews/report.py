import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score

from .data import LABELS, OUT, PROBA, ROOT, load_splits
from .evaluate import blend, bootstrap_interval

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
    "frida_lora": "FRIDA, LoRA",
    "xlmr_large_s1": "XLM-RoBERTa-large, seed 1",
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


def p_text(p):
    return f"= {p:.3f}" if p >= 0.001 else "< 0.001"


def leakage_tables():
    leak = json.loads((OUT / "leakage.json").read_text())
    names = {"seen": "Used to train the published model", "unseen": "Not used to train it", "all": "Whole test set"}
    write("leakage.tex", "\n".join(
        f"{label} & {leak[key]['reviews']:,} & {pct(leak[key]['published'])} & {pct(leak[key]['blend'])} \\\\" for key, label in names.items()))
    u = leak["unseen"]
    recovered = json.loads((ROOT / "results" / "rureviews_reference" / "published" / "xlmr_large_smetanin.json").read_text())
    return {
        "CkptRecovered": pct(recovered["macro_f1"]),
        "Hypotheses": f"{leak['hypotheses']:,}", "SplitZ": f"{leak['train_z']:.1f}", "OtherZ": f"{leak['best_other_seed_z']:.1f}",
        "SeenShare": f"{100 * leak['seen']['reviews'] / leak['all']['reviews']:.0f}", "CkptAll": pct(leak["all"]["published"]),
        "CkptSeen": pct(leak["seen"]["published"]), "CkptUnseen": pct(u["published"]), "BlendUnseen": pct(u["blend"]),
        "Unseen": f"{u['reviews']:,}", "UnseenGain": pct(u["blend"] - u["published"]), "UnseenP": p_text(u["p"]),
        "UnseenLow": pct(u["gain_ci95"][0]), "UnseenHigh": pct(u["gain_ci95"][1]),
    }


def reference_tables():
    folder = ROOT / "results" / "rureviews_reference"
    final, checks = (json.loads((folder / f"{n}.json").read_text()) for n in ("final", "comparison"))
    results, everything = final["results"], checks["all"]
    names = {"published_checkpoint": "Published XLM-R-large"}
    order = sorted((n for n in results if n not in ("blend", "published_checkpoint")), key=lambda n: results[n]["macro_f1"])
    rows = []
    for n in [*order, "published_checkpoint", "blend"]:
        r = results[n]
        label = names.get(n, title(n)) + ("*" if n in checks["unfinished"] else "")
        weight = f"{final['weights'][n]:.2f}" if n in final["weights"] else "--"
        cells = [label, weight, *[pct(v) for v in r["class_f1"]], pct(r["macro_f1"]), f"{100 * r['ci95'][0]:.1f}--{100 * r['ci95'][1]:.1f}"]
        if n == "published_checkpoint":
            rows.append(r"\hline")
        if n == "blend":
            cells = [rf"\textbf{{{c}}}" for c in cells]
        rows.append(" & ".join(cells) + r" \\")
    write("reference.tex", "\n".join(rows))
    labels = {"all": "All test reviews", "no_copies": "Without texts that also occur in training or validation data", "finished_only": "Blend without the interrupted run"}
    write("reference_checks.tex", "\n".join(
        f"{label} & {checks[k]['reviews']:,} & {pct(checks[k]['published'])} & {pct(checks[k]['blend'])} & "
        f"{pct(checks[k]['gain_ci95'][0])} to {pct(checks[k]['gain_ci95'][1])} & {checks[k]['p']:.3f} \\\\" for k, label in labels.items()))
    return {
        "RefBlend": pct(everything["blend"]), "RefGain": pct(everything["blend"] - everything["published"]), "RefP": p_text(everything["p"]),
        "RefLow": pct(everything["gain_ci95"][0]), "RefHigh": pct(everything["gain_ci95"][1]),
        "RefWins": str(everything["wins"]), "RefLosses": str(everything["losses"]),
        "RefFinished": pct(checks["finished_only"]["blend"]), "RefFinishedP": p_text(checks["finished_only"]["p"]),
        "RefFinishedLow": pct(checks["finished_only"]["gain_ci95"][0]), "RefFinishedHigh": pct(checks["finished_only"]["gain_ci95"][1]),
        "RefModern": pct(results["rumodernbert_base_s0"]["macro_f1"]), "RefWithoutModern": pct(final["ablation"]["without rumodernbert_base_s0"]),
        "RefNeutralOurs": pct(checks["class_f1"]["blend"]["neutral"]), "RefNeutralTheirs": pct(checks["class_f1"]["published"]["neutral"]),
    }


def llm_tables(test, blended, final):
    runs = sorted((json.loads(p.read_text()) for p in (OUT / "llm").glob("final_*.json")), key=lambda r: r["shots"])
    if not runs:
        return {}
    y = test["label"].to_numpy()
    rows = np.load(OUT / "llm" / f"{runs[0]['name']}_test.npz")["rows"]
    entries, macros = [], {"LlmReviews": f"{len(rows):,}"}
    for r, key in zip(runs, ("Zero", "Few")):
        pred = np.load(OUT / "llm" / f"{r['name']}_test.npz")["logits"].argmax(1)
        shots = f"{3 * r['shots']} examples" if r["shots"] else "zero-shot"
        entries.append((f"Qwen3.5-4B, {shots}", pred))
        macros |= {f"Llm{key}": pct(f1_score(y[rows], pred, average="macro")), f"Llm{key}Neutral": f"{100 * np.mean(pred == 1):.0f}",
                   f"Llm{key}Seconds": f"{r['test']['seconds_per_review']:.1f}", f"Llm{key}Shots": str(3 * r["shots"])}
    for n in ("tfidf_word", "rubert_tiny2", "xlmr_large_s0"):
        entries.append((title(n), np.load(PROBA / f"{n}_test.npy").argmax(1)[rows]))
    entries.append((title("blend"), blended[rows]))
    lines = []
    for label, pred in entries:
        lo, hi = bootstrap_interval(y[rows], pred)
        by_class = " & ".join(pct(v) for v in f1_score(y[rows], pred, average=None))
        lines.append(f"{label} & {by_class} & {pct(f1_score(y[rows], pred, average='macro'))} & {100 * lo:.1f}--{100 * hi:.1f} \\\\")
    write("llm.tex", "\n".join(lines))
    return macros


def diversity_figure(final):
    names, corr = final["diversity"]["names"], np.array(final["diversity"]["error_correlation"])
    short = [title(n).replace("--", "-").replace(", seed ", " s").replace(" + LR", "") for n in names]
    fig, (left, right) = plt.subplots(1, 2, figsize=(8, 3.6), width_ratios=[1.25, 1])
    left.imshow(corr, cmap="Blues", vmin=0.4, vmax=1)
    left.set_xticks(range(len(names)), short, rotation=40, ha="right", fontsize=7)
    left.set_yticks(range(len(names)), short, fontsize=7)
    for i in range(len(names)):
        for j in range(len(names)):
            left.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=6.5, color="white" if corr[i, j] > 0.72 else "black")
    sizes = [len(r["members"]) for r in final["subsets"]]
    right.plot(sizes, [100 * r["val_macro_f1"] for r in final["subsets"]], marker="o", color="#2f6db3", label="Validation")
    right.plot(sizes, [100 * r["test_macro_f1"] for r in final["subsets"]], marker="s", color="#c4622d", label="Test")
    right.set_xlabel("Models in the blend")
    right.set_ylabel("Macro F1, %")
    right.set_xticks(sizes)
    right.legend(frameon=False)
    right.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(GENERATED / "diversity.pdf", metadata={"CreationDate": None})
    a, b = names.index("ruroberta_large_s0"), names.index("ruroberta_large_s1")
    lexical = [i for i, n in enumerate(names) if n.startswith("tfidf")]
    neural = [i for i in range(len(names)) if i not in lexical and names[i] != "rubert_tiny2"]
    cross = corr[np.ix_(lexical, neural)]
    four = final["subsets"][3]
    return {"SeedCorr": f"{corr[a, b]:.2f}", "CrossLow": f"{cross.min():.2f}", "CrossHigh": f"{cross.max():.2f}",
            "AllWrong": f"{100 * final['diversity']['all_wrong']:.1f}", "UniformF": pct(final["uniform_macro_f1"]),
            "FourF": pct(four["test_macro_f1"]), "FourMembers": ", ".join(title(n) for n in four["members"])}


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

    ours = results["blend"]
    lo, hi = ours["ci95"]
    best = final["best_single"]
    mc, xl = final["comparisons"][best], final["comparisons"]["xlmr_large_s0"]
    macros = {
        "BlendF": pct(ours["macro_f1"]), "BlendLow": pct(lo), "BlendHigh": pct(hi),
        "BestSingle": title(best), "BestSingleF": pct(results[best]["macro_f1"]),
        "Wins": str(mc["wins"]), "Losses": str(mc["losses"]), "PText": p_text(mc["p"]),
        "XlmrF": pct(results["xlmr_large_s0"]["macro_f1"]), "XlmrWins": str(xl["wins"]), "XlmrLosses": str(xl["losses"]), "XlmrPText": p_text(xl["p"]),
        "XlmrGain": pct(ours["macro_f1"] - results["xlmr_large_s0"]["macro_f1"]),
        "XlmrGainLow": pct(xl["gain_ci95"][0]), "XlmrGainHigh": pct(xl["gain_ci95"][1]),
        "RepeatedRows": f"{stats['repeated_rows']:,}", "ConflictRows": f"{stats['conflicting_rows']:,}",
        "MajorityAgreement": f"{100 * stats['majority_agreement_on_repeated']:.1f}",
    }

    splits = load_splits()
    train, test = splits["train"], splits["test"]
    short = train["review"].str.len().between(30, 90)
    examples = []
    for label in range(len(LABELS)):
        pool = train.index[short & (train["label"] == label)]
        examples += [(label, train["review"][i]) for i in np.random.default_rng(1).choice(pool, 2, replace=False)]
    write("examples.tex", "\n".join(f"{clean(text)} & {LABELS[label]} \\\\" for label, text in examples))
    names = list(final["weights"])
    stack = np.stack([np.load(PROBA / f"{n}_test.npy") for n in names]).astype(float)
    proba = blend(stack, np.array([final["weights"][n] for n in names]))
    y, pred = test["label"].to_numpy(), proba.argmax(1)
    words = test["group"].str.split().str.len().to_numpy()
    bins = [(0, 5), (5, 15), (15, 30), (30, 10_000)]
    accuracy = [float((pred == y)[(words >= a) & (words < b)].mean()) for a, b in bins]
    macros |= {"AccShort": pct(accuracy[0]), "AccLong": pct(accuracy[-1])}
    macros |= leakage_tables() | reference_tables() | diversity_figure(final) | llm_tables(test, pred, final)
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
    fig.savefig(GENERATED / "errors.pdf", metadata={"CreationDate": None})
    print(json.dumps(macros, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
