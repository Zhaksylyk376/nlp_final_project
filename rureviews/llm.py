import argparse
import json
import time
import urllib.request

import numpy as np
from sklearn.metrics import f1_score

from .data import LABELS, OUT, load_splits

LLM = OUT / "llm"
INSTRUCTIONS = {
    "plain": (
        "Определи тональность отзыва о товаре из интернет-магазина одежды. "
        "Ответь одним словом: negative, neutral или positive."
    ),
    "stars": (
        "Покупатель интернет-магазина одежды написал отзыв и поставил товару оценку от 1 до 5 звёзд. "
        "По тексту отзыва определи класс оценки: negative — 1 или 2 звезды, neutral — 3 звезды, "
        "positive — 4 или 5 звёзд. Отзыв, в котором есть и плюсы, и минусы, обычно neutral. "
        "Ответь одним словом: negative, neutral или positive."
    ),
}


class Server:
    def __init__(self, url):
        self.url = url

    def post(self, path, body):
        request = urllib.request.Request(self.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=600) as response:
            return json.loads(response.read())

    def render(self, messages):
        body = {"messages": messages, "chat_template_kwargs": {"enable_thinking": False}}
        return self.post("/apply-template", body)["prompt"]

    def label_tokens(self):
        tokens = [self.post("/tokenize", {"content": label})["tokens"][0] for label in LABELS]
        assert len(set(tokens)) == len(LABELS)
        return tokens

    def remember(self, prefix):
        self.post("/slots/0?action=erase", {})
        self.post("/completion", {"prompt": prefix, "n_predict": 0, "id_slot": 0, "cache_prompt": True})
        self.post("/slots/0?action=save", {"filename": "prefix.bin"})

    def classify(self, prompt, tokens):
        self.post("/slots/0?action=restore", {"filename": "prefix.bin"})
        body = {"prompt": prompt, "n_predict": 1, "temperature": 0, "n_probs": 40, "id_slot": 0, "cache_prompt": True}
        top = self.post("/completion", body)["completion_probabilities"][0]["top_logprobs"]
        found = {item["id"]: item["logprob"] for item in top}
        floor = min(found.values())
        return [found.get(token, floor) for token in tokens], top[0]["id"] in tokens


def subset(part, size, seed):
    order = np.random.default_rng(seed).permutation(len(part))
    return np.sort(order[:size])


def demonstrations(train, per_class, seed):
    rng = np.random.default_rng(seed)
    readable = train["review"].str.len().between(30, 300)
    picks = [rng.choice(train.index[readable & (train["label"] == label)], per_class, replace=False) for label in range(len(LABELS))]
    messages = []
    for i in rng.permutation(np.concatenate(picks)):
        messages += [{"role": "user", "content": f"Отзыв: {train['review'][i]}"},
                     {"role": "assistant", "content": LABELS[train["label"][i]]}]
    return messages


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8099")
    parser.add_argument("--name", required=True)
    parser.add_argument("--prompt", choices=INSTRUCTIONS, default="stars")
    parser.add_argument("--shots", type=int, default=0)
    parser.add_argument("--parts", nargs="+", default=["val", "test"])
    parser.add_argument("--val-size", type=int, default=600)
    parser.add_argument("--test-size", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    parts = load_splits()
    server = Server(args.url)
    tokens = server.label_tokens()
    demos = demonstrations(parts["train"], args.shots, args.seed) if args.shots else []
    system = {"role": "system", "content": INSTRUCTIONS[args.prompt]}
    server.remember(server.render([system, *demos, {"role": "user", "content": "Отзыв: @"}]).split("@")[0].rstrip())
    LLM.mkdir(parents=True, exist_ok=True)

    report = vars(args) | {"tokens": tokens}
    for name in args.parts:
        part = parts[name]
        rows = subset(part, args.val_size if name == "val" else args.test_size, args.seed)
        logits, valid, start = [], [], time.time()
        for n, i in enumerate(rows, 1):
            prompt = server.render([system, *demos, {"role": "user", "content": f"Отзыв: {part['review'][i]}"}])
            scores, ok = server.classify(prompt, tokens)
            logits.append(scores)
            valid.append(ok)
            if n % 100 == 0:
                print(f"{args.name} {name} {n}/{len(rows)} {(time.time() - start) / n:.2f}s", flush=True)
        logits = np.array(logits)
        pred = logits.argmax(1)
        y = part["label"].to_numpy()[rows]
        np.savez(LLM / f"{args.name}_{name}.npz", rows=rows, logits=logits)
        report[name] = {"macro_f1": f1_score(y, pred, average="macro"), "class_f1": f1_score(y, pred, average=None).tolist(),
                        "predicted_share": (np.bincount(pred, minlength=3) / len(pred)).tolist(),
                        "valid": float(np.mean(valid)), "seconds_per_review": (time.time() - start) / len(rows)}
        print(json.dumps(report[name]), flush=True)
    (LLM / f"{args.name}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
