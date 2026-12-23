import argparse
import json
import time
from itertools import permutations

import numpy as np
import torch
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .data import OUT, load_splits
from .transformer import length_batches


@torch.inference_mode()
def predict(model, tokenizer, texts, max_len, batch):
    ids = tokenizer(list(texts), truncation=True, max_length=max_len)["input_ids"]
    lengths = np.array([len(x) for x in ids])
    out, start = np.empty((len(ids), 3), dtype=np.float32), time.time()
    batches = length_batches(lengths, batch)
    for n, rows in enumerate(batches, 1):
        padded = tokenizer.pad({"input_ids": [ids[i] for i in rows]}, return_tensors="pt")
        out[rows] = model(input_ids=padded["input_ids"], attention_mask=padded["attention_mask"]).logits.softmax(-1).numpy()
        if n % 50 == 0:
            print(f"{n}/{len(batches)} {time.time() - start:.0f}s", flush=True)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="sismetanin/xlm_roberta_large-ru-sentiment-rureviews")
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()

    parts = load_splits()
    tokenizer = AutoTokenizer.from_pretrained("FacebookAI/xlm-roberta-large")
    model = AutoModelForSequenceClassification.from_pretrained(args.model).eval()
    sample = parts["val"].sample(600, random_state=0)
    y = sample["label"].to_numpy()
    raw = predict(model, tokenizer, sample["review"], args.max_len, args.batch)
    order = max(permutations(range(3)), key=lambda p: f1_score(y, raw[:, p].argmax(1), average="macro"))
    print("label order", order, f1_score(y, raw[:, order].argmax(1), average="macro"), flush=True)

    test = parts["test"]
    proba = predict(model, tokenizer, test["review"], args.max_len, args.batch)[:, order]
    folder = OUT / "published"
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "xlmr_large_smetanin_test.npy", proba)
    score = f1_score(test["label"], proba.argmax(1), average="macro")
    (folder / "xlmr_large_smetanin.json").write_text(json.dumps(
        {"model": "sismetanin/xlm_roberta_large-ru-sentiment-rureviews", "label_order": order, "max_len": args.max_len, "macro_f1": score}, indent=2))
    print("test", score)


if __name__ == "__main__":
    main()
