import argparse
import json
import re
import time

import numpy as np
import torch
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

from .data import OUT, load_splits, save_proba

try:
    import mlflow
except Exception:
    mlflow = None


def length_batches(lengths, size, rng=None):
    if rng is None:
        order = np.argsort(lengths, kind="stable")
        return [order[i:i + size] for i in range(0, len(order), size)]
    order = rng.permutation(len(lengths))
    batches = []
    for i in range(0, len(order), size * 50):
        pool = order[i:i + size * 50]
        pool = pool[np.argsort(lengths[pool], kind="stable")]
        batches += [pool[j:j + size] for j in range(0, len(pool), size)]
    return [batches[i] for i in rng.permutation(len(batches))]


def micro_batches(batch, lengths, token_budget):
    size = max(1, token_budget // int(lengths[batch].max()))
    return [batch[i:i + size] for i in range(0, len(batch), size)]


def parameter_groups(model, lr, decay, weight_decay):
    depth = model.config.num_hidden_layers
    groups = {}
    for name, param in model.named_parameters():
        match = re.search(r"\.layers?\.(\d+)\.", name)
        if match:
            level = depth - int(match.group(1))
        elif "embeddings" in name:
            level = depth + 1
        else:
            level = 0
        wd = 0.0 if param.ndim < 2 else weight_decay
        group = groups.setdefault((level, wd), {"params": [], "lr": lr * decay**level, "weight_decay": wd})
        group["params"].append(param)
    return list(groups.values())


class Runner:
    def __init__(self, args):
        self.args = args
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.amp = self.device == "cuda"
        self.dtype = torch.bfloat16 if self.amp and torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
        self.tokenizer = AutoTokenizer.from_pretrained(args.model)
        self.model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=3).float().to(self.device)
        if args.checkpointing:
            self.model.gradient_checkpointing_enable()

    def encode(self, texts):
        return self.tokenizer(list(texts), truncation=True, max_length=self.args.max_len)["input_ids"]

    def forward(self, ids, batch):
        padded = self.tokenizer.pad({"input_ids": [ids[i] for i in batch]}, return_tensors="pt").to(self.device)
        with torch.autocast(self.device, dtype=self.dtype, enabled=self.amp):
            return self.model(input_ids=padded["input_ids"], attention_mask=padded["attention_mask"]).logits

    @torch.inference_mode()
    def predict(self, ids):
        self.model.eval()
        lengths = np.array([len(x) for x in ids])
        out = np.empty((len(ids), 3), dtype=np.float32)
        for batch in length_batches(lengths, self.args.batch * 4):
            out[batch] = self.forward(ids, batch).float().softmax(-1).cpu().numpy()
        return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--layer-decay", type=float, default=0.95)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--smoothing", type=float, default=0.05)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--token-budget", type=int, default=2560)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpointing", action="store_true")
    parser.add_argument("--max-steps", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    parts = load_splits()
    runner = Runner(args)
    ids = {p: runner.encode(parts[p]["review"]) for p in parts}
    labels = torch.tensor(parts["train"]["label"].to_numpy(), device=runner.device)
    y_val = parts["val"]["label"].to_numpy()
    lengths = np.array([len(x) for x in ids["train"]])

    optimiser = torch.optim.AdamW(parameter_groups(runner.model, args.lr, args.layer_decay, args.weight_decay))
    total = args.epochs * int(np.ceil(len(lengths) / args.batch))
    schedule = get_cosine_schedule_with_warmup(optimiser, int(0.1 * total), total)
    scaler = torch.amp.GradScaler(runner.device, enabled=runner.amp and runner.dtype == torch.float16)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=args.smoothing)

    if mlflow:
        mlflow.set_experiment("rureviews")
        mlflow.start_run(run_name=args.name)
        mlflow.log_params(vars(args))

    best, history, step, start = -1.0, [], 0, time.time()
    for epoch in range(1, args.epochs + 1):
        runner.model.train()
        losses = []
        for batch in length_batches(lengths, args.batch, rng):
            optimiser.zero_grad(set_to_none=True)
            batch_loss = 0.0
            for part in micro_batches(batch, lengths, args.token_budget):
                loss = criterion(runner.forward(ids["train"], part).float(), labels[part]) * len(part) / len(batch)
                scaler.scale(loss).backward()
                batch_loss += loss.item()
            scaler.unscale_(optimiser)
            torch.nn.utils.clip_grad_norm_(runner.model.parameters(), 1.0)
            scaler.step(optimiser)
            scaler.update()
            schedule.step()
            losses.append(batch_loss)
            step += 1
            if step % 100 == 0:
                print(f"{args.name} step {step}/{total} loss={np.mean(losses[-100:]):.4f} {time.time() - start:.0f}s", flush=True)
            if step == args.max_steps:
                return
        val = runner.predict(ids["val"])
        score = f1_score(y_val, val.argmax(1), average="macro")
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_macro_f1": float(score)})
        print(history[-1], flush=True)
        if mlflow:
            mlflow.log_metrics({k: v for k, v in history[-1].items() if k != "epoch"}, step=epoch)
        if score > best:
            best = score
            save_proba(args.name, val, runner.predict(ids["test"]))

    log = {**vars(args), "history": history, "seconds": time.time() - start, "device": runner.device,
           "parameters": sum(p.numel() for p in runner.model.parameters())}
    (OUT / f"train_{args.name}.json").write_text(json.dumps(log, indent=2))
    if mlflow:
        mlflow.end_run()


if __name__ == "__main__":
    main()
