import argparse
import json
import time

import numpy as np
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from sklearn.metrics import f1_score
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig, T5EncoderModel, get_cosine_schedule_with_warmup

from .data import OUT, PROBA, load_splits, save_proba
from .transformer import length_batches, micro_batches

FAMILIES = {
    "frida": {"template": "categorize_sentiment: {}", "targets": ["q", "k", "v", "o", "wi_0", "wi_1", "wo"], "pool": "first"},
    "decoder": {"template": "Отзыв: {}\nТональность:", "targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                "pool": "last"},
}


class Classifier(torch.nn.Module):
    def __init__(self, backbone, width, pool, dropout=0.1):
        super().__init__()
        self.backbone, self.pool = backbone, pool
        self.dropout = torch.nn.Dropout(dropout)
        self.head = torch.nn.Linear(width, 3)

    def forward(self, input_ids, attention_mask):
        hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        at = attention_mask.sum(1) - 1 if self.pool == "last" else torch.zeros_like(attention_mask[:, 0])
        pooled = hidden[torch.arange(len(hidden), device=hidden.device), at]
        with torch.autocast(hidden.device.type, enabled=False):
            return self.head(self.dropout(pooled.float()))


def run_in_float32(module, device):
    forward = module.forward

    def wrapped(x):
        with torch.autocast(device, enabled=False):
            return forward(x.float())

    module.forward = wrapped


def load_backbone(args, family, dtype):
    if args.family == "frida":
        backbone = T5EncoderModel.from_pretrained(args.model).float()
        backbone.gradient_checkpointing_enable()
        backbone.enable_input_require_grads()
    elif args.four_bit:
        quantisation = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
        backbone = AutoModel.from_pretrained(args.model, quantization_config=quantisation, device_map={"": 0})
        backbone.config.use_cache = False
        backbone = prepare_model_for_kbit_training(backbone)
    else:
        backbone = AutoModel.from_pretrained(args.model).float()
        backbone.config.use_cache = False
    width = backbone.config.hidden_size
    config = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, target_modules=family["targets"], use_rslora=True)
    return get_peft_model(backbone, config), width


def compact(value):
    if isinstance(value, dict):
        return {k: compact(v) for k, v in value.items()}
    if isinstance(value, list):
        return [compact(v) for v in value]
    if torch.is_tensor(value) and value.is_floating_point() and value.ndim:
        return value.detach().to("cpu", torch.bfloat16)
    return value


def newest_state(name, settings):
    states = []
    for path in (OUT / "partial").glob(f"{name}_*.pt"):
        try:
            state = torch.load(path, map_location="cpu", weights_only=True)
        except Exception as error:
            print(f"cannot read {path.name}: {error}", flush=True)
            continue
        if state["settings"] == settings:
            states.append(state)
    return max(states, key=lambda s: s["step"], default=None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--four-bit", action="store_true")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--smoothing", type=float, default=0.05)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--token-budget", type=int, default=2560)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=400)
    args = parser.parse_args()
    settings = {k: v for k, v in vars(args).items() if k != "save_every"}

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda"
    dtype = torch.bfloat16 if amp and torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    family = FAMILIES[args.family]

    parts = load_splits()
    if args.limit:
        parts = {p: d.sample(args.limit, random_state=0).reset_index(drop=True) for p, d in parts.items()}
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="right")
    head, tail = family["template"].split("{}")
    tail_ids = tokenizer(tail, add_special_tokens=False)["input_ids"] if tail else []

    def encode(texts):
        rows = tokenizer([head + t for t in texts], truncation=True, max_length=args.max_len - len(tail_ids))["input_ids"]
        return [r + tail_ids for r in rows]

    ids = {p: encode(d["review"]) for p, d in parts.items()}
    backbone, width = load_backbone(args, family, dtype)
    for name, module in backbone.named_modules():
        if name.endswith(".wo"):
            run_in_float32(module, device)
    model = Classifier(backbone, width, family["pool"]).to(device)
    trainable = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("head.")]
    optimiser = torch.optim.AdamW([{"params": trainable, "lr": args.lr}, {"params": model.head.parameters(), "lr": args.head_lr}], weight_decay=0.01)
    lengths = np.array([len(x) for x in ids["train"]])
    total = args.epochs * int(np.ceil(len(lengths) / args.batch))
    schedule = get_cosine_schedule_with_warmup(optimiser, int(0.05 * total), total)
    scaler = torch.amp.GradScaler(device, enabled=amp and dtype == torch.float16)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=args.smoothing)
    labels = torch.tensor(parts["train"]["label"].to_numpy(), device=device)
    y_val = parts["val"]["label"].to_numpy()

    def forward(rows, batch):
        padded = tokenizer.pad({"input_ids": [rows[i] for i in batch]}, return_tensors="pt").to(device)
        with torch.autocast(device, dtype=dtype, enabled=amp):
            return model(padded["input_ids"], padded["attention_mask"])

    @torch.inference_mode()
    def predict(rows):
        model.eval()
        out = np.empty((len(rows), 3), dtype=np.float32)
        for batch in length_batches(np.array([len(x) for x in rows]), args.batch * 2):
            out[batch] = forward(rows, batch).softmax(-1).cpu().numpy()
        return out

    learned = {n: p for n, p in model.named_parameters() if p.requires_grad}
    best, history, step, spent, first_epoch, skip, losses = -1.0, [], 0, 0.0, 1, 0, []
    state = newest_state(args.name, settings)
    if state:
        with torch.no_grad():
            for n, p in learned.items():
                p.copy_(state["weights"][n])
        optimiser.load_state_dict(state["optimiser"])
        schedule.load_state_dict(state["schedule"])
        scaler.load_state_dict(state["scaler"])
        rng.bit_generator.state = json.loads(state["rng"])
        history, step, spent, losses = state["history"], state["step"], state["seconds"], state["losses"]
        first_epoch, skip = state["epoch"], state["done"]
        if all((PROBA / f"{args.name}_{p}.npy").exists() for p in ("val", "test")):
            best = state["best"]
        print(f"{args.name} continues from step {step}/{total}", flush=True)
    start = time.time() - spent

    def save_state(epoch, done, rng_state):
        folder = OUT / "partial"
        folder.mkdir(parents=True, exist_ok=True)
        slot = (step // args.save_every) % 2
        torch.save({"settings": settings, "weights": {n: p.detach().cpu() for n, p in learned.items()}, "optimiser": compact(optimiser.state_dict()),
                    "schedule": schedule.state_dict(), "scaler": scaler.state_dict(), "rng": rng_state, "history": history, "step": step,
                    "seconds": time.time() - start, "losses": losses, "epoch": epoch, "done": done, "best": float(best)},
                   folder / f"{args.name}_{slot}.pt")
        print(f"{args.name} saved at step {step}", flush=True)

    for epoch in range(first_epoch, args.epochs + 1):
        model.train()
        rng_state = json.dumps(rng.bit_generator.state)
        for done, batch in enumerate(length_batches(lengths, args.batch, rng), 1):
            if done <= skip:
                continue
            optimiser.zero_grad(set_to_none=True)
            batch_loss = 0.0
            for part in micro_batches(batch, lengths, args.token_budget):
                loss = criterion(forward(ids["train"], part), labels[part]) * len(part) / len(batch)
                scaler.scale(loss).backward()
                batch_loss += loss.item()
            scaler.unscale_(optimiser)
            torch.nn.utils.clip_grad_norm_([p for g in optimiser.param_groups for p in g["params"]], 1.0)
            scaler.step(optimiser)
            scaler.update()
            schedule.step()
            losses.append(batch_loss)
            step += 1
            if step % 100 == 0:
                mean = np.mean(losses[-100:])
                print(f"{args.name} step {step}/{total} loss={mean:.4f} {time.time() - start:.0f}s", flush=True)
                if not np.isfinite(mean):
                    raise RuntimeError("loss is not finite")
            if step % args.save_every == 0 or done * args.batch >= len(lengths):
                save_state(epoch, done, rng_state)
        skip = 0
        val = predict(ids["val"])
        score = f1_score(y_val, val.argmax(1), average="macro")
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_macro_f1": float(score)})
        print(history[-1], flush=True)
        losses = []
        if score > best and not args.limit:
            best = score
            save_proba(args.name, val, predict(ids["test"]))

    adapters, everything = backbone.get_nb_trainable_parameters()
    counts = {"parameters": everything - adapters, "trainable": adapters}
    log = {**vars(args), "history": history, "seconds": time.time() - start, "device": device, **counts}
    if not args.limit:
        (OUT / f"train_{args.name}.json").write_text(json.dumps(log, indent=2))
        for path in (OUT / "partial").glob(f"{args.name}_*.pt"):
            path.unlink()
    print(json.dumps(log))


if __name__ == "__main__":
    main()
