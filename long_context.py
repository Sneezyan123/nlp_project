"""Fine-tune two ModernBERT checkpoints and test paired 512/1024-token inputs."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

import analysis


MODELS = {
    "ModernBERT-base": ("answerdotai/ModernBERT-base", "8949b909ec900327062f0ebf497f51aef5e6f0c8"),
    "gte-modernbert-base": ("Alibaba-NLP/gte-modernbert-base", "e7f32e3c00f91d699e8c43b53106206bcc72bb22"),
}
OUT = analysis.OUT / "long_context"
SEED = analysis.SEED
BATCH = 8
TRAIN_SIZE = 4096
SHORT, LONG = 512, 1024


def split_data(corpus):
    train, test = analysis.split(corpus)
    reference = pd.read_csv(analysis.OUT / "test_predictions.csv")
    if not test[["file", "label"]].reset_index(drop=True).equals(reference[["file", "label"]]):
        raise ValueError("Changed evaluation articles. Recheck the corpus and split.")
    fit, _ = train_test_split(train, train_size=TRAIN_SIZE, stratify=train.label, random_state=SEED)
    return fit.reset_index(drop=True), test.reset_index(drop=True)


def batches(tokens, indices, limit, shuffle=False):
    # Group texts of similar length, then randomise the order of training batches.
    ordered = sorted(indices, key=lambda i: min(len(tokens[i]), limit))
    chunks = [ordered[i:i+BATCH] for i in range(0, len(ordered), BATCH)]
    if shuffle:
        np.random.default_rng(SEED).shuffle(chunks)
    return chunks


def inputs(tokens, indices, limit, tokenizer):
    items = []
    for i in indices:
        ids = tokens[i]
        if len(ids) > limit:
            ids = ids[:limit-1] + [tokenizer.sep_token_id]
        items.append({"input_ids": ids})
    return tokenizer.pad(items, padding=True, pad_to_multiple_of=8, return_tensors="pt").to("cuda")


def run(name, fit, test, offline):
    start = time.monotonic()
    torch.manual_seed(SEED)
    repo, revision = MODELS[name]
    opts = dict(revision=revision, local_files_only=offline)
    tokenizer = AutoTokenizer.from_pretrained(repo, **opts)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    model = AutoModelForSequenceClassification.from_pretrained(
        repo, **opts, attn_implementation="sdpa", dtype=dtype, num_labels=3,
        id2label=dict(enumerate(analysis.LABELS)), classifier_pooling="mean").to("cuda")
    model.requires_grad_(False)
    layers = model.model.layers[-3:]
    for module in [layers, model.head, model.classifier]:
        module.float().requires_grad_(True)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([
        {"params": layers.parameters(), "lr": 5e-5},
        {"params": list(model.head.parameters()) + list(model.classifier.parameters()), "lr": 2e-4},
    ], weight_decay=.01, foreach=False)
    def tokenize(frame):
        return tokenizer(frame.text.tolist(), max_length=LONG, truncation=True)["input_ids"]

    tokens = tokenize(fit)
    targets = torch.tensor(fit.label.map(analysis.LABELS.index).to_numpy(), device="cuda")
    weights = len(fit) / (3 * targets.bincount().float())
    train_batches = batches(tokens, range(len(fit)), LONG, shuffle=True)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(.06 * len(train_batches)), len(train_batches))
    model.train()
    for step, idx in enumerate(train_batches, 1):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
            logits = model(**inputs(tokens, idx, LONG, tokenizer)).logits
            loss = torch.nn.functional.cross_entropy(logits.float(), targets[idx], weight=weights)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if step % 50 == 0 or step == 1:
            print(name, "train", step, len(train_batches), round(loss.item(), 3),
                  round(time.monotonic()-start), flush=True)
    save_dir = analysis.ROOT / "checkpoints"
    save_dir.mkdir(exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad},
               save_dir / f"{name}_long.pt")
    model.eval()
    tokens = tokenize(test)
    extended = np.array([len(t) > SHORT for t in tokens])
    result = dict(model=repo, revision=revision, seed=SEED, train=len(fit), test=len(test),
                  epochs=1, batch=BATCH, train_limit=LONG, tuned_layers=3, device=torch.cuda.get_device_name(), dtype=str(dtype),
                  trainable=sum(p.numel() for p in params), extended=int(extended.sum()), metrics={})
    saved = test[["file", "label"]].assign(tokens_capped=[len(t) for t in tokens])
    probs = np.empty((len(test), 3))
    with torch.no_grad():
        for limit in [LONG, SHORT]:
            # Inputs that already fit the short window are identical. Reuse their scores.
            indices = range(len(test)) if limit == LONG else np.flatnonzero(extended)
            groups = batches(tokens, indices, limit)
            for step, idx in enumerate(groups, 1):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
                    logits = model(**inputs(tokens, idx, limit, tokenizer)).logits
                probs[idx] = logits.float().softmax(-1).cpu().numpy()
                if step % 100 == 0:
                    print(name, "test", limit, step, len(groups), round(time.monotonic()-start), flush=True)
            pred = np.array(analysis.LABELS)[probs.argmax(1)]
            saved[f"pred_{limit}"] = pred
            for j, label in enumerate(analysis.LABELS):
                saved[f"p_{limit}_{label}"] = probs[:, j]
            result["metrics"][limit] = analysis.evaluate(test.label, pred)
            print(name, limit, result["metrics"][limit]["macro_f1"], flush=True)
    saved.to_csv(OUT / f"{name}.csv", index=False)
    (OUT / f"{name}.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--model", choices=list(MODELS))
    parser.add_argument("--corpus", type=Path, help="Optional full-text CSV cached from training_data(full_text=True)")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Use a CUDA GPU")
    OUT.mkdir(parents=True, exist_ok=True)
    corpus = pd.read_csv(args.corpus) if args.corpus else analysis.training_data(full_text=True)
    fit, test = split_data(corpus)
    for name in ([args.model] if args.model else MODELS):
        run(name, fit, test, args.offline)
        torch.cuda.empty_cache()
