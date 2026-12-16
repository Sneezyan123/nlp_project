"""Fine-tune a transformer classifier on the same split as analysis.py and score the October news.

Needs the packages in requirements-neural.txt and, in practice, a CUDA GPU (a free Colab or Kaggle T4 works).
Run from the project root after analysis.py has been run at least once:

    python transformer.py                                   # distilroberta-base on cleaned text
    python transformer.py --model roberta-base --batch 4 --accumulate 4
    python transformer.py --text raw                        # interim preprocessing: how much boilerplate helps
    python transformer.py --limit 300 --epochs 1            # quick smoke test, results are not meaningful
    python transformer.py --model roberta-base --resume     # continue after a crash from the last finished epoch

Writes, for a run named <model>_<text>:
    results/transformer_<run>.json              test metrics in the same format as model_comparison.csv
    results/transformer_<run>_predictions.csv   label, prediction and class probabilities for each test text
    results/transformer_<run>_outlets.csv       mean scores by outlet and October, as outlet_october.csv
"""
import argparse
import copy
import json
import os
import re
import sys
import time
import traceback


import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          get_linear_schedule_with_warmup)

import analysis

LABELS = analysis.LABELS


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="distilroberta-base", help="Hugging Face model id or local path")
    parser.add_argument("--text", choices=["cleaned", "raw"], default="cleaned",
                        help="cleaned: same input as the linear models; raw: interim preprocessing")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=8, help="texts per forward pass; lower it if CUDA runs out of memory")
    parser.add_argument("--accumulate", type=int, default=2, help="gradient accumulation steps (effective batch = batch × accumulate)")
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--dev", type=float, default=.1, help="share of the training part held out to pick the best epoch")
    parser.add_argument("--gradient-checkpointing", action="store_true", help="less GPU memory, about 30%% slower")
    parser.add_argument("--limit", type=int, help="use only this many training texts (smoke test)")
    parser.add_argument("--no-news", action="store_true", help="skip scoring the October news archive")
    parser.add_argument("--save", help="directory to save the fine-tuned model and tokenizer")
    parser.add_argument("--attention", choices=["sdpa", "eager"], default="sdpa",
                        help="eager avoids fused attention kernels that failed with CUDA errors on a Windows laptop GPU")
    parser.add_argument("--freeze-embeddings", action="store_true",
                        help="keep the word-embedding matrix fixed: about 0.45 GB less GPU memory for roberta-base")
    parser.add_argument("--resume", action="store_true", help="continue from checkpoints/<run>.pt written after each epoch")
    return parser.parse_args()


def loader(tokenizer, texts, labels, batch, max_length, shuffle):
    encoded = tokenizer(list(texts), truncation=True, max_length=max_length)
    items = [{"input_ids": ids, "attention_mask": mask, **({"labels": int(y)} if labels is not None else {})}
             for ids, mask, y in zip(encoded["input_ids"], encoded["attention_mask"],
                                     labels if labels is not None else [None] * len(texts))]
    generator = torch.Generator().manual_seed(analysis.SEED)
    return DataLoader(items, batch_size=batch, shuffle=shuffle, generator=generator,
                      collate_fn=DataCollatorWithPadding(tokenizer))


@torch.no_grad()
def probabilities(model, batches, device):
    model.eval()
    out = []
    for batch in batches:
        batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            out.append(torch.softmax(model(**batch).logits.float(), -1).cpu().numpy())
    return np.concatenate(out)


def main():
    args = arguments()
    torch.manual_seed(analysis.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("Warning: no CUDA GPU found. Full training on CPU takes several hours.")
    run = re.sub(r"[^\w.-]+", "-", args.model.split("/")[-1]) + "_" + args.text
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    output = analysis.OUT / "smoke" if args.limit else analysis.OUT
    output.mkdir(exist_ok=True)
    if args.limit:
        run += f"_limit{args.limit}"
    column = "text" if args.text == "cleaned" else "raw"
    start = time.time()

    corpus = analysis.training_data()
    train, test = analysis.split(corpus)
    if args.limit:
        train = train.sample(min(args.limit, len(train)), random_state=analysis.SEED)
        test = test.sample(min(args.limit, len(test)), random_state=analysis.SEED)
    fit, dev = train_test_split(train, test_size=args.dev, random_state=analysis.SEED, stratify=train.label)
    code = {label: i for i, label in enumerate(LABELS)}

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=code,
        attn_implementation=args.attention).to(device)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    if args.freeze_embeddings:
        model.get_input_embeddings().weight.requires_grad_(False)
    fit_batches = loader(tokenizer, fit[column], fit.label.map(code), args.batch, args.max_length, True)
    dev_batches = loader(tokenizer, dev[column], None, args.batch * 2, args.max_length, False)
    test_batches = loader(tokenizer, test[column], None, args.batch * 2, args.max_length, False)

    # Classes are imbalanced (Left 45%, Center 23%); weight the loss as class_weight="balanced" does.
    counts = fit.label.value_counts().reindex(LABELS).to_numpy()
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(counts.sum() / (len(LABELS) * counts), dtype=torch.float, device=device))
    # foreach=False updates one tensor at a time: slower by seconds, but no parameter-sized temporary copies on a small GPU.
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=.01, foreach=False)
    steps = len(fit_batches) // args.accumulate * args.epochs
    schedule = get_linear_schedule_with_warmup(optimizer, int(.06 * steps), steps)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    history, best, best_state, first, skipped = [], -1, None, 1, 0
    checkpoint = analysis.ROOT / "checkpoints" / f"{run}.pt"
    if args.resume and checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        scaler.load_state_dict(state["scaler"])
        history, best, best_state, skipped = state["history"], state["best"], state["best_state"], state["skipped"]
        first = state["epoch"] + 1
        print(f"Resumed after epoch {state['epoch']}, dev macro-F1 history {history}", flush=True)
    for epoch in range(first, args.epochs + 1):
        model.train()
        fit_batches.generator.manual_seed(analysis.SEED + epoch)  # the same shuffle whether or not the run resumed
        for step, batch in enumerate(fit_batches, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("labels")
            try:
                with torch.autocast(device.type, enabled=device.type == "cuda"):
                    loss = loss_fn(model(**batch).logits.float(), labels) / args.accumulate
                scaler.scale(loss).backward()
            except (torch.OutOfMemoryError, RuntimeError) as error:
                # A 4 GB laptop GPU occasionally runs out of memory on one long batch: drop that update and go on.
                if "out of memory" not in str(error) or skipped >= 100:
                    raise
                skipped += 1
                loss = None
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                print(f"epoch {epoch}  step {step}: out of GPU memory, batch skipped ({skipped} so far)", flush=True)
                continue
            if step % args.accumulate == 0 or step == len(fit_batches):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=False)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                schedule.step()
            if step % 200 == 0 and loss is not None:
                memory = f"  peak GPU {torch.cuda.max_memory_reserved() / 2**30:.2f} GB" if device.type == "cuda" else ""
                print(f"epoch {epoch}  step {step}/{len(fit_batches)}  loss {loss.item() * args.accumulate:.3f}{memory}", flush=True)
        dev_f1 = f1_score(dev.label, np.array(LABELS)[probabilities(model, dev_batches, device).argmax(1)], average="macro")
        history.append(round(float(dev_f1), 4))
        print(f"epoch {epoch}  dev macro-F1 {dev_f1:.3f}  ({time.time() - start:.0f} s)", flush=True)
        if dev_f1 > best:
            best, best_state = dev_f1, copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        checkpoint.parent.mkdir(exist_ok=True)
        torch.save(dict(epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(), schedule=schedule.state_dict(),
                        scaler=scaler.state_dict(), history=history, best=best, best_state=best_state, skipped=skipped), checkpoint)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    model.load_state_dict(best_state)

    test_probs = probabilities(model, test_batches, device)
    predicted = np.array(LABELS)[test_probs.argmax(1)]
    metrics = analysis.evaluate(test.label, predicted)
    result = dict(model=f"{args.model} (fine-tuned)", text=args.text, run=run, train=len(fit), dev=len(dev), test=len(test),
                  epochs=args.epochs, best_epoch=int(np.argmax(history)) + 1, dev_macro_f1=history,
                  lr=args.lr, effective_batch=args.batch * args.accumulate, max_length=args.max_length,
                  device=torch.cuda.get_device_name() if device.type == "cuda" else "cpu", limit=args.limit,
                  skipped_batches=skipped, frozen_embeddings=args.freeze_embeddings, **metrics)
    test.assign(predicted=predicted, **{f"p_{label.lower()}": test_probs[:, i] for i, label in enumerate(LABELS)})[
        ["file", "label", "predicted"] + [f"p_{label.lower()}" for label in LABELS]
    ].to_csv(output / f"transformer_{run}_predictions.csv", index=False)

    if not args.no_news:
        news, _ = analysis.news_data(include_raw=args.text == "raw")
        news = news[~news.id.isin(corpus.id)].copy()
        if args.limit:
            news = news.sample(min(args.limit, len(news)), random_state=analysis.SEED)
        news_probs = probabilities(model, loader(tokenizer, news[column], None, args.batch * 2, args.max_length, False), device)
        for i, label in enumerate(LABELS):
            news[label] = news_probs[:, i]
        news["score"] = news.Right - news.Left
        news.groupby(["outlet", "year"]).agg(n=("score", "size"), score=("score", "mean"), left=("Left", "mean"),
                                             center=("Center", "mean"), right=("Right", "mean")
                                             ).to_csv(output / f"transformer_{run}_outlets.csv")

    result["seconds"] = round(time.time() - start)
    result["scored_news"] = not args.no_news
    (output / f"transformer_{run}.json").write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
    if args.save:
        model.save_pretrained(args.save)
        tokenizer.save_pretrained(args.save)
    print(json.dumps({k: result[k] for k in ["model", "text", "accuracy", "macro_f1", "ci_low", "ci_high", "seconds"]}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        # After a "sticky" CUDA error the process can hang on exit. Leave at once so a wrapper can rerun with --resume.
        traceback.print_exc()
        sys.stderr.flush()
        if os.name == "nt":  # skip DLL teardown, where a broken CUDA context can hang the process
            import ctypes
            ctypes.windll.kernel32.TerminateProcess(ctypes.windll.kernel32.GetCurrentProcess(), 1)
        os._exit(1)
