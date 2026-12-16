"""Comparable ModernBERT-base fine-tune for Colab. See prepare_modern.py."""
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import transformers
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score
import analysis
from paired_evaluation import paired, PROBS

REPO = "answerdotai/ModernBERT-base"
REV = "8949b909ec900327062f0ebf497f51aef5e6f0c8"
OUT = Path("results/modern_full")
BEST = Path("modern-best")
LABELS = np.array(analysis.LABELS)
BATCH, EPOCHS, LR = 16, 3, 2e-5


def report(*args):
    print(*args, flush=True)


def run():
    assert torch.cuda.is_available(), "This run needs a Colab GPU"
    start = time.monotonic()
    torch.manual_seed(42)
    OUT.mkdir(exist_ok=True, parents=True)
    data = pd.read_csv("modern_data.csv", keep_default_na=False)
    fit, dev, test = [data[data.split == part].reset_index(drop=True) for part in ["train", "dev", "test"]]
    assert [len(x) for x in (fit, dev, test)] == [12250, 1362, 3404]
    assert data.file.is_unique and data.id.is_unique
    reference = pd.read_csv("reference.csv")
    assert test[["file","label"]].equals(reference[["file","label"]])
    gpu = torch.cuda.get_device_name()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    report("DEVICE", gpu, dtype, "transformers", transformers.__version__)
    tokenizer = AutoTokenizer.from_pretrained(REPO, revision=REV)
    model = AutoModelForSequenceClassification.from_pretrained(
        REPO, revision=REV, num_labels=3, id2label=dict(enumerate(analysis.LABELS)),
        label2id={s:i for i,s in enumerate(analysis.LABELS)}, classifier_pooling="mean",
        attn_implementation="sdpa").cuda()
    model.requires_grad_(True)
    model.get_input_embeddings().weight.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    count = sum(p.numel() for p in params)
    assert count > 90_000_000
    report("TRAINABLE", count, "encoder layers", len(model.model.layers))

    def encode(values, limit):
        return tokenizer(values.tolist(), truncation=True, max_length=limit, return_attention_mask=False)["input_ids"]

    def feed(tokens, ids):
        return tokenizer.pad([{"input_ids": tokens[i]} for i in ids], padding=True,
                             pad_to_multiple_of=8, return_tensors="pt").to("cuda")

    @torch.inference_mode()
    def predict(tokens):
        model.eval()
        probs = np.empty((len(tokens),3))
        order = sorted(range(len(tokens)), key=lambda i:len(tokens[i]))
        for pos in range(0,len(order),16):
            ids = order[pos:pos+16]
            with torch.autocast("cuda",dtype=dtype):
                logits = model(**feed(tokens,ids)).logits
            probs[ids] = logits.float().softmax(-1).cpu().numpy()
        assert np.isfinite(probs).all() and np.allclose(probs.sum(1),1)
        return probs

    train_tokens, dev_tokens = encode(fit.text,512), encode(dev.text,512)
    y = torch.tensor(fit.label.map(analysis.LABELS.index).tolist(), device="cuda")
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=.01, foreach=False)
    # Match the floor-based schedule and final partial update in transformer.py.
    steps = len(fit)//BATCH * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, int(.06*steps), steps)
    scaler = torch.amp.GradScaler(enabled=dtype == torch.float16)
    history, best, best_epoch = [], -1, 0
    train_start = time.monotonic()
    for epoch in range(1,EPOCHS+1):
        order = DataLoader(range(len(fit)),batch_size=BATCH,shuffle=True,
                           generator=torch.Generator().manual_seed(42+epoch))
        model.train()
        epoch_start = time.monotonic()
        for step, idx in enumerate(order,1):
            ids = idx.tolist()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=dtype):
                logits = model(**feed(train_tokens,ids)).logits
                # A single-label weighted mean CE for a batch of one cancels its class weight.
                # RoBERTa accumulated 16 such losses, each divided by 16, including the tail.
                loss = torch.nn.functional.cross_entropy(logits.float(),y[ids],reduction="sum")/BATCH
            if not torch.isfinite(loss):
                raise FloatingPointError((epoch,step))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params,1.,foreach=False)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            if step in (1,25,100,len(order)) or step%150==0:
                torch.cuda.synchronize()
                used = time.monotonic()-epoch_start
                report("TRAIN",epoch,step,len(order),"loss",round(loss.item(),4),"elapsed_s",round(used,2),
                       "eta_train_s",round(used/step*((4-epoch)*len(order)-step)))
        preds = LABELS[predict(dev_tokens).argmax(axis=1)]
        f1 = float(f1_score(dev.label,preds,average="macro"))
        history.append(f1)
        if f1>best:
            best, best_epoch = f1, epoch
            model.save_pretrained(BEST, safe_serialization=True)
            tokenizer.save_pretrained(BEST)
        report("VALIDATION",epoch,round(f1,6),"best",best_epoch,"total_s",round(time.monotonic()-start))
    trained = time.monotonic()-train_start
    del optimizer, scheduler, params, model
    torch.cuda.empty_cache()
    model = AutoModelForSequenceClassification.from_pretrained(BEST,attn_implementation="sdpa").cuda()
    def evaluate(tokens, name):
        p = predict(tokens)
        res = test[["file","label"]].copy()
        res["predicted"] = LABELS[p.argmax(axis=1)]
        res[PROBS] = p
        res.to_csv(OUT/(name+".csv"),index=False)
        return res
    primary = evaluate(encode(test.text,512),"predictions")
    metrics = analysis.evaluate(primary.label, primary.predicted)
    comp = paired(primary.label, reference.predicted, primary.predicted)
    info = dict(model=REPO,revision=REV,device=gpu,torch=str(torch.__version__),transformers=transformers.__version__,
                train=len(fit),dev=len(dev),test=len(test),epochs=EPOCHS,dev_macro_f1=history,best_epoch=best_epoch,
                trainable=count,frozen_word_embeddings=True,seed=42,lr=LR,effective_batch=BATCH,max_words=350,
                max_length=512,precision=str(dtype),training_and_validation_s=trained,vs_roberta=comp,**metrics)
    def save():
        info["seconds"]=time.monotonic()-start
        (OUT/"metrics.json").write_text(json.dumps(info,indent=2,allow_nan=False))
    save()
    report("PRIMARY",json.dumps(comp))
    # Separate diagnostic. Both arms receive the original uncropped article.
    long = encode(test.full,1024)
    short = [t[:511]+[tokenizer.sep_token_id] if len(t)>512 else t for t in long]
    before, after = evaluate(short,"full512"), evaluate(long,"full1024")
    extra = np.array([len(t)>512 for t in long])
    info["context"] = {name:paired(test.label[mask],before.predicted[mask],after.predicted[mask])
                       for name,mask in [("all",np.ones(len(test),dtype=bool)),("over_512",extra)]}
    info["context"]["short_disagreements"] = int((before.predicted[~extra]!=after.predicted[~extra]).sum())
    save()
    report("CONTEXT",json.dumps(info["context"]))
    report("FINISHED", round(info["seconds"],1))


if __name__ == "__main__":
    run()
