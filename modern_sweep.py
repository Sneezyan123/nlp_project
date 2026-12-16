"""Time-bounded ModernBERT hyperparameter search in the existing Colab workspace."""
import argparse
import gc
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import transformers
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
import analysis
from modern_full import REPO, REV, LABELS
from paired_evaluation import paired, PROBS

ROOT = Path("results/modern_sweep")
SAVE = Path("sweep-best")
TMP = Path("sweep-state")
BATCH = 16
GRID = [(5e-5,1e-5),(2e-5,.01),(8e-5,1e-5),(5e-5,.01),(2e-5,1e-5),(8e-5,.01)]


def log(*args):
    print(*args,flush=True)


def main(deadline):
    start=time.time()
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    assert deadline-start > 180, "Insufficient budget"
    for d in [ROOT,SAVE,TMP]:
        d.mkdir(exist_ok=True,parents=True)
    df=pd.read_csv("modern_data.csv",keep_default_na=False)
    fit,dev=[df[df.split==x].reset_index(drop=True) for x in ("train","dev")]
    assert (len(fit),len(dev))==(12250,1362)
    log("START",torch.cuda.get_device_name(),"budget",round(deadline-start),"s")
    tok=AutoTokenizer.from_pretrained(REPO,revision=REV,local_files_only=True)
    def encode(series):
        return tok(series.tolist(),truncation=True,max_length=512,return_attention_mask=False)["input_ids"]
    x,dx=encode(fit.text),encode(dev.text)
    y=torch.tensor(fit.label.map(analysis.LABELS.index).tolist(),device="cuda")
    def batch(texts,index):
        return tok.pad([dict(input_ids=texts[i]) for i in index],padding=True,
                       pad_to_multiple_of=8,return_tensors="pt").to("cuda")
    @torch.inference_mode()
    def predict(model,texts):
        model.eval()
        out=np.empty((len(texts),3))
        order=sorted(range(len(texts)),key=lambda i:len(texts[i]))
        for pos in range(0,len(order),32):
            ids=order[pos:pos+32]
            with torch.autocast("cuda",dtype=torch.bfloat16):
                vals=model(**batch(texts,ids)).logits
            out[ids]=vals.float().softmax(-1).cpu().numpy()
        assert np.isfinite(out).all()
        return out

    rows=[]
    meta=dict(model=REPO,revision=REV,device=torch.cuda.get_device_name(),torch=str(torch.__version__),
              transformers=transformers.__version__,train=len(fit),dev=len(dev),test=3404,max_words=350,max_length=512,
              batch=BATCH,schedule_epochs=6,patience=2,grid=GRID,history=rows,
              selection="seed 42, highest development macro-F1, then first attained; repeats never used in selection",
              stages="6 x 2 epochs, top 3 to epoch 3, best to 6, then independent repeats if time allows")
    def save():
        meta["seconds"]=round(time.time()-start,2)
        (ROOT/"metrics.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
    estimate=94
    def enough(n=1):
        return deadline-time.time() > estimate*n + 74
    def train(i,seed,until):
        nonlocal estimate
        lr,wd=GRID[i]
        tag=f"{i}_{seed}"
        ck=TMP/(tag+".pt")
        prior=[r for r in rows if r["trial"]==i and r["seed"]==seed]
        if prior and prior[-1]["stopped"]:
            return
        torch.manual_seed(seed)
        model=AutoModelForSequenceClassification.from_pretrained(REPO,revision=REV,local_files_only=True,
              num_labels=3,id2label=dict(enumerate(analysis.LABELS)),label2id={l:k for k,l in enumerate(analysis.LABELS)},
              classifier_pooling="mean",attn_implementation="sdpa").cuda()
        model.get_input_embeddings().weight.requires_grad_(False)
        params=[p for p in model.parameters() if p.requires_grad]
        opt=torch.optim.AdamW(params,lr=lr,weight_decay=wd,fused=True)
        steps=(len(fit)//BATCH)*6
        sch=get_linear_schedule_with_warmup(opt,int(.06*steps),steps)
        if prior:
            state=torch.load(ck,map_location="cpu",weights_only=True)
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["opt"])
            sch.load_state_dict(state["sch"])
            torch.cuda.set_rng_state(state["rng"])
            del state
        for epoch in range(len(prior)+1,until+1):
            if not enough(): break
            t=time.time()
            log("BEGIN",i,seed,lr,wd,epoch,"remaining",int(deadline-t))
            model.train()
            order=DataLoader(range(len(fit)),batch_size=BATCH,shuffle=True,
                             generator=torch.Generator().manual_seed(seed+epoch))
            for step,idx in enumerate(order,1):
                if step%10==0 and time.time()>deadline-70:
                    log("TIME_LIMIT",i,epoch,step)
                    return
                ids=idx.tolist()
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    logits=model(**batch(x,ids)).logits
                    loss=torch.nn.functional.cross_entropy(logits.float(),y[ids],reduction="sum")/BATCH
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params,1.0,foreach=True,error_if_nonfinite=True)
                opt.step()
                sch.step()
                if step in (100,400) and epoch==1:
                    log("STEP",i,seed,step,round(time.time()-t,1),round(loss.item(),3))
            p=predict(model,dx)
            f=float(f1_score(dev.label,LABELS[p.argmax(1)],average="macro"))
            record=dict(trial=i,lr=lr,weight_decay=wd,seed=seed,epoch=epoch,dev_macro_f1=f,
                        seconds=round(time.time()-t,2))
            prior.append(record)
            record["stopped"]=(epoch-max(prior,key=lambda a:a["dev_macro_f1"])["epoch"]>=2)
            rows.append(record)
            if seed==42 and f>meta.get("best",{}).get("dev_macro_f1",-1):
                meta["best"]=record
                model.save_pretrained(SAVE)
                tok.save_pretrained(SAVE)
                dev[["file","label"]].assign(predicted=LABELS[p.argmax(1)]).to_csv(ROOT/"dev_best.csv",index=False)
            if seed!=42 and f==max(r["dev_macro_f1"] for r in prior):
                model.save_pretrained(TMP/("repeat-"+str(seed)))
            estimate=max(25,1.04*np.mean([r["seconds"] for r in rows])+2)
            save()
            log("DEV",i,seed,epoch,round(f,6),"sec",record["seconds"],"best",meta['best']['trial'],
                round(meta['best']['dev_macro_f1'],6),"left",round(deadline-time.time()))
            if record["stopped"]: break
        if seed==42 and prior and prior[-1]["epoch"]<6 and enough():
            torch.save(dict(model=model.state_dict(),opt=opt.state_dict(),sch=sch.state_dict(),
                            rng=torch.cuda.get_rng_state()),ck)

    def rank():
        return sorted(set(r["trial"] for r in rows if r["seed"]==42),
                      key=lambda i:-max(r["dev_macro_f1"] for r in rows if r["trial"]==i and r["seed"]==42))
    for i in range(len(GRID)):
        if not enough(): break
        train(i,42,2)
    for i in rank()[:3]:
        if enough(): train(i,42,3)
    if enough(): train(rank()[0],42,6)
    selected=meta["best"].copy()
    log("SELECTED",selected)
    save()
    repeats=[]
    for seed in [43,44]:
        if not enough(selected["epoch"]): break
        train(selected["trial"],seed,6)
        if any(r["seed"]==seed and r["epoch"]>=selected["epoch"] for r in rows):
            repeats.append(seed)
    log("TESTING",int(deadline-time.time()))
    gc.collect()
    torch.cuda.empty_cache()
    test=df[df.split=="test"].reset_index(drop=True)
    ref=pd.read_csv("reference.csv")
    assert len(test)==3404 and test[["file","label"]].equals(ref[["file","label"]])
    tx=encode(test.text)
    meta["repeat_tests"]=[]
    for seed in [42]+repeats:
        if seed!=42 and time.time()>deadline-28: break
        folder=SAVE if seed==42 else TMP/("repeat-"+str(seed))
        model=AutoModelForSequenceClassification.from_pretrained(folder,attn_implementation="sdpa").cuda()
        p=predict(model,tx)
        pred=LABELS[p.argmax(axis=1)]
        out=test[["file","label"]].assign(predicted=pred)
        out[PROBS]=p
        out.to_csv(ROOT/("predictions.csv" if seed==42 else f"repeat_{seed}.csv"),index=False)
        if seed==42:
            meta.update(analysis.evaluate(test.label,pred))
            meta["vs_roberta"]=paired(test.label,ref.predicted,pred)
        else:
            meta["repeat_tests"].append(dict(seed=seed,macro_f1=float(f1_score(test.label,pred,average="macro"))))
        save()
        log("RESULT",seed,round(f1_score(test.label,pred,average="macro"),6),meta["seconds"])
        del model
    log("COMPLETE",meta["vs_roberta"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--deadline",type=float,required=True,help="Unix time including final evaluation")
    main(parser.parse_args().deadline)
