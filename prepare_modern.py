"""Prepare a private, split-locked Colab job without local model computation."""
import hashlib
import json
import zipfile
import pandas as pd
from sklearn.model_selection import train_test_split
import analysis

ROOT=analysis.ROOT
JOB=ROOT/"logs/modern"
JOB.mkdir(parents=True,exist_ok=True)


def build():
    cache = ROOT/"logs/defence/corpus.csv.gz"
    corpus=pd.read_csv(cache,keep_default_na=False) if cache.exists() else analysis.training_data(full_text=True)
    train,test=analysis.split(corpus)
    fit,dev=train_test_split(train,test_size=.1,random_state=42,stratify=train.label)
    ref=pd.read_csv(ROOT/"results/transformer_roberta-base_cleaned_predictions.csv")
    assert test.file.tolist()==ref.file.tolist() and test.label.tolist()==ref.label.tolist()
    df=pd.concat([fit.assign(split="train"),dev.assign(split="dev"),test.assign(split="test")],ignore_index=True)
    df["full"]=df.text.where(df.split=="test","")
    df["text"]=df.text.map(lambda t:" ".join(t.split()[:350]))
    assert df.text.map(analysis.fingerprint).equals(df.id)
    archive=JOB/"modern-input.zip"
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for path in ("analysis.py","paired_evaluation.py","modern_full.py"):
            z.write(ROOT/path,path)
        z.writestr("modern_data.csv",df[["file","id","label","text","full","split"]].to_csv(index=False))
        z.write(ROOT/"results/transformer_roberta-base_cleaned_predictions.csv","reference.csv")
    sha=hashlib.sha256(archive.read_bytes()).hexdigest()
    cells=[]
    def cell(src,kind="code"):
        item=dict(cell_type=kind,metadata={},source=src.strip().splitlines(True))
        if kind=="code":
            item.update(outputs=[],execution_count=None)
        cells.append(item)
    cell("""# ModernBERT і RoBERTa на спільній вибірці
Запустіть усі клітинки на GPU і виберіть файл modern-input.zip. Три епохи, 12 250 статей, 1 362 для вибору епохи, 3 404 для тесту. Основне порівняння обмежене 350 словами та 512 токенами. Окремий тест розширює контекст без зміни ваг. Результати завантажуються автоматично. Ваги найкращої епохи зберігаються у /content/modern-best на час сесії.""","markdown")
    cell("""from google.colab import files
from pathlib import Path
import hashlib, zipfile, sys, subprocess, os, io, torch
assert torch.cuda.is_available(), 'Оберіть середовище з GPU'
print(torch.cuda.get_device_name(),flush=True)
blob=next(iter(files.upload().values()))
assert hashlib.sha256(blob).hexdigest() == '"""+sha+"""'
with zipfile.ZipFile(io.BytesIO(blob)) as z:
    z.extractall('/content')
del blob
os.environ.update(HF_HUB_DISABLE_PROGRESS_BARS='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
subprocess.check_call([sys.executable,'-m','pip','install','-q','transformers>=5.0,<6','safetensors'])
print('DATA READY')""")
    cell("""with open("modern-run.log","w") as log:
    job=subprocess.Popen([sys.executable,'-u','modern_full.py'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    for line in job.stdout:
        log.write(line)
        if line.startswith(('TRAIN','VALIDATION','PRIMARY','CONTEXT','DEVICE','FINISHED')):
            print(line.strip(),flush=True)
    if job.wait():
        log.flush()
        print(Path('modern-run.log').read_text()[-3000:])
        raise RuntimeError('Training failed')""")
    cell("""with zipfile.ZipFile('modern-results.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in Path('results/modern_full').glob('*'):
        z.write(p)
    z.write('modern-run.log')
files.download('modern-results.zip')""")
    cell("""# Зберегти ваги найкращої епохи й токенізатор до завершення сесії
import zipfile, hashlib
from pathlib import Path
from google.colab import files
archive = Path('/content/ModernBERT-AllSides.zip')
folder = Path('/content/modern-best')
assert (folder/'model.safetensors').is_file()
with zipfile.ZipFile(archive, 'w') as out:
    for p in sorted(folder.iterdir()):
        if p.is_file():
            out.write(p, p.name)
with archive.open('rb') as stream:
    print('EXPORT', archive.stat().st_size, hashlib.file_digest(stream, 'sha256').hexdigest(), flush=True)
files.download(str(archive))""")
    nb=dict(nbformat=4,nbformat_minor=0,metadata=dict(accelerator="GPU",colab={"gpuType":"A100"},
         kernelspec=dict(name="python3",display_name="Python 3")),cells=cells)
    (ROOT/"ModernBERT-full.ipynb").write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf8')
    print(archive.stat().st_size,sha)


if __name__=="__main__":
    build()
