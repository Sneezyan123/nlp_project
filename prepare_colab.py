"""Package only the project inputs required for the private Colab session."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import pandas as pd
from sklearn.model_selection import train_test_split

import analysis


ROOT = analysis.ROOT
PACKAGE = ROOT / "logs" / "colab" / "newsroom-input.zip"


def make_package(corpus):
    train, test = analysis.split(corpus)
    fit, _ = train_test_split(train, train_size=4096, stratify=train.label, random_state=analysis.SEED)
    reference = pd.read_csv(analysis.OUT / "test_predictions.csv")
    assert test.file.tolist() == reference.file.tolist()
    selection = pd.concat([fit.assign(split="train"), test.assign(split="test")], ignore_index=True)
    PACKAGE.parent.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(PACKAGE, "w", zipfile.ZIP_DEFLATED, compresslevel=2) as z:
        for path in ["analysis.py", "long_context.py", "newsroom.py", "paired_evaluation.py",
                     "results/test_predictions.csv", "results/long_context/ModernBERT-base.csv",
                     "results/transformer_distilroberta-base_cleaned_predictions.csv",
                     "results/transformer_roberta-base_cleaned_predictions.csv"]:
            z.write(ROOT / path, path)
        z.writestr("selection.csv", selection[["split", "file", "label", "text"]].to_csv(index=False))
        z.write(analysis.OUT / "articles.csv.gz", "results/articles.csv.gz")
    return hashlib.sha256(PACKAGE.read_bytes()).hexdigest()


def notebook(sha):
    cells = []

    def add(kind, src):
        cell = dict(cell_type=kind, metadata={}, source=src.strip().splitlines(keepends=True))
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add("markdown", """# Чи впізнаємо редакцію за заголовком?
Політичні новини США, жовтень 2016–2019 · 17 198 статей.

**Потрібне середовище з GPU L4 або A100.** Запустіть усі клітинки й виберіть файл `newsroom-input.zip` із папки logs/colab. Блокнот використовує тимчасовий диск Colab. Наприкінці завантажте архів результатів.""")
    add("code", """import torch, sys, zipfile, hashlib, subprocess
from pathlib import Path
from google.colab import files
assert torch.cuda.is_available(), 'Оберіть середовище GPU'
print(torch.cuda.get_device_name())
upload = files.upload()
blob = next(iter(upload.values()))
assert hashlib.sha256(blob).hexdigest() == '""" + sha + """', 'Потрібен відповідний архів проєкту'
import io
with zipfile.ZipFile(io.BytesIO(blob)) as z:
    z.extractall('/content')
del blob, upload
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'transformers>=5.0,<6', 'safetensors'])
print('Дані готові')""")
    add("markdown", """## 1. Чи переноситься стиль заголовків на інший рік?
Навчаємо класифікатор видань на 2016–2018 роках. Перевіряємо на 2019 році. Прибираємо назви видань, точні повтори текстів і заголовків. До тесту беремо лише видання з усіма чотирма роками. Показник balanced accuracy дає однакову вагу кожному виданню.
## 2. Якщо порівняти схожі сюжети, чи зблизяться оцінки?
Для кожної дати шукаємо взаємно найближчі заголовки різних видань за GTE. Основний поріг 0,75. Порівнюємо абсолютний розрив індексів з усіма можливими парами цих же видань за цей день. Перевіряємо чутливість до порогу. Схожі заголовки не гарантують тотожної події.""")
    add("code", """import os
os.environ.update(HF_HUB_DISABLE_PROGRESS_BARS='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='2')
def run(source):
    subprocess.run([sys.executable,'-u','-c',source],check=True)
run("import runpy; runpy.run_path('newsroom.py',run_name='__main__')")""")
    add("markdown", """## 3. Чи впливає довжина контексту?
Для GTE-ModernBERT оновлюємо три останні шари й класифікатор. Використовуємо 4 096 навчальних та 3 404 тестові статті, обрані так само, як для ModernBERT. Порівнюємо два ліміти для одних ваг.""")
    add("code", """run('''
import pandas as pd
import long_context as lc
d=pd.read_csv("selection.csv")
fit=d[d.split=="train"].reset_index(drop=True)
test=d[d.split=="test"].reset_index(drop=True)
assert test.file.tolist()==pd.read_csv("results/test_predictions.csv").file.tolist()
assert len(fit)==4096 and len(test)==3404
lc.run("gte-modernbert-base",fit,test,False)
''')""")
    add("markdown", """## 4. Наскільки стійкий результат?
Парний бутстреп 10 000 разів відбирає ті самі статті для обох прогнозів. Архів містить лише звіти, прогнози та відібрані пари заголовків.""")
    add("code", """run("from paired_evaluation import main; main()")
with zipfile.ZipFile('newsroom-final.zip','w',zipfile.ZIP_DEFLATED) as out:
    for sub in ['newsroom','long_context']:
        for p in Path('results',sub).glob('*'):
            out.write(p)
    out.write('results/ensemble.json')
print('Завершено. Результати збережені у newsroom-final.zip')
files.download('newsroom-final.zip')""")
    add("code", """import json, pandas as pd
from IPython.display import display, Markdown
def load_report(name):
    return json.loads((Path("results")/name).read_text())
display(Markdown("### Розпізнавання редакції · збалансована точність"))
reports = load_report("newsroom/variants.json")
display(pd.DataFrame({k:{m:v[m]["balanced_accuracy"] for m in ["words","characters"]} for k,v in reports.items()}))
display(Markdown("### Розриви індексів за порогами подібності й за роками"))
for name in ["matching", "by_year"]:
    display(pd.DataFrame(load_report("newsroom/"+name+".json")))
display(Markdown("### Вплив довжини тексту"))
for p in Path('results/long_context').glob('*.paired.json'):
    print(p.name)
    display(pd.DataFrame(json.loads(p.read_text())).T)
""")
    return dict(nbformat=4, nbformat_minor=0, metadata=dict(accelerator="GPU", colab={"gpuType":"L4"},
                kernelspec={"name":"python3","display_name":"Python 3"}), cells=cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path)
    args = parser.parse_args()
    corpus = pd.read_csv(args.corpus) if args.corpus else analysis.training_data(full_text=True)
    doc = notebook(make_package(corpus))
    for cell in doc["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), "colab", "exec")
    (ROOT / "newsroom.ipynb").write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    print(PACKAGE, PACKAGE.stat().st_size)
