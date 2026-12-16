"""Build the private, standalone Google Colab demo using the cloud export."""
from pathlib import Path
import base64
import hashlib
import json
import zipfile
import io

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "logs/demo"
OUT = ROOT / "output/demo/PostClassifier.ipynb"


def read(name):
    return (ROOT / name).read_text(encoding="utf-8-sig")


def preprocess():
    a = read("analysis.py")
    return ("import re\n" + a[a.index("GLUED ="):a.index("SEED = 42")] +
            a[a.index("def features("):a.index("def raw_features(")])


def code(name, source):
    block = f"#@title {name}\n{source.strip()}\n"
    compile(block, name, "exec")
    return dict(cell_type="code", metadata={"cellView":"form"}, execution_count=None,
                outputs=[], source=block.splitlines(True))


SETUP = """
import base64, hashlib, os, subprocess, sys, json
from importlib.metadata import version, PackageNotFoundError
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
try:
    installed = version("gradio")
except PackageNotFoundError:
    installed = ""
if installed != "6.33.1":
    pkg = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gradio==6.33.1"],
                         capture_output=True, text=True)
    if pkg.returncode:
        raise RuntimeError(pkg.stderr[-1800:])
parts = []
"""

LAUNCH = """
import socket, time, threading, requests, uvicorn, gradio as gr
from google.colab import output
from fastapi import FastAPI

if "demo_server" in globals():
    demo_server.should_exit = True
app = make_ui(weights, samples)
service = gr.mount_gradio_app(FastAPI(), app, path="/", css=CSS, footer_links=[], ssr_mode=False)
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
demo_server = uvicorn.Server(uvicorn.Config(service, host="127.0.0.1", port=port, log_level="error"))
worker = threading.Thread(target=demo_server.run, daemon=True)
worker.start()
for _ in range(200):
    if demo_server.started:
        break
    if not worker.is_alive():
        raise RuntimeError("Не вдалося запустити Gradio.")
    time.sleep(.1)
url = f"http://127.0.0.1:{port}"
requests.get(url + "/config", timeout=10).raise_for_status()
output.serve_kernel_port_as_window(port, anchor_text="Відкрити демо в окремій вкладці")
output.serve_kernel_port_as_iframe(port, height=760)
"""


def build():
    weight_file = WORK / "news-demo.npz"
    buffer = io.BytesIO()
    with zipfile.ZipFile(weight_file) as archive, zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as target:
        for name in sorted(archive.namelist()):
            if name.startswith("article_"):
                target.writestr(zipfile.ZipInfo(name), archive.read(name), compress_type=zipfile.ZIP_DEFLATED)
        assert len(target.namelist()) == 5
    weights = buffer.getvalue()
    digest = hashlib.sha256(weights).hexdigest()
    examples = base64.b64encode((WORK / "posts.json").read_bytes()).decode()
    cells = [dict(cell_type="markdown", metadata={}, source=[
        "# Політична мова в новинах США\n",
        "**Запуск** · Натисніть **Ctrl + F9** або **Run all**. Демо з’явиться під останньою клітинкою. "
        "Достатньо CPU. Базова модель і три приклади вже в блокноті.\n\n",
        "**Для RoBERTa** · У панелі «Файли» ліворуч завантажте `roberta-post.zip` до `/content`. "
        "Після завершення завантаження виконайте всі клітинки. Без архіву працює логістична регресія. "
        "Назву активної моделі видно під формою.\n\n",
        "Введіть англійською **заголовок і текст** або виберіть приклад. Натисніть **Визначити позицію**. "
        "Щоб показати форму на весь екран, відкрийте її в окремій вкладці.\n"
    ]), code("Підготовка Gradio", SETUP)]
    encoded = base64.b64encode(weights).decode()
    chunks = [encoded[i:i+1600000] for i in range(0, len(encoded), 1600000)]
    for i, part in enumerate(chunks, 1):
        data = "\n".join(part[j:j+1600] for j in range(0, len(part), 1600))
        cells.append(code(f"Ваги моделі · {i} з {len(chunks)}",
                          f'parts.append(base64.b64decode("""\n{data}\n"""))'))
    cells.append(code("Перевірка файлу та підготовка прикладів",
                      f'weights = b"".join(parts)\nassert hashlib.sha256(weights).hexdigest() == "{digest}"\n'
                      f'samples = json.loads(base64.b64decode("{examples}"))\n' + preprocess()))
    cells.append(code("Модель та інтерфейс", read("demo/app.py")))
    cells.append(code("Демонстрація · Gradio", LAUNCH))
    doc = dict(nbformat=4, nbformat_minor=0, metadata={
        "kernelspec":{"name":"python3","display_name":"Python 3"},
        "colab":{"provenance":[],"private_outputs":True}}, cells=cells)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    print(OUT, OUT.stat().st_size, digest)


if __name__ == "__main__":
    build()
