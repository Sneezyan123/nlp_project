"""Single-post Gradio demo. The Colab notebook embeds the training-time cleaner."""
from collections import Counter
from html import escape
import io
import re
import numpy as np

if "features" not in globals():
    from analysis import features

NAMES = {"Left": "Лівий", "Center": "Центристський", "Right": "Правий"}
COLORS = {"Left": "#2c5f9e", "Center": "#706854", "Right": "#b4471f"}
TOKEN = re.compile(r"(?u)\b\w\w+\b")


def prepare(title, body):
    title, body = (title or "").strip(), (body or "").strip()
    if not title or not body:
        raise ValueError("Заповніть заголовок і текст допису.")
    if len(title) > 500 or len(body) > 70000:
        raise ValueError("Залиште до 500 символів у заголовку та до 70 000 у тексті.")
    if re.search("[а-яіїєґ]", title + body, re.I) or not re.search("[a-zA-Z]", title):
        raise ValueError("Модель навчалася англійською. Введіть англомовний заголовок і текст.")
    if len(re.findall(r"[a-zA-Z]{2,}", body)) < 5:
        raise ValueError("Додайте принаймні п’ять англійських слів до тексту допису.")
    text = features(title + "\n" + body)
    return text


class Classifier:
    """Sublinear word/bigram TF-IDF, L2 normalization and multinomial regression."""
    def __init__(self, weights):
        with np.load(io.BytesIO(weights), allow_pickle=False) as a:
            self.vocab = {t: i for i, t in enumerate(a["article_terms"].tobytes().decode().split("\n"))}
            self.classes = a["article_classes"].tolist()
            self.coef = a["article_coef"]
            self.bias = a["article_bias"]
            self.idf = a["article_idf"]
        assert set(self.classes) == set(NAMES)
        assert self.coef.shape == (len(NAMES), len(self.vocab))

    name = "TF-IDF та логістична регресія"

    def predict(self, title, body):
        text = prepare(title, body)
        tokens = TOKEN.findall(text.lower())
        grams = tokens + [" ".join(pair) for pair in zip(tokens, tokens[1:])]
        counts = Counter(t for t in grams if t in self.vocab)
        if not counts:
            raise ValueError("У тексті немає знайомих моделі слів. Спробуйте інший допис.")
        indices = [self.vocab[t] for t in counts]
        values = (1 + np.log(list(counts.values()))) * self.idf[indices]
        logits = self.bias + self.coef[:, indices] @ (values / np.linalg.norm(values))
        exp = np.exp(logits-logits.max())
        return dict(zip(self.classes, exp/exp.sum())), len(text.split())


class Roberta:
    name = "RoBERTa-base · донавчена на AllSides"

    def __init__(self, path):
        import json
        import torch
        import zipfile
        from safetensors.torch import load
        from tokenizers import Tokenizer
        from transformers import RobertaConfig, RobertaForSequenceClassification

        with zipfile.ZipFile(path) as archive:
            config = RobertaConfig(**json.loads(archive.read("config.json")), num_labels=3)
            self.net = RobertaForSequenceClassification(config)
            self.net.load_state_dict(load(archive.read("model.safetensors")), strict=True)
            self.net.eval()
            self.tokenizer = Tokenizer.from_str(archive.read("tokenizer.json").decode())
            self.tokenizer.enable_truncation(max_length=512)
            checks = json.loads(archive.read("checks.json"))
        for raw, expected in checks:
            p = self.probabilities(features(raw))
            if p.argmax() != np.argmax(expected) or not np.allclose(p, expected, atol=.025):
                raise RuntimeError("Контрольний прогноз RoBERTa не збігся. Перевірте ваги та токенізатор.")
        print("RoBERTa · контрольні прогнози збігаються для всіх трьох класів.")

    def probabilities(self, text):
        import torch
        tokens = self.tokenizer.encode(text).ids
        with torch.inference_mode():
            output = self.net(input_ids=torch.tensor([tokens]))
            return output.logits[0].softmax(-1).numpy()

    def predict(self, title, body):
        text = prepare(title, body)
        return dict(zip(("Left", "Center", "Right"), self.probabilities(text))), len(text.split())


def percent(value):
    return f"{100*value:.1f}%".replace(".", ",")


def result(model, title, body):
    try:
        probs, length = model.predict(title, body)
    except ValueError as exc:
        return f'<div class="notice" role="alert">{escape(str(exc))}</div>'
    best, runner, _ = sorted(probs, key=probs.get, reverse=True)
    rows = []
    for label, name in NAMES.items():
        pct = probs[label]*100
        rows.append(f'<div class="score"><span>{name}</span><i><b style="width:{pct:.3f}%;'
                    f'background:{COLORS[label]}"></b></i><strong>{percent(probs[label])}</strong></div>')
    note = ""
    if length < 40:
        note = "Текст коротший за навчальні приклади. Спробуйте додати контекст."
    elif probs[best] - probs[runner] < .10:
        note = "Два класи мають близькі оцінки. Прогноз непевний."
    return (f'<section class="prediction" aria-live="polite"><small>ПРОГНОЗ МОДЕЛІ</small>'
            f'<h2 style="color:{COLORS[best]}">{NAMES[best]}</h2>'
            + "".join(rows) + f'<p>{note}</p></section>')


CSS = """
.gradio-container{max-width:1040px!important;margin:auto!important;padding-top:16px!important}
.mast,.prediction,.notice{font-family:Inter,Arial,sans-serif;color:#16213a}
.mast{background:#16213a;border-radius:10px;padding:21px 26px;color:#f6f4ef}
.mast h1{font-size:28px!important;line-height:1.2!important;color:#f6f4ef!important;margin:5px 0 0}
.mast small,.prediction small{color:#f2a673;letter-spacing:1.6px;font-weight:700;font-size:12px}
.prediction,.notice{padding:22px 24px;background:#f6f4ef;border:1px solid #dfdbd0;border-radius:10px}
.prediction small{color:#596476}.prediction h2{font-size:clamp(24px,3vw,34px)!important;margin:6px 0 24px}
.score{display:grid;grid-template-columns:115px 1fr 54px;align-items:center;font-size:14px;gap:8px;margin:18px 0}
.score strong{text-align:right}.score i,.score b{display:block;height:10px;background:#e3dfd6;border-radius:5px}
.prediction p{font-size:14px;line-height:1.4;margin:10px 0 0;color:#505b70}
.submit-btn{background:#16213a!important;color:white!important;font-weight:600!important}
"""


def make_ui(weights, samples):
    import gradio as gr
    from pathlib import Path
    bundle = Path("/content/roberta-post.zip")
    model = Roberta(bundle) if bundle.is_file() else Classifier(weights)
    print("Активна модель —", model.name)
    assert "Заповніть" in result(model, "", "")
    for title, body in samples:
        p, _ = model.predict(title, body)
        assert np.isclose(sum(p.values()), 1)
        print(title[:18], " · ", " / ".join(percent(p[k]) for k in NAMES))
    empty = '<div class="notice">Тут з’явиться прогноз для допису.</div>'
    with gr.Blocks(title="Політична позиція допису", analytics_enabled=False) as app:
        gr.HTML('<div class="mast"><small>НОВИНИ США</small><h1>Яка політична позиція допису?</h1></div>')
        with gr.Row():
            with gr.Column(scale=6, min_width=310):
                title = gr.Textbox(label="Заголовок", placeholder="Введіть заголовок англійською",
                                   lines=1, max_lines=2, value=samples[0][0], elem_id="post-title")
                body = gr.Textbox(label="Текст допису", placeholder="Вставте англомовний текст",
                                  lines=6, max_lines=6, value=samples[0][1], elem_id="post-body")
                with gr.Row():
                    go = gr.Button("Визначити позицію", elem_classes="submit-btn", scale=3)
                    clear = gr.Button("Очистити", scale=1)
            with gr.Column(scale=5, min_width=310):
                card = gr.HTML(empty, elem_id="post-result")
                gr.Markdown("Модель оцінює схожість із трьома класами AllSides за першими 350 словами "
                            "заголовка й тексту разом (до 512 токенів для RoBERTa). За цим прогнозом не можна встановити погляди автора.")
        def fill_example(index):
            def populate():
                return *samples[index], empty
            return populate

        with gr.Row():
            for i, name in enumerate(["Лівий приклад", "Центристський приклад", "Правий приклад"]):
                gr.Button(name, size="sm").click(fill_example(i), None, [title, body, card], queue=False)
        gr.Markdown(model.name + " · Англомовні новини США · Приклади з тестової частини AllSides")
        go.click(lambda a,b: result(model,a,b), [title,body], card, queue=False, api_name="classify")
        clear.click(lambda: ("","",empty), None, [title,body,card], queue=False)
        for box in [title,body]:
            box.change(None, None, card, js=f"() => `{empty}`", queue=False, show_progress="hidden")
    return app
