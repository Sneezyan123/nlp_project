"""Build the final defence deck (PDF + editable PPTX) in the style of the interim defence.

All numbers are read from results/; run `python final_presentation.py`.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.util import Emu, Pt
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parent
RES, ASSETS = ROOT / "results", ROOT / "assets"
PDF, PPTX = ROOT / "output/pdf/final.pdf", ROOT / "output/pptx/final.pptx"
DEMO_URL = "https://colab.research.google.com/drive/1fKeBmgtqywq1TLyPmJsn0jrOr82gIzRg"
REPO_URL = "https://github.com/Sneezyan123/nlp_project"

W, H = 1440, 810
NAVY, PAPER, SAND, ORANGE = "#16213A", "#F6F4EF", "#ECE8DF", "#B4471F"
BLUE, RUST, GREY, LIGHT = "#2C5F9E", "#C0561F", "#6F6A5F", "#B9B2A4"
INK, MUTED, PALE, PEACH = "#4A5163", "#5E6472", "#C9D1E0", "#F2A673"
HEAD, RULE = "#E4E2DD", "#9E9C96"
RUB, BOLD, BODY, STRONG = "Rubik400", "Rubik700", "Inter400", "Inter700"
for font in (RUB, BOLD, BODY, STRONG):
    pdfmetrics.registerFont(TTFont(font, str(ASSETS / f"{font}.ttf")))
EMU = 12192000 / W          # slide is 13.333 in wide
PT = 960 / W                # PDF units -> PowerPoint points


# ---------------------------------------------------------------- formatting
def read(name):
    return json.loads((RES / name).read_text(encoding="utf-8"))


def n(v):
    return f"{int(round(v)):,}".replace(",", "\u00a0")


def f(v, d=3, signed=False):
    if abs(v) < .5 * 10 ** -d:
        v, signed = 0.0, False
    return format(v, ("+" if signed else "") + f".{d}f").replace(".", ",").replace("-", "−")


def pct(v, d=1):
    return f(100 * v, d) + "%"


def ci(lo, hi, d=3):
    return f"[{f(lo, d, True)}; {f(hi, d, True)}]"


def mix(a, b, t):
    a, b = (np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)]) for c in (a, b))
    return "#" + "".join(f"{int(round(x)):02X}" for x in a + (b - a) * min(max(t, 0), 1))


# ------------------------------------------------------------------ drawing
class Deck:
    """Every primitive is drawn twice: on the PDF canvas and on a PPTX slide."""

    def __init__(self):
        PDF.parent.mkdir(parents=True, exist_ok=True)
        PPTX.parent.mkdir(parents=True, exist_ok=True)
        self.pdf = Canvas(str(PDF), pagesize=(W, H), invariant=1)
        self.pdf.setTitle("Політична мова в новинах США, 2016–2019 · Фінальний захист")
        self.pdf.setAuthor("Артем Онищук, Максим Мацелюх, Іван Полянський")
        self.ppt = Presentation()
        self.ppt.slide_width, self.ppt.slide_height = Emu(int(W * EMU)), Emu(int(H * EMU))
        self.count, self.slide = 0, None

    @staticmethod
    def e(v):
        return Emu(int(round(v * EMU)))

    def new(self, dark=False, notes=""):
        if self.count:
            self.pdf.showPage()
        self.count += 1
        self.dark = dark
        bg = NAVY if dark else PAPER
        self.pdf.setFillColor(HexColor(bg))
        self.pdf.rect(0, 0, W, H, fill=1, stroke=0)
        self.slide = self.ppt.slides.add_slide(self.ppt.slide_layouts[6])
        fill = self.slide.background.fill
        fill.solid()
        fill.fore_color.rgb = RGBColor.from_string(bg[1:])
        if getattr(self, "speaker", ""):
            notes = f"Говорить: {self.speaker}. {notes}"
        if notes:
            self.slide.notes_slide.notes_text_frame.text = notes.replace("—", "-").replace("–", "-")

    def rect(self, x, y, w, h, color, radius=0, oval=False):
        self.pdf.setFillColor(HexColor(color))
        if oval:
            self.pdf.circle(x + w / 2, H - y - h / 2, w / 2, fill=1, stroke=0)
        elif radius:
            self.pdf.roundRect(x, H - y - h, w, h, radius, fill=1, stroke=0)
        else:
            self.pdf.rect(x, H - y - h, w, h, fill=1, stroke=0)
        kind = MSO_SHAPE.OVAL if oval else MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
        s = self.slide.shapes.add_shape(kind, self.e(x), self.e(y), self.e(w), self.e(h))
        s.fill.solid()
        s.fill.fore_color.rgb = RGBColor.from_string(color[1:])
        s.line.fill.background()
        s.shadow.inherit = False
        if radius and not oval:
            s.adjustments[0] = radius / min(w, h)

    def line(self, x, y, x2, y2, color=RULE, width=1.2):
        self.pdf.setStrokeColor(HexColor(color))
        self.pdf.setLineWidth(width)
        self.pdf.line(x, H - y, x2, H - y2)
        c = self.slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, self.e(x), self.e(y), self.e(x2), self.e(y2))
        c.line.color.rgb = RGBColor.from_string(color[1:])
        c.line.width = Pt(width * PT)

    def arrow(self, x, y, x2, color=ORANGE):
        self.line(x, y, x2, y, color, 2)
        self.line(x2 - 9, y - 7, x2, y, color, 2)
        self.line(x2 - 9, y + 7, x2, y, color, 2)

    def text(self, x, y, w, value, size=20, font=BODY, color=INK, align="left", leading=None,
             max_h=None, url=None):
        """Wrap like the PDF, then reuse the same line breaks in PowerPoint. Returns the height."""
        value = str(value).replace("—", "-").replace("–", "-")
        rows = []
        for part in value.split("\n"):
            rows += simpleSplit(part, font, size, w) or [""]
        lh = leading or size * 1.3
        height = (len(rows) - 1) * lh + size * 1.2
        if (max_h and height > max_h + .5) or y + height > H - 20 or x + w > W - 20 + 1:
            raise ValueError(f"slide {self.count}: text does not fit: {value[:60]!r} h={height:.0f}")
        self.pdf.setFillColor(HexColor(color))
        self.pdf.setFont(font, size)
        draw = {"left": self.pdf.drawString, "center": self.pdf.drawCentredString,
                "right": self.pdf.drawRightString}[align]
        left = x + {"left": 0, "center": w / 2, "right": w}[align]
        for i, row in enumerate(rows):
            draw(left, H - y - size * .95 - i * lh, row)
        if url:
            self.pdf.linkURL(url, (x, H - y - height, x + pdfmetrics.stringWidth(value, font, size), H - y),
                             relative=0, thickness=0)
        box = self.slide.shapes.add_textbox(self.e(x), self.e(y - size * .12), self.e(w + 4), self.e(height))
        tf = box.text_frame
        tf.word_wrap = False
        tf.auto_size = MSO_AUTO_SIZE.NONE
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = MSO_ANCHOR.TOP
        p = tf.paragraphs[0]
        p.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[align]
        p.line_spacing = Pt(lh * PT)
        p.text = "\v".join(rows)  # paragraph-level \v becomes a real <a:br/>, run-level would be escaped
        for run in p.runs:
            run.font.size = Pt(size * PT)
            run.font.name = "Rubik" if font.startswith("Rubik") else "Inter"
            run.font.bold = font.endswith("700")
            run.font.color.rgb = RGBColor.from_string(color[1:])
            if url:
                run.hyperlink.address = url
        return height

    def image(self, path, x, y, w, h):
        self.pdf.drawImage(str(path), x, H - y - h, w, h)
        self.slide.shapes.add_picture(str(path), self.e(x), self.e(y), self.e(w), self.e(h))

    def save(self):
        self.pdf.save()
        self.ppt.save(PPTX)


D = Deck()


def header(section, title):
    dark = D.dark
    D.text(96, 92, 1248, section.upper(), 18, STRONG, PEACH if dark else ORANGE)
    D.text(96, 128, 1248, title, 40, BOLD, PAPER if dark else NAVY, max_h=56)


def foot(value, y=736):
    D.text(96, y, 1248, value, 16, BODY, PALE if D.dark else MUTED, max_h=44)


def panel(x, y, w, h, title, body, size=19, fill=SAND, title_color=NAVY, body_color=INK):
    D.rect(x, y, w, h, fill, 12)
    D.text(x + 26, y + 24, w - 52, title, 22, BOLD, title_color, max_h=32)
    D.text(x + 26, y + 66, w - 52, body, size, BODY, body_color, max_h=h - 84)


def table(x, y, widths, heights, rows, size=18, right=(), colors=None, bold_cols=()):
    """Header row on grey, thin grid; colors[(r, c)] overrides a cell's text colour."""
    total = sum(widths)
    D.rect(x, y, total, heights[0], HEAD)
    yy = y
    for r, (row, h) in enumerate(zip(rows, heights, strict=True)):
        xx = x
        for c, (value, w) in enumerate(zip(row, widths, strict=True)):
            header_cell = r == 0
            color = (colors or {}).get((r, c), NAVY if header_cell or c == 0 else INK)
            font = STRONG if header_cell or c in bold_cols else BODY
            th = len(simpleSplit(str(value), font, size, w - 28)) * size * 1.3 - size * .1
            D.text(xx + 14, yy + (h - th) / 2, w - 28, value, size, font, color,
                   align="right" if c in right else "left", max_h=h - 8)
            xx += w
        yy += h
    yy = y
    for h in heights:
        D.line(x, yy, x + total, yy)
        yy += h
    D.line(x, yy, x + total, yy)
    xx = x
    for w in widths:
        D.line(xx, y, xx, yy)
        xx += w
    D.line(xx, y, xx, yy)
    return yy


# ------------------------------------------------------------------- slides
def s_title():
    D.new(dark=True, notes="Тема: як мова семи американських видань співвідноситься з лівою, центристською чи правою подачею у жовтні 2016-2019 і чи можна це виміряти моделлю, навченою на AllSides.")
    D.text(96, 96, 1248, "Політична мова в новинах США,", 62, BOLD, PAPER)
    D.text(96, 174, 700, "2016 - 2019", 62, BOLD, PAPER)
    D.rect(96, 296, 120, 5, PEACH)
    D.text(96, 342, 620, "Наскільки мова семи американських видань схожа на ліву, центристську чи праву подачу і як вона змінюється від жовтня до жовтня",
           25, BODY, PALE, leading=36)
    D.text(96, 612, 720, "Артем Онищук · Максим Мацелюх · Іван Полянський", 24, BODY, PAPER)
    D.text(96, 656, 720, "Фінальний захист · Грудень 2026", 18, BODY, PALE)
    D.image(ASSETS / "election-map.png", 836, 205, 448, 448)


def s_task():
    D.new(notes="Модель дає ймовірності трьох класів, з них рахуємо індекс від -1 до +1. Це подібність мови до прикладів AllSides, а не ставлення до кандидатів.")
    header("1 · Розуміння задачі", "Чи можна виміряти, до якої сторони ближча мова видання?")
    for i, (t, b) in enumerate([
        ("Мотивація", "Ту саму подію видання подають по-різному: інші слова, теми й голоси. Якщо цю різницю можна виміряти, видання й роки можна порівнювати між собою."),
        ("Вхід і вихід", "Вхід: заголовок і перші 350 слів англомовної статті. Вихід: P(Left), P(Center), P(Right) та індекс P(Right) − P(Left)."),
        ("Межі", "7 онлайн-видань, чотири жовтні 2016-2019, вибори 2016 за штатами. Не вимірюємо ставлення до кандидатів, телеефір і вплив на виборців."),
    ]):
        panel(96 + i * 426, 228, 396, 250, t, b, 19)
    D.text(96, 540, 1248, "Індекс статті = P(Right) − P(Left)", 22, BOLD, NAVY)
    D.rect(96, 592, 624, 14, BLUE)
    D.rect(720, 592, 624, 14, RUST)
    D.rect(717, 582, 6, 34, NAVY)
    D.text(96, 624, 400, "−1 · Left", 18, STRONG, BLUE)
    D.text(620, 624, 200, "0", 18, STRONG, NAVY, align="center")
    D.text(944, 624, 400, "+1 · Right", 18, STRONG, RUST, align="right")


def s_data():
    m = read("metrics.json")
    D.new(notes="AllSides розмічений, на ньому навчаємо й тестуємо. All the News 2.0 - архів без міток, до нього застосовуємо модель. Поділ 13 612 / 3 404, стратифікований. В архіві The Hill дає 43% статей, Fox News лише 87.")
    header("2 · Розуміння даних", "Два корпуси: один для навчання, інший для аналізу")
    rows = [["Джерело", "Обсяг", "Роль"],
            ["Labelled Corpus, AllSides (Kaggle)", f"{n(m['n_corpus'])} з {n(m['n_files'])} текстів",
             "Навчання й тест. Мітки редакторів AllSides, без дублікатів і суперечливих міток."],
            ["All the News 2.0", f"{n(m['n_news'])} з {n(m['raw_news'])} статей",
             "Аналіз. Жовтні 2016-2019, 7 видань, політичні заголовки, без дублікатів."],
            ["FEC, Federal Elections 2016", "50 штатів і DC", "Голоси за Трампа й Клінтон за штатами."]]
    table(96, 222, [330, 250, 668], [52, 80, 80, 56], rows, 19)
    D.text(96, 556, 1248, "Мітки AllSides", 18, BODY, MUTED)
    total, x = m["n_corpus"], 96
    for label, color in (("Left", BLUE), ("Center", GREY), ("Right", RUST)):
        c = m["counts"][label]
        w = 1248 * c / total
        D.rect(x, 588, w, 54, color, 0)
        D.text(x + 18, 603, w - 30, f"{label} {n(c)} · {round(100 * c / total)}%", 20, STRONG, "#FFFFFF")
        x += w
    pair = pd.read_csv(RES / "newsroom/pairs.csv").query("headline_a == '5 takeaways from the vice presidential debate'").iloc[0]
    D.text(96, 676, 1248, "Приклад з архіву, 5 жовтня 2016", 18, BODY, MUTED)
    D.text(96, 708, 600, f"{pair.outlet_a}: «{pair.headline_a}»", 19, STRONG, NAVY)
    D.text(720, 708, 624, f"{pair.outlet_b}: «{pair.headline_b}»", 19, STRONG, NAVY)


def s_archive():
    o = pd.read_csv(RES / "outlet_october.csv")
    t = pd.read_csv(RES / "topic_shares.csv").merge(o[["outlet", "year", "n"]])
    topics = t.assign(**{c: t[c] * t.n for c in ("election", "impeachment", "immigration")}).groupby("year")[["election", "impeachment", "immigration", "n"]].sum()
    topics = topics[["election", "impeachment", "immigration"]].div(topics.n, axis=0)
    counts = o.pivot(index="outlet", columns="year", values="n")
    order = ["The Hill", "Politico", "CNN", "CNBC", "The New York Times", "Vox", "Fox News"]
    D.new(notes="Архів нерівномірний: The Hill дає 43% статей, Fox News є тільки в жовтні 2017 (87 статей). Тому середні по всіх виданнях разом не показуємо, а про Fox окремих висновків не робимо. Теми змінюються: 2016 - вибори, 2019 - імпічмент. Теми рахували за ключовими словами в заголовку.")
    header("2 · Розуміння даних", "Архів нерівномірний за виданнями й темами")
    rows = [["Видання", "2016", "2017", "2018", "2019"]]
    for name in order:
        rows.append([name] + ["-" if np.isnan(v) else n(v) for v in counts.loc[name]])
    rows.append(["Усього"] + [n(v) for v in counts.sum()])
    table(96, 222, [270, 125, 125, 125, 125], [48] + [52] * 8, rows, 18, right=(1, 2, 3, 4),
          colors={(8, c): NAVY for c in range(5)})
    D.text(980, 222, 364, "Частка заголовків за темою", 20, BOLD, NAVY)
    x0, w, y0, step = 980, 364, 270, 124
    for i, (key, label, color) in enumerate([("election", "Вибори", BLUE), ("impeachment", "Імпічмент", RUST), ("immigration", "Міграція", GREY)]):
        y = y0 + i * step
        D.text(x0, y, 200, label, 18, STRONG, NAVY)
        for j, year in enumerate(topics.index):
            v = topics.loc[year, key]
            bx = x0 + j * (w / 4)
            h = 62 * v / .2
            D.rect(bx + 8, y + 108 - h, w / 4 - 22, max(h, 2), color)
            D.text(bx + 2, y + 108 - h - 20, w / 4 - 20, f"{f(100 * v, 1)}%", 14, STRONG, NAVY, align="center")
    for j, year in enumerate(topics.index):
        D.text(x0 + j * (w / 4) + 2, y0 + 2 * step + 116, w / 4 - 20, str(year), 14, BODY, MUTED, align="center")


def s_checks():
    m = read("metrics.json")
    cv = pd.read_csv(RES / "grouped_cv.csv").macro_f1
    ov = pd.read_csv(RES / "overlap_check.csv").set_index(["model", "subset"]).macro_f1
    rob = read("transformer_roberta-base_cleaned.json")
    lr, rb = "TF-IDF 1–2-grams + LR", "roberta-base_cleaned"
    D.new(notes="Чому macro-F1: Center лише 23% корпусу, і точність або weighted F1 ховали б помилки на ньому. Поділ стратифікований, тест не бачила жодна модель, епоху трансформерів обирали на окремій валідації. В AllSides одна подія представлена кількома статтями, тому перевіряємо групову CV за номером події та тест без схожих текстів: оцінки майже не змінюються. Усі перевірки на AllSides; на архіві міток немає, для цього підготували ручну розмітку 150 статей.")
    header("5 · Оцінювання", "Як оцінювали і чи можна вірити цим числам")
    rows = [["Що", "Як", "Результат"],
            ["Метрика", "Macro-F1: Center лише 23% корпусу, кожен клас має однакову вагу", f"«Завжди Left»: {f(m['base_f1'])}"],
            ["Поділ", f"Стратифікований, {n(m['train'])} / {n(m['test'])}; епоху трансформерів обирали на {n(rob['dev'])} валідаційних", "Тест бачили лише раз"],
            ["Довірчі інтервали", "Бутстреп 1 000 вибірок тесту; парний бутстреп і Мак-Немар для порівнянь", f"RoBERTa {f(rob['macro_f1'])} {ci(rob['ci_low'], rob['ci_high'])}"],
            ["Групова 5-блочна CV", "Статті однієї події завжди в одному блоці", f"LogReg {f(cv.mean())} ± {f(cv.std(ddof=0))}"],
            ["Без «сусідів» у навчанні", "Тест без статей тієї ж події й класу", f"LogReg {f(ov[(lr, 'no sibling in training')])} · RoBERTa {f(ov[(rb, 'no sibling in training')])}"],
            ["Без схожих текстів", "Косинус TF-IDF до навчальних статей < 0,5", f"LogReg {f(ov[(lr, 'max cosine < 0.5')])} · RoBERTa {f(ov[(rb, 'max cosine < 0.5')])}"]]
    table(96, 222, [290, 580, 378], [48] + [70] * 6, rows, 18)


def s_cleaning():
    s = read("experiments/summary.json")["recall_by_marker"]
    comp = pd.read_csv(RES / "model_comparison.csv").set_index("model")
    before, after = comp.loc["TF-IDF words + LR, interim preprocessing", "macro_f1"], comp.loc["TF-IDF words + LR", "macro_f1"]
    D.new(notes="Базова модель майже безпомилково знаходила Right, якщо в тексті був банер Fox, і вгадувала лише половину без нього. Те саме з підписами до фото. Ми прибрали ці сліди з обох корпусів. Якість упала, але модель більше не спирається на службові рядки.")
    header("3 · Підготовка даних", "Без очищення модель впізнає службові рядки видань")
    rows = [["Маркер у тексті", "Клас", "Повнота з маркером", "Повнота без маркера"]]
    for key, marker, cls in [("Right recall, fox_listen_plug", "«You can now listen to Fox News articles!»", "Right"),
                             ("Center recall, getty", "getty (підпис до фото)", "Center"),
                             ("Left recall, credit", "credit (підпис до фото)", "Left")]:
        (cw, rw), (co, ro) = s[key]["with"], s[key]["without"]
        rows.append([marker, cls, f"{pct(rw)} · {n(cw)} ст.", f"{pct(ro)} · {n(co)} ст."])
    table(96, 222, [520, 150, 289, 289], [48, 56, 56, 56], rows, 18, right=(2, 3))
    for i, (t, b) in enumerate([
        ("Що прибрали", "Назви видань, банери, підписи до фото, URL, цифри"),
        ("Ознаки Right", "до: newyou, listen, articles\nпісля: percent, democrat, illegal"),
        ("Macro-F1 LogReg", f"{f(before)} → {f(after)}"),
    ]):
        panel(96 + i * 426, 488, 396, 150, t, b, 19)


def boot_ci(path, reps=1000, seed=42):
    """95% bootstrap interval of macro-F1 over test articles, as for the single models."""
    p = pd.read_csv(path)
    classes = ["Left", "Center", "Right"]
    y = p.label.map(classes.index).to_numpy()
    yhat = p.predicted.map(classes.index).to_numpy()
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(reps):
        i = rng.integers(0, len(y), len(y))
        m = np.bincount(y[i] * 3 + yhat[i], minlength=9).reshape(3, 3)
        tp = np.diag(m)
        scores.append(np.mean(2 * tp / np.maximum(m.sum(0) + m.sum(1), 1)))
    return np.percentile(scores, [2.5, 97.5])


def s_models():
    comp = pd.read_csv(RES / "model_comparison.csv").set_index("model")
    ens = read("ensembles/metrics.json")["scores"]
    rows = []
    for key, label, color in [("Always predict the majority class", "Завжди Left", GREY),
                              ("TF-IDF 1–2-grams + LR", "LogReg, 1-2-грами", RUST),
                              ("TF-IDF 1–2-grams + linear SVM", "LinearSVC, 1-2-грами", RUST)]:
        r = comp.loc[key]
        rows.append((label, r.macro_f1, r.ci_low, r.ci_high, color))
    for file, label in [("transformer_distilroberta-base_cleaned.json", "DistilRoBERTa"),
                        ("modern_sweep/metrics.json", "ModernBERT"),
                        ("transformer_roberta-base_cleaned.json", "RoBERTa")]:
        r = read(file)
        rows.append((label, r["macro_f1"], r["ci_low"], r["ci_high"], NAVY))
    for key, label in [("RD", "RoBERTa + DistilRoBERTa"), ("RM", "RoBERTa + ModernBERT"), ("RDM", "Усі три")]:
        if key == "RD":
            r = read("ensemble.json")
            lo, hi = r["ci_low"], r["ci_high"]
        else:
            lo, hi = boot_ci(RES / f"ensembles/{key}.csv")
        rows.append((label, ens[key]["macro_f1"], lo, hi, BLUE))
    D.new(notes="Усі моделі на тих самих 3 404 тестових статтях, лінії - 95% бутстреп-інтервали. Трансформери випереджають лінійні моделі приблизно на 0,26. ModernBERT - після підбору lr, weight decay і кількості епох на валідації (lr 5e-5, wd 0,01, 6 епох). Ансамблі - рівне усереднення ймовірностей. Найкраща - всі три моделі: 0,895.")
    header("4 · Моделювання", "Macro-F1 на тесті AllSides, 95% ДІ")
    x0, scale, y0, step = 470, 760, 262, 50
    for i, (label, color) in enumerate([("Базова", GREY), ("Лінійна", RUST), ("Трансформер", NAVY), ("Ансамбль", BLUE)]):
        D.rect(470 + i * 180, 207, 16, 16, color, 8, oval=True)
        D.text(494 + i * 180, 205, 150, label, 16, BODY, INK)
    for k in range(6):
        x = x0 + scale * k / 5
        D.line(x, y0 - 10, x, y0 + step * len(rows) - 10, "#D8D4CB", 1)
        D.text(x - 30, y0 + step * len(rows) - 4, 60, f(k / 5, 1), 16, BODY, MUTED, align="center")
    for i, (label, v, lo, hi, color) in enumerate(rows):
        y = y0 + i * step
        D.text(96, y + 6, 360, label, 18, BODY, NAVY, align="right")
        D.rect(x0, y, scale * v, 32, color, 0)
        D.line(x0 + scale * lo, y + 16, x0 + scale * hi, y + 16, "#000000" if color in (GREY, RUST) else PEACH, 1.5)
        D.text(x0 + scale * hi + 10, y + 6, 70, f(v), 18, STRONG, NAVY)


def s_paired():
    ens = read("ensembles/metrics.json")["comparisons"]
    sweep = read("modern_sweep/metrics.json")
    full = read("modern_full/metrics.json")
    pil = [read(f"long_context/{x}.paired.json")["all"] for x in ("ModernBERT-base", "gte-modernbert-base")]
    D.new(notes="Парний бутстреп на тих самих статтях. ModernBERT після підбору гіперпараметрів не відрізняється від RoBERTa. Ансамблі з ModernBERT значущо кращі за RoBERTa; усі три разом виправляють 90 помилок RoBERTa і додають 45. Комбінації порівнювали на тесті, тож вибір найкращої - post hoc; рівне усереднення всіх трьох моделей - найпростіший варіант без підбору. Довший контекст допомагає лише пілотам, у яких навчали останні 3 шари.")
    header("4 · Моделювання", "Ансамбль трьох моделей значущо кращий за RoBERTa")

    def p(v):
        return "< 0,001" if v < .001 else f(v)
    rows = [["Порівняння", "Δ macro-F1", "95% ДІ", "p (Мак-Немар)", "Виправлено / нових"]]
    for label, r in [("ModernBERT проти RoBERTa", sweep["vs_roberta"]),
                     ("RoBERTa + DistilRoBERTa проти RoBERTa", read("ensemble.json")["vs_roberta"]),
                     ("RoBERTa + ModernBERT проти RoBERTa", ens["RM_vs_R"]),
                     ("Усі три проти RoBERTa", ens["RDM_vs_R"]),
                     ("ModernBERT: 1 024 проти 512 токенів", full["context"]["all"]),
                     ("ModernBERT, пілот: 1 024 проти 512", pil[0]),
                     ("GTE-ModernBERT, пілот: 1 024 проти 512", pil[1])]:
        rows.append([label, f(r["delta"], 3, True), ci(*r["delta_ci"]), p(r["mcnemar_p"]), f"{r['gained']} / {r['lost']}"])
    colors = {(i, 1): BLUE for i in (3, 4, 6, 7)}
    table(96, 222, [470, 150, 240, 170, 218], [52] + [60] * 7, rows, 19, right=(1, 2, 3, 4), colors=colors)


def outlet_means(path):
    o = pd.read_csv(path)
    return o.groupby("outlet").apply(lambda g: np.average(g.score, weights=g.n), include_groups=False)


def s_heatmap():
    o = pd.read_csv(RES / "outlet_october.csv")
    grid = o.pivot(index="outlet", columns="year", values="score")
    order = outlet_means(RES / "outlet_october.csv").sort_values().index.tolist()
    D.new(notes="Середній індекс логістичної регресії. Порядок видань майже не змінюється: CNN, NYT і Vox найближчі до Left, The Hill праворуч і зсувається вправо до 2018. У кожному жовтні CNN нижче за The Hill. Якщо лишити лише впевнені прогнози (max P > 0,6, 67% статей), знак той самий у всіх 25 парах видання × рік. Fox News - лише 87 статей у 2017.")
    header("6 · Результати", "Індекс видань за жовтнями: порядок стабільний")
    x0, y0, cw, rh = 380, 262, 230, 56
    for j, year in enumerate(grid.columns):
        D.text(x0 + j * cw, 226, cw - 8, f"Жовтень {year}", 18, STRONG, NAVY, align="center")
    for i, name in enumerate(order):
        y = y0 + i * rh
        D.text(96, y + 16, 270, name, 19, BODY, NAVY)
        for j, year in enumerate(grid.columns):
            v = grid.loc[name, year]
            x = x0 + j * cw
            if np.isnan(v):
                D.rect(x, y, cw - 8, rh - 6, "#E7E4DC")
                continue
            t = abs(v) / .55
            D.rect(x, y, cw - 8, rh - 6, mix(PAPER, BLUE if v < 0 else RUST, t))
            D.text(x, y + 15, cw - 8, f(v, 2, True), 18, STRONG, "#FFFFFF" if t > .5 else NAVY, align="center")
    D.rect(x0, y0 + 7 * rh + 10, 18, 14, BLUE)
    D.text(x0 + 26, y0 + 7 * rh + 7, 240, "ближче до Left", 16, BODY, MUTED)
    D.rect(x0 + 220, y0 + 7 * rh + 10, 18, 14, RUST)
    D.text(x0 + 246, y0 + 7 * rh + 7, 240, "ближче до Right", 16, BODY, MUTED)


def s_models_disagree():
    lr = outlet_means(RES / "outlet_october.csv")
    rb_raw = pd.read_csv(RES / "transformer_roberta-base_cleaned_outlets.csv")
    rb = outlet_means(RES / "transformer_roberta-base_cleaned_outlets.csv")
    hill = rb_raw[rb_raw.outlet.eq("The Hill")]
    hill_center = np.average(hill.center, weights=hill.n)
    clean = read("newsroom/variants.json")["clean"]
    order = lr.sort_values().index.tolist()
    D.new(notes="Ті самі 17 198 статей, дві моделі. Регресія дає помірні значення, RoBERTa крайні: CNN майже -1, The Hill майже завжди Center. Схоже, RoBERTa впізнає видання. Окремо: класифікатор видань за самим заголовком (без назв видань, навчання 2016-2018, тест 2019) дає 42,5% збалансованої точності проти 16,7% навмання. Тому індекс рахуємо регресією.")
    header("6 · Результати", "Ті самі статті, інша модель: інші значення індексу")
    x0, scale, y0, step = 330, 420, 262, 60
    D.rect(330, 208, 16, 16, GREY, 8, oval=True)
    D.text(354, 206, 260, "Логістична регресія", 16, BODY, INK)
    D.rect(560, 208, 16, 16, RUST, 8, oval=True)
    D.text(584, 206, 200, "RoBERTa", 16, BODY, INK)
    zero = x0 + scale
    for v in (-1, -.5, 0, .5):
        x = zero + v * scale
        D.line(x, y0 - 12, x, y0 + step * len(order) - 20, NAVY if v == 0 else "#D8D4CB", 1.2 if v == 0 else 1)
        D.text(x - 40, y0 + step * len(order) - 8, 80, f(v, 1, True) if v else "0", 16, BODY, MUTED, align="center")
    for i, name in enumerate(order):
        y = y0 + i * step + 10
        D.text(96, y - 11, 220, name, 18, BODY, NAVY)
        a, b = zero + lr[name] * scale, zero + rb[name] * scale
        D.line(min(a, b), y, max(a, b), y, "#D5CDBF", 4)
        D.rect(a - 9, y - 9, 18, 18, GREY, 9, oval=True)
        D.rect(b - 9, y - 9, 18, 18, RUST, 9, oval=True)
        D.text(max(a, b) + 16, y - 10, 70, f(rb[name], 2, True), 16, STRONG, RUST)
    for i, (value, label) in enumerate([(f(hill_center, 2), "P(Center) для The Hill у RoBERTa"),
                                        (pct(clean["characters"]["balanced_accuracy"]), f"видання вгадується за заголовком (навмання {pct(clean['chance'])})")]):
        y = 236 + i * 220
        D.rect(1000, y, 344, 190, SAND, 12)
        D.text(1026, y + 24, 292, value, 48, BOLD, RUST)
        D.text(1026, y + 100, 292, label, 18, BODY, INK, max_h=70)


def s_pairs():
    years = read("newsroom/by_year.json")
    total = next(r for r in read("newsroom/matching.json") if r["threshold"] == .75)
    D.new(notes="Беремо пари найбільш схожих заголовків різних видань одного дня (GTE-ModernBERT, взаємно найближчі, косинус ≥ 0,75). Контроль: усі пари статей тих самих двох видань того ж дня. Розрив індексів у схожих сюжетах менший на 7,6%, напрямок однаковий у всі жовтні й за порогів 0,70-0,85. Це асоціація: може йти від спільних цитат або передруків.")
    header("6 · Результати", "Схожі сюжети різних видань мають ближчі індекси")
    rows = [["Жовтень", "Пар", "Схожі", "Контроль", "Різниця [95% ДІ]"]]
    for r in years:
        rows.append([r["year"], n(r["n"]), f(r["matched"]), f(r["reference"]), f"{f(r['delta'], 3, True)} {ci(*r['ci'])}"])
    rows.append(["Разом", n(total["n"]), f(total["matched"]), f(total["reference"]), f"{f(total['delta'], 3, True)} {ci(*total['ci'])}"])
    table(96, 222, [140, 110, 130, 140, 330], [48] + [56] * 5, rows, 19, right=(1, 2, 3, 4),
          colors={(6, c): NAVY for c in range(5)})
    D.rect(980, 222, 364, 190, SAND, 12)
    D.text(1006, 246, 312, f"−{pct(1 - total['matched'] / total['reference'])}", 48, BOLD, RUST)
    D.text(1006, 322, 312, "розрив індексів у парах схожих заголовків", 18, BODY, INK)


def s_states():
    m = read("metrics.json")["states"]
    sel = pd.read_csv(RES / "state_votes.csv").query("size >= 10")
    D.new(notes="Кожна точка - штат із щонайменше 10 статтями. За трьома порогами значущого зв'язку немає, знак кореляції нестабільний. Згадка штату може стосуватися команди чи університету, а місце події не визначає, де живуть читачі.")
    header("6 · Результати", "Зв'язку індексу з голосуванням у штатах не виявлено")
    gx, gy, gw, gh = 170, 250, 600, 380
    xmin, xmax, ymin, ymax = -.6, 0, .3, .7
    for t in np.arange(ymin, ymax + .01, .1):
        y = gy + gh - (t - ymin) / (ymax - ymin) * gh
        D.line(gx, y, gx + gw, y, "#D8D4CB", 1)
        D.text(gx - 66, y - 10, 56, f"{round(t * 100)}%", 15, BODY, MUTED, align="right")
    for t in np.arange(xmin, xmax + .01, .1):
        x = gx + (t - xmin) / (xmax - xmin) * gw
        D.text(x - 30, gy + gh + 10, 60, f(t, 1), 15, BODY, MUTED, align="center")
    for r in sel.itertuples():
        x = gx + (r.mean - xmin) / (xmax - xmin) * gw
        y = gy + gh - (r.r_share - ymin) / (ymax - ymin) * gh
        D.rect(x - 8, y - 8, 16, 16, BLUE, 8, oval=True)
    D.text(gx, gy + gh + 40, gw, "Середній індекс статей про штат, жовтень 2016", 16, BODY, NAVY, align="center")
    D.text(96, 208, 700, "Частка голосів за Трампа", 16, STRONG, NAVY)
    rows = [["Статей", "Штатів", "ρ Спірмена", "p"]]
    for k in ("5", "10", "20"):
        r = m[k]
        rows.append([f"≥ {k}", str(r["states"]), f(r["rho"], 2, True), f(r["p_value"])])
    table(844, 250, [130, 110, 150, 110], [52, 60, 60, 60], rows, 19, right=(1, 2, 3))


def s_demo():
    D.new(notes="Live demo в Google Colab: вводимо англійською заголовок і текст новини, натискаємо «Визначити позицію», отримуємо Лівий / Центристський / Правий з відсотками. Перед виступом завантажити roberta-post.zip у /content і виконати всі клітинки.")
    header("7 · Демо", "Класифікатор новин у Google Colab")
    steps = [("Вхід", "Заголовок і текст новини англійською"),
             ("Модель", "RoBERTa або LogReg, перші 350 слів"),
             ("Вихід", "Лівий, Центристський чи Правий з відсотками")]
    for i, (t, b) in enumerate(steps):
        x = 96 + i * 428
        D.rect(x, 250, 380, 190, NAVY if i == 2 else SAND, 12)
        D.text(x + 26, 274, 328, t, 24, BOLD, PAPER if i == 2 else NAVY)
        D.text(x + 26, 322, 328, b, 20, BODY, PALE if i == 2 else INK, max_h=100)
        if i < 2:
            D.arrow(x + 386, 345, x + 422)
    D.text(96, 520, 900, "Відкрити демо в Google Colab", 30, BOLD, BLUE, url=DEMO_URL)


def s_conclusions():
    D.new(dark=True, notes="Головний урок: метрика на розміченому корпусі каже, наскільки добре модель відтворює мітки, але не каже, що саме вона вимірює.")
    header("Підсумок", "Висновки й обмеження")
    D.text(96, 222, 600, "Висновки", 24, BOLD, PEACH)
    y = 270
    for i, item in enumerate(["Окремо RoBERTa, ModernBERT і DistilRoBERTa не розрізняються (≈ 0,88). Ансамбль усіх трьох: 0,895, значущо краще.",
                              "Порядок видань стабільний у 2016-2019: CNN, NYT і Vox ближчі до Left, The Hill найправіший.",
                              "Моделі частково впізнають видання, тому абсолютні значення індексу залежать від моделі.",
                              "Зв'язку з голосуванням у штатах не виявлено."]):
        D.text(96, y, 30, f"{i + 1}", 20, BOLD, PEACH)
        y += D.text(130, y, 566, item, 20, BODY, PAPER, max_h=80) + 18
    D.text(764, 222, 580, "Обмеження", 24, BOLD, PEACH)
    y = 270
    for item in ["Немає розмічених архівних статей",
                 "Fox News: лише 87 статей",
                 "Ручну розмітку 150 статей не завершили"]:
        D.text(764, y, 20, "•", 20, BOLD, PEACH)
        y += D.text(794, y, 550, item, 20, BODY, PALE, max_h=80) + 18
    D.rect(96, 632, 1248, 3, PEACH)
    D.text(96, 656, 1248, "Висока F1 на розміченому корпусі ще не означає, що модель вимірює політичну мову. Треба перевіряти, на що вона спирається.",
           21, RUB, PAPER, max_h=64)


def s_team():
    D.new(notes="Розподіл роботи в команді.")
    header("Команда", "Внесок учасників")
    rows = [["Учасник", "Внесок"],
            ["Артем Онищук", "Збір і очищення обох корпусів, базова модель TF-IDF + LogReg та індекс видань. Донавчання DistilRoBERTa, RoBERTa і ModernBERT, досліди з довшим контекстом, ансамбль. Демо в Colab."],
            ["Максим Мацелюх", "Порівняння моделей і аналіз помилок, розширене очищення від слідів видань. Групова CV, перевірка схожих текстів, бутстреп-інтервали й тести Мак-Немара. Впізнавання видання за заголовком."],
            ["Іван Полянський", "Теми заголовків, штати й кореляції з виборами 2016 року. Зіставлення схожих заголовків через GTE, підготовка вибірки для ручної розмітки. Презентація й документація репозиторію."]]
    table(96, 222, [300, 948], [48, 92, 92, 92], rows, 19)
    D.text(96, 616, 1248, "Дякуємо!", 34, BOLD, NAVY)
    D.text(96, 684, 600, "Демо в Google Colab", 20, STRONG, BLUE, url=DEMO_URL)
    D.text(420, 684, 600, "github.com/Sneezyan123/nlp_project", 20, STRONG, BLUE, url=REPO_URL)


A, M, I = "Артем", "Максим", "Іван"
SPEAKERS = dict(s_title=A, s_task=A, s_data=A, s_archive=I, s_cleaning=M, s_models=A, s_checks=M,
                s_heatmap=M, s_models_disagree=M, s_pairs=I, s_states=I, s_demo=A, s_conclusions=I, s_team=I)


if __name__ == "__main__":
    for build in (s_title, s_task, s_data, s_archive, s_cleaning, s_models, s_checks, s_heatmap,
                  s_models_disagree, s_pairs, s_states, s_demo, s_conclusions, s_team):
        D.speaker = SPEAKERS[build.__name__]
        build()
    D.save()
    print(PDF, PPTX, D.count)
