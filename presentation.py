"""Rebuild the Ukrainian defence PDF using the team's interim layout."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parent
DATA, ASSETS = ROOT / "results", ROOT / "assets"
DEST = ROOT / "output/pdf/polarization.pdf"
DEMO_URL = "https://colab.research.google.com/drive/1fKeBmgtqywq1TLyPmJsn0jrOr82gIzRg"
W, H = 1440, 810
NAVY, PAPER, SAND, ORANGE = "#16213A", "#F6F4EF", "#ECE8DF", "#B4471F"
BLUE, RUST, GREY = "#2C5F9E", "#C0561F", "#6F6A5F"
INK, MUTED, PALE, PEACH = "#4A5163", "#5E6472", "#C9D1E0", "#F2A673"
RUB, BOLD, BODY, STRONG = "Rubik400", "Rubik700", "Inter400", "Inter700"
for font in [RUB, BOLD, BODY, STRONG]:
    pdfmetrics.registerFont(TTFont(font, str(ASSETS / (font + ".ttf"))))


def read(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def n(value):
    return f"{int(value):,}".replace(",", " ")


def f(value, digits=3, signed=False):
    if abs(value) < .5 * 10**(-digits):
        value, signed = 0, False
    return format(value, ("+" if signed else "") + f".{digits}f").replace(".", ",").replace("-", "−")


def score(value):
    return f(value, 2, True)


def panel(x, y, w, h, fill=SAND, radius=12):
    canvas.setFillColor(HexColor(fill))
    canvas.roundRect(x, H-y-h, w, h, radius, fill=1, stroke=0)
    items.append(dict(type="box", x=x, y=y, w=w, h=h, fill=fill, radius=radius))


def line(x, y, x2, y2, color="#C9C6BF", width=1):
    canvas.setStrokeColor(HexColor(color))
    canvas.setLineWidth(width)
    canvas.line(x, H-y, x2, H-y2)


def text(x, y, w, value, size=22, font=BODY, color=INK, *, align="left", leading=None, role="Text", max_h=None):
    value = str(value)
    lines = simpleSplit(value, font, size, w)
    lh = leading or size*1.35
    height = (len(lines)-1)*lh + size*1.16
    if max_h and height > max_h or y+height > H or x+w > W+1:
        raise ValueError((len(slides), value, height, max_h))
    canvas.setFillColor(HexColor(color))
    canvas.setFont(font, size)
    draw = {"left": canvas.drawString, "center": canvas.drawCentredString, "right": canvas.drawRightString}[align]
    left = x + {"left": 0, "center": w/2, "right": w}[align]
    for i, row in enumerate(lines):
        if pdfmetrics.stringWidth(row, font, size) > w+1:
            raise ValueError((value, w))
        draw(left, H-y-size-i*lh, row)
    items.append(dict(type="text", x=x, y=y, w=w, h=height, value=value, font=font, size=size,
                      color=color, role=role, align=align, lines=lines))


def begin(section="", title="", *, dark=False, cue="", sources=()):
    global items
    if slides:
        canvas.showPage()
    bg = NAVY if dark else PAPER
    canvas.setFillColor(HexColor(bg))
    canvas.rect(0, 0, W, H, fill=1, stroke=0)
    items = []
    slides.append(dict(bg=bg, items=items, cue=cue, sources=sources))
    if section:
        text(96, 94, 1248, section.upper(), 18, STRONG, PEACH if dark else ORANGE, role="Section")
        text(96, 131, 1248, title, 42, BOLD, PAPER if dark else NAVY, role="Title", max_h=54)


def foot(value, y=730):
    text(96, y, 1248, value, 18, BODY, MUTED, role="Footnote", max_h=60)


def heading(x, y, w, title, size=25, color=NAVY):
    text(x, y, w, title, size, BOLD, color, role="Panel heading", max_h=size*1.25)


def table(x, y, widths, heights, rows, size=21, right=()):
    start = len(items)
    panel(x, y, sum(widths), heights[0], "#E4E2DD", 0)
    yy = y
    for i, (values, h) in enumerate(zip(rows, heights, strict=True)):
        xx = x
        line(x, yy, x+sum(widths), yy, "#9E9C96", 1.3)
        for j, (v, w) in enumerate(zip(values, widths, strict=True)):
            line(xx, yy, xx, yy+h, "#9E9C96", 1.3)
            text(xx+14, yy+12, w-28, v, size, STRONG if not i else BODY, NAVY if not i or not j else INK,
                 align="right" if j in right else "left", max_h=h-19)
            xx += w
        line(xx, yy, xx, yy+h, "#9E9C96", 1.3)
        yy += h
    line(x, yy, x+sum(widths), yy, "#9E9C96", 1.3)
    del items[start:]
    items.append(dict(type="table", x=x, y=y, w=sum(widths), h=sum(heights), rows=rows,
                      widths=widths, heights=heights, size=size, right=right))


def chart(start, kind, bounds, categories, names, values, colors, source):
    del items[start:]
    x, y, w, h = bounds
    items.append(dict(type="chart", kind=kind, x=x, y=y, w=w, h=h, categories=categories,
                      names=names, values=values, colors=colors, source=source))


def open_talk():
    begin(dark=True, cue="Артем · 0:00–0:20. Ми досліджуємо, як американські медіа пишуть про політику. Нас цікавить, що впізнає алгоритм, коли ми просимо його визначити політичну позицію тексту. Почнемо з двох реальних заголовків.",
          sources=["Карта виборів зі слайда 1 проміжного захисту команди."])
    text(96, 90, 1248, "Політична мова в новинах США", 70, BOLD, PAPER, role="Title", max_h=88)
    text(96, 172, 650, "2016–2019", 62, BOLD, PEACH)
    panel(96, 315, 120, 5, PEACH, 0)
    text(96, 365, 626, "Що впізнає модель у новині — політичну позицію чи почерк редакції?", 34, RUB, PAPER, leading=46)
    text(96, 613, 733, "Артем Онищук · Максим Мацелюх · Іван Полянський", 26, RUB, PAPER)
    text(96, 666, 700, "Обробка природної мови · Фінальний захист", 21, BODY, PALE)
    canvas.drawImage(str(ASSETS / "election-map.png"), 838, H-665, 463, 463)
    items.append(dict(type="image", x=838, y=202, w=463, h=463))

    begin("Дебати у США · 5 жовтня 2016 року", "Який із цих заголовків написала CNN?",
          cue="Артем · 0:20–0:45. Один заголовок написала CNN, другий належить The Hill. Попросіть підняти руки тих, хто обрав перший варіант. Зачекайте кілька секунд. Різниця між заголовками рівно в одному слові.",
          sources=["All the News 2.0. results/newsroom/pairs.csv, 5 жовтня 2016 року, пара 148db7134a та 5b6449bda7."])
    pair = debates()
    for i, (key, color) in enumerate([("a", BLUE), ("b", RUST)]):
        y = 232 + i*204
        first, rest = pair["headline_"+key].split(" ", 1)
        text(94, y-16, 310, first, 126, BOLD, color, align="center")
        text(457, y+37, 892, rest, 38, RUB, NAVY, max_h=60)
    panel(96, 410, 1248, 2, "#D5D1C8", 0)
    text(96, 667, 1248, "Один заголовок належить CNN, другий — The Hill.", 26, BODY, MUTED)


def debates():
    pairs = pd.read_csv(DATA / "newsroom/pairs.csv")
    return pairs[pairs.headline_a.eq("5 takeaways from the vice presidential debate")].iloc[0]


def newsroom():
    variants = read("newsroom/variants.json")
    clean = variants["clean"]
    acc = clean["characters"]["balanced_accuracy"]
    simple = variants["plain"]["characters"]["balanced_accuracy"]
    begin("Почерк редакції", "CNN написала «5», а The Hill — «Five»",
          cue="Артем · 0:45–1:25. Ця пара за 2016 рік лише ілюструє стиль. Сам тест проводили на іншому році. Ми прибрали назви видань і повтори заголовків, навчили логістичну регресію на 13 008 заголовках за 2016–2018 роки. Вона бачила фрагменти по 3–5 символів. Оцінювали середню повноту шести видань, щоб великі редакції не визначали результат. Зміст і тема теж можуть допомагати моделі.",
          sources=["results/newsroom/variants.json, clean і plain. results/newsroom/pairs.csv. newsroom.py."])
    text(92, 234, 561, f(100*acc, 1)+"%", 119, BOLD, BLUE, max_h=146)
    text(98, 417, 500, "збалансованої точності у визначенні видання за самим заголовком.", 28, RUB, NAVY)
    heading(715, 257, 624, "А якщо навмання?", 33)
    text(715, 319, 590, f"Якщо вибирати з шести видань навмання, отримаємо {f(100*clean['chance'],1)}%.", 26)
    heading(715, 456, 620, "А якщо прибрати пунктуацію?", 31)
    text(715, 515, 590, f"Коли залишили тільки літери й цифри, точність за тією ж метрикою впала до {f(simple*100,1)}%.", 25)
    foot(f"Прибрали назви видань і взяли фрагменти по 3–5 символів. Навчання — {n(clean['train'])} заголовків за 2016–2018 роки. Тест — {n(clean['test'])} за 2019 рік.", 704)

    stats = read("experiments/summary.json")["recall_by_marker"]["Right recall, fox_listen_plug"]
    begin("Аналіз помилок", "Хто підказав моделі відповідь? Кнопка «Слухати»", dark=True,
          cue="Максим · 1:25–2:05. Уявіть, що ви навчаєте модель розуміти політику, а вона вивчає кнопку прослуховування. Порівнюємо дві групи статей із міткою Right. Це частка правильних відповідей у кожній групі. Після спільного очищення назв, підписів, цифр і службових рядків macro-F1 моделі на словах знизився з 0,681 до 0,551. Виділити ефект лише однієї фрази за цим порівнянням не можна.",
          sources=["results/experiments/summary.json, recall_by_marker. results/model_comparison.csv, TF-IDF words + LR."])
    text(96, 235, 1250, "“You can now listen to Fox News articles!”", 54, BOLD, PEACH, max_h=72)
    text(96, 348, 1238, "Як часто базова модель правильно розпізнавала статті з міткою Right?", 28, BODY, PAPER)
    for i,(key,label) in enumerate([("with","із цією фразою"),("without","без неї")]):
        count,recall = stats[key]
        x = 96+i*646
        panel(x, 435, 584, 3, PEACH, 0)
        text(x, 458, 590, f(100*recall,1)+"%", 85, BOLD, PAPER)
        text(x, 579, 590, f"{label}  ·  {n(count)} статей", 25, BODY, PALE)
    text(96, 704, 1230, "Перед наступним навчанням прибрали назви видань, службові рядки й підписи до фото.", 22, BODY, PALE)


def models():
    begin("Навчання на AllSides", "ModernBERT майже наздогнала RoBERTa",
          cue="Максим · 2:05–3:00. У корпусі 17 016 очищених статей із мітками Left, Center і Right. Для індексу архівних текстів використовуємо інтерпретовану регресію на словах і парах слів. Для класифікації донавчили трансформери. Перед кожною моделлю ті самі 350 слів, максимум 512 токенів. Після трьох епох обрали ваги за валідацією. Ансамбль усереднює ймовірності двох RoBERTa. Для різниці ModernBERT та RoBERTa парний 95% інтервал від −0,0200 до +0,0011. Маємо один запуск кожної моделі.",
          sources=["results/model_comparison.csv, results/modern_full/metrics.json, results/transformer_*_cleaned.json, results/ensemble.json."])
    labels = ["TF-IDF + регресія", "ModernBERT", "DistilRoBERTa", "RoBERTa", "Ансамбль 50/50"]
    values = [m["macro_f1"], modern["macro_f1"], distil["macro_f1"], rob["macro_f1"], ens["macro_f1"]]
    colors = [GREY, RUST, BLUE, BLUE, NAVY]
    heading(96, 239, 745, "Macro-F1 на 3 404 тестових статтях", 27)
    start = len(items)
    for i,(label,v,color) in enumerate(zip(labels,values,colors)):
        y=316+i*66
        text(88, y+7, 242, label, 21, BODY, NAVY, align="right")
        panel(350,y,484*v,44,color,0)
        text(350+484*v-99,y+7,84,f(v),21,STRONG,"#FFFFFF",align="right")
    chart(start,"bars",[82,292,772,363],labels,["Macro-F1"],[values],colors,
          "results/metrics.json, modern_full/metrics.json, transformer_*_cleaned.json і ensemble.json, macro_f1")
    heading(898, 240, 459, "Три епохи на AllSides", 27)
    text(898, 302, 445, "RoBERTa та ModernBERT навчали на тих самих 12 250 статтях. На 1 362 інших статтях обрали найкращу епоху.", 23)
    gap=rob["macro_f1"]-modern["macro_f1"]
    text(895, 475, 444, f(gap,4), 55, BOLD, RUST)
    text(898, 560, 448, "Такою була перевага RoBERTa за macro-F1. Статистично її не підтвердили.", 22)
    foot("Macro-F1 однаково зважує класи Left, Center і Right. Ансамбль усереднює прогнози RoBERTa та DistilRoBERTa.", 706)

    begin("Довший контекст", "Чи варто моделі дочитувати статтю?",
          cue="Максим · 3:00–3:45. Пораду після проміжного захисту перевірили на ModernBERT і GTE від Alibaba. У кожному рядку ваги незмінні. Пілоти навчали на 4 096 статтях одну епоху з лімітом 1 024 токени. Оновлювали три останні шари і класифікатор. У повному запуску оновлювали всі шари енкодера з лімітом 512 токенів. На тесті ми зняли бар’єр у 350 слів, звідси 0,868 замість 0,871. Різні режими навчання не дозволяють приписати розбіжність одному чиннику.",
          sources=["results/modern_full/metrics.json, context.all. results/long_context/*.paired.json, all."])
    trials = [read("long_context/"+s+".paired.json")["all"] for s in ("ModernBERT-base","gte-modernbert-base")]
    trials.append(modern["context"]["all"])
    rows = [["Донавчання", "512 токенів", "1 024 токени", "Зміна macro-F1"]]
    for lab, rec in zip(["ModernBERT · пілот", "GTE від Alibaba · пілот", "ModernBERT · повне"],trials):
        rows.append([lab, f(rec["macro_f1_before"]), f(rec["macro_f1_after"]),f(rec["delta"],3,True)])
    table(96,235,[434,239,254,321],[63,68,68,68],rows,24,[1,2,3])
    rec=trials[-1]
    text(96, 553, 1240, f"У пілотах довший текст допоміг. Після повного донавчання ModernBERT виправила {rec['gained']} помилок, але помилилася ще в {rec['lost']} випадках. Виграшу від довшого тексту не виявили.", 27, RUB, NAVY, max_h=133)
    foot("На тесті зняли обмеження у 350 слів. Пілоти навчалися з лімітом 1 024 токени, повна модель — з лімітом 512.", 714)


def paired_stories():
    pairs = pd.read_csv(DATA / "newsroom/pairs.csv")
    bad = pairs[pairs.headline_a.str.contains("Trump campaign is hanging out")].iloc[0]
    record=next(r for r in read("newsroom/matching.json") if r["threshold"]==.75)
    reduction=100*(1-record["matched"]/record["reference"])
    begin("Зіставлення заголовків · 20 жовтня 2016 року", "Один Трамп, два Обами. Це одна подія?",
          cue="Іван · 3:45–4:30. GTE шукала пари найближчих заголовків із різних редакцій за один день. З дебатами все вдалося. Але тут перший заголовок про зустріч із братом Барака Обами, а другий про слова самого Барака Обами. Схожість перевищила наш поріг 0,75. Тому говоримо про схожі заголовки. У середньому розрив індексів статей для таких пар на 7,6% менший, ніж у всіх парах тих самих видань за той самий день. Індекс регресії дорівнює P(Right) мінус P(Left).",
          sources=["All the News 2.0. results/newsroom/pairs.csv, рядок 47d22f47a7 та 65ed0bfe75. results/newsroom/matching.json, поріг 0,75."])
    for i,key in enumerate(["a","b"]):
        x=96+i*650
        text(x,240,585,bad["outlet_"+key],26,STRONG,ORANGE)
        text(x,303,580,"“"+bad["headline_"+key]+"”",32,BOLD,NAVY,max_h=145)
    text(96,465,1235,f"Подібність за GTE — {f(bad.cosine)}. Модель об’єднала новину про брата Обами з цитатою самого Обами.",24)
    panel(96,558,1248,2,"#C8C4BA",0)
    text(96,586,328,"−"+f(reduction,1)+"%",65,BOLD,RUST)
    text(402,582,941,f"У {n(record['n'])} парах зі схожими заголовками середній розрив між індексами статей був меншим. Він становив {f(record['matched'])} проти {f(record['reference'])} для всіх пар тих самих видань за той самий день.",23,BODY,NAVY)
    foot(f"Індекс = P(Right) − P(Left). Логістична регресія оцінила {n(m['n_news'])} статей із семи видань за жовтень кожного року від 2016 до 2019.",718)


def votes():
    begin("Вибори 2016 року", "Чи можна за новинами вгадати, як голосував штат?",
          cue="Іван · 4:30–5:05. Індекс регресії лежить між −1 і +1. Кожна точка на графіку відповідає одному штату. Ми зіставили середній індекс статей про нього з часткою голосів за Трампа серед двох основних кандидатів. Для порогів 5, 10 та 20 статей отримали p приблизно 0,061, 0,556 та 0,653. Ми не знаємо, які новини насправді читали мешканці цих штатів.",
          sources=["results/state_votes.csv, results/metrics.json, states. FEC, Federal Elections 2016, с. 6."])
    selected = pd.read_csv(DATA / "state_votes.csv").query("size >= 10")
    start = len(items)
    text(96, 232, 750, "Частка Трампа серед голосів за двох кандидатів", 22, STRONG, NAVY)
    for t in range(30, 71, 10):
        y = 599-(t-30)*7.5
        line(166, y, 785, y)
        text(87, y-12, 62, f"{t}%", 18, BODY, MUTED, align="right")
    for i in range(7):
        x = 166+i*103
        text(x-40, 613, 80, f(-.6+i*.1, 1), 18, BODY, MUTED, align="center")
    for row in selected.itertuples():
        x, y = 166+(row.mean+.6)*1030, 599-(row.r_share-.30)*750
        panel(x-8, y-8, 16, 16, BLUE, 8)
    text(124, 658, 679, "Середній індекс статей про штат", 20, BODY, NAVY, align="center")
    chart(start, "scatter", [91, 237, 712, 453], selected.state.tolist(), ["Частка голосів за Трампа"],
          [selected["mean"].tolist(), selected.r_share.tolist()], [BLUE], "results/state_votes.csv, size >= 10, mean та r_share")
    result=m["states"]["10"]
    text(858, 247, 480, f(result["rho"],2), 65, BOLD, RUST)
    text(861, 348, 466, "Кореляція Спірмена для 20 штатів із щонайменше 10 статтями про кожен. Значення p = "+f(result["p_value"])+".", 23)
    text(861, 519, 480, "За жодного з трьох порогів ми не виявили статистично значущого зв’язку.", 27, BOLD, NAVY)
    foot("Одна точка — один штат. Перевірили три пороги відбору — щонайменше 5, 10 або 20 статей про штат.",718)


def live_demo():
    begin("Живе демо · Gradio", "Що скаже RoBERTa про ті самі дебати?",
          cue="Артем · 5:05–6:05. До виступу завантажте roberta-post.zip у /content у Colab, виконайте всі клітинки та перевірте назву моделі під формою. На захисті відкрийте готову форму, натисніть «Дебати», потім «Визначити позицію». Замініть у заголовку 5 на Five, залишивши текст без змін. Порівняйте оцінки. Що змінилося? Нагадайте, що цей класифікатор бачить і заголовок, і уривок. У регресії індекси цілих статей CNN і The Hill про ці дебати становили −0,96 та +0,01. Тут працює RoBERTa на уривку.",
          sources=[DEMO_URL, "All the News 2.0, CNN, 5 жовтня 2016. PostClassifier.ipynb, приклад «Дебати» з вагами RoBERTa."])
    text(96, 244, 668, debates().headline_a, 35, BOLD, NAVY, max_h=110)
    text(96, 390, 602, "“For one night, Mike Pence put a calmer, gentler face on the 2016 Republican ticket. And Tim Kaine’s pestering style helped him do it.”", 25)
    text(96, 577, 625, "CNN, 5 жовтня 2016 року · початок статті", 20, BODY, MUTED)
    panel(791,228,553,369)
    text(822, 260, 493, "Прогноз для прикладу «Дебати»",22,STRONG,NAVY)
    text(815,309,500,"99,7%",89,BOLD,BLUE)
    text(822,434,485,"Лівий",36,BOLD,NAVY)
    text(822,519,503,"Центристський 0,2%    Правий 0,1%",21,BODY,INK)
    link = "Відкрити демо в Google Colab"
    text(96, 666, 568, link, 29, BOLD, BLUE, role="Colab")
    items[-1]["url"] = DEMO_URL
    width = pdfmetrics.stringWidth(link, BOLD, 29)
    canvas.linkURL(DEMO_URL, (96,H-712,96+width,H-657), relative=0, thickness=0)
    line(96, 708, 96+width, 708, BLUE, 1.5)
    text(688,668,660,"Що зміниться, якщо замінити «5» на «Five»?",24,STRONG,NAVY,align="right")


def conclusion():
    name="The New York Times"
    news=pd.read_csv(DATA/"articles.csv.gz")
    rt=pd.read_csv(DATA/"transformer_roberta-base_cleaned_outlets.csv")
    selected=rt[rt.outlet.eq(name)]
    scores = [news[news.outlet.eq(name)].score.mean(),np.average(selected.score,weights=selected.n)]
    assert selected.n.sum()==news.outlet.eq(name).sum()
    begin("Висновок", "The New York Times змінила позицію?",dark=True,
          cue="Іван · 6:05–6:40. Дайте аудиторії секунду помітити різні знаки. Ми змінили тільки модель. Обидві отримали ті самі статті. На AllSides ми непогано відтворюємо мітки, але в історичному архіві невідомо, наскільки точно вони передають позицію тексту. Для незалежної перевірки підготували 150 статей без назв видань. Дякуємо, готові до запитань.",
          sources=["results/articles.csv.gz, results/transformer_roberta-base_cleaned_outlets.csv. Середнє за статтями, зважене за їх кількістю."])
    text(96,222,1248,"Ми змінили тільки модель.",36,RUB,PEACH)
    for i,(label,num) in enumerate(zip(["Логістична регресія","RoBERTa"],scores)):
        x=96+i*649
        text(x,339,594,score(num),96,BOLD,PAPER)
        text(x,475,597,label,25,BODY,PALE)
    panel(96,563,1248,3,PEACH,0)
    text(96,602,1221,f"Середній індекс тих самих статей змінив знак. Щоб відрізнити політичну позицію від стилю редакції, потрібні незалежні оцінки читачів.",29,RUB,PAPER,max_h=130)
    text(96,745,1248,"Ми підготували 150 текстів для перевірки. Читачі не бачитимуть назв видань і прогнозів моделей.",19,BODY,PALE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", type=Path, help="Save the layout for an editable export")
    args = parser.parse_args()
    m = read("metrics.json")
    rob = read("transformer_roberta-base_cleaned.json")
    modern = read("modern_full/metrics.json")
    distil = read("transformer_distilroberta-base_cleaned.json")
    ens = read("ensemble.json")
    DEST.parent.mkdir(parents=True, exist_ok=True)
    slides = []
    canvas = Canvas(str(DEST), pagesize=(W, H), invariant=1)
    canvas.setTitle("Політична мова в новинах США, 2016–2019 · Фінальний захист")
    canvas.setAuthor("Артем Онищук, Максим Мацелюх, Іван Полянський")
    open_talk()
    newsroom()
    models()
    paired_stories()
    votes()
    live_demo()
    conclusion()
    assert len(slides) == 10
    canvas.save()
    if args.layout:
        args.layout.write_text(json.dumps(slides, ensure_ascii=False), encoding="utf-8")
    print(DEST, len(slides))
