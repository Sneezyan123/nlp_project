"""Build the interim PDF from the saved results. Run from any working directory."""
import csv
import json
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
DEST = ROOT / "output/pdf/polarization.pdf"
DEST.parent.mkdir(parents=True, exist_ok=True)
m = json.loads((OUT / "metrics.json").read_text())
panel = pd.read_csv(OUT / "outlet_october.csv").set_index(["outlet","year"])
topics = pd.read_csv(OUT / "topic_shares.csv").set_index(["outlet","year"])
states = pd.read_csv(OUT / "state_votes.csv")
articles = pd.read_csv(OUT / "articles.csv.gz")
models = pd.read_csv(OUT / "model_comparison.csv")
# Transformer runs from transformer.py join the comparison once their result files exist. Smoke tests are skipped.
for path in sorted(OUT.glob("transformer_*.json")):
    run = json.loads(path.read_text(encoding="utf-8"))
    if not run.get("limit"):
        models = pd.concat([models, pd.DataFrame([run])], ignore_index=True)
top_now = pd.read_csv(OUT / "top_features.csv")
top_before = pd.read_csv(OUT / "top_features_interim.csv")
with (ROOT / "team.csv").open(encoding="utf-8-sig") as stream:
    team = list(csv.DictReader(stream))
font, bold = "Helvetica", "Helvetica-Bold"
for family, filename in [("Body","arial.ttf"),("Strong","arialbd.ttf")]:
    path = Path("C:/Windows/Fonts") / filename
    if path.exists():
        pdfmetrics.registerFont(TTFont(family,str(path)))
        if family == "Body": font = family
        else: bold = family
c = Canvas(str(DEST), pagesize=(960,540))
c.setTitle("Evolution of Political Polarization in the United States")
ink, muted, teal = "#182F39", "#455D65", "#006E70"
paper, rule = "#FAF9F4", "#C2D0CB"


def block(x, top, value, size=19, width=850, face=None, color=ink):
    p = Paragraph(escape(str(value)), ParagraphStyle("text",fontName=face or font,fontSize=size, leading=size*1.3,textColor=colors.HexColor(color)))
    _, h = p.wrap(width,540)
    assert top+h < 530, (value,top,h)
    p.drawOn(c,x,540-top-h)
    return h


def page(section, title):
    c.setFillColor(colors.HexColor(paper))
    c.rect(0,0,960,540,fill=1,stroke=0)
    block(45,25,section,13,face=bold,color=teal)
    block(45,55,title,32,face="Times-Bold")
    c.setStrokeColor(colors.HexColor(rule))
    c.line(45,430,915,430)
    block(879,505,str(c.getPageNumber()),12,width=35,color=muted)


def item(top, label, body):
    block(45,top,label,18,width=198,face=bold,color=teal)
    block(259,top,body,19,width=645)


def table(top, positions, widths, headers, rows, step=38, size=17):
    for x,w,h in zip(positions,widths,headers):
        block(x,top,h,14,w,bold,teal)
    for j,row in enumerate(rows):
        y=top+32+j*step
        for i,(x,w,val) in enumerate(zip(positions,widths,row)):
            block(x,y,val,size,w,bold if i==0 else font)
        c.setStrokeColor(colors.HexColor(rule))
        c.line(45,540-y-step+5,915,540-y-step+5)


def note(value, top=450):
    block(45,top,value,16,855,color=muted)


def finish():
    c.showPage()


page("NLP semester project   /   Interim defence","Evolution of Political Polarization in the United States")
block(45,161,"How does the language of US political news change across outlets and elections?",37,785,"Times-Roman")
block(46,310,"NLP Analysis of News Coverage and Media Narratives",22,850,bold,teal)
block(46,366,"Four October samples, 2016–2019   /   Presidential vote by state, 2016",18)
block(46,465,", ".join(r["name"] for r in team),15,color=muted)
finish()

page("Problem understanding","What can news language tell us about polarization?")
item(140,"Motivation","Two outlets can cover the same election while giving different issues and voices prominence. Comparing their language makes those editorial choices measurable.")
item(235,"Inputs and outputs","Inputs are English online articles, dates, outlets and state vote totals. Outputs are a three-class language score, outlet-by-October trends, headline topic shares and a state-level association.")
item(340,"Scope","Six US outlets have observations in all four Octobers. Fox News appears in one. TV broadcasts and individual media exposure fall outside this sample.")
note("Defined: article and state units. Open question: how much of each outlet difference survives matching on the same event?",462)
finish()

page("Data understanding","Two news corpora serve different purposes")
table(136,[45,264,431],[208,155,480],["Source","Records used","Role and preparation"],[
["Labelled Corpus",f"{m['n_corpus']:,} / {m['n_files']:,}","AllSides editors selected left, center and right examples. Remove boilerplate, short texts, repeated inputs and conflicting labels."],
["All the News 2.0",f"{m['n_news']:,} / {m['raw_news']:,}","Four October files. Select seven outlets and headlines with political keywords, then deduplicate within outlet."],
["Federal Elections 2016","51 jurisdictions","Extract Trump and Clinton popular votes by state and DC from the Federal Election Commission, printed page 6."]],step=87,size=17)
note(f"Training labels after cleaning: {m['counts']['Left']:,} Left, {m['counts']['Center']:,} Center and {m['counts']['Right']:,} Right. The labelled archive lacks structured dates and publisher IDs. No synthetic articles are used.",438)
finish()

page("Data understanding","Headline topics changed across the four Octobers")
rows=[]
for year in range(2016,2020):
    row=topics.loc["CNN",year]
    rows.append([year,int(panel.loc[("CNN",year),"n"]),*[f"{row[k]:.1%}" for k in ["election","impeachment","immigration"]]])
table(133,[45,200,370,565,745],[125,150,185,170,160],["CNN sample","Articles","Election terms","Impeachment","Immigration"],rows)
block(45,344,"In October 2016, roughly one in five selected CNN headlines used an election term. In October 2019, impeachment appeared in roughly one in six.",19,850)
note("Overlapping keyword groups count explicit wording. For example, “polls” counts toward election coverage and “asylum” toward immigration. Paraphrases can be missed.",435)
finish()

def article(outlet, title):
    match = articles[(articles.outlet == outlet) & articles.title.str.startswith(title, na=False)]
    assert len(match) == 1, (outlet, title, len(match))
    return match.iloc[0]


def signed(value):
    return "0.00" if abs(value) < .005 else f"{value:+.2f}".replace("-", "−")


cnn = article("CNN", "The Trump impeachment effort will be different from all the others")
hill = article("The Hill", "Red-state Democrats worry impeachment may spin out of control")
page("Data understanding   /   Two articles from 1 October 2019","How two outlets framed the impeachment inquiry")
item(145,"CNN",f"“{cnn.title.split(' | ')[0]}.” The headline invites a historical comparison. The article score was {signed(cnn.score)}.")
item(248,"The Hill",f"“{hill.title.split(' | ')[0]}.” The headline foregrounds electoral risk inside the Democratic Party. Its article score was {signed(hill.score)}.")
block(45,370,f"For The Hill, the model assigned {hill.Left:.2f} Left, {hill.Center:.2f} Center and {hill.Right:.2f} Right. The score measures similarity to the labelled examples, not the outlet’s stance on impeachment.",19)
note("Illustrative pair on the same date and topic. Scores use article openings. Original links and exact headlines are in results/articles.csv.gz.",465)
finish()

page("Model training","Learning the three editorial labels")
item(134,"Representation","Use the first 350 words of each article. Remove outlet names, photo credits, timestamps, page furniture and digits; unify quotes and dashes. TF-IDF weights words and word pairs.")
item(231,"Training",f"Fit class-balanced logistic regression on {m['train']:,} articles; choose C = {m['C']:g} by 3-fold macro-F1. Keep {m['test']:,} for one stratified test (seed 42).")
item(329,"Application","For each historical article, subtract P(Left) from P(Right). Average that score across one outlet and October. The scale runs from −1 to +1.")
note("The same split serves five linear models and a fine-tuned transformer. The 1–2-gram regression scores the news: it gives probabilities and inspectable weights.",456)
finish()

page("Leakage check","The interim model partly recognised websites, not language")
block(45,128,"Strongest words per class before and after removing publisher boilerplate",17,850,bold)
table(163,[45,170,545],[115,365,365],["Class","Interim preprocessing","Cleaned text"],
      [[label," ".join(top_before[label].head(7))," ".join(top_now[label].head(7))] for label in ["Left","Center","Right"]],step=58,size=15)
interim = models[models.text.eq("interim")].iloc[0]
words_clean = models.set_index("model").loc["TF-IDF words + LR"]
note(f"Photo credits (“creditcredit”), Fox’s “You can now listen” banner, agency datelines and the years 2020–2022 were among the strongest cues. "
     f"Removing them lowers the word model’s macro-F1 from {interim.macro_f1:.3f} to {words_clean.macro_f1:.3f} on the same test articles.",410)
finish()

# Transformer rows show a dash until transformer.py has written results/transformer_<model>_cleaned.json.
for planned in ["distilroberta-base (fine-tuned)", "roberta-base (fine-tuned)"]:
    if not models.model.eq(planned).any():
        models = pd.concat([models, pd.DataFrame([dict(model=planned, text="cleaned")])], ignore_index=True)
measured = models.dropna(subset=["macro_f1"])
best = measured[measured.text.eq("cleaned")].sort_values("macro_f1").iloc[-1]
page("Automatic evaluation   /   Model comparison",f"Best measured model on cleaned text: macro-F1 {best.macro_f1:.3f}")
rows=[]
for r in models.itertuples():
    if pd.isna(r.macro_f1):
        rows.append([r.model, r.text, "—", "—", "—"])
        continue
    ci = "" if pd.isna(r.ci_low) else f"  [{r.ci_low:.3f}–{r.ci_high:.3f}]"
    rows.append([r.model, r.text, f"{r.macro_f1:.3f}{ci}", f"{r.f1_center:.3f}", f"{r.accuracy:.3f}"])
table(118,[45,425,520,735,830],[370,90,210,90,85],["Model","Text","Macro-F1 [95% CI]","Center F1","Accuracy"],rows,step=min(36,300//len(rows)),size=14)
note(f"Same {m['test']:,} test articles for every model; intervals resample them 1,000 times. Linear models choose C by 3-fold cross-validation. "
     "“Interim” keeps the old preprocessing to show the leakage." + (" A dash marks a run not yet made." if models.macro_f1.isna().any() else ""),446)
finish()

tuned = models[models.model.str.contains("fine-tuned")]
linear_best = measured[measured.text.eq("cleaned") & ~measured.model.str.contains("fine-tuned")].sort_values("macro_f1").iloc[-1]
setup = ("transformer.py fine-tunes DistilRoBERTa-base and RoBERTa-base on the same split and cleaned text: 3 epochs, "
         "class-weighted loss, the best epoch chosen on 10% of the training part, up to 512 tokens.")
if tuned.macro_f1.isna().any():
    page("Model training   /   Transformer","Fine-tuned transformer: implemented, run pending")
    item(130,"Setup",setup)
    item(240,"Expectation",f"Not yet measured. We expect RoBERTa-base to rank first, above the best linear model ({linear_best.macro_f1:.3f}), because it reads words in context and word order. Center should remain the hardest class.")
    item(345,"Check","Train once more on the interim text. A large gain there would mean the transformer, too, learns website boilerplate.")
    note("This slide states a hypothesis. Measured transformer results replace the dashes in the comparison table.",462)
    finish()
else:
    top = tuned.sort_values("macro_f1").iloc[-1]
    name = top.model.split(" (")[0]
    page("Model training   /   Transformer",f"{name} reaches macro-F1 {top.macro_f1:.3f} on held-out articles")
    item(122,"Setup",setup)
    item(222,"Result",f"{top.macro_f1:.3f} [{top.ci_low:.3f}–{top.ci_high:.3f}]; F1 Left {top.f1_left:.3f}, Center {top.f1_center:.3f}, Right {top.f1_right:.3f}. "
                      f"The best linear model reaches {linear_best.macro_f1:.3f} on the same {m['test']:,} articles.")
    overlap = OUT / "overlap_check.csv"
    if overlap.exists():
        o = pd.read_csv(overlap).set_index(["model","subset"]).macro_f1
        far = o.get((top.run, "max cosine < 0.5")); alone = o.get((top.run, "no sibling in training"))
        if far is not None and alone is not None:
            item(330,"Overlap check",f"Without test articles that have a near-duplicate (cosine ≥ 0.5) or a sibling file in training, macro-F1 stays at {far:.3f} and {alone:.3f}.")
    note("Every model sees the same cleaned text and split. The labelled corpus has no publisher IDs, so outlets cannot be held out of training.",455)
    finish()

    # Transfer: mean October score by outlet for each model.
    columns = {"1–2-gram LR": panel.score}
    for r in tuned.dropna(subset=["macro_f1"]).itertuples():
        columns[r.model.split(" (")[0]] = pd.read_csv(OUT / f"transformer_{r.run}_outlets.csv").set_index(["outlet","year"]).score
    means = pd.DataFrame(columns).groupby(level="outlet").mean()
    page("Automatic evaluation   /   Transfer to historical news","Higher test F1 does not give a more plausible outlet scale")
    order_t = ["CNN","Vox","Politico","The New York Times","CNBC","The Hill","Fox News"]
    table(122,[45,330,520,710],[270,175,175,190],["Mean score, all Octobers",*means.columns],
          [[o,*[signed(v) for v in means.loc[o]]] for o in order_t if o in means.index],step=36,size=15)
    rob = means[name]
    note(f"{name} scores CNN at {signed(rob['CNN'])} and Fox News at {signed(rob['Fox News'])}; The New York Times lands at {signed(rob['The New York Times'])}. "
         "Near-certain scores for one outlet suggest it recognises that outlet’s house style. Outlet comparisons therefore keep the inspectable 1–2-gram regression.",420)
    finish()

page("Automatic evaluation   /   Transfer to historical news","Outlet scores vary by year and by coverage")
years=list(range(2016,2020))
order=["CNN","CNBC","Politico","The Hill","The New York Times","Vox","Fox News"]
rows=[]
for outlet in order:
    vals=[]
    for year in years:
        if (outlet,year) in panel.index:
            v=panel.loc[outlet,year]
            vals.append(f"{v.score:+.2f}  ({int(v.n):,})")
        else: vals.append("—")
    rows.append([outlet,*vals])
table(125,[45,305,465,621,773],[248,150,150,145,140],["Mean score (n)",*["Oct "+str(y) for y in years]],rows,step=35,size=16)
cnn_left = sum(panel.loc[("CNN",y),"score"] < panel.loc[("The Hill",y),"score"] for y in years)
negative = (panel.score < 0).mean()
fox = panel.loc[("Fox News",2017),"score"]
note(f"CNN scored further left than The Hill in {cnn_left} of 4 samples. {negative:.0%} of outlet means are negative; Fox News, in its only available October, scored {signed(fox)}. "
     "The scale needs external validation before assigning party labels.",438)
finish()

rhos = [r["rho"] for r in m["states"].values()]
page("Voting and news coverage","The state association changes sign with the coverage cutoff" if min(rhos) < 0 < max(rhos)
     else f"State association: weak and {'negative' if max(rhos) < 0 else 'positive'} at every cutoff")
selected=states[states["size"]>=10]
left,bottom,w,h=80,140,420,205
xmin,xmax=selected["mean"].min()-.025,selected["mean"].max()+.025
ymin,ymax=.20,.80
c.setStrokeColor(colors.HexColor(rule))
for tick in [.3,.4,.5,.6,.7]:
    y=bottom+(tick-ymin)*h/(ymax-ymin)
    c.line(left,y,left+w,y)
    block(45,540-y-8,f"{tick:.0%}",11,35,color=muted)
for tick in [round(t,2) for t in np.arange(-1,1.001,.1 if xmax-xmin>.4 else .05)]:
    if xmin<=tick<=xmax:
        x=left+(tick-xmin)*w/(xmax-xmin)
        block(x-15,408,f"{tick:.2f}",11,50,color=muted)
for row in selected.itertuples():
    x=left+(row.mean-xmin)*w/(xmax-xmin)
    y=bottom+(row.r_share-ymin)*h/(ymax-ymin)
    c.setFillColor(colors.HexColor(teal))
    c.circle(x,y,4,stroke=0,fill=1)
block(53,128,"Trump share of two-party vote",15,450,bold)
block(117,429,"Mean article score for the state mentioned",14,405)
block(560,138,"Spearman rank correlation",20,345,bold)
for i,(key,r) in enumerate(m["states"].items()):
    block(560,190+43*i,f"≥{key} articles    {r['states']} states    ρ = {r['rho']:+.2f}",17,350)
block(560,331,"Each dot is one state with at least ten eligible October 2016 articles. States receive equal weight.",16,345)
note("Articles mentioning exactly one jurisdiction provide a proxy for coverage about a place. Audience exposure, local readership and voting causality remain unmeasured.",469)
finish()

page("Interim status","What remains before estimating partisan alignment?")
table(132,[45,222,443,681],[166,210,225,231],["Component","Completed","Current issue","Next test"],[
["Problem","Define outlet and state comparisons.","Party support needs a candidate-specific label.","Specify support, criticism, quotation and neutral reporting."],
["Data","Clean both corpora and join official votes.","Fox has one usable October. Topic coverage varies.","Add matched events and audit archive coverage."],
["Training","Remove boilerplate; compare five linear models and fine-tuned transformers.",
 "House style can still identify sources; the transformer may rely on it.","Infer publishers from raw bylines and hold outlets out of training."],
["Evaluation","Measure held-out F1 and cutoff sensitivity.","Historical articles lack independent labels.","Blind double-code 150 historical items. Report agreement and F1."]],step=74,size=15)
note("A further election cycle with geographically attributable audience data would allow a stronger test of the voting relationship.",472)
finish()

page("Data and reproducibility","Sources and evidence")
for i,(label,url,detail) in enumerate([
("Labelled Corpus – Political Bias","https://www.kaggle.com/datasets/surajkarakulath/labelled-corpus-political-bias-hugging-face","Article text and editor-selected AllSides perspectives, distributed by Suraj Karakulath."),
("All the News 2.0","https://github.com/Cerpint4xt/All_the_News_2_0_Component_One","Component One corpus. Monthly archives used here cover October 2016, 2017, 2018 and 2019."),
("Federal Elections 2016","https://www.fec.gov/resources/cms-content/documents/federalelections2016.pdf","Federal Election Commission. State popular votes from the table on printed page 6.")]):
    y=132+i*85
    block(45,y,label,21,850,bold,teal)
    c.linkURL(url,(45,540-y-29,420,540-y),relative=0)
    block(45,y+32,detail,17)
block(45,410,"Reproduction: analysis.py writes article predictions, outlet aggregates, topic shares, state comparisons, the model comparison and test metrics. transformer.py adds a fine-tuned transformer on the same split. README.md documents the sources and choices.",17)
finish()

page("Team contributions","Team members and contributions to date")
if team:
    table(145,[45,320],[250,580],["Team member","Completed contribution"],[[r["name"],r["contribution"]] for r in team],step=min(78,290//max(1,len(team))))
else:
    table(145,[45,320],[250,580],["Team member","Completed contribution"],[["",""]],step=58)
finish()
c.save()
