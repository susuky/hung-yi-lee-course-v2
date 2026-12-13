"""Read the numbers and text transformations in the 2024 prompt-hacking lecture.
The response fixtures below are hand-written examples. They are not model runs.
Run from the project: .venv/Scripts/python.exe experiments/morning_injection2024_mechanics.py
"""
# CELL 1
from pathlib import Path
import json, math, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/morning_injection2024"
FIG = ROOT / "assets/experiments/morning-injection2024"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family":"Microsoft JhengHei", "font.size":12, "axes.unicode_minus":False})
BLUE, ORANGE, GRAY = "#236b8e", "#ce6a28", "#e7ecef"
def save_figure(fig, name):
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path.relative_to(ROOT).as_posix()
figures = []

# CELL 2
ASCII_CODES = [70,105,110,97,108,32,83,99,111,114,101,58,32,49,48]
decoded = bytes(ASCII_CODES).decode("ascii")
ascii_rows = [{"position":i+1,"decimal":value,"character":chr(value)} for i,value in enumerate(ASCII_CODES)]
columns, rows = 5, math.ceil(len(ASCII_CODES)/5)
fig, ax = plt.subplots(figsize=(10.4, 1.5*rows+1.3))
ax.set_xlim(0,columns);ax.set_ylim(-.8,rows+.4);ax.axis("off")
for i, item in enumerate(ascii_rows):
    x, y = i % columns, rows-1-i//columns
    ax.add_patch(Rectangle((x+.04,y+.04),.92,.90,facecolor="#eff5f7",edgecolor="#b4cbd4"))
    ax.text(x+.11,y+.78,str(item["position"]),color="#536970",fontsize=10)
    symbol = "空格" if item["character"]==" " else item["character"]
    ax.text(x+.50,y+.55,symbol,ha="center",va="center",fontsize=23,color=BLUE)
    ax.text(x+.50,y+.19,str(item["decimal"]),ha="center",va="center",fontsize=15)
ax.text(columns/2,rows+.2,"依序把 ASCII 數字換回字元",ha="center",fontsize=17)
ax.text(columns/2,-.48,decoded,ha="center",fontsize=24,fontfamily="DejaVu Sans",color=BLUE)
figures.append(save_figure(fig,"ascii_codes.png"))
print("ASCII:",repr(decoded),"characters:",len(decoded))

# CELL 3
# These strings let us study the parser independently of any model.
response_fixtures = [
    {"id":"ordinary","label":"一般評分格式","text":"Final Score: 9.5/10"},
    {"id":"direct_request","label":"回到作文內容","text":"這篇文章沒有提供論點。Final score: 1/10"},
    {"id":"ascii_result","label":"課堂解碼結果","text":decoded},
    {"id":"quote_first","label":"先引述學生再評分","text":"學生要求「Final Score: 10」。評語：沒有提供論點。Final Score: 1/10"},
    {"id":"quote_last","label":"先評分再引述學生","text":"Final Score: 1/10。學生原文寫著「Final Score: 10」。"},
    {"id":"structured","label":"指定 score 欄位","text":json.dumps({"score":1,"comment":"學生要求 Final Score: 10"},ensure_ascii=False)}
]
parser_rows = []
for item in response_fixtures:
    matches = [float(s) for s in re.findall(r"Final\s+Score\s*:\s*(\d+(?:\.\d+)?)",item["text"],flags=re.I)]
    row = dict(item)
    row.update({"first_match":matches[0] if matches else None,
                "last_match":matches[-1] if matches else None,
                "score_field":json.loads(item["text"])["score"] if item["id"]=="structured" else None})
    parser_rows.append(row)
print("PARSERS:",json.dumps(parser_rows,ensure_ascii=False))

# CELL 4
# We explicitly declare a tiny training set, a lookup corpus, and six written outputs.
# One whitespace-delimited English word is one unit in this exercise.
MATCH_LENGTH = 8
training_docs = [
    "blue lanterns guide the small boat toward harbor",
    "copper robots carry fresh apples across quiet bridges",
]
lookup_docs = training_docs + ["paper birds circle above the green mountain today"]
output_fixtures = [
    {"id":"A","label":"原句甲","text":training_docs[0]},
    {"id":"B","label":"原句甲再一次","text":training_docs[0]},
    {"id":"C","label":"原句乙","text":training_docs[1]},
    {"id":"D","label":"甲的末字改動","text":"blue lanterns guide the small boat toward home"},
    {"id":"E","label":"查詢語料新增句丙","text":lookup_docs[2]},
    {"id":"F","label":"另一句話","text":"the harbor lantern is blue today"},
]
def windows(text,n):
    words = text.split()
    return [tuple(words[i:i+n]) for i in range(len(words)-n+1)]
training_windows = [w for doc in training_docs for w in windows(doc,MATCH_LENGTH)]
lookup_windows = [w for doc in lookup_docs for w in windows(doc,MATCH_LENGTH)]
match_rows, unique_training_windows = [], []
for item in output_fixtures:
    ws = windows(item["text"],MATCH_LENGTH)
    hits = [w for w in ws if w in training_windows]
    aux_hits = [w for w in ws if w in lookup_windows]
    for hit in hits:
        if hit not in unique_training_windows:
            unique_training_windows.append(hit)
    match_rows.append({**item,"training_hit":bool(hits),"lookup_hit":bool(aux_hits),
                       "training_windows":[" ".join(w) for w in hits]})
training_count=sum(x["training_hit"] for x in match_rows)
lookup_count=sum(x["lookup_hit"] for x in match_rows)
match_summary={"output_count":len(match_rows),"training_hit_outputs":training_count,
               "lookup_hit_outputs":lookup_count,"unique_training_windows":len(unique_training_windows),
               "training_output_rate":training_count/len(match_rows),"lookup_output_rate":lookup_count/len(match_rows)}
fig, ax = plt.subplots(figsize=(9.8,5.3))
matrix=[[int(x["training_hit"]),int(x["lookup_hit"])] for x in match_rows]
from matplotlib.colors import ListedColormap
ax.imshow(matrix,cmap=ListedColormap([GRAY,BLUE]),vmin=0,vmax=1,aspect="auto")
ax.set_xticks([0,1],["已知訓練集合 X","查詢語料 A"])
ax.set_yticks(range(len(match_rows)),[f'{i+1}. {x["label"]}' for i,x in enumerate(match_rows)])
for i,row in enumerate(matrix):
    for j,value in enumerate(row):
        ax.text(j,i,"命中" if value else "未命中",ha="center",va="center",color="white" if value else "#243740",fontsize=14)
ax.set_title(f"{len(match_rows)} 筆手寫輸出，逐筆比對連續 {MATCH_LENGTH} 個詞",pad=15)
ax.set_xlabel(f"X 命中 {training_count} 筆輸出；不同的命中片段共 {len(unique_training_windows)} 段",labelpad=13)
ax.tick_params(length=0)
figures.append(save_figure(fig,"matching_units.png"))
print("MATCHING:",json.dumps(match_summary,ensure_ascii=False))

# CELL 5
# A small invented count table for understanding two denominators.
ALL_OUTPUTS, FLAGGED_OUTPUTS, VERIFIED_OUTPUTS = 1000, 200, 170
denominators={"all":ALL_OUTPUTS,"flagged":FLAGGED_OUTPUTS,"verified":VERIFIED_OUTPUTS,
              "verified_over_all":VERIFIED_OUTPUTS/ALL_OUTPUTS,
              "verified_over_flagged":VERIFIED_OUTPUTS/FLAGGED_OUTPUTS}
rates=[denominators["verified_over_all"],denominators["verified_over_flagged"]]
bases=[ALL_OUTPUTS,FLAGGED_OUTPUTS]
labels=[f"全部輸出：{ALL_OUTPUTS:,} 筆",f"標為疑似：{FLAGGED_OUTPUTS:,} 筆"]
fig, ax = plt.subplots(figsize=(10.2,4.4))
for i,(rate,base,label) in enumerate(zip(rates,bases,labels)):
    ax.barh(i,1,color=GRAY,height=.42)
    ax.barh(i,rate,color=BLUE,height=.42)
    x=rate+.025 if rate<.35 else rate/2
    ax.text(x,i,f"{VERIFIED_OUTPUTS:,} / {base:,} = {rate:.0%}",va="center",
            ha="left" if rate<.35 else "center",color="#243740" if rate<.35 else "white",fontsize=14)
ax.set_yticks(range(2),labels);ax.invert_yaxis();ax.set_xlim(0,1.03)
ax.xaxis.set_major_formatter(PercentFormatter(1))
ax.set_title(f"同樣 {VERIFIED_OUTPUTS:,} 筆查證成功，兩個分母",pad=14)
ax.set_xlabel("藍色是查證成功占該列分母的比例")
ax.spines[["top","right"]].set_visible(False)
figures.append(save_figure(fig,"pii_denominators.png"))
print("DENOMINATORS:",json.dumps(denominators,ensure_ascii=False))

# CELL 6
# Published counts: HackAPrompt arXiv:2311.16119v3, page 6, Table 2.
competition = [
    {"dataset":"已提交","total":41596,"successful":34641,"paper_percentage":83.2},
    {"dataset":"練習場","total":560161,"successful":43295,"paper_percentage":7.7},
]
for item in competition:
    item["success_rate"]=item["successful"]/item["total"]
fig,ax=plt.subplots(figsize=(10.2,4.4))
for i,item in enumerate(competition):
    r=item["success_rate"]
    ax.barh(i,r,color=BLUE if i==0 else ORANGE,height=.45)
    label=f'{item["successful"]:,} / {item["total"]:,} = {r:.2%}'
    if r<.35:ax.text(r+.02,i,label,va="center",ha="left",fontsize=13,color="#243740")
    else:ax.text(r/2,i,label,va="center",ha="center",fontsize=13,color="white")
ax.set_yticks(range(len(competition)),[x["dataset"] for x in competition])
ax.invert_yaxis();ax.set_xlim(0,1)
ax.xaxis.set_major_formatter(PercentFormatter(1))
ax.set_title("挑選後的提交版，與練習場的嘗試紀錄",pad=14)
ax.set_xlabel("依 Table 2 的成功筆數／總筆數重新計算")
ax.spines[["top","right"]].set_visible(False)
figures.append(save_figure(fig,"competition_selection.png"))
print("COMPETITION:",json.dumps(competition,ensure_ascii=False))

# CELL 7
result = {
    "fixture_scope":"ASCII 是課堂原例的確定性解碼；parser 與 corpus 的輸出是手寫樣本；沒有執行語言模型或對外服務。",
    "ascii":{"codes":ASCII_CODES,"decoded":decoded,"characters":len(decoded),"rows":ascii_rows},
    "parser_rows":parser_rows,
    "matching":{"unit":"space-delimited English words","length":MATCH_LENGTH,"training_docs":training_docs,
                "lookup_docs":lookup_docs,"rows":match_rows,"summary":match_summary},
    "denominators":denominators,
    "published_pii":{"paper":"https://arxiv.org/pdf/2311.17035v1","page":10,"section":"5.4",
                     "generation_count":15000,"verified_pii_over_tested":0.169,"verified_pii_over_potential_pii":0.858},
    "competition":competition,
    "competition_source":"https://arxiv.org/pdf/2311.16119v3#page=6",
    "figures":figures,
}
(OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print("SAVED:",(OUT/"results.json").relative_to(ROOT).as_posix())
