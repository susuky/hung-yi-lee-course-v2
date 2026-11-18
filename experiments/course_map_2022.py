"""Small, fully specified examples for the 2022 course map."""
from pathlib import Path
from itertools import permutations
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/course-map-2022"
FIG = ROOT / "assets/figures/course-map-2022"

def background_examples():
    labels = [1, 1, 1, 1, 0, 0, 0, 0]
    cases = {
        "original": labels.copy(),
        "swapped": [1-y for y in labels],
        "balanced": [1, 0, 1, 0, 1, 0, 1, 0],
    }
    result = {}
    for name, backgrounds in cases.items():
        rows = [{"id":i+1, "label":y, "shape":"circle" if y else "square",
                 "blue_background":bg, "background_prediction":bg,
                 "shape_prediction":y} for i,(y,bg) in enumerate(zip(labels, backgrounds))]
        result[name] = {"rows":rows,
                        "background_accuracy":sum(r["background_prediction"] == r["label"] for r in rows)/8,
                        "shape_accuracy":sum(r["shape_prediction"] == r["label"] for r in rows)/8}
    return result

def unpaired_examples():
    source = ["A", "B"]
    target = ["P", "Q"]
    rows = []
    for ordered in permutations(target):
        mapping = dict(zip(source, ordered))
        inverse = {v:k for k,v in mapping.items()}
        marginal = {y:sum(.5 for x in source if mapping[x] == y) for y in target}
        cycle = [inverse[mapping[x]] for x in source]
        rows.append({"mapping":mapping,"output_marginal":marginal,
                     "cycle_outputs":cycle,"satisfies_A_to_P":mapping["A"]=="P"})
    return rows

def lifelong_examples():
    traces = {
        "retained": [[90,None,None],[88,91,None],[86,89,92]],
        "forgotten": [[90,None,None],[55,91,None],[40,52,92]],
    }
    result = {}
    for name, table in traces.items():
        average = sum(table[-1])/3
        previous_peak = [max(row[j] for row in table[:-1] if row[j] is not None) for j in range(2)]
        drops = [peak-table[-1][j] for j,peak in enumerate(previous_peak)]
        result[name] = {"accuracy_percent":table,"final_average_percent":average,
                        "old_task_drops_percentage_points":drops,
                        "mean_old_task_drop_percentage_points":sum(drops)/2}
    return result

def public_private_example():
    true = ["Pokemon","Pokemon","Digimon","Pokemon","Digimon","Digimon"]
    pred = ["Pokemon","Digimon","Digimon","Digimon","Digimon","Pokemon"]
    rows = [{"id":i+1,"answer":y,"prediction":p,"correct":y==p,
             "split":"public" if i<3 else "private"} for i,(y,p) in enumerate(zip(true,pred))]
    return {"rows":rows,"public_accuracy":sum(r["correct"] for r in rows[:3])/3,
            "private_accuracy":sum(r["correct"] for r in rows[3:])/3,
            "combined_accuracy":sum(r["correct"] for r in rows)/6}

def grade_example():
    scores = [10,10,10,10,10,9,9,9,8,8,7,6,5,4,3]
    return {"scores":scores,"top_ten":sorted(scores,reverse=True)[:10],
            "historical_2022_total":sum(sorted(scores,reverse=True)[:10]),
            "all_fifteen_sum":sum(scores)}

def make_results():
    return {"scope":"Self-authored deterministic examples, except the six-row public/private table transcribed from the 2022 Rules PDF.",
            "background":background_examples(),"unpaired":unpaired_examples(),
            "lifelong":lifelong_examples(),"public_private":public_private_example(),
            "historical_grade":grade_example()}

def draw_background(result):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11})
    fig, axes = plt.subplots(3,8,figsize=(15,6.5))
    colors = {1:"#176b98",0:"#e2ad50"}
    names = {"original":"Original","swapped":"Swapped","balanced":"Balanced"}
    for row,(name,case) in enumerate(result.items()):
        for col,sample in enumerate(case["rows"]):
            ax=axes[row,col];ax.set(xlim=(0,1),ylim=(0,1),aspect="equal")
            ax.set_facecolor(colors[sample["blue_background"]])
            if sample["shape"]=="circle":
                ax.add_patch(Circle((.5,.5),.26,facecolor="white",edgecolor="#1c2733",linewidth=1.8))
            else:
                ax.add_patch(Rectangle((.25,.25),.5,.5,facecolor="white",edgecolor="#1c2733",linewidth=1.8))
            ax.set_xticks([]);ax.set_yticks([])
            ax.set_title(f"{sample['id']}: y={sample['label']}",fontsize=10,pad=5)
            for spine in ax.spines.values():spine.set_visible(False)
        axes[row,0].set_ylabel(f"{names[name]}\nBackground: {case['background_accuracy']:.0%}\nShape: {case['shape_accuracy']:.0%}",
                               rotation=0,labelpad=74,ha="right",va="center",fontsize=11)
    fig.suptitle("Same eight shapes, three background assignments",fontsize=17,y=.98)
    fig.text(.53,.018,"Rules: blue background predicts class 1; circle predicts class 1. Class 0 is a square.",
             ha="center",fontsize=11)
    fig.subplots_adjust(left=.18,right=.99,bottom=.08,top=.90,hspace=.50,wspace=.13)
    path=FIG/"01-background-swap.png";fig.savefig(path,dpi=140);plt.close(fig)
    return path

def draw_lifelong(result):
    fig,axes=plt.subplots(1,2,figsize=(12.4,4.6))
    cmap=plt.get_cmap("Blues").copy();cmap.set_bad("#eeeeee")
    for ax,(name,case) in zip(axes,result.items()):
        data=np.array([[np.nan if x is None else x for x in row] for row in case["accuracy_percent"]])
        ax.imshow(np.ma.masked_invalid(data),vmin=0,vmax=100,cmap=cmap)
        ax.set_xticks(range(3),["Task 1","Task 2","Task 3"])
        ax.set_yticks(range(3),["After Task 1","After Task 2","After Task 3"])
        for i in range(3):
            for j in range(3):
                val=data[i,j];text="Future" if np.isnan(val) else f"{val:.0f}%"
                ax.text(j,i,text,ha="center",va="center",fontsize=15,
                        color="white" if not np.isnan(val) and val>=65 else "#233746")
        ax.set_title(("Retained" if name=="retained" else "Forgotten")+
                     f"\nFinal average: {case['final_average_percent']:.2f}%",fontsize=14)
        ax.set_xlabel(f"Old-task mean drop: {case['mean_old_task_drop_percentage_points']:.1f} percentage points",labelpad=12)
        for spine in ax.spines.values():spine.set_visible(False)
    fig.suptitle("Record old tasks after every new task",fontsize=17)
    fig.tight_layout(rect=(0,0,1,.94))
    path=FIG/"02-lifelong-accuracy.png";fig.savefig(path,dpi=140);plt.close(fig)
    return path

def main():
    OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
    results=make_results()
    paths=[draw_background(results["background"]),draw_lifelong(results["lifelong"])]
    (OUT/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    summary={"background":{k:[v["background_accuracy"],v["shape_accuracy"]] for k,v in results["background"].items()},
             "unpaired":results["unpaired"],"lifelong":results["lifelong"],
             "public_private":{k:v for k,v in results["public_private"].items() if k!="rows"},
             "grade":results["historical_grade"],"figures":[p.relative_to(ROOT).as_posix() for p in paths]}
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()
