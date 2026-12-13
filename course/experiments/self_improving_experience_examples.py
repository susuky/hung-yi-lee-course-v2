"""Executable harness evolution: actual PDF tables, finite candidate search and fast state.

Run with .venv/Scripts/python.exe experiments/self_improving_experience_examples.py.
The five candidate policies are supplied explicitly. Development scores come from
rendered PDF geometry/text; four held-out tasks are opened only after selection.
"""
from pathlib import Path
from dataclasses import dataclass,asdict
import hashlib
import json
import math
import time
import fitz
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/self-improving-experience"
FIG=ROOT/"assets/figures/self-improving-experience"
FONT=11.
PADDING=12.
MARGIN=36.
PAGE={"portrait":(595.,842.),"landscape":(842.,595.)}
POLICIES=["portrait","landscape","shrink","column_count","measured_split"]

@dataclass
class Task:
    id:str
    headers:list
    rows:list
    require_portrait:bool=False
    min_font:float=10.

def make_task(name,n,kind,portrait=False):
    suffix={"short":"x","medium":"Net_Total","wide":"Balance_Amount",
            "verywide":"International_Account_Balance_Amount"}[kind]
    headers=["id"]+[f"C{i}_{suffix}" for i in range(1,n)]
    rows=[[name+f"_R{r}"]+[name+f"_R{r}C{c}" for c in range(1,n)] for r in range(1,4)]
    return Task(name,headers,rows,portrait)

def tasks():
    dev=[make_task("D01",4,"short",True),make_task("D02",8,"short",True),
         make_task("D03",5,"medium"),make_task("D04",6,"wide"),
         make_task("D05",8,"wide"),make_task("D06",6,"wide",True),
         make_task("D07",3,"wide",True),make_task("D08",9,"medium")]
    heldout=[make_task("H01",7,"short",True),make_task("H02",5,"wide"),
             make_task("H03",10,"wide",True),make_task("H04",4,"verywide")]
    return dev,heldout

def widths(task,font):
    columns=list(zip(task.headers,*task.rows))
    return [max(fitz.get_text_length(text,fontname="helv",fontsize=font)
                for text in col)+PADDING for col in columns]

def split_columns(ws,available):
    groups=[];current=[0];used=ws[0]
    for i in range(1,len(ws)):
        if ws[0]+ws[i]>available+1e-9:
            raise ValueError("A single column needs text wrapping before horizontal splitting.")
        if used+ws[i]>available and len(current)>1:
            groups.append(current);current=[0];used=ws[0]
        current.append(i);used+=ws[i]
    groups.append(current)
    return groups

def plan(task,policy):
    font=FONT;orientation="portrait";ws=widths(task,font)
    avail={k:v[0]-2*MARGIN for k,v in PAGE.items()}
    if policy=="landscape":orientation="landscape"
    elif policy=="shrink":
        if sum(ws)>avail["portrait"]:
            units=sum(widths(task,1.))-len(ws)*PADDING
            font=max(3.,(avail["portrait"]-len(ws)*PADDING)/units)
            ws=widths(task,font)
    elif policy=="column_count":
        orientation="landscape" if len(ws)>=7 else "portrait"
    elif policy=="measured_split":
        if sum(ws)<=avail["portrait"]:
            orientation="portrait"
        elif not task.require_portrait:
            orientation="landscape"
        if sum(ws)>avail[orientation]:
            return {"orientation":orientation,"font":font,"widths":ws,
                    "groups":split_columns(ws,avail[orientation])}
    elif policy!="portrait":raise ValueError(policy)
    return {"orientation":orientation,"font":font,"widths":ws,
            "groups":[list(range(len(ws)))]}

def render_and_evaluate(task,policy):
    spec=plan(task,policy)
    path=OUT/"pdfs"/(task.id+"-"+policy+".pdf")
    doc=fitz.open()
    for number,cols in enumerate(spec["groups"],1):
        width,height=PAGE[spec["orientation"]]
        page=doc.new_page(width=width,height=height)
        page.insert_text((MARGIN,27),f"{task.id} | {policy} | part {number}",
                         fontname="helv",fontsize=10,color=(.18,.22,.28))
        y=54.
        for row_index,row in enumerate([task.headers]+task.rows):
            x=MARGIN
            for col in cols:
                w=spec["widths"][col]
                rect=fitz.Rect(x,y,x+w,y+26)
                page.draw_rect(rect,color=(.35,.43,.5),width=.5,
                               fill=(.9,.95,.97) if row_index==0 else (1,1,1))
                page.insert_text((x+PADDING/2,y+17),row[col],fontname="helv",
                                 fontsize=spec["font"],color=(.08,.12,.18))
                x+=w
            y+=26
    doc.save(path,garbage=4,deflate=True);doc.close()
    # Read the saved artifact. Bounds come from the PDF's vector rectangles,
    # text presence and font size come from its extracted spans.
    doc=fitz.open(path);text_set=set();bounds_ok=True;orientation_ok=True
    font_sizes=[];rectangles=0;headers_per_page=[];row_ids_per_page=[]
    expected=[text for row in task.rows for text in row]+task.headers
    expected_set=set(expected);expected_row_ids={row[0] for row in task.rows}
    for page in doc:
        orientation_ok &= (not task.require_portrait or page.rect.height>page.rect.width)
        for drawing in page.get_drawings():
            rect=drawing["rect"];rectangles+=1
            bounds_ok &= rect.x0>=MARGIN-.01 and rect.x1<=page.rect.width-MARGIN+.01
            bounds_ok &= rect.y0>=36-.01 and rect.y1<=page.rect.height-MARGIN+.01
        spans=[span for block in page.get_text("dict")["blocks"]
               for line in block.get("lines",[]) for span in line.get("spans",[])]
        page_text={span["text"] for span in spans}
        text_set.update(page_text)
        font_sizes.extend(span["size"] for span in spans if span["text"] in expected_set)
        # The first table row occupies y=[54,80). Sort actual text coordinates,
        # so omitted, reordered or clipped headers affect the evaluation.
        header_spans=[span for span in spans
                      if 54 <= (span["bbox"][1]+span["bbox"][3])/2 < 80]
        header_spans.sort(key=lambda span:span["bbox"][0])
        headers_per_page.append([span["text"] for span in header_spans])
        row_ids_per_page.append(sorted(expected_row_ids & page_text))
    missing=[text for text in expected if text not in text_set]
    repeated_id_ok=all(headers and headers[0]=="id" and headers.count("id")==1
                       for headers in headers_per_page)
    repeated_id_ok &= all(set(ids)==expected_row_ids for ids in row_ids_per_page)
    actual_order=[name for headers in headers_per_page for name in headers if name!="id"]
    order_ok=actual_order==task.headers[1:]
    font_ok=bool(font_sizes) and min(font_sizes)>=task.min_font-1e-5
    conditions={"bounds":bool(bounds_ok),"orientation":bool(orientation_ok),
                "font_size":font_ok,"content":not missing,"column_order":order_ok,
                "repeated_id":bool(repeated_id_ok)}
    result={"task_id":task.id,"policy":policy,"score":int(all(conditions.values())),
            "conditions":conditions,"missing_text":missing,"pages":len(doc),
            "font":spec["font"],"orientation":spec["orientation"],
            "column_widths":spec["widths"],"total_width":sum(spec["widths"]),
            "groups":spec["groups"],"vector_rectangles":rectangles,
            "headers_read_from_pdf":headers_per_page,"row_ids_read_from_pdf":row_ids_per_page,
            "pdf":path.relative_to(ROOT).as_posix(),
            "pdf_sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
    doc.close()
    return result

def per_instance_archive(scores,names):
    matrix=np.array([[row["score"] for row in scores[name]] for name in names])
    maxima=matrix.max(axis=0)
    eligible=[i for i in range(len(names)) if np.any(matrix[i]==maxima)]
    keep=[i for i in eligible if not any(
        np.all(matrix[j]>=matrix[i]) and np.any(matrix[j]>matrix[i])
        for j in eligible if j!=i)]
    retained=matrix[keep];best=retained.max(axis=0)
    mass=(retained==best).sum(axis=1)
    return {"dimensions":[r["task_id"] for r in scores[names[0]]],
            "score_matrix":matrix.tolist(),"retained":[names[i] for i in keep],
            "best_instance_counts":dict(zip([names[i] for i in keep],mass.tolist())),
            "sampling_probability":dict(zip([names[i] for i in keep],(mass/mass.sum()).tolist()))}

def fast_memory():
    def update(W,k,v,eta):
        return W-eta*np.outer(W@k-v,k)
    zero=np.zeros((2,2));k1=np.array([1.,0.]);k2=np.array([0.,1.])
    v1=np.array([1.,2.]);v2=np.array([-1.,3.]);v3=np.array([4.,-2.])
    W1=update(zero,k1,v1,1.);W2=update(W1,k2,v2,1.)
    collision=update(W2,k1,v3,1.);partial=update(W2,k1,v3,.25)
    loss=lambda pred,target:float(.5*np.sum((pred-target)**2))
    return {"loss":"0.5 * ||W k - v||^2","initial":zero.tolist(),
            "first":{"key":k1.tolist(),"value":v1.tolist(),"W":W1.tolist()},
            "orthogonal_second":{"key":k2.tolist(),"value":v2.tolist(),"W":W2.tolist(),
                                 "first_read":(W2@k1).tolist(),"second_read":(W2@k2).tolist()},
            "collision":{"new_value":v3.tolist(),"W":collision.tolist(),
                         "old_value_loss":loss(collision@k1,v1),
                         "new_value_loss":loss(collision@k1,v3)},
            "partial_collision":{"eta":.25,"W":partial.tolist(),
                                 "old_value_loss":loss(partial@k1,v1),
                                 "new_value_loss":loss(partial@k1,v3)}}

def mutual_information(channel,p_action=.5):
    channel=np.asarray(channel,dtype=float)
    pa=np.array([p_action,1-p_action])
    joint=pa[:,None]*channel;py=joint.sum(axis=0);value=0.
    for a in range(2):
        for y in range(2):
            if joint[a,y]>0:
                value+=joint[a,y]*math.log2(joint[a,y]/(pa[a]*py[y]))
    return float(value),joint,py

def intrinsic_examples():
    channels={"controllable":[[1.,0.],[0.,1.]],
              "constant":[[1.,0.],[1.,0.]],
              "random_independent":[[.5,.5],[.5,.5]]}
    rows={}
    for name,channel in channels.items():
        mi,joint,py=mutual_information(channel)
        grid=np.linspace(0,1,1001)
        values=[mutual_information(channel,p)[0] for p in grid]
        rows[name]={"channel":channel,"uniform_joint":joint.tolist(),
                    "output_probability":py.tolist(),"uniform_mutual_information_bits":mi,
                    "capacity_grid_bits":max(values)}
    learnable=0.;noise=0.;history=[]
    for step in range(5):
        history.append({"step":step,"learnable_prediction":learnable,
                        "learnable_squared_error":(learnable-1.)**2,
                        "noise_prediction":noise,
                        "noise_expected_squared_error":.5*(noise-1)**2+.5*(noise+1)**2})
        # Gradient of half the expected squared error; expectation is exact.
        learnable-=.5*(learnable-1.)
        noise-=.5*(.5*(noise-1)+.5*(noise+1))
    return {"one_step_channels":rows,"prediction_history":history}

def main():
    started=time.perf_counter();(OUT/"pdfs").mkdir(parents=True,exist_ok=True)
    FIG.mkdir(parents=True,exist_ok=True)
    dev,heldout=tasks()
    scores={name:[render_and_evaluate(task,name) for task in dev] for name in POLICIES}
    means={name:float(np.mean([r["score"] for r in rows])) for name,rows in scores.items()}
    # Held-out tasks have not been rendered or scored at this point.
    selected=max(POLICIES,key=lambda name:(means[name],-sum(r["pages"] for r in scores[name])))
    selection={"selected":selected,"development_means":means,"selection_uses":"development only",
               "tie_break":"fewer rendered pages, then earlier supplied candidate"}
    test={name:[render_and_evaluate(task,name) for task in heldout]
          for name in dict.fromkeys(["portrait",selected])}
    archive=per_instance_archive(scores,POLICIES[:-1])
    old_ids=["D01","D02","D06","D07"];new_ids=["D04","D05","D08"]
    lineage=[]
    for name in ["portrait","landscape","measured_split"]:
        row={r["task_id"]:r for r in scores[name]}
        lineage.append({"policy":name,
                        "old_group_score":float(np.mean([row[x]["score"] for x in old_ids])),
                        "new_group_score":float(np.mean([row[x]["score"] for x in new_ids]))})
    memory=fast_memory();intrinsic=intrinsic_examples()
    checks=[]
    def check(name,condition):
        checks.append({"name":name,"passed":bool(condition)})
        if not condition:raise AssertionError(name)
    check("task IDs are disjoint",not ({x.id for x in dev}&{x.id for x in heldout}))
    check("eight development and four held-out tasks",len(dev)==8 and len(heldout)==4)
    check("measured policy passes every development task",means["measured_split"]==1)
    check("selected policy is measured split",selected=="measured_split")
    check("selected policy passes all held-out tasks",all(x["score"]==1 for x in test[selected]))
    check("baseline fails at least one development case",means["portrait"]<1)
    check("landscape loses portrait-only old tasks",lineage[1]["old_group_score"]<lineage[0]["old_group_score"])
    check("merged conditional policy preserves old and solves new",lineage[-1]["old_group_score"]==lineage[-1]["new_group_score"]==1)
    check("archive sampling probabilities sum to one",abs(sum(archive["sampling_probability"].values())-1)<1e-12)
    for row in scores["measured_split"]+test[selected]:
        check("measured "+row["task_id"]+" keeps font and geometry",row["font"]==11 and row["conditions"]["bounds"])
    check("orthogonal key preserves previous value",memory["orthogonal_second"]["first_read"]==[1.,2.])
    check("aligned key has old-value loss 12.5",memory["collision"]["old_value_loss"]==12.5)
    check("partial write has old-value loss .78125",memory["partial_collision"]["old_value_loss"]==.78125)
    for name,expected in [("controllable",1.),("constant",0.),("random_independent",0.)]:
        check(name+" channel capacity",abs(intrinsic["one_step_channels"][name]["capacity_grid_bits"]-expected)<1e-12)
    check("random target expected error remains one",all(r["noise_expected_squared_error"]==1 for r in intrinsic["prediction_history"]))
    check("learnable target squared error falls by factor four",
          all(abs(r["learnable_squared_error"]-4.**(-r["step"]))<1e-12 for r in intrinsic["prediction_history"]))
    result={"task_definition":{"font":FONT,"minimum_font":10,"padding_per_column":PADDING,
                               "page_points":PAGE,"margins":MARGIN,"rows_per_task":3},
            "development_tasks":[asdict(x) for x in dev],"heldout_tasks":[asdict(x) for x in heldout],
            "development_scores":scores,"selection":selection,"heldout_scores":test,
            "evaluation_calls":{"development":len(dev)*len(POLICIES),"heldout_after_selection":len(heldout)*len(test)},
            "archive_before_measured_candidate":archive,"lineage":{"old_ids":old_ids,"new_ids":new_ids,"rows":lineage},
            "memory_rule":{"trigger":"measured column width exceeds portrait content width",
                           "action":"landscape if allowed; split with repeated ID when still too wide",
                           "preserve":["minimum 10 pt text","portrait-only constraint","all columns and row IDs"]},
            "fast_weight_memory":memory,"intrinsic_motivation":intrinsic,
            "checks":checks,"all_passed":all(x["passed"] for x in checks),
            "elapsed_seconds_before_plots":time.perf_counter()-started}
    (OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10})
    fig,axes=plt.subplots(1,2,figsize=(11.5,4),gridspec_kw={"width_ratios":[2.2,1]})
    matrix=np.array([[r["score"] for r in scores[name]] for name in POLICIES])
    axes[0].imshow(matrix,cmap="Blues",vmin=0,vmax=1,aspect="auto")
    axes[0].set_xticks(range(8),[x.id for x in dev]);axes[0].set_yticks(range(5),POLICIES)
    axes[0].set_title("Actual PDF checks on eight development tasks")
    for i in range(5):
        for j in range(8):axes[0].text(j,i,str(matrix[i,j]),ha="center",va="center",color="white" if matrix[i,j] else "black")
    names=list(test);values=[np.mean([r["score"] for r in test[name]]) for name in names]
    axes[1].bar(range(len(names)),values,color=["#8498a6","#1d796e"])
    axes[1].set_xticks(range(len(names)),["Initial","Selected"]);axes[1].set_ylim(0,1.12)
    axes[1].set_ylabel("Pass fraction");axes[1].set_title("Four held-out tasks")
    for i,value in enumerate(values):axes[1].text(i,value+.025,f"{value:.0%}",ha="center")
    fig.tight_layout()
    for ext in ["svg","png"]:fig.savefig(FIG/("pdf-harness-scores."+ext),dpi=160)
    plt.close(fig)
    for policy in ["portrait","measured_split"]:
        doc=fitz.open(OUT/"pdfs"/("D04-"+policy+".pdf"))
        doc[0].get_pixmap(matrix=fitz.Matrix(1.5,1.5),alpha=False).save(FIG/("table-"+policy+".png"))
        doc.close()
    fig,axes=plt.subplots(1,2,figsize=(10.5,3.7))
    hist=intrinsic["prediction_history"]
    axes[0].plot([r["step"] for r in hist],[r["learnable_squared_error"] for r in hist],"o-",label="Predictable target")
    axes[0].plot([r["step"] for r in hist],[r["noise_expected_squared_error"] for r in hist],"s--",label="Independent random target")
    axes[0].set(xlabel="Expected-gradient updates",ylabel="Expected squared prediction error",ylim=(-.03,1.1))
    axes[0].legend(fontsize=9)
    names=["controllable","constant","random_independent"]
    values=[intrinsic["one_step_channels"][x]["uniform_mutual_information_bits"] for x in names]
    axes[1].bar(range(3),values,color=["#1d796e","#98a2ae","#c3a46e"])
    axes[1].set_xticks(range(3),["Action chooses\noutcome","Always same\noutcome","Random,\naction-independent"])
    axes[1].set(ylabel="I(Action; Outcome), bits",ylim=(0,1.15))
    for i,v in enumerate(values):axes[1].text(i,v+.03,str(int(v)),ha="center")
    fig.tight_layout()
    for ext in ["svg","png"]:fig.savefig(FIG/("curiosity-and-control."+ext),dpi=160)
    plt.close(fig)
    print(json.dumps({"selected":selected,"development_means":means,
                      "heldout_means":{name:float(np.mean([r["score"] for r in rows])) for name,rows in test.items()},
                      "checks":len(checks),"all_passed":True,
                      "elapsed_seconds":time.perf_counter()-started}))
if __name__=="__main__":
    main()
