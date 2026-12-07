"""Complete tables and CSV exports for the HW3 notebook."""
from pathlib import Path
import json,html,os,re
import numpy as np
import pandas as pd
from IPython.display import display,HTML,Image,Markdown
import hw3_core as C
LAB=Path(__file__).resolve().parent
ROOT=LAB.parents[2]
def plain(x):return C.jsonable(x)
def read(path):return json.loads(Path(path).read_text(encoding="utf-8"))
def safe(name):return re.sub(r"[^A-Za-z0-9_.-]+","-",name).strip("-")
def cell(x):
    if isinstance(x,(dict,list,tuple,np.ndarray)):return json.dumps(plain(x),ensure_ascii=False,separators=(",",":"))
    return plain(x)
class Tables:
    def __init__(self,out,notebook_dir=None):
        self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True)
        self.notebook_dir=Path(notebook_dir or ROOT/"notebooks")
        self.entries=[]
    def show(self,name,rows,columns=None,title=None,show=True):
        if isinstance(rows,pd.DataFrame):df=rows.copy()
        else:df=pd.DataFrame(rows,columns=columns)
        for c in df.columns:
            if df[c].dtype=="object":df[c]=df[c].map(cell)
        filename=safe(name)+".csv";path=self.out/filename
        df.to_csv(path,index=False,float_format="%.17g")
        href=Path(os.path.relpath(path,self.notebook_dir)).as_posix()
        entry=dict(name=name,title=title or name,filename=filename,rows=len(df),columns=list(map(str,df.columns)),path=str(path),href=href)
        self.entries.append(entry)
        if show:
            heading="<p><strong>"+html.escape(title or name)+"</strong> · "+str(len(df))+" 列 · "+'<a href="'+html.escape(href)+'">完整 CSV</a></p>'
            body=df.to_html(index=False,escape=True,float_format=lambda x:f"{x:.10g}",max_rows=None,max_cols=None,border=0)
            if len(df)>40:body="<details><summary>展開全部 "+str(len(df))+" 列</summary>"+body+"</details>"
            display(HTML(heading+body))
        return df
    def tree(self,name,value,show=True):
        value=plain(value)
        if isinstance(value,dict):
            scalars=[(k,v) for k,v in value.items() if not isinstance(v,(dict,list))]
            if scalars:self.show(name+"-scalars",scalars,["field","value"],title=name,show=show)
            for k,v in value.items():
                if isinstance(v,(dict,list)):self.tree(name+"-"+k,v,show)
        elif isinstance(value,list):
            if not value:
                self.show(name,[],["index","value"],show=show);return
            if all(isinstance(v,dict) for v in value):
                if all(all(not isinstance(x,dict) for x in v.values()) for v in value):
                    self.show(name,value,show=show)
                else:
                    for i,v in enumerate(value):self.tree(name+f"-{i:03d}",v,show)
                return
            try:a=np.asarray(value)
            except ValueError:a=np.asarray(value,dtype=object)
            if a.ndim==1:self.show(name,[(i,v) for i,v in enumerate(value)],["index","value"],show=show)
            elif a.ndim==2:self.show(name,[(i,*v) for i,v in enumerate(a.tolist())],["row"]+[f"c{j}" for j in range(a.shape[1])],show=show)
            else:self.show(name,[(*ix,a[ix]) for ix in np.ndindex(a.shape)],[f"i{j}" for j in range(a.ndim)]+["value"],show=show)
        else:self.show(name,[("value",value)],["field","value"],show=show)
    def manifest(self):
        path=self.out/"manifest.json"
        path.write_text(json.dumps(self.entries,ensure_ascii=False,indent=2),encoding="utf-8")
        display(HTML("<p>已輸出 "+str(len(self.entries))+" 個完整 CSV；<a href='"+Path(os.path.relpath(path,self.notebook_dir)).as_posix()+"'>欄位與路徑索引</a>。</p>"))
        return self.entries
def show_group(tables,result,n):
    g=result["groups"][n-1]
    display(Markdown("### "+g["id"]+"．"+g["title"]))
    tables.tree("g"+g["id"]+"-inputs",g["inputs"])
    tables.tree("g"+g["id"]+"-outputs",g["outputs"])
def show_figures(manifest,output_dir,numbers):
    for row in manifest:
        if row["number"] in numbers:
            display(Image(filename=str(Path(output_dir)/row["filename"])))
            display(Markdown("**"+row["title"]+"**  \n"+row["caption"]))
def training_inputs(tables,training_dir):
    p=Path(training_dir);cfg=read(p/"config.json");raw=read(p/"data.json");effective=read(p/"effective-data.json")
    tables.tree("training-config",cfg)
    tables.tree("training-original-data",raw)
    tables.tree("training-effective-data",effective)
    tables.tree("training-hmm-counts",read(p/"hmm/counts.json"))
    tables.tree("training-hmm-model",read(p/"hmm/estimated-model.json"))
def training_qp(tables,training_dir):
    p=Path(training_dir);r=read(p/"results.json")
    tables.tree("training-all-constraints",read(p/"ssvm-constraints.json"))
    for m in r["models"]:
        if m["kind"]=="ssvm":
            tables.tree(m["name"]+"-qp",read(p/m["name"]/"qp.json"))
            tables.tree(m["name"]+"-model",read(p/m["name"]/"optimal-model.json"))
def training_updates(tables,training_dir):
    p=Path(training_dir);r=read(p/"results.json")
    for m in r["models"]:
        if m["kind"]!="crf":continue
        name=m["name"];d=p/name
        tables.tree(name+"-first",read(d/"first-update.json"))
        with np.load(d/"trace.npz") as z:
            cols=["step","coordinate","theta_before","data_gradient","gradient","theta_after"]
            rows=[(int(z["step"][s]),j,z["before"][s,j],z["data_gradient"][s,j],z["gradient"][s,j],z["after"][s,j]) for s in range(len(z["step"])) for j in range(z["before"].shape[1])]
            tables.show(name+"-every-update",rows,cols,title=name+"：每一步、每個參數")
            for k in ["mean_nll","regularizer","objective","per_sequence_nll","logZ","expected_features","probabilities"]:
                tables.tree(name+"-allsteps-"+k,z[k],show=False)
        with np.load(d/"checkpoints.npz") as z:
            tables.show(name+"-checkpoint-weights",[(int(s),*w) for s,w in zip(z["steps"],z["weights"])],["step"]+[f"w{j}" for j in range(z["weights"].shape[1])])
        tables.tree(name+"-history",read(d/"history.json"))
        for stage in ["initial","best","last"]:tables.tree(name+"-"+stage+"-model",read(d/(stage+"-model.json")))
    display(Markdown("全部步數的 NLL、log Z、期望特徵與路徑機率另逐項匯出完整 CSV，下載入口列在最後索引；本格展開每次參數更新、全部 checkpoint 與第一步的全部候選。"))
def training_results(tables,training_dir,probe_utterance=2):
    p=Path(training_dir);r=read(p/"results.json")
    tables.tree("training-result-summary",r)
    summary=[];details=[]
    for m in r["models"]:
        for stage in m["stages"]:
            for split in ["train","validation","test"]:
                ev=read(p/m["name"]/"evaluations"/(stage+"-"+split+".json"))
                summary.append(dict(model=m["name"],stage=stage,split=split,**ev["metrics"]))
                for e in ev["utterances"]:
                    details.append(dict(model=m["name"],stage=stage,split=split,id=e["id"],gold=e["gold"],prediction=e["prediction"],gold_string=e["gold_pipeline"]["submission"],prediction_string=e["prediction_pipeline"]["submission"],distance=e["edit"]["distance"],frame_errors=e["frame_errors"],nll=e["nll"]))
                # Complete candidate scores, marginals, and edit traces remain downloadable.
                tables.tree(m["name"]+"-"+stage+"-"+split+"-all",ev,show=False)
    tables.show("all-model-stage-split-metrics",summary)
    tables.show("all-utterance-decisions",details)
    for m in r["selected_models"]:
        ev=read(p/m["name"]/"evaluations"/(m["stage"]+"-test.json"))
        e=ev["utterances"][int(probe_utterance)]
        tables.tree(m["name"]+"-selected-test-probe",e)
    return r
def csv_index(tables):
    # Build the download view before adding the index file itself.
    rows=[dict(title=e["title"],rows=e["rows"],columns=e["columns"],file=e["filename"]) for e in tables.entries]
    tables.show("all-csv-files",rows,title="全部 CSV 與欄位")
    tables.manifest()
    links="".join("<li><a href='"+html.escape(e["href"])+"'>"+html.escape(e["filename"])+"</a> · "+str(e["rows"])+" 列</li>" for e in tables.entries)
    display(HTML("<details><summary>下載每個完整 CSV</summary><ul>"+links+"</ul></details>"))
