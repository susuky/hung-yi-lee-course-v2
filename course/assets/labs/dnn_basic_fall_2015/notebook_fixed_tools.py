
"""Full tables and CSV exports for the 28 editable Basic DNN examples."""
from pathlib import Path
from copy import deepcopy
from html import escape
import json
import numpy as np
import pandas as pd
from IPython.display import HTML, Image, display
import basic_examples

LAB = Path(__file__).resolve().parent
TITLES = {
1:"像素、展平與 one-hot",2:"單一 sigmoid 的每個乘積",3:"十個獨立 sigmoid 與 argmax",
4:"XOR 的四個點與候選直線",5:"原課 XNOR 電路",6:"九參數 XOR 的完整前向",
7:"3→2→3→2 的全部前向步驟",8:"逐筆與矩陣 batch",9:"完整參數向量",
10:"未平方 L2 與平方誤差",11:"四個候選函數的 argmin",12:"移除活化後的仿射合成",
13:"正弦 Taylor 每項與餘項界",14:"可微但不等於 Taylor 級數的例子",
15:"二次曲面、梯度與信賴圓",16:"步長與實際成本",17:"駐點與鞍點",
18:"原課二十點的最小平方解",19:"三個學習率的完整軌跡",20:"逐筆 SGD 的全部更新",
21:"Mini-batch 與最後短批",22:"初始化的九參數梯度與對稱性",23:"依 validation 選 checkpoint",
24:"零補值平移的全部像素",25:"LeCun 兩權重曲面與 Hessian",
26:"隱藏單元置換與參數中點",27:"分散式二元特徵",28:"Newton 與 saddle-free 步驟"}
NOTES = {
1:"class_order 決定 one-hot 的欄位；數字 0 在本例最後一欄。像素索引採 row-major。",
2:"先逐項相乘，再加 bias；增廣輸入的最後一格固定為 1。",
3:"這十個輸出是獨立 sigmoid。argmax 依給定類別順序處理精確同分。",
4:"正、負類的仿射特徵和相等；表格逐一代入四條候選直線。",
5:"原課 AND/NOT/OR 電路輸出 XNOR。XOR 欄是其補數。",
6:"W 為輸出×輸入；完整列出 hidden 的兩組加權項，再計算輸出。",
7:"每筆輸入都保留 products、z、activation，三層依序接起來。",
8:"X 在 data 以樣本×特徵保存；矩陣式 W Xᵀ+b 以欄表示樣本。",
9:"先按每層 W 的列順序，再列 bias；全部 25 個新增網路參數在表中。",
10:"原課成本是平均未平方 L2。本組同時計算平方 L2，並列兩種輸出梯度。",
11:"本組 scalar L2 等於絕對誤差；先算每筆殘差，再對三筆取平均。",
12:"逐層合成 W 與 b；直接仿射結果和移除 sigmoid 的前向結果一致。",
13:"每列保留所有 Taylor 項。Lagrange 餘項使用 sin/cos 導數絕對值≤1 的界。",
14:"在 0 的所有導數皆為 0；非零位置的函數值直接由 exp(−1/x²) 計算。",
15:"固定 radius 的負梯度步最小化一階模型；exact_ball_delta 最小化原二次成本。",
16:"表格同時列一階預測與二階餘項，兩者相加得到實際更新後成本。",
17:"四次函數的駐點與二維鞍點分開計算；每次更新都保留完整位置與梯度。",
18:"二十筆 x/y 沿原課。此重算明定 mean squared error，列出 normal equations 與 Hessian。",
19:"預設完整保存 80、3000、300 次更新，含 step 0。發散成本以科學記號與對數軸呈現。",
20:"等機率單筆梯度的期望取在同一個 θ；循序更新則每筆重新計算當下梯度。",
21:"每次更新平均當批實際筆數。預設 B=6 的末批只有 2 筆。",
22:"zero、identical_nonzero、random 三組都列完整初值與每一步九個梯度。",
23:"依 validation_loss、epoch、seed 排序；test_accuracy 在選定後報告。",
24:"先補零，再搬動原像素；跨出邊界的像素被裁掉，表中保留墨跡總數。",
25:"y=tanh(w1 tanh(w0 x))，loss=(y−target)²。Hessian 分成 Gauss–Newton 與殘差項。",
26:"交換 hidden 單元連同輸出權重保持函數；兩組參數之間的線性插值也完整重算。",
27:"列舉所有 2^3 種二元組合，線性輸出用三個權重與一個 bias。",
28:"H 的特徵值取絕對值後求解 saddle-free 步；與梯度下降、Newton 同起點比較。"
}

def load_data(overrides=None):
    data=json.loads((LAB/"data.json").read_text(encoding="utf8"))
    for key,updates in (overrides or {}).items():
        key=str(key)
        data["groups"][key].update(deepcopy(updates))
        data["groups"][key]["origin"] += "；此 Notebook 已依 OVERRIDES 修改本組輸入。"
    return data

def run(data, output_dir):
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    result=basic_examples.run(data)
    for name,obj in [("data.json",data),("results.json",result)]:
        (output_dir/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")
    return result

def native(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {str(k):native(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [native(v) for v in x]
    return x

def cell(x):
    x=native(x)
    if isinstance(x,(list,dict)):return json.dumps(x,ensure_ascii=False,separators=(",",":"),allow_nan=False)
    return x

def scalar(x):return not isinstance(x,(list,dict,np.ndarray))

def flatten_record(obj,prefix=""):
    if not isinstance(obj,dict):return {prefix or "value":cell(obj)}
    row={}
    for k,v in obj.items():
        key=f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v,dict):row.update(flatten_record(v,key))
        else:row[key]=cell(v)
    return row

def tables(obj,path):
    """Keep traces as full row tables; nested numeric arrays remain valid JSON cells."""
    if isinstance(obj,dict):
        flat=[{"field":k,"value":cell(v)} for k,v in obj.items() if scalar(v)]
        if flat:yield path,pd.DataFrame(flat)
        for k,v in obj.items():
            if not scalar(v):yield from tables(v,path+"."+k)
    elif isinstance(obj,list):
        if not obj:
            yield path,pd.DataFrame({"value":[]});return
        if all(isinstance(v,dict) for v in obj):
            if any(any(k in v for k in ("trace","events","rows","orders")) for v in obj):
                for i,v in enumerate(obj):yield from tables(v,f"{path}[{i}]")
            else:
                frame=pd.DataFrame([flatten_record(v) for v in obj])
                frame.insert(0,"record",range(len(frame)))
                yield path,frame
        else:
            try:a=np.asarray(obj)
            except ValueError:a=np.asarray(obj,dtype=object)
            if a.dtype!=object and a.ndim>=2:
                shape=a.shape;flat=a.reshape((-1,shape[-1]))
                indices=list(np.ndindex(shape[:-1]))
                rows=[{**{f"i{k}":int(v) for k,v in enumerate(index)},**{f"v{j}":cell(value) for j,value in enumerate(row)}} for index,row in zip(indices,flat)]
                yield path+" [shape="+",".join(map(str,shape))+"]",pd.DataFrame(rows)
            elif all(scalar(v) for v in obj):
                yield path,pd.DataFrame({"index":range(len(obj)),"value":[cell(v) for v in obj]})
            else:
                for i,v in enumerate(obj):yield from tables(v,f"{path}[{i}]")
    else:
        yield path,pd.DataFrame([{"value":cell(obj)}])

def slug(text):
    import re
    return re.sub(r"[^A-Za-z0-9_-]+","-",text).strip("-")

def export_all(results,output_dir):
    output_dir=Path(output_dir);folder=output_dir/"csv";folder.mkdir(parents=True,exist_ok=True)
    entries=[]
    for key,group in results["groups"].items():
        for role in ("inputs","outputs"):
            for n,(path,frame) in enumerate(tables(group[role],role)):
                filename=f"{int(key):02d}-{role}-{n:02d}-{slug(path)}.csv"
                frame.to_csv(folder/filename,index=False,encoding="utf-8",float_format="%.17g")
                entries.append({"group":int(key),"role":role,"field":path,"csv":"csv/"+filename,"rows":len(frame),"columns":list(frame.columns)})
    (output_dir/"table-manifest.json").write_text(json.dumps(entries,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    return entries

def show_frame(frame,title):
    pd.set_option("display.max_colwidth",None)
    display(HTML("<h4>"+escape(title)+"</h4><div style='overflow:auto;max-width:100%'>"+
                 frame.to_html(index=False,max_rows=None,max_cols=None,escape=True,float_format=lambda x:format(x,".17g"))+"</div>"))

def show_group(results,key,output_dir):
    key=str(key);g=results["groups"][key]
    display(HTML(f"<h3>{int(key):02d}　{escape(TITLES[int(key)])}</h3><p>{escape(NOTES[int(key)])}</p>"))
    for role in ("inputs","outputs"):
        display(HTML("<h4>"+("完整輸入" if role=="inputs" else "全部計算結果")+"</h4>"))
        for title,frame in tables(g[role],role):show_frame(frame,title)
    manifest=json.loads((Path(output_dir)/"table-manifest.json").read_text(encoding="utf8"))
    links=[e for e in manifest if e["group"]==int(key)]
    import os
    display(HTML("<p>本組 CSV："+ " · ".join(f'<a href="{escape(Path(os.path.relpath(Path(output_dir)/e["csv"],Path.cwd())).as_posix())}">{escape(Path(e["csv"]).name)}</a>' for e in links)+"</p>"))

def show_figures(manifest,output_dir,after_group):
    for item in manifest:
        if item["after_group"]==int(after_group):
            display(Image(filename=str(Path(output_dir)/item["path"])))
            display(HTML("<p>"+escape(item["caption"])+"</p>"))

def overview(results):
    rows=[]
    for key,g in results["groups"].items():
        rows.append({"group":int(key),"title":TITLES[int(key)],"origin":g["inputs"]["origin"],"outputs":"、".join(g["outputs"])})
    show_frame(pd.DataFrame(rows),"28 組計算與完整輸出欄位")
