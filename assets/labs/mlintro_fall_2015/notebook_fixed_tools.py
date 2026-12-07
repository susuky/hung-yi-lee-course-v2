"""Display and export the complete fixed examples for the 2015 fall introduction."""
from pathlib import Path
import json, re, os, html, copy
import numpy as np
import pandas as pd
from IPython.display import display, HTML, Markdown, Image
from intro_examples import run, plain
LAB=Path(__file__).resolve().parent
ROOT=LAB.parents[2]

def configure_display():
    pd.set_option('display.max_rows',None)
    pd.set_option('display.max_columns',None)
    pd.set_option('display.max_colwidth',None)
    pd.set_option('display.width',200)
    pd.set_option('display.float_format',lambda x:format(x,'.10g'))

def build(data,output):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    result=run(copy.deepcopy(data))
    for name,value in [('data.json',data),('results.json',result)]:
        (out/name).write_text(json.dumps(plain(value),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return result

def leaves(value,prefix=''):
    value=plain(value)
    if isinstance(value,dict):
        for key,item in value.items():yield from leaves(item,prefix+'/'+str(key))
    elif isinstance(value,list):
        for index,item in enumerate(value):yield from leaves(item,prefix+'/'+str(index))
    else:yield {'path':prefix or '/', 'value':value}

def scalar(value):return not isinstance(value,(dict,list,tuple,np.ndarray))
def cell(value):
    value=plain(value)
    return json.dumps(value,ensure_ascii=False,separators=(',',':')) if isinstance(value,(dict,list)) else value

def tables(value,path):
    value=plain(value)
    if isinstance(value,dict):
        simple=[{'name':k,'value':v} for k,v in value.items() if scalar(v)]
        if simple:yield path,pd.DataFrame(simple)
        for key,item in value.items():
            if not scalar(item):yield from tables(item,path+'/'+key)
    elif isinstance(value,list):
        if not value:
            yield path,pd.DataFrame({'item':[],'value':[]})
        elif all(scalar(v) for v in value):
            yield path,pd.DataFrame({'index':list(range(len(value))),'value':value})
        elif all(isinstance(v,dict) for v in value):
            keys=list(dict.fromkeys(k for row in value for k in row))
            yield path,pd.DataFrame([{key:cell(row.get(key)) for key in keys} for row in value])
        elif all(isinstance(v,list) and all(scalar(t) for t in v) for v in value):
            if len(set(map(len,value)))==1:
                df=pd.DataFrame(value,columns=['c'+str(i) for i in range(len(value[0]))])
                df.insert(0,'row',range(len(value)));yield path,df
            else:yield path,pd.DataFrame({'row':range(len(value)),'values':[cell(v) for v in value]})
        else:
            for i,item in enumerate(value):yield from tables(item,path+'/'+str(i))
    else:yield path,pd.DataFrame([{'value':value}])

def show_group(name,group,output):
    out=Path(output);csv=out/'csv';csv.mkdir(parents=True,exist_ok=True)
    full=csv/(name+'--all-values.csv')
    pd.DataFrame(list(leaves(group))).to_csv(full,index=False,encoding='utf-8-sig')
    nbdir=ROOT/'notebooks'
    href=os.path.relpath(full,nbdir).replace('\\','/')
    display(HTML('<p><a href="'+html.escape(href,quote=True)+'" download>下載這組全部輸入與計算座標 CSV</a></p>'))
    records=[]
    for i,(path,df) in enumerate(tables(group,name),1):
        filename=name+'--'+str(i).zfill(2)+'--'+re.sub('[^a-zA-Z0-9_-]+','_',path[len(name):]).strip('_')+'.csv'
        target=csv/filename;df.to_csv(target,index=False,encoding='utf-8-sig')
        table=df.to_html(index=False,escape=True,border=0,max_rows=None,max_cols=None)
        label=html.escape(path)
        if len(df)>24:table='<details><summary>'+label+' · '+str(len(df))+' rows</summary>'+table+'</details>'
        else:table='<h4>'+label+'</h4>'+table
        display(HTML(table))
        records.append(dict(path=path,file=filename,rows=len(df),columns=list(df.columns)))
    (out/(name+'-tables.json')).write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
    return None

def show_figures(manifest,output,numbers):
    for item in manifest:
        if item['number'] in numbers:
            display(Markdown('### '+item['title']))
            display(Image(filename=str(Path(output)/'figures'/item['filename'])))
            display(Markdown(item['caption']))

def inventory(output):
    out=Path(output)
    return pd.DataFrame([
        {'item':'當次輸入','path':str(out/'data.json'),'count':1},
        {'item':'24組完整結果','path':str(out/'results.json'),'count':1},
        {'item':'逐組/逐表CSV','path':str(out/'csv'),'count':len(list((out/'csv').glob('*.csv')))},
        {'item':'16張算例圖','path':str(out/'figures'),'count':len(list((out/'figures').glob('*.png')))}
    ])
