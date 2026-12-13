"""Complete tables and CSV exports for the three structured-learning lessons."""
from pathlib import Path
import copy,html,json,os,re
import numpy as np
import pandas as pd
from IPython.display import display,HTML,Markdown,Image
from structured_core import jsonable
from structured_examples import build as build_examples
LAB=Path(__file__).resolve().parent
ROOT=LAB.parents[2]

def configure_display():
    pd.set_option('display.max_rows',None)
    pd.set_option('display.max_columns',None)
    pd.set_option('display.max_colwidth',None)
    pd.set_option('display.float_format',lambda x:format(x,'.12g'))
    display(HTML('<style>.structured-table{overflow:auto;max-width:100%;margin:.6rem 0}.structured-table table{white-space:nowrap}.structured-table:focus{outline:2px solid #2563eb}details.structured-detail>summary{cursor:pointer;padding:.4rem 0}</style>'))

def merge(base,changes):
    out=copy.deepcopy(base)
    for k,v in changes.items():
        out[k]=merge(out[k],v) if isinstance(v,dict) and isinstance(out.get(k),dict) else copy.deepcopy(v)
    return out

def rebuild(data,output):
    return build_examples(Path(output),copy.deepcopy(data))

def leaves(value,prefix=''):
    value=jsonable(value)
    if isinstance(value,dict):
        for k,v in value.items():yield from leaves(v,prefix+'/'+str(k))
    elif isinstance(value,list):
        for i,v in enumerate(value):yield from leaves(v,prefix+'/'+str(i))
    else:yield {'path':prefix or '/', 'value':value}

def scalar(value):return not isinstance(value,(dict,list,tuple,np.ndarray))
def cell(value):
    value=jsonable(value)
    return json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False) if isinstance(value,(dict,list)) else value

def tables(value,path):
    value=jsonable(value)
    if isinstance(value,dict):
        simple=[{'name':k,'value':v} for k,v in value.items() if scalar(v)]
        if simple:yield path,pd.DataFrame(simple)
        for k,v in value.items():
            if not scalar(v):yield from tables(v,path+'/'+k)
    elif isinstance(value,list):
        if not value:yield path,pd.DataFrame({'index':[],'value':[]})
        elif all(scalar(v) for v in value):
            yield path,pd.DataFrame({'index':range(len(value)),'value':value})
        elif all(isinstance(v,dict) for v in value):
            keys=list(dict.fromkeys(k for row in value for k in row))
            yield path,pd.DataFrame([{k:cell(row.get(k)) for k in keys} for row in value])
        elif all(isinstance(v,list) and all(scalar(t) for t in v) for v in value):
            if len({len(v) for v in value})==1:
                df=pd.DataFrame(value,columns=['c'+str(i) for i in range(len(value[0]))])
                df.insert(0,'row',range(len(value)))
                yield path,df
            else:yield path,pd.DataFrame({'row':range(len(value)),'values':[cell(v) for v in value]})
        else:
            for i,v in enumerate(value):yield from tables(v,path+'/'+str(i))
    else:yield path,pd.DataFrame([{'value':value}])

def relative_link(path):
    return os.path.relpath(Path(path),ROOT/'notebooks').replace('\\','/')

def show_group(number,result,output):
    key=next(k for k in result['groups'] if int(k.split('-')[0])==number)
    group=jsonable(result['groups'][key])
    out=Path(output);csv=out/'csv';csv.mkdir(parents=True,exist_ok=True)
    full=csv/(key+'--all-values.csv')
    pd.DataFrame(list(leaves(group))).to_csv(full,index=False,encoding='utf-8-sig')
    display(HTML('<p><a download href="'+html.escape(relative_link(full),quote=True)+'">下載本組全部輸入與計算座標 CSV</a></p>'))
    records=[]
    for i,(path,df) in enumerate(tables(group,key),1):
        slug=re.sub('[^a-zA-Z0-9_-]+','_',path[len(key):]).strip('_') or 'metadata'
        target=csv/(key+'--'+str(i).zfill(3)+'--'+slug+'.csv')
        df.to_csv(target,index=False,encoding='utf-8-sig')
        table='<div class="structured-table" tabindex="0">'+df.to_html(index=False,escape=True,border=0,max_rows=None,max_cols=None)+'</div>'
        title=html.escape(path)
        if len(df)>24 or any(isinstance(v,str) and len(v)>180 for v in df.to_numpy().flat):
            table='<details class="structured-detail"><summary>'+title+' · '+str(len(df))+' rows</summary>'+table+'</details>'
        else:table='<h4>'+title+'</h4>'+table
        display(HTML(table))
        records.append({'path':path,'file':target.name,'rows':len(df),'columns':list(df.columns)})
    (out/(key+'-tables.json')).write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def show_figures(manifest,output,numbers):
    for item in manifest:
        if item['number'] in numbers:
            display(Markdown('### '+item['title']))
            display(Image(filename=str(Path(output)/'figures'/item['filename'])))
            display(Markdown(item['caption']))

def inventory(output):
    out=Path(output)
    rows=[
        {'內容':'當次完整輸入','數量':1,'檔案':relative_link(out/'data.json')},
        {'內容':'48 組完整結果','數量':48,'檔案':relative_link(out/'results.json')},
        {'內容':'每組每表 CSV','數量':len(list((out/'csv').glob('*.csv'))),'檔案':relative_link(out/'csv')},
        {'內容':'計算圖','數量':len(list((out/'figures').glob('*.png'))),'檔案':relative_link(out/'figures'/'manifest.json')}
    ]
    df=pd.DataFrame(rows);display(df)
    display(HTML('<p>'+ ' · '.join('<a href="'+html.escape(row['檔案'],quote=True)+'" download>'+html.escape(row['內容'])+'</a>' for row in rows if row['內容']!='每組每表 CSV')+'</p>'))
    return None
