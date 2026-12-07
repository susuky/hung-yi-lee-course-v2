from html import escape
import json
from pathlib import Path
LABELS=json.loads(Path(__file__).with_name('speech_labels.json').read_text(encoding='utf8'))
def friendly(k):return LABELS.get(str(k),str(k))
STYLE=""".table-scroll{max-width:100%;overflow:auto;margin:.7rem 0}.table-scroll:focus-visible{outline:3px solid #007e87;outline-offset:3px}table{border-collapse:collapse;font-size:.92rem;min-width:100%}th,td{padding:.4rem .55rem;border:1px solid #ccd8dc;text-align:left;vertical-align:top}th{background:#edf3f5}h3,h4{line-height:1.4}details{margin:.7rem 0}summary{font-weight:650;cursor:pointer}pre{white-space:pre-wrap;overflow-wrap:anywhere}.sr-only{position:absolute;width:1px;height:1px;padding:0;overflow:hidden;clip:rect(0,0,0,0);white-space:nowrap;border:0}"""
def leaf(x):return not isinstance(x,(dict,list))or isinstance(x,dict)and set(x)=={'real','imag'}
def scalar(x):
    if isinstance(x,dict)and set(x)=={'real','imag'}:
        re,im=x['real'],x['imag']
        if im==0:return format(re,'.12g')
        return format(re,'.12g')+(' + 'if im>=0 else' − ')+format(abs(im),'.12g')+'i'
    if isinstance(x,bool):return '是'if x else'否'
    if isinstance(x,float):return format(x,'.12g')
    if x is None:return '—'
    if isinstance(x,list):return '['+', '.join(scalar(v)for v in x)+']'
    return str(x)
def table(head,rows,title):
    return '<div class="table-scroll" tabindex="0" role="region" aria-label="'+escape(title,quote=True)+'"><table><caption class="sr-only">'+escape(title)+'</caption><thead><tr>'+''.join('<th scope="col">'+escape(friendly(v))+'</th>'for v in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(('<th scope="row">'if i==0 else'<td>')+escape(scalar(x))+('</th>'if i==0 else'</td>')for i,x in enumerate(row))+'</tr>'for row in rows)+'</tbody></table></div>'
def cell(x):return leaf(x)or isinstance(x,list)and all(leaf(v)for v in x)
def s16_input_labels(v):
    if isinstance(v,dict):return {('比較值（candidate）'if k=='candidate'else k):s16_input_labels(x)for k,x in v.items()}
    if isinstance(v,list):return [s16_input_labels(x)for x in v]
    return v
def render_tree(v,title,level=3):
    if title=='S16 全部輸入':v=s16_input_labels(v)
    if title=='S08 全部輸入' and isinstance(v,dict):v={('真實聲學特徵（real）'if k=='real'else k):x for k,x in v.items()}
    title=friendly(title);h=min(level,6);out=f'<h{h}>'+escape(title)+f'</h{h}>'
    if leaf(v):return out+'<p>'+escape(scalar(v))+'</p>'
    if isinstance(v,dict):
        vals=[[friendly(k),x]for k,x in v.items()if cell(x)]
        if vals:out+=table(['量','值'],vals,title)
        for k,x in v.items():
            if not cell(x):out+='<details><summary>'+escape(friendly(k))+'</summary>'+render_tree(x,friendly(k),h+1)+'</details>'
    elif isinstance(v,list):
        if not v:out+='<p>[]</p>'
        elif all(leaf(x)for x in v):out+=table(['索引','值'],[[i,x]for i,x in enumerate(v)],title)
        elif all(isinstance(x,list)and all(leaf(y)for y in x)for x in v):
            width=max(map(len,v));out+=table(['列']+list(range(width)),[[i]+x+['']*(width-len(x))for i,x in enumerate(v)],title)
        elif all(isinstance(x,dict)and all(cell(y)for y in x.values())for x in v):
            keys=list(dict.fromkeys(k for x in v for k in x));out+=table(['列']+keys,[[i]+[x.get(k,'')for k in keys]for i,x in enumerate(v)],title)
        else:
            for i,x in enumerate(v):out+='<details><summary>'+escape(title+' '+str(i))+'</summary>'+render_tree(x,title+' '+str(i),h+1)+'</details>'
    return out
