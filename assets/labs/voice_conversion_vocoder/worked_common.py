from html import escape
import math as _math

def num(v):
    if v is None:return '—'
    if isinstance(v,bool):return '是'if v else '否'
    if isinstance(v,int):return str(v)
    if isinstance(v,float):return format(v,'.10g')
    return escape(str(v))
def vec(v):return '['+', '.join(vec(x)if isinstance(x,(list,tuple))else num(x)for x in v)+']'
def cell(v):return vec(v)if isinstance(v,(list,tuple))else num(v)
def paras(*items):return ''.join('<p>'+x+'</p>'for x in items)
def heading(title):return '<h4>'+escape(title)+'</h4>'
def math(tex):return '<div class="math">\\['+escape(tex,quote=False)+'\\]</div>'
def details(title,body):return '<details><summary>'+escape(title)+'</summary>'+body+'</details>'
def table(head,rows,label):
    return '<div class="table-scroll" tabindex="0" role="region" aria-label="'+escape(label,quote=True)+'"><table><thead><tr>'+''.join('<th scope="col">'+str(x)+'</th>'for x in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(('<th scope="row">'+str(x)+'</th>')if i==0 else '<td>'+str(x)+'</td>'for i,x in enumerate(row))+'</tr>'for row in rows)+'</tbody></table></div>'
def matrix(a,title,columns=None):
    if not a:return paras(title+'：空陣列。')
    if not isinstance(a[0],(list,tuple)):a=[a]
    return heading(title)+table(['列／欄']+(columns or [str(i)for i in range(len(a[0]))]),[[str(i)]+[cell(v)for v in row]for i,row in enumerate(a)],title)
def pairs(rows,title):return table(['項目','值'],[[escape(str(k)),cell(v)]for k,v in rows],title)
def fields(d,items,title):return pairs([(label,d[key])for key,label in items],title)
def flatten(a,prefix=''):
    if isinstance(a,dict):
        for k,v in a.items():yield from flatten(v,prefix+('.'if prefix else '')+str(k))
    elif isinstance(a,(list,tuple)):
        for i,v in enumerate(a):yield from flatten(v,prefix+'['+str(i)+']')
    else:yield prefix,a
def update_table(before,gradient,after,title):
    b=dict(flatten(before));g=dict(flatten(gradient));a=dict(flatten(after))
    return table(['參數','更新前','梯度','更新後'],[[escape(k),num(v),num(g[k]),num(a[k])]for k,v in b.items()],title)

