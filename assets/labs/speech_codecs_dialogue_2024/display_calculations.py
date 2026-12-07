from html import escape
import json
def scalar(v):
    if isinstance(v,float):return format(v,'.12g')
    return str(v)
def view(v):
    if isinstance(v,dict):
        return ''.join('<section><h4>'+escape(str(k))+'</h4>'+view(x)+'</section>' for k,x in v.items())
    if isinstance(v,list):
        if not v:return '<p>[]</p>'
        if all(isinstance(x,dict) for x in v):
            keys=list(dict.fromkeys(k for row in v for k in row))
            head='<tr><th>row</th>'+''.join('<th>'+escape(str(k))+'</th>' for k in keys)+'</tr>'
            rows=''.join('<tr><th>'+str(i)+'</th>'+''.join('<td>'+view(row.get(k,''))+'</td>' for k in keys)+'</tr>' for i,row in enumerate(v))
        elif all(isinstance(x,list) and all(not isinstance(y,(dict,list)) for y in x) for x in v):
            head='<tr><th>row</th>'+''.join('<th>'+str(k)+'</th>' for k in range(max(map(len,v))))+'</tr>'
            rows=''.join('<tr><th>'+str(i)+'</th>'+''.join('<td>'+escape(scalar(y))+'</td>' for y in row)+'</tr>' for i,row in enumerate(v))
        else:
            head='<tr><th>index</th><th>value</th></tr>'
            rows=''.join('<tr><th>'+str(i)+'</th><td>'+view(x)+'</td></tr>' for i,x in enumerate(v))
        return '<div class="scd-table"><table><thead>'+head+'</thead><tbody>'+rows+'</tbody></table></div>'
    return '<span>'+escape(scalar(v))+'</span>'
