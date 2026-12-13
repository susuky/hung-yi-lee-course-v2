from html import escape
import json,math
LABELS={'invited':'受邀人數','pretest_responses':'前測填答人數','posttest_responses':'後測填答人數','paired_responses':'前後都有填的人數','pretest_response_percent':'前測填答率(%)','posttest_response_percent':'後測填答率(%)','paired_percent_of_invited':'配對人數／受邀人數(%)','paired_percent_of_pretest_responders':'配對人數／前測填答者(%)','pre':'前測','post':'後測','point_change':'分數差','percentage_point_change':'得分率百分點差','pre_mean':'前測平均','post_mean':'後測平均','mean_point_change':'平均分數差','mean_percentage_point_change':'平均得分率百分點差','paired_rows':'前後配對資料','all_pre_rows':'全部前測與後測狀態','responders_pre_mean':'後測填答者的前測平均','responders_post_mean':'後測填答者的後測平均','all_pre_mean':'全部前測平均','unpaired_difference':'不同人數平均相減','paired_mean_change':'同一批人的平均變化','post_response_percent':'後測填答率(%)'}
STYLE=""".table-scroll{max-width:100%;overflow:auto;margin:.7rem 0}.table-scroll:focus-visible{outline:3px solid #007e87;outline-offset:3px}table{border-collapse:collapse;font-size:.92rem;min-width:100%}th,td{padding:.4rem .55rem;border:1px solid #ccd8dc;text-align:left;vertical-align:top}th{background:#edf3f5}h3,h4{line-height:1.4}details{margin:.7rem 0}summary{font-weight:650;cursor:pointer}pre{white-space:pre-wrap;overflow-wrap:anywhere}"""
def scalar(x):
 if isinstance(x,bool):return 'True' if x else 'False'
 if isinstance(x,float):return format(x,'.10g')
 if x is None:return 'None'
 if isinstance(x,(dict,list)):return json.dumps(x,ensure_ascii=False,separators=(',',':'))
 return str(x)
def table(head,rows,label):
 return '<div class="table-scroll" tabindex="0" role="region" aria-label="'+escape(label,quote=True)+'"><table><thead><tr>'+''.join('<th scope="col">'+escape(str(v))+'</th>' for v in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(('<th scope="row">' if i==0 else '<td>')+escape(scalar(v))+('</th>' if i==0 else '</td>') for i,v in enumerate(row))+'</tr>' for row in rows)+'</tbody></table></div>'
def leaf(v):return not isinstance(v,(list,dict))
def label(k):return LABELS.get(str(k),str(k))
def render_tree(v,title,level=3):
 h=min(level,6);out=f'<h{h}>'+escape(title)+f'</h{h}>'
 if isinstance(v,dict):
  scalars=[[label(k),x] for k,x in v.items() if leaf(x)]
  if scalars:out+=table(['量','值'],scalars,title)
  for k,x in v.items():
   if not leaf(x):out+='<details><summary>'+escape(label(k))+'</summary>'+render_tree(x,label(k),h+1)+'</details>'
 elif isinstance(v,list):
  if not v:out+='<p>空序列 []</p>'
  elif all(leaf(x) for x in v):out+=table(['索引','值'],[[i,x] for i,x in enumerate(v)],title)
  elif all(isinstance(x,list) and all(leaf(y) for y in x) for x in v):
   width=max(map(len,v));out+=table(['列']+list(range(width)),[[i]+x+['']*(width-len(x)) for i,x in enumerate(v)],title)
  elif all(isinstance(x,dict) and all(leaf(y) or isinstance(y,list) and all(leaf(z) for z in y) for y in x.values()) for x in v):
   keys=list(dict.fromkeys(k for x in v for k in x));out+=table(['列']+[label(k) for k in keys],[[i]+[x.get(k,'') for k in keys] for i,x in enumerate(v)],title)
  else:
   for i,x in enumerate(v):out+='<details><summary>'+escape(title+' '+str(i))+'</summary>'+render_tree(x,title+' '+str(i),h+1)+'</details>'
 else:out+='<p>'+escape(scalar(v))+'</p>'
 return out
