from html import escape
import json,math
LABELS={'H':'encoder 表示 H','E':'碼本 E','Q':'分段後 Q','prediction':'預測','probabilities':'各碼字機率','distance':'距離','logits':'softmax 前分數','picked':'選中的碼字 ID','gradients':'全部梯度','updated':'更新後參數','loss':'loss','after_loss':'更新後 loss','parameters':'更新前參數','component_gradients':'各 loss 的梯度分量','ctc':'CTC','tts':'配對 TTS','reconstruction':'無配對重建','total':'加權總和','all_paths':'全部 CTC 路徑','valid_paths':'符合答案的路徑','posterior':'條件音素機率','alpha':'forward α','beta':'backward β','groups':'原影格的分段索引','training':'逐步訓練','M':'固定中間表示 M','Wgamma':'Wγ','Wbeta':'Wβ','bgamma':'bγ','bbeta':'bβ','speaker':'speaker embedding','d_gamma':'γ 的梯度','d_beta':'β 的梯度','spectral_loss':'頻譜與差分 loss','published_table':'原論文完整 Table 1','comparisons':'逐列比較','operations':'編輯動作'}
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
   if not leaf(x):out+='<details open><summary>'+escape(label(k))+'</summary>'+render_tree(x,label(k),h+1)+'</details>'
 elif isinstance(v,list):
  if not v:out+='<p>空序列 []</p>'
  elif all(leaf(x) for x in v):out+=table(['索引','值'],[[i,x] for i,x in enumerate(v)],title)
  elif all(isinstance(x,list) and all(leaf(y) for y in x) for x in v):
   width=max(map(len,v));out+=table(['列']+list(range(width)),[[i]+x+['']*(width-len(x)) for i,x in enumerate(v)],title)
  elif all(isinstance(x,dict) and all(leaf(y) or isinstance(y,list) and all(leaf(z) for z in y) for y in x.values()) for x in v):
   keys=list(dict.fromkeys(k for x in v for k in x));out+=table(['列']+[label(k) for k in keys],[[i]+[x.get(k,'') for k in keys] for i,x in enumerate(v)],title)
  else:
   for i,x in enumerate(v):out+='<details open><summary>'+escape(title+' '+str(i))+'</summary>'+render_tree(x,title+' '+str(i),h+1)+'</details>'
 else:out+='<p>'+escape(scalar(v))+'</p>'
 return out
