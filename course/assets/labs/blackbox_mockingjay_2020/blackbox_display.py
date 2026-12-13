from html import escape
import json,math
LABELS={'E':'encoder E','D':'重建讀出 D','q':'重建偏差 q','X':'全部輸入 X','H':'表示 H','prediction':'預測','probabilities':'真人機率','logits':'logits','loss':'loss','weighted_loss':'三種遮罩加權 loss','weighted_gradients':'加權梯度','gradients':'梯度','gradient_input':'輸入梯度','gradient_w':'分類權重梯度','gradient_b':'分類偏差梯度','before':'更新前','after':'更新後','all_windows':'九個完整視窗','output_matrices':'濾波輸出','linear_filter_matrices':'線性濾波矩陣','pretraining':'遮罩重建訓練','classifier_training':'固定 encoder 的分類訓練','context_matrix':'上下文平均矩陣 A','selection_fraction':'選取比例','layer_records':'逐層數字','single_matrix_comparison':'兩種 norm 的同輸入比較','grid':'完整 epsilon 網格','classifier_scores':'分類結果','encoder_parameter_update':'encoder 實際更新量','gradient_E_if_unfrozen':'若解凍時的 encoder 梯度','true_label':'真正類別','probability_bonafide':'真人機率','source_after':'來源模型結果','targets_after':'目標模型結果','delta':'擾動 δ','projected':'投影後輸入','candidate':'投影前候選值'}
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
