"""Editable RNN inputs, complete HTML tables, and lossless leaf CSV exports."""
from pathlib import Path
from copy import deepcopy
import csv,html,json,os
import numpy as np
from IPython.display import display,HTML,Image
import rnn_examples
LAB=Path(__file__).resolve().parent
TITLES={
1:"十進位加法的進位",2:"原課 hello 的 softmax",3:"40參數 hello 前向",4:"每步 hidden 的 Jacobian",
5:"句界重設與接續",6:"Elman 與 Jordan 回饋",7:"雙向讀取與時間對齊",8:"兩層 recurrent 網路",
9:"Encoder–decoder 與 EOS",10:"影像向量初始化 decoder",11:"整句機率與 beam search",12:"Temperature 與指定抽樣",
13:"CTC 的合併順序",14:"CTC 全路徑與 forward/backward",15:"音素到詞的完整候選",
16:"LSTM 單步的四組訊號",17:"原課五步 LSTM 控制",18:"原課九步 LSTM 控制",
19:"三步 LSTM 全前向",20:"cell carry 與完整狀態 Jacobian",21:"Peephole 讀舊與新 cell",22:"耦合 input/forget",
23:"各模型參數數量",24:"早期語音 RNN 原表",25:"共享 scalar 權重的冪次與梯度",
26:"40參數完整 BPTT 與 SGD",27:"四個 loss 各自的梯度",28:"Detach 邊界與每個 loss 的 horizon",
29:"變長 batch 的兩種平均",30:"非線性 Jacobian 的時間乘積",31:"譜半徑、Jordan 與非正規矩陣",
32:"原直方圖與明列矩陣冪次",33:"Pascanu cliff 與裁切後成本",34:"Global 與逐座標 clipping",
35:"GD、CM、NAG 的完整軌跡",36:"AdaGrad、RMSProp 與 epsilon",37:"LSTM 完整 BPTT",
38:"Peephole 的額外梯度",39:"Cho GRU 的前向與反傳",40:"GRU gate 定義與 reset 順序",
41:"SCRN 先更新本輪 context",42:"SCRN 可學的逐格 decay",43:"Identity 初始化與 active ReLU",
44:"加總任務與 1/6 母體基準",45:"Pascanu 即時正則與裁切",46:"Pascanu／Sutskever 七張原表",
47:"Cho／SCRN／IRNN 十一張原表",48:"同一道延遲讀取題的六種 cell"}
NOTES={
1:"依個位、十位、百位更新carry；保存順序為低位在前。",2:"這組logit是原課示意，與第3群新增完整參數分開。",
3:"所有參數均已列齊；以欄向量計算，時間索引從0開始。",4:"每個Jacobian保留行列意義與完整浮點值。",
5:"第二句的state可明確重設，或接續第一句最後state。",6:"Jordan回饋前一步輸出機率；teacher回饋另列。",
7:"reverse處理順序與對齊原time的輸出各自保存。",8:"上層在同一時間讀取下層的新hidden。",
9:"teacher-forcing與greedy依各自實際輸入路徑計算；stopped_at_eos明列停止狀態。",
10:"影像經projection得到decoder初始hidden，完整自回饋步驟全部保留。",
11:"每條序列保留原機率；超過max_content的尾端質量另列。",
12:"抽樣取第一個累積機率嚴格大於U的index；每個temperature都使用明列uniforms。",
13:"先合併相鄰重複，再移除blank。",14:"每個target都列全部81條路徑、DP、posterior與logit梯度。",
15:"完整9個詞/分界候選均列出。",16:"LSTM gate排列為i、f、candidate、o。",
17:"原控制例使用identity candidate/output；理想0/1gate與有限sigmoid分列。",
18:"每步cell更新前、更新後與輸出都保留。",19:"標準LSTM使用tanh candidate與tanh cell-output。",
20:"direct carry與完整(h,c) Jacobian分開保存，其他路徑可有正負貢獻。",
21:"input/forget peephole讀舊cell，output peephole讀本輪更新後cell。",
22:"本例f=1−i，獨立參數量依其實際結構計數。",
23:"input、hidden、output、layer/context維度均可在CONFIG改動。",
24:"原TIMIT訓練/RM992測試與無LM條件沿來源保存。",
25:"共享參數收到每個時間copy的梯度加總。",26:"sum或mean由輸入reduction決定；全部40個座標列出。",
27:"每個loss沿自己的反向路徑計算，再檢查逐項相加。",
28:"detached chunk仍接續前向值；sliding horizon對每個loss分別截斷。",
29:"token平均與先句內平均再句間平均各有完整梯度。",
30:"activation的狀態定義決定D與W的乘法順序。",31:"有限時間矩陣norm也受非正規結構影響。",
32:"原六列histogram保留；新4×4矩陣的每一個冪次完整顯示。",
33:"逐點保存raw/clipped下一步參數與實際loss；custom包含不穩定fixed point。",
34:"global裁切保留方向，逐座標裁切依各格閾值改變方向。",
35:"NAG在lookahead位置求梯度；每一步gradient_point均保存。",
36:"四種初始化/epsilon約定分開；負首梯度的尺度使用絕對值。",
37:"所有gate、state、input、初始state及參數梯度逐項顯示。",
38:"output peephole的梯度先回到本輪cell，再傳input/forget分支。",
39:"z保留舊hidden；reset發生在candidate recurrent矩陣之前。",
40:"互補z需把gate preactivation參數變號；reset前/後是不同運算。",
41:"hidden使用當步s_t；精確區塊有αP與A+(1−α)PB。",
42:"decay=sigmoid(beta)，每格共享跨時間；trace中的decay gradient是總敏感度。",
43:"ReLU零點導數定為0；identity是指定初始值，參數梯度仍求得。",
44:"三筆樣本MSE、均勻分布母體1/6與論文.1767分別列出。",
45:"hidden與upstream在這個immediate derivative中固定，兩個版本公式分開。",
46:"明確數字table鍵遞迴計數：Pascanu1＋Sutskever6=7。",
47:"明確原表計數：Cho3＋SCRN4＋IRNN4=11；table2/3的原文閱讀範圍保留。",
48:"六模型使用同一個明列輸入；gate/hidden、全部梯度與第一步敏感度均保存。"}
def default_config():
 d=json.loads((LAB/'data.json').read_text(encoding='utf-8'))['added']
 return {k:deepcopy(d[k])for k in ['bptt','temperature','cliff','clipping','quadratic','adaptive','counts']}|{
  'hello':{'h_initial':deepcopy(d['hello']['h_initial'])},
  'ctc':{'probabilities':deepcopy(d['ctc']['probabilities'])},
  'lstm':{'X':deepcopy(d['lstm']['X'])},'peephole':{'X':deepcopy(d['peephole']['X'])},
  'coupled':{'X':deepcopy(d['coupled']['X'])},'gru':{'X':deepcopy(d['gru']['X'])},
  'scrn':{'alpha':d['scrn']['alpha']},
  'scrn_adaptive':{'params':{'beta':deepcopy(d['scrn_adaptive']['params']['beta'])}},
  'irnn':{'scales':deepcopy(d['irnn']['scales']),'terminal_upstream':deepcopy(d['irnn']['terminal_upstream'])},
  'regularizer':{'coefficient':d['regularizer']['coefficient'],'clip':d['regularizer']['clip']}}
def custom_config():
 c=default_config()
 c['hello']['h_initial']=[.25,-.1,.04]
 c['bptt'].update(eta=.03,detach_before=[1,3],horizons=[1,3,4])
 c['temperature'].update(temperatures=[.35,.8,1.7],uniforms=[.05,.45,.85])
 c['ctc']['probabilities']=[[.4,.5,.1],[.3,.2,.5],[.2,.5,.3],[.25,.25,.5]]
 for k in ['lstm','peephole','coupled']:c[k]['X'][0]=[.6,-.1]
 c['gru']['X'][1]=[-.3,.5]
 c['scrn']['alpha']=.8;c['scrn_adaptive']['params']['beta']=[.5,-1.]
 c['irnn'].update(scales=[1.,.1],terminal_upstream=[.4,-.3])
 c['cliff']['points'].append([5.,.5-5/(1+np.exp(-.5))])
 c['clipping']['threshold']=.8
 c['quadratic'].update(eta=.05,momentum=.6,steps=10)
 c['adaptive'].update(eta=.06,rho=.85,epsilon=1e-4)
 c['counts']['hidden']=4
 c['regularizer'].update(coefficient=.3,clip=.4)
 return c
def merge(dst,src):
 for k,v in src.items():
  if isinstance(v,dict)and isinstance(dst.get(k),dict):merge(dst[k],v)
  else:dst[k]=deepcopy(v)
def prepare_inputs(config):
 d=json.loads((LAB/'data.json').read_text(encoding='utf-8'));merge(d['added'],config);return d
def textvalue(x):
 if isinstance(x,(float,np.floating)):return format(float(x),'.17g')
 if isinstance(x,(bool,np.bool_)):return 'true'if x else'false'
 if isinstance(x,(int,np.integer)):return str(int(x))
 if x is None:return 'null'
 if isinstance(x,(bool,np.bool_)):return 'true'if x else'false'
 return str(x)
def table(headers,rows):
 return '<div class="rnn-table"><table><thead><tr>'+''.join('<th>'+html.escape(str(x))+'</th>'for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(textvalue(x))+'</td>'for x in row)+'</tr>'for row in rows)+'</tbody></table></div>'
def render(v,path='value'):
 if isinstance(v,dict):
  scalars=[(k,a)for k,a in v.items()if not isinstance(a,(dict,list))]
  blocks=table(['欄位','值'],scalars)if scalars else''
  for k,a in v.items():
   if isinstance(a,(dict,list)):blocks+='<details open><summary>'+html.escape(str(k))+'</summary>'+render(a,path+'.'+str(k))+'</details>'
  return blocks
 if isinstance(v,list):
  if not v:return '<p>[]</p>'
  if all(not isinstance(x,(dict,list))for x in v):return table(['index',path],list(enumerate(v)))
  if all(isinstance(x,list)for x in v):
   lens=[len(x)for x in v]
   if len(set(lens))==1 and all(not isinstance(y,(dict,list))for x in v for y in x):
    return table(['row']+[str(j)for j in range(lens[0])],[[i,*x]for i,x in enumerate(v)])
  return ''.join('<details open><summary>'+html.escape(f'{path}[{i}]')+'</summary>'+render(x,f'{path}[{i}]')+'</details>'for i,x in enumerate(v))
 return '<p>'+html.escape(textvalue(v))+'</p>'
def leaves(v,path=()):
 if isinstance(v,dict):
  if not v:yield path,'empty_dict','{}'
  for k,x in v.items():yield from leaves(x,path+(k,))
 elif isinstance(v,list):
  if not v:yield path,'empty_list','[]'
  for i,x in enumerate(v):yield from leaves(x,path+(i,))
 else:yield path,type(v).__name__,json.dumps(v,ensure_ascii=False,allow_nan=False)
def export_all(result,out):
 out=Path(out);csvdir=out/'csv';csvdir.mkdir(parents=True,exist_ok=True)
 files=[]
 for g in result['groups']:
  for branch in ['inputs','outputs']:
   fn=csvdir/f"{g['number']:02}-{g['id']}-{branch}.csv";rows=list(leaves(g[branch]))
   with fn.open('w',encoding='utf-8-sig',newline='')as f:
    w=csv.writer(f);w.writerow(['path_json','type','value_json'])
    w.writerows([[json.dumps(list(p),ensure_ascii=False),t,v]for p,t,v in rows])
   files.append({'group':g['number'],'branch':branch,'path':fn.relative_to(out).as_posix(),'rows':len(rows)})
 (out/'csv-index.json').write_text(json.dumps(files,ensure_ascii=False,indent=2),encoding='utf-8')
 return files
def style():
 display(HTML('<style>.rnn-table{max-width:100%;overflow-x:auto;margin:1em 0}.rnn-table table{border-collapse:collapse;font-size:12px}.rnn-table th,.rnn-table td{padding:4px 8px;border:1px solid #cbd5e1;text-align:right;white-space:nowrap}.rnn-table th{background:#eef4f9;color:#142236}details{margin:.5em 0}summary{font-weight:600;cursor:pointer}</style>'))
def show_group(result,number,out,manifest):
 g=next(q for q in result['groups']if q['number']==number);out=Path(out)
 display(HTML('<h2>'+str(number)+'. '+TITLES[number]+'</h2><p>'+NOTES[number]+'</p><h3>完整輸入</h3>'+render(g['inputs'],'inputs')+'<h3>完整輸出與中間值</h3>'+render(g['outputs'],'outputs')))
 links=[]
 for branch in ['inputs','outputs']:
  fn=out/'csv'/f"{number:02}-{g['id']}-{branch}.csv"
  links.append('<a href="'+html.escape(Path(os.path.relpath(fn,Path.cwd())).as_posix(),quote=True)+'">'+branch+' CSV</a>')
 display(HTML('<p>'+' · '.join(links)+'</p>'))
 for item in manifest['figures']:
  if item['display_at']==number:
   display(Image(filename=str(out/item['path'])))
   display(HTML('<p>'+html.escape(item['caption'])+'</p>'))
