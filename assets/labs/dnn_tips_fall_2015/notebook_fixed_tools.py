"""Display and export all forty explicit-input calculations."""
from pathlib import Path
import copy,json,html,csv
import numpy as np
import pandas as pd
from IPython.display import display,HTML,Image
from build_results import build_results
from notebook_fixed_figures import build_figures
pd.set_option('display.max_rows',None)
pd.set_option('display.max_columns',None)
pd.set_option('display.max_colwidth',None)
pd.set_option('display.float_format',lambda x:f'{x:.9g}')
def scalar(x):return not isinstance(x,(dict,list,tuple))
def leaves(x,path=''):
 if isinstance(x,dict):
  for k,v in x.items():yield from leaves(v,path+'.'+str(k) if path else str(k))
 elif isinstance(x,(list,tuple)):
  for j,v in enumerate(x):yield from leaves(v,path+f'[{j}]')
 else:yield path,x
def record_tree(x):
 if isinstance(x,dict):return all(record_tree(v) for v in x.values())
 if isinstance(x,list):return all(not isinstance(v,dict) and record_tree(v) for v in x)
 return True
def frames(x,path):
 if isinstance(x,dict):
  small={k:v for k,v in x.items() if scalar(v)}
  if small:yield path,pd.DataFrame([{'field':k,'value':v} for k,v in small.items()])
  for k,v in x.items():
   if not scalar(v):yield from frames(v,path+'.'+str(k))
 elif isinstance(x,list):
  if not x:yield path,pd.DataFrame(columns=['index','value'])
  elif all(scalar(v) for v in x):yield path,pd.DataFrame({'index':range(len(x)),'value':x})
  elif all(isinstance(v,list) and all(scalar(z) for z in v) for v in x) and len({len(v) for v in x})==1:
   yield path,pd.DataFrame([{'row':j,**{f'c{k}':z for k,z in enumerate(v)}} for j,v in enumerate(x)])
  elif all(isinstance(v,dict) and record_tree(v) for v in x):
   yield path,pd.DataFrame([{'record':j,**dict(leaves(v))} for j,v in enumerate(x)])
  else:
   for j,v in enumerate(x):yield from frames(v,path+f'[{j}]')
 else:yield path,pd.DataFrame([{'value':x}])
def prepare(root,config):
 root=Path(root);lab=root/'assets/labs/dnn_tips_fall_2015'
 data=json.loads((lab/'data.json').read_text(encoding='utf-8'))
 for k,patch in config.get('overrides',{}).items():
  data['groups'][str(k)]['inputs'].update(copy.deepcopy(patch))
  old=data['groups'][str(k)].get('provenance',{})
  data['groups'][str(k)]['provenance']={'kind':'自訂參數重算','course_pages':old.get('course_pages',[]),'base':old,'changed_fields':list(patch)}
 out=lab/'runs'/config['run_name'];out.mkdir(parents=True,exist_ok=True)
 result=build_results(data)
 for filename,obj in [('input.json',data),('config.json',config),('results.json',result)]:
  (out/filename).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 (out/'csv').mkdir(exist_ok=True);(out/'tables').mkdir(exist_ok=True)
 figs=build_figures(result,out/'figures')
 run={'root':root,'lab':lab,'out':out,'config':config,'result':result,'figures':figs,'tables':[],'groups_shown':[]}
 display(HTML('<style>.tips-table{overflow:auto;max-width:100%;margin:.7em 0}.tips-table table{border-collapse:collapse;white-space:nowrap}.tips-table th,.tips-table td{padding:5px 9px;border:1px solid #d6e0eb}.tips-table th{background:#edf2f7}.tips-path{overflow-wrap:anywhere;font-size:1em}</style>'))
 print(f"本次輸出：{out.relative_to(root).as_posix()}；40群已由本次輸入重算。")
 display(pd.DataFrame([{'group':k,'title':v['title'],'changed_fields':', '.join(config.get('overrides',{}).get(k,{}))} for k,v in result['groups'].items()]))
 return run
def show_group(run,key):
 key=str(key);group=run['result']['groups'][key]
 for scope in ['inputs','outputs']:
  display(HTML('<h3>'+('完整輸入' if scope=='inputs' else '完整中間值與結果')+'</h3>'))
  for path,df in frames(group[scope],scope):
   number=sum(t['group']==key for t in run['tables'])+1
   filename=f'group-{int(key):02d}-{number:03d}.csv'
   df.to_csv(run['out']/'csv'/filename,index=False,float_format='%.17g')
   rendered=df.to_html(index=False,escape=True,float_format=lambda x:f'{x:.9g}',na_rep='NaN',border=0)
   (run['out']/'tables'/filename.replace('.csv','.html')).write_text(rendered,encoding='utf-8')
   href='../'+(run['out']/'csv'/filename).relative_to(run['root']).as_posix()
   display(HTML('<h4 class="tips-path">'+html.escape(path)+' · <a href="'+html.escape(href,quote=True)+'">CSV</a></h4><div class="tips-table">'+rendered+'</div>'))
   run['tables'].append({'group':key,'path':path,'csv':'csv/'+filename,'html':'tables/'+filename.replace('.csv','.html'),'rows':len(df),'columns':list(df.columns)})
  # A second, simple path/value CSV keeps every leaf easy to locate.
  rows=[{'path':p,'type':type(v).__name__,'value':v} for p,v in leaves(group[scope],scope)]
  filename=f'group-{int(key):02d}-{scope}-all-values.csv'
  with (run['out']/'csv'/filename).open('w',newline='',encoding='utf-8') as f:
   w=csv.DictWriter(f,fieldnames=['path','type','value']);w.writeheader();w.writerows(rows)
 for fig in run['figures']:
  if str(fig['group'])==key:
   display(Image(filename=str(run['out']/'figures'/fig['filename'])))
   display(HTML('<p>'+html.escape(fig['caption'])+'</p>'))
 run['groups_shown'].append(key)
 print(f"第{key}群：全部輸入與結果已顯示；CSV在 {run['out'].relative_to(run['root']).as_posix()}/csv/。")
def finish(run):
 index={'run_name':run['config']['run_name'],'groups':run['groups_shown'],'tables':run['tables'],'figures':run['figures']}
 (run['out']/'index.json').write_text(json.dumps(index,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 display(pd.DataFrame([{'group':k,'tables':sum(t['group']==k for t in run['tables']),'rows':sum(t['rows'] for t in run['tables'] if t['group']==k),'figures':sum(str(f['group'])==k for f in run['figures'])} for k in run['groups_shown']]))
 print(f"完成 {len(run['groups_shown'])} 群、{len(run['tables'])} 張完整表、{len(run['figures'])} 張圖。")
 print('input.json 是本次實際輸入；results.json 是重算結果；index.json 列出每張表的數值路徑與CSV。')
