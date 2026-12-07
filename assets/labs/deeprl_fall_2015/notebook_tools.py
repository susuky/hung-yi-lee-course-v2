"""DeepRL Notebook 的表格、CSV 與可重跑入口。"""
from pathlib import Path
import copy, csv, html, json, os, shutil
import numpy as np
import pandas as pd
from IPython.display import HTML, Markdown, display
import deeprl_examples as E

LAB=Path(__file__).resolve().parent
ROOT=LAB.parents[2]
FOUNDATIONS=[f"{i:02d}_" for i in list(range(1,12))+[24,25]]
RESEARCH=[f"{i:02d}_" for i in range(12,24)]
DISPLAY_FLOAT=lambda x: format(x,'.10g')

def jsonable(x): return E.clean(x)

def dump(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(jsonable(obj),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    return path

def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))

def configure_display():
    pd.set_option('display.max_rows',None)
    pd.set_option('display.max_columns',None)
    pd.set_option('display.max_colwidth',None)
    pd.set_option('display.float_format',DISPLAY_FLOAT)

def link(path,label=None):
    path=Path(path)
    href=Path(os.path.relpath(path,ROOT/'notebooks')).as_posix()
    return '<a href="'+html.escape(href,quote=True)+'">'+html.escape(label or path.name)+'</a>'

def links(paths):
    display(HTML('<p>'+' · '.join(link(p) for p in paths)+'</p>'))

def cell(value):
    value=jsonable(value)
    if isinstance(value,(dict,list)):return json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    if value is None:return 'null'
    return value

def dataframe(value):
    value=jsonable(value)
    if isinstance(value,dict):
        return pd.DataFrame([{'field':k,'value':cell(v)} for k,v in value.items()])
    if isinstance(value,list):
        if not value:return pd.DataFrame(columns=['index','value'])
        if all(isinstance(v,dict) for v in value):
            return pd.DataFrame([{k:cell(v) for k,v in row.items()} for row in value])
        if all(isinstance(v,list) for v in value) and len({len(v) for v in value})==1:
            if all(not isinstance(v,(dict,list)) for row in value for v in row):
                out=pd.DataFrame(value,columns=[f'column_{i}' for i in range(len(value[0]))])
                out.insert(0,'row',range(len(out)))
                return out
        return pd.DataFrame({'index':range(len(value)),'value':[cell(v) for v in value]})
    return pd.DataFrame([{'value':cell(value)}])

def table(value,title,path=None,open_rows=24):
    df=value.copy() if isinstance(value,pd.DataFrame) else dataframe(value)
    if path is not None:
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        df.to_csv(path,index=False,encoding='utf-8-sig',float_format='%.17g')
    body=df.to_html(index=False,escape=True,float_format=DISPLAY_FLOAT,border=0)
    title_html=html.escape(title)
    download=(' · '+link(path,'CSV')) if path is not None else ''
    label=f'{title_html}（{len(df)} 列）{download}'
    if len(df)>open_rows:
        output='<details><summary>'+label+'</summary><div style="overflow-x:auto">'+body+'</div></details>'
    else:
        output='<h4>'+label+'</h4><div style="overflow-x:auto">'+body+'</div>'
    display(HTML(output))
    return df

def scalar_rows(obj,prefix=''):
    obj=jsonable(obj)
    if isinstance(obj,dict):
        for k,v in obj.items():yield from scalar_rows(v,prefix+'.'+str(k) if prefix else str(k))
    elif isinstance(obj,list):
        if not obj:yield {'path':prefix,'type':'list','value':'[]'}
        for i,v in enumerate(obj):yield from scalar_rows(v,prefix+f'[{i}]')
    else:
        kind='null' if obj is None else 'bool' if isinstance(obj,bool) else type(obj).__name__
        yield {'path':prefix,'type':kind,'value':json.dumps(obj,ensure_ascii=False,allow_nan=False)}

def flat_csv(obj,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    count=0
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['path','type','value']);writer.writeheader()
        for row in scalar_rows(obj):writer.writerow(row);count+=1
    return dict(path=path.as_posix(),rows=count)

def safe_name(s): return ''.join(c if c.isalnum() or c in '-_.' else '_' for c in s)

def show_tree(obj,title,csvdir,prefix):
    obj=jsonable(obj)
    if isinstance(obj,dict):
        scalars={k:v for k,v in obj.items() if not isinstance(v,(dict,list))}
        if scalars:table(scalars,title,csvdir/(safe_name(prefix)+'-scalars.csv'))
        for k,v in obj.items():
            if isinstance(v,(dict,list)):
                show_tree(v,title+' / '+k,csvdir,prefix+'--'+str(k))
    else:
        table(obj,title,csvdir/(safe_name(prefix)+'.csv'))

def show_group(result,group_id,run):
    g=result['groups'][group_id];run=Path(run);csvdir=run/'csv';csvdir.mkdir(exist_ok=True)
    path=csvdir/(group_id+'--all-values.csv');info=flat_csv(g,path)
    display(HTML('<p>'+link(path,'完整逐值 CSV')+f"：{info['rows']} 個欄位；下方保留每個輸入、中間值與輸出。</p>"))
    show_tree(g,group_id,csvdir,group_id)
    return None

def apply_edits(data,edits):
    for path,value in edits.items():
        keys=path.split('.');node=data
        for k in keys[:-1]:node=node[int(k)] if isinstance(node,list) else node[k]
        key=keys[-1]
        if isinstance(node,list):node[int(key)]=copy.deepcopy(value)
        else:node[key]=copy.deepcopy(value)
    return data

def prepare_fixed(run_name,settings,edits=None):
    run=LAB/'runs'/run_name;run.mkdir(parents=True,exist_ok=True)
    d=read(LAB/'data.json');d['settings'].update(settings)
    apply_edits(d,edits or {})
    result=E.build_results(d)
    dump(run/'data.json',d);dump(run/'results.json',result)
    dump(run/'configuration.json',dict(settings=d['settings'],edits=edits or {}))
    return run,d,result

def group_ids(result,lesson):
    prefixes=FOUNDATIONS if lesson=='foundations' else RESEARCH
    return [k for k in result['groups'] if any(k.startswith(p) for p in prefixes)]

def show_figures(manifest,group_id,folder):
    from IPython.display import Image
    for row in manifest:
        if row.get('group')==group_id:
            display(Image(filename=str(Path(folder)/row['filename'])))
            display(Markdown(row['caption']))

def file_inventory(run):
    run=Path(run);rows=[]
    for p in sorted(run.rglob('*')):
        if p.is_file() and p.name not in ('executed.ipynb','inventory.csv'):
            rows.append(dict(file=p.relative_to(run).as_posix(),bytes=p.stat().st_size))
    table(rows,'本次產物',run/'inventory.csv')
    return rows

def load_training(training_dir):
    training_dir=Path(training_dir);aggregate=read(training_dir/'results.json')
    records=[]
    for row in aggregate['runs']:
        name=f"continuous-ddpg-{row['seed']}" if row['method']=='ddpg' else f"student-{row['method']}-{row['seed']}"
        folder=training_dir/name
        rec=dict(name=name,folder=folder,summary=read(folder/'summary.json'),model=read(folder/'model.json'))
        rec['metrics']=read(folder/('evaluations.json' if row['method']=='ddpg' else 'metrics.json'))
        rec['first_updates']=read(folder/'first-updates.json')
        rec['updates']=pd.read_csv(folder/'updates.csv')
        rec['transitions']=pd.read_csv(folder/'transitions.csv')
        records.append(rec)
    return aggregate,records

def short_training(output,config):
    import train_experiments as T
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    summaries=[]
    for seed in config['seeds']:
        for method in config['methods']:
            summaries.append(T.train_student(output/f'student-{method}-{seed}',seed=seed,method=method,**config['student']))
        summaries.append(T.train_continuous(output/f'continuous-ddpg-{seed}',seed=seed,**config['continuous']))
    result=dict(config=config,runs=summaries)
    dump(output/'results.json',result)
    return result

def training_summary(records):
    rows=[]
    for r in records:
        s=r['summary'];c=r['model']['config']
        common=dict(run=r['name'],seed=s['seed'],method=s['method'],steps=s['environment_steps'],updates=s['updates'],hidden=c['hidden'],gamma=c['gamma'])
        if s['method']=='ddpg':
            common.update(horizon=c['horizon'],return_initial=s['initial_mean_returns']['actor'],
                          return_final=s['final_mean_returns']['actor'],zero=s['final_mean_returns']['zero'],riccati=s['final_mean_returns']['lqr'])
        else:
            a=s['initial_metrics'];b=s['final_metrics']
            common.update(initial_policy_value=a['policy_start_value'],final_policy_value=b['policy_start_value'],
                          exact_optimal=b['optimal_start_value'],correct_actions=b['correct_actions'],
                          q_rmse=b['q_rmse'],bellman_residual=b['max_bellman_residual'])
        rows.append(common)
    return pd.DataFrame(rows)

def export_training(records,run,label):
    run=Path(run);out=run/'csv'/label;out.mkdir(parents=True,exist_ok=True);rows=[]
    for rec in records:
        name=rec['name'];folder=rec['folder']
        for key in ['model','first_updates','metrics']:
            path=out/(name+'--'+key+'.csv');info=flat_csv(rec[key],path)
            rows.append(dict(run=name,kind=key,file=path.as_posix(),rows=info['rows']))
        with np.load(folder/'arrays.npz') as z:
            for key in z.files:
                a=z[key]
                if a.ndim==0:df=pd.DataFrame({'value':[a.item()]})
                elif a.ndim==1:df=pd.DataFrame({'coordinate':range(a.size),'value':a})
                else:df=pd.DataFrame(a.reshape(a.shape[0],-1));df.insert(0,'row',range(len(df)))
                path=out/(name+'--'+key+'.csv');df.to_csv(path,index=False,encoding='utf-8-sig',float_format='%.17g')
                rows.append(dict(run=name,kind=key,file=path.as_posix(),rows=len(df)))
        for filename in ['transitions.csv','updates.csv','episodes.csv']:
            path=folder/filename
            if path.exists():
                rows.append(dict(run=name,kind=filename,file=path.as_posix(),rows=len(pd.read_csv(path))))
    dump(run/(label+'-export-manifest.json'),rows)
    return rows

def show_training_downloads(rows,title):
    display(HTML('<details><summary>'+html.escape(title)+f'（{len(rows)} 份）</summary><ul>'+
                 ''.join('<li>'+html.escape(r['run']+' / '+r['kind'])+'：'+link(r['file'])+f"（{r['rows']} 列）</li>" for r in rows)+'</ul></details>'))

def show_checkpoint_metrics(records,run,label):
    for rec in records:
        if rec['summary']['method']=='ddpg':
            rows=[dict(environment_steps=m['environment_steps'],**m['mean_returns']) for m in rec['metrics']]
        else:rows=rec['metrics']
        table(rows,rec['name']+'：全部 checkpoint',Path(run)/'csv'/label/(rec['name']+'--checkpoint-display.csv'))

def show_first_update(rec,run,label,index=0):
    if not rec['first_updates']:
        display(Markdown('Tabular 每步的舊 Q、target、loss 與更新索引保存在 updates.csv；其最終學得的表為 tabular_Q。'))
        table(rec['summary']['final_metrics']['Q'],'Tabular 最終 Q',Path(run)/'csv'/label/(rec['name']+'--final-Q.csv'))
        return
    q=rec['first_updates'][index]
    show_tree(q,rec['name']+f' / update {index}',Path(run)/'csv'/label,rec['name']+f'--update-{index}')

def show_final_paths(rec,run,label):
    e=rec['metrics'][-1]
    table(e['reference'],'本次有限時域 Riccati 係數',Path(run)/'csv'/label/(rec['name']+'--reference.csv'))
    for policy,paths in e['policies'].items():
        rows=[]
        for path in paths:
            rows += [dict(initial_state=path['initial_state'],return_value=path['return_value'],**row) for row in path['steps']]
        table(rows,rec['name']+' / '+policy+'：完整評估軌跡',Path(run)/'csv'/label/(rec['name']+'--'+policy+'-paths.csv'))

configure_display()
