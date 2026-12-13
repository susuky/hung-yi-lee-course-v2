"""Readable tables and complete CSV exports for the Basic DNN training notebooks."""
from pathlib import Path
import copy,json
import numpy as np
import pandas as pd
from IPython.display import display,HTML,Image
from train_mnist import run_training,layout,unpack,forward,objective

LAB=Path(__file__).resolve().parent
def read_json(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def format_float(x):return f'{x:.10g}'
def table_view(frame,title=None,limit=None):
    if title:display(HTML('<h3>'+title+'</h3>'))
    display(frame if limit is None else frame.head(limit))
    if limit is not None and len(frame)>limit:print(f'此處列出前 {limit} 列；完整 {len(frame)} 列保存在下方 CSV。')
def numeric_frame(a,prefix='v'):
    a=np.asarray(a)
    if a.ndim==0:return pd.DataFrame({'value':[a.item()]})
    if a.ndim==1:return pd.DataFrame({'index':np.arange(len(a)),prefix:a})
    a=a.reshape(a.shape[0],-1)
    return pd.DataFrame(a,columns=[f'{prefix}{i}' for i in range(a.shape[1])])
def parameter_labels(lay):
    names=[]
    for key,v in lay.items():
        for coord in np.ndindex(*v['shape']):names.append(key+'['+','.join(map(str,coord))+']')
    return names
def short_config(cfg):
    c=copy.deepcopy(cfg['short'])
    return c
def prepare_notebook(cfg):
    out=LAB/'runs'/cfg['run_name'];out.mkdir(parents=True,exist_ok=True)
    (out/'notebook-config.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf-8')
    new=run_training(short_config(cfg),out/'training')
    original=read_json(LAB/'training/results.json')
    return {'out':out,'original':original,'short':new,'original_dir':LAB/'training','short_dir':out/'training','config':cfg}
def export_run(root,out,prefix):
    root=Path(root); out=Path(out); csv=out/'csv'/prefix;csv.mkdir(parents=True,exist_ok=True)
    result=read_json(root/'results.json');config=read_json(root/'config.json')
    tables={};records=[]
    def add(key,frame,source):
        fp=csv/(key+'.csv');fp.parent.mkdir(parents=True,exist_ok=True)
        frame.to_csv(fp,index=False,float_format='%.17g')
        tables[key]=frame;records.append({'scope':prefix,'table':key,'rows':len(frame),'columns':len(frame.columns),'path':fp.relative_to(out).as_posix(),'source':source})
    data=np.load(root/'data.npz')
    for split in ['train','validation','test']:
        add('data/'+split,pd.DataFrame({'row':np.arange(len(data[split+'_labels'])),'original_id':data[split+'_ids'],'label':data[split+'_labels']}),'data.npz: '+split+' ids/labels')
    add('splits',pd.DataFrame([{'split':s,'count':v['count'],**{f'class_{k}':n for k,n in enumerate(v['class_counts'])}} for s,v in result['data']['splits'].items()]),'results.json: data.splits')
    add('settings',pd.DataFrame(config['runs']),'config.json: runs')
    add('selection',pd.DataFrame([{'selected_run':result['selection']['selected_run'],'criterion':', '.join(result['selection']['criterion']),**result['selection']['reported_test']}]),'results.json: selection')
    add('models',pd.DataFrame([{'id':r['id'],'parameter_count':r['parameter_count'],'updates':r['updates'],'best_epoch':r['best_checkpoint']['epoch'],'best_step':r['best_checkpoint']['step'],'validation_loss':r['best_checkpoint']['validation_loss'],'validation_accuracy':r['best_checkpoint']['validation_accuracy'],'test_loss':r['scores']['best']['test']['loss'],'test_correct':r['scores']['best']['test']['correct'],'test_accuracy':r['scores']['best']['test']['accuracy'],'elapsed_seconds':r['elapsed_seconds']} for r in result['runs']]),'results.json: runs')
    for r in result['runs']:
        rid=r['id'];rd=root/rid;lay=read_json(rd/'parameter-layout.json');names=parameter_labels(lay)
        add(rid+'/history',pd.DataFrame(r['history']),rid+'/history.json')
        add(rid+'/parameter-layout',pd.DataFrame([{'parameter':k,**v,'count':v['stop']-v['start']} for k,v in lay.items()]),rid+'/parameter-layout.json')
        orders=np.load(rd/'orders.npy');add(rid+'/orders',pd.DataFrame({'epoch':np.repeat(np.arange(1,len(orders)+1),orders.shape[1]),'position':np.tile(np.arange(orders.shape[1]),len(orders)),'training_row':orders.ravel(),'original_id':data['train_ids'][orders.ravel()]}),rid+'/orders.npy + data.npz')
        u=np.load(rd/'updates.npz');batches=np.load(rd/'batches.npy')
        add(rid+'/updates',pd.DataFrame({'step':u['step'],'batch_count':u['batch_count'],'loss_before':u['loss_before'],'gradient_norm':u['gradient_norm']}),rid+'/updates.npz')
        ub=np.repeat(np.arange(len(batches)),u['batch_count']);position=np.concatenate([np.arange(n) for n in u['batch_count']]);idx=batches[ub,position]
        add(rid+'/batches',pd.DataFrame({'step':ub+1,'position':position,'training_row':idx,'original_id':data['train_ids'][idx]}),rid+'/batches.npy + data.npz')
        probes=u['probe_indices'];nprobe=len(probes)
        add(rid+'/update-probes',pd.DataFrame({'step':np.repeat(u['step'],nprobe),'coordinate':np.tile(probes,len(u['step'])),'parameter':np.tile(np.asarray(names,dtype=object)[probes],len(u['step'])),'before':u['theta_before'].ravel(),'gradient':u['gradient'].ravel(),'after':u['theta_after'].ravel()}),rid+'/updates.npz')
        f=np.load(rd/'first-step.npz')
        x=pd.DataFrame(f['X'],columns=[f'x_{i}' for i in range(f['X'].shape[1])]);x.insert(0,'label',f['labels']);x.insert(0,'original_id',f['original_ids']);x.insert(0,'training_row',f['batch_indices']);add(rid+'/first-input',x,rid+'/first-step.npz: X/labels/ids')
        h=np.concatenate([f[k] for k in ['z1','hidden','d_hidden','d_z1']],axis=1);hcols=[f'{k}_{i}' for k in ['z1','hidden','d_hidden','d_z1'] for i in range(f['hidden'].shape[1])]
        add(rid+'/first-hidden',pd.DataFrame(h,columns=hcols),rid+'/first-step.npz: z1/hidden/d_hidden/d_z1')
        keys=['target','z2','output','residual','d_output','d_z2'];o=pd.DataFrame(np.concatenate([f[k] for k in keys],axis=1),columns=[f'{k}_{i}' for k in keys for i in range(10)]);o.insert(0,'norm',f['norm']);o.insert(0,'label',f['labels']);add(rid+'/first-output',o,rid+'/first-step.npz: output intermediates')
        add(rid+'/first-parameters',pd.DataFrame({'coordinate':np.arange(len(names)),'parameter':names,'before':f['theta_before'],'gradient':f['gradient'],'after':f['theta_after']}),rid+'/first-step.npz: complete first update')

        groups=[]
        for key,v in lay.items():
            sl=slice(v['start'],v['stop']);gg=f['gradient'][sl];delta=f['theta_after'][sl]-f['theta_before'][sl]
            groups.append({'parameter':key,'count':v['stop']-v['start'],'gradient_norm':float(np.linalg.norm(gg)),'gradient_min':float(np.min(gg)),'gradient_max':float(np.max(gg)),'update_norm':float(np.linalg.norm(delta))})
        add(rid+'/first-parameter-groups',pd.DataFrame(groups),rid+'/first-step.npz: gradient/update group summaries')
        full=np.load(rd/'full-update-traces.npz');steps=full['zero_based_step'];n=len(names)
        add(rid+'/complete-update-traces',pd.DataFrame({'step':np.repeat(steps+1,n),'coordinate':np.tile(np.arange(n),len(steps)),'parameter':np.tile(names,len(steps)),'before':full['theta_before'].ravel(),'gradient':full['gradient'].ravel(),'after':full['theta_after'].ravel()}),rid+'/full-update-traces.npz')
        summary=[]
        for stage in ['initial','best','last']:
            theta=np.load(rd/(stage+'.npz'))['theta'];add(rid+'/'+stage+'-parameters',pd.DataFrame({'coordinate':np.arange(n),'parameter':names,'value':theta}),rid+'/'+stage+'.npz')
            for split in ['train','validation','test']:
                z=np.load(rd/f'{stage}-{split}-predictions.npz')
                frame=pd.DataFrame(z['output'],columns=[f'score_{i}' for i in range(10)])
                frame.insert(0,'prediction',z['predictions']);frame.insert(0,'label',z['labels']);frame.insert(0,'original_id',z['ids'])
                frame['correct']=frame['prediction']==frame['label']
                add(rid+'/'+stage+'-'+split+'-predictions',frame,rid+f'/{stage}-{split}-predictions.npz')
                add(rid+'/'+stage+'-'+split+'-confusion',pd.DataFrame(z['confusion'],columns=[f'pred_{i}' for i in range(10)]).rename_axis('gold').reset_index(),rid+f'/{stage}-{split}-predictions.npz: confusion')
                summary.append({'stage':stage,'split':split,**r['scores'][stage][split]})
        add(rid+'/evaluation',pd.DataFrame(summary),rid+'/result.json: scores')
    return tables,records
def export_all(bundle):
    all_tables={};all_records=[]
    for name in ['original','short']:
        t,records=export_run(bundle[name+'_dir'],bundle['out'],name)
        all_tables[name]=t;all_records.extend(records)
    index=pd.DataFrame(all_records);index.to_csv(bundle['out']/'csv-index.csv',index=False)
    bundle['tables']=all_tables;bundle['csv_index']=index
    (bundle['out']/'notebook-results.json').write_text(json.dumps({'original':bundle['original'],'short':bundle['short'],'csv':all_records},ensure_ascii=False,indent=2),encoding='utf-8')
    return bundle
def show(bundle,scope,keys,limit=None):
    for key in keys:
        table_view(bundle['tables'][scope][key],scope+' / '+key,limit)
        print((bundle['out']/'csv'/scope/(key+'.csv')).as_posix())
def first_parameter_summary(bundle,scope,rid):
    tab=bundle['tables'][scope][rid+'/first-parameters'];lay=read_json(bundle[scope+'_dir']/rid/'parameter-layout.json')
    return pd.DataFrame([{'parameter':k,'shape':v['shape'],'count':v['stop']-v['start'],'gradient_norm':float(np.linalg.norm(tab['gradient'].to_numpy()[v['start']:v['stop']])),'gradient_min':float(tab['gradient'].iloc[v['start']:v['stop']].min()),'gradient_max':float(tab['gradient'].iloc[v['start']:v['stop']].max()),'update_norm':float(np.linalg.norm((tab['after']-tab['before']).to_numpy()[v['start']:v['stop']]))} for k,v in lay.items()])
def show_figures(bundle,ids):
    for item in bundle['figures']:
        if item['id'] in ids:
            display(Image(filename=str(bundle['out']/item['path'])))
            display(HTML('<p>'+item['caption']+'</p>'))
