"""Read saved arrays; export tables into a separate run folder."""
from training_notebook_tools import *

def training_tables(T,folder,export_folder):
    T=plain(T)
    folder=Path(folder);tables={};rows=[]
    for m in T['finite']['models']:
        for stage,split_metrics in m['metrics'].items():
            for split,metrics in split_metrics.items():
                rows.append(dict(model=m['name'],kind=m['kind'],l2=m['l2'],stage=stage,split=split,best_step=m['best_step'],a=([0.,0.] if stage=='initial' else m['best_weights'] if stage=='best' else m['last_weights'])[0],b=([0.,0.] if stage=='initial' else m['best_weights'] if stage=='best' else m['last_weights'])[1],**metrics))
    tables['finite-models']=pd.DataFrame(rows);rows=[]
    for m in T['finite']['models']:
        for c in read_json(folder/m['directory']/'checkpoints.json'):
            for split,metrics in c['metrics'].items():rows.append(dict(model=m['name'],kind=m['kind'],l2=m['l2'],step=c['step'],a=c['weights'][0],b=c['weights'][1],split=split,**metrics))
        tables['updates--'+m['name']]=pd.DataFrame(flat_update_rows(folder/m['directory']/'updates.npz'))
    tables['finite-checkpoints']=pd.DataFrame(rows);rows=[];state_rows=[];prefix=[]
    for ch in T['sampling']['chains']:
        rows.append({k:(json.dumps(v,ensure_ascii=False) if isinstance(v,list) else v) for k,v in ch.items() if k!='counts_at_prefix' and not isinstance(v,dict)})
        for i in range(16):state_rows.append(dict(chain=ch['name'],beta=ch['final_beta'],state_index=i,target=ch['target_probabilities'][i],frequency=ch['retained_frequencies'][i],count=ch['retained_counts'][i]))
        for rec in ch['counts_at_prefix']:
            for i in range(16):prefix.append(dict(chain=ch['name'],sweeps=rec['sweeps'],state_index=i,count=rec['counts'][i],frequency=rec['frequencies'][i]))
    tables['sampling-chains']=pd.DataFrame(rows);tables['sampling-states']=pd.DataFrame(state_rows);tables['sampling-prefixes']=pd.DataFrame(prefix)
    with np.load(folder/T['sampling']['data']) as z:tables['sampling-first-site-updates']=pd.DataFrame(z['first_updates'],columns=T['sampling']['first_updates_columns'])
    rows=[];checkpoints=[]
    for m in T['images']['models']:
        for stage,split_metrics in m['stage_metrics'].items():
            for split,metrics in split_metrics.items():rows.append(dict(model=m['name'],l2=m['l2'],stage=stage,split=split,best_step=m['best_step'],a=([0.,0.] if stage=='initial' else m['best_weights'] if stage=='best' else m['last_weights'])[0],b=([0.,0.] if stage=='initial' else m['best_weights'] if stage=='best' else m['last_weights'])[1],**metrics))
        for c in read_json(folder/m['directory']/'checkpoints.json'):checkpoints.append(dict(model=m['name'],l2=m['l2'],step=c['step'],a=c['weights'][0],b=c['weights'][1],train_mean_pl=c['train_mean_pl'],valid_mean_pl=c['valid_mean_pl']))
        tables['updates--'+m['name']]=pd.DataFrame(flat_update_rows(folder/m['directory']/'updates.npz'))
    tables['image-models']=pd.DataFrame(rows);tables['image-checkpoints']=pd.DataFrame(checkpoints)
    rows=[];perimage=[]
    for run in T['images']['inference']:
        for split,predictions in run['metrics'].items():
            for prediction,metrics in predictions.items():
                base=dict(run=run['name'],weights_source=run['weights_source'],method=run['method'],prediction=prediction,split=split,a=run['weights'][0],b=run['weights'][1])
                rows.append(dict(**base,**{k:(json.dumps(v,ensure_ascii=False) if isinstance(v,list) else v) for k,v in metrics.items()}))
                for i,(err,iou) in enumerate(zip(metrics['per_image_pixel_errors'],metrics['per_image_foreground_iou'])):perimage.append(dict(**base,image_index=i,pixel_errors=err,foreground_iou=iou))
    for split,metrics in T['images']['baseline_noisy'].items():
        base=dict(run='noisy-input',weights_source='',method='input',prediction='input',split=split,a=None,b=None)
        rows.append(dict(**base,**{k:(json.dumps(v,ensure_ascii=False) if isinstance(v,list) else v) for k,v in metrics.items()}))
        for i,(err,iou) in enumerate(zip(metrics['per_image_pixel_errors'],metrics['per_image_foreground_iou'])):perimage.append(dict(**base,image_index=i,pixel_errors=err,foreground_iou=iou))
    tables['image-predictions']=pd.DataFrame(rows);tables['image-per-image']=pd.DataFrame(perimage)
    recipes=read_json(folder/T['images']['recipes'])
    tables['image-recipes']=pd.DataFrame([dict(split=s,index=i,recipe=json.dumps(r,ensure_ascii=False)) for s,rs in recipes.items() for i,r in enumerate(rs)])
    rows=[]
    for p in sorted(folder.rglob('*.npz')):
        with np.load(p) as z:
            for k in z.files:rows.append(dict(file=p.relative_to(folder).as_posix(),array=k,shape=str(z[k].shape),dtype=str(z[k].dtype),elements=z[k].size))
    tables['array-inventory']=pd.DataFrame(rows)
    out=Path(export_folder)/'csv';out.mkdir(parents=True,exist_ok=True);manifest=[]
    for key,frame in tables.items():
        file=out/(key+'.csv');frame.to_csv(file,index=False,encoding='utf-8-sig');manifest.append(dict(file='csv/'+file.name,rows=len(frame)))
    (Path(export_folder)/'csv-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    return tables,manifest
