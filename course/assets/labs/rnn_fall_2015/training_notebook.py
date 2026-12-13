"""Readable experiments for the two Fall 2015 recurrent-network lessons."""
from pathlib import Path
import copy,json,sys,contextlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from IPython.display import display,Image,Markdown,HTML
LAB=Path(__file__).resolve().parent
ROOT=LAB.parents[2]
sys.path.insert(0,str(LAB))
import rnn_training as training
FAMILIES=['tanh','lstm','gru','scrn','irnn','irnn_small']
SPLITS=['test','longer_delay','extra_distractors']
def read_json(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def arrays(p):
    with np.load(p) as z:return {k:z[k] for k in z.files}
def model(b,scope,task,family):
    return next(m for m in b[scope]['models'] if m['task']==task and m['family']==family)
def model_path(b,scope,m):return b['roots'][scope]/m['directory']
def dataset(b,scope,task,split):return arrays(b['roots'][scope]/'data'/task/(split+'.npz'))
def prediction(b,scope,m,split,stage='best'):
    return arrays(model_path(b,scope,m)/m['stages'][stage]['splits'][split]['predictions'])
def put(b,scope,name,values):
    frame=pd.DataFrame(values);folder=b['out']/'csv'/scope;folder.mkdir(parents=True,exist_ok=True)
    p=folder/(name+'.csv');frame.to_csv(p,index=False,float_format='%.17g')
    b['tables'][scope+'/'+name]=frame
    b['csv'].append({'scope':scope,'name':name,'rows':len(frame),'columns':len(frame.columns),'path':p.relative_to(ROOT).as_posix()})
def parameter_names(layout):
    return [r['name']+'['+','.join(map(str,ix))+']' for r in layout for ix in np.ndindex(tuple(r['shape']))]
def prepare(config):
    out=LAB/'runs'/config['run_name'];out.mkdir(parents=True,exist_ok=True)
    original=read_json(LAB/'training/results.json')
    with (out/'training.log').open('w',encoding='utf-8') as log,contextlib.redirect_stdout(log):
        fresh=training.run_training(out/'training',copy.deepcopy(config['training']))
    print(json.dumps({'run':config['run_name'],**fresh['totals']},ensure_ascii=False))
    b={'out':out,'original':original,'new':fresh,'roots':{'original':LAB/'training','new':out/'training'},'tables':{},'csv':[],'figures':{},'probes':{},'paired':{}}
    for scope in ['original','new']:export_tables(b,scope)
    make_figures(b)
    (out/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    pd.DataFrame(b['csv']).to_csv(out/'csv-index.csv',index=False)
    (out/'figures/index.json').write_text(json.dumps(b['figures'],ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return b
def get_probe(b,scope,task,family,split='test',index=0):
    key=(scope,task,family,split,index)
    if key in b['probes']:return b['probes'][key]
    m=model(b,scope,task,family)
    old=next((p for p in m['probes'] if p['stage']=='best' and p['split']==split and p['index']==index),None)
    if old:p=b['roots'][scope]/old['path']
    else:
        p=b['out']/'additional-probes'/scope/f'{task}--{family}--{split}--{index:03d}.npz';p.parent.mkdir(parents=True,exist_ok=True)
        checkpoint=arrays(model_path(b,scope,m)/f"checkpoint-{m['best_step']:06d}.npz")
        params=training.unpack(checkpoint['theta'],m['layout'])
        training.save_probe(p,params,family,b[scope]['config'],dataset(b,scope,task,split),task,index)
    z=arrays(p);b['probes'][key]=z
    name=f'{task}-{family}-{split}-{index:03d}'
    forward={};backward={};parameter_rows=[];initial=[]
    T=len(z['input'])
    for k,v in z.items():
        if k.startswith(('forward_','gradient_')) or k in ['input','input_gradient','logits']:
            v=np.asarray(v)
            if v.ndim>=1 and len(v)==T:
                flat=v.reshape(T,-1)
                target=backward if k.startswith('gradient_') or k=='input_gradient' else forward
                for j in range(flat.shape[1]):target[f'{k}_{j}']=flat[:,j]
        if k.startswith('parameter_') and not k.startswith('parameter_gradient_'):
            param=k.removeprefix('parameter_');g=z['parameter_gradient_'+param]
            for ix in np.ndindex(v.shape):parameter_rows.append({'parameter':param,'coordinate':','.join(map(str,ix)),'value':v[ix],'gradient':g[ix]})
        if k.startswith('initial_') and not k.startswith('initial_gradient_'):
            state=k.removeprefix('initial_')
            for j,value in enumerate(v):initial.append({'state':state,'coordinate':j,'value':value,'gradient':z['initial_gradient_'+state][j]})
    for label,values in [('forward',forward),('backward',backward)]:
        frame=pd.DataFrame(values);frame.insert(0,'time',np.arange(T));put(b,scope,name+'-'+label,frame)
    put(b,scope,name+'-parameters',parameter_rows);put(b,scope,name+'-initial',initial)
    return z
def paired_case(b,scope,family):
    m=model(b,scope,'recall',family);plain=prediction(b,scope,m,'test');stress=prediction(b,scope,m,'extra_distractors')
    eligible=np.flatnonzero((plain['errors_per_sequence']==0)&(stress['errors_per_sequence']>0))
    idx=int(eligible[0]) if len(eligible) else 0
    reason='first base-correct sequence that fails with extra distractors' if len(eligible) else 'sequence 0; no base-correct to stress-error transition'
    rows=[]
    for split,p in [('test',plain),('extra_distractors',stress)]:
        d=dataset(b,scope,'recall',split)
        for t in range(d['X'].shape[1]):
            row={'split':split,'sequence':idx,'time':t,'command':int(d['commands'][idx,t]),'symbol':int(d['symbols'][idx,t]),'is_query':bool(d['loss_mask'][idx,t]),'target':int(d['Y'][idx,t]),'prediction':int(p['prediction'][idx,t]),'gold_probability':p['probabilities'][idx,t,int(d['Y'][idx,t])]}
            row.update({f'x{j}':v for j,v in enumerate(d['X'][idx,t])})
            row.update({f'p{j}':v for j,v in enumerate(p['probabilities'][idx,t])});rows.append(row)
        get_probe(b,scope,'recall',family,split,idx)
    put(b,scope,f'recall-{family}-paired-predictions',rows)
    info={'family':family,'sequence':idx,'selection':reason,'eligible_sequences':len(eligible)}
    b['paired'][(scope,family)]=info;return info
def export_tables(b,scope):
    r=b[scope];settings=[];metrics=[];histories=[];checkpoints=[];allarrays=[];splitrows=[]
    for task,di in r['datasets'].items():
        for split,values in di['splits'].items():
            splitrows.append({'task':task,'split':split,'count':values['count'],'length':values['length'],'input_dimensions':values['input_dimensions'],'baseline':values.get('always_zero_accuracy',values.get('constant_one_mse')),'baseline_metric':'always-zero query accuracy' if task=='recall' else 'constant-one MSE'})
    put(b,scope,'datasets',splitrows)
    for m in r['models']:
        base=model_path(b,scope,m);settings.append({'model':m['id'],'task':m['task'],'family':m['family'],'parameters':m['parameters'],'initialization_seed':m['initialization_seed'],'updates':m['updates'],'selected_step':m['best_step']})
        histories.extend({'model':m['id'],**h} for h in read_json(base/'history.json'))
        for cp in m['checkpoints']:
            for split in ['train','valid']:checkpoints.append({'model':m['id'],'step':cp['step'],'split':split,**cp[split]})
        for stage,s in m['stages'].items():
            for split,record in s['splits'].items():metrics.append({'model':m['id'],'stage':stage,'step':s['step'],'split':split,**record['metrics']})
        u=arrays(base/'updates.npz');names=parameter_names(m['layout'])
        first={'flat_index':np.arange(len(names)),'parameter':names}
        for k,v in u.items():
            first[k]=v[0]
            allarrays.append({'model':m['id'],'file':(base/'updates.npz').relative_to(ROOT).as_posix(),'array':k,'shape':'x'.join(map(str,v.shape)),'values':v.size})
        put(b,scope,m['id']+'-first-update',first)
        if m['id']=='recall--lstm':
            coordinates=np.unique(np.linspace(0,len(names)-1,min(12,len(names)),dtype=int))
            records=[]
            for step in range(m['updates']):
                for coord in coordinates:records.append({'step':step+1,'parameter':names[coord],'flat_index':int(coord),**{k:v[step,coord] for k,v in u.items()}})
            put(b,scope,'lstm-coordinate-history',records)
        for split in SPLITS:
            p=prediction(b,scope,m,split)
            if m['task']=='recall':
                frame=pd.DataFrame({'sequence':np.arange(len(p['prediction'])),'query_count':p['queries_per_sequence'],'errors':p['errors_per_sequence'],'all_correct':p['errors_per_sequence']==0})
                rows=[]
                for i,t in zip(*np.nonzero(p['loss_mask'])):rows.append({'sequence':int(i),'time':int(t),'target':int(p['target'][i,t]),'prediction':int(p['prediction'][i,t]),**{f'p{j}':v for j,v in enumerate(p['probabilities'][i,t])}})
                put(b,scope,m['id']+'-'+split+'-queries',rows)
            else:frame=pd.DataFrame({'sequence':np.arange(len(p['prediction'])),'target':p['target'],'prediction':p['prediction'],'error':p['error'],'squared_error':p['squared_error']})
            put(b,scope,m['id']+'-'+split+'-predictions',frame)
    put(b,scope,'models',settings);put(b,scope,'metrics',metrics);put(b,scope,'history',histories);put(b,scope,'checkpoints',checkpoints);put(b,scope,'complete-update-array-index',allarrays)
    for family in FAMILIES:get_probe(b,scope,'recall',family)
    for family in ['lstm','gru','irnn']:get_probe(b,scope,'adding',family)
    pairs=[paired_case(b,scope,f) for f in ['lstm','gru']]
    put(b,scope,'paired-selection',pairs)
def savefig(b,key,fig):
    folder=b['out']/'figures';folder.mkdir(exist_ok=True);p=folder/(key+'.png')
    fig.savefig(p,dpi=150,bbox_inches='tight');plt.close(fig);b['figures'][key]=p.relative_to(ROOT).as_posix()
def heat(ax,v,title,cmap='viridis',limits=None):
    v=np.asarray(v)
    if v.ndim==1:v=v[:,None]
    if 'gradient' in title:cmap='coolwarm'
    if cmap=='coolwarm' and limits is None:
        extent=float(np.max(np.abs(v)));limits=(-extent,extent) if extent else (-1.,1.)
    kw={} if limits is None else {'vmin':limits[0],'vmax':limits[1]}
    im=ax.imshow(v.T,aspect='auto',origin='lower',cmap=cmap,**kw);ax.set(title=title,xlabel='Time',ylabel='Coordinate');ax.figure.colorbar(im,ax=ax,shrink=.78)
    ax.set_yticks(range(v.shape[1]));ax.set_xticks(np.unique(np.linspace(0,len(v)-1,min(len(v),7),dtype=int)))
def task_figures(b):
    d=dataset(b,'original','recall','test');i=0;T=d['X'].shape[1];fig,axs=plt.subplots(3,1,figsize=(12,8),constrained_layout=True,sharex=True)
    heat(axs[0],d['X'][i],'Recall input: three symbol channels, write, read, reset')
    axs[0].set_yticks(range(6),['symbol 0','symbol 1','symbol 2','write','read','reset'])
    axs[1].step(range(T),d['Y'][i],where='mid',label='Required memory');q=d['loss_mask'][i];axs[1].scatter(np.flatnonzero(q),d['Y'][i,q],color='#d65935',s=65,label='Scored reads');axs[1].set_yticks([0,1,2]);axs[1].legend();axs[1].set(xlabel='Time',ylabel='Target symbol')
    axs[2].scatter(range(T),d['commands'][i]);axs[2].set_yticks([0,1,2,3],['distractor','write','read','reset']);axs[2].set(xlabel='Time',ylabel='Command',xlim=(-.5,T-.5));savefig(b,'01-recall-task',fig)
    d=dataset(b,'original','adding','test');v=d['X'][0,:,0];mark=d['selected_mask'][0];fig,ax=plt.subplots(figsize=(12,4),constrained_layout=True)
    ax.bar(range(len(v)),v,color=np.where(mark,'#d65935','#b9c8cc'));ax.set(xlabel='Time',ylabel='Input value',title=f"Adding: sum only the two marked values; target = {d['Y'][0,0]:.8f}")
    for t in np.flatnonzero(mark):ax.annotate(f'{v[t]:.6f}',(t,v[t]),xytext=(0,8),textcoords='offset points',ha='center')
    ax.set_ylim(0,1.15);savefig(b,'02-adding-task',fig)
def learning(b,scope,task,key):
    fig,axs=plt.subplots(1,2,figsize=(13,5),constrained_layout=True)
    for family in FAMILIES:
        m=model(b,scope,task,family);c=m['checkpoints'];x=[v['step'] for v in c]
        for ax,split in zip(axs,['train','valid']):
            y=[v[split]['objective'] for v in c];ax.plot(x,y,label=family,lw=1.6)
            if split=='valid':
                best=next(v for v in c if v['step']==m['best_step']);ax.scatter([best['step']],[best[split]['objective']],facecolors='none',edgecolors='black',s=45)
            ax.set(xlabel='Update',ylabel='Mean read CE' if task=='recall' else 'MSE',title=split);ax.set_yscale('log');ax.grid(alpha=.2)
    if task=='adding':
        for ax,split in zip(axs,['train','valid']):ax.axhline(b[scope]['datasets']['adding']['splits'][split]['constant_one_mse'],color='gray',ls='--',label='Predict 1')
    axs[0].legend(fontsize=8);fig.suptitle(scope+': '+task);savefig(b,key,fig)
def results(b,scope,task,key):
    columns=['query_accuracy','sequence_exact'] if task=='recall' else ['mse','mae']
    fig,axs=plt.subplots(1,2,figsize=(14,5),constrained_layout=True);x=np.arange(6);width=.25
    for ax,col in zip(axs,columns):
        for j,split in enumerate(SPLITS):
            values=[model(b,scope,task,f)['stages']['best']['splits'][split]['metrics'][col] for f in FAMILIES]
            ax.bar(x+(j-1)*width,values,width,label=split)
        ax.set_xticks(x,FAMILIES,rotation=25,ha='right');ax.set_ylabel(col);ax.grid(axis='y',alpha=.2)
        if task=='recall':ax.set_ylim(0,1.05)
        else:ax.set_yscale('log')
    axs[0].legend(fontsize=8);fig.suptitle(scope+': validation-selected checkpoints');savefig(b,key,fig)
def updates(b,scope,key):
    m=model(b,scope,'recall','lstm');h=pd.DataFrame(read_json(model_path(b,scope,m)/'history.json'));u=arrays(model_path(b,scope,m)/'updates.npz')
    fig,axs=plt.subplots(2,2,figsize=(13,8),constrained_layout=True)
    axs[0,0].plot(h.step,h.batch_loss);axs[0,0].set(xlabel='Update',ylabel='Batch read CE');axs[0,0].set_yscale('log')
    for name in ['gradient_norm','used_gradient_norm']:axs[0,1].plot(h.step,h[name],label=name,alpha=.8)
    axs[0,1].plot(h.step,np.linalg.norm(u['change'],axis=1),label='parameter change norm',alpha=.7);axs[0,1].set_yscale('log');axs[0,1].set(xlabel='Update',ylabel='L2 norm');axs[0,1].legend(fontsize=8)
    axs[1,0].plot(h.step,h.clip_factor);axs[1,0].set(xlabel='Update',ylabel='Global clipping multiplier',ylim=(0,1.05))
    traces=b['tables'][scope+'/lstm-coordinate-history']
    for name in traces.parameter.unique()[:6]:
        q=traces[traces.parameter==name];axs[1,1].plot(q.step,q.theta_after,label=name)
    axs[1,1].legend(fontsize=7);axs[1,1].set(xlabel='Update',ylabel='Parameter value')
    for ax in axs.flat:ax.grid(alpha=.2)
    fig.suptitle(scope+': recall LSTM, every update');savefig(b,key,fig)
def first_update(b,scope,key):
    f=b['tables'][scope+'/recall--lstm-first-update'];fig,axs=plt.subplots(3,1,figsize=(13,9),constrained_layout=True)
    for ax,cols,label in zip(axs,[['theta_before','theta_after'],['gradient_raw','gradient_used'],['state_v_after','change']],['Parameter','Gradient','RMSProp state / change']):
        for col in cols:ax.plot(f.flat_index,f[col],label=col,alpha=.75)
        ax.set(xlabel='Flattened parameter coordinate',ylabel=label);ax.legend();ax.grid(alpha=.2)
    fig.suptitle(scope+': LSTM update 1, complete parameter vector');savefig(b,key,fig)
def lstm_state(b,scope,key):
    z=get_probe(b,scope,'recall','lstm');fig,axs=plt.subplots(4,2,figsize=(14,13),constrained_layout=True)
    for ax,k in zip(axs.flat,['i','f','g','o','old_cell_term','new_cell_term','c','h']):
        limits=(0,1) if k in ['i','f','o'] else None
        heat(ax,z['forward_'+k],k,limits=limits)
    fig.suptitle(scope+': selected LSTM, test sequence 0');savefig(b,key,fig)
def lstm_backward(b,scope,key):
    z=get_probe(b,scope,'recall','lstm');fig,axs=plt.subplots(2,2,figsize=(14,8),constrained_layout=True)
    for ax,k in zip(axs.flat[:3],['input_gradient','gradient_h','gradient_c']):heat(ax,z[k],k,cmap='coolwarm')
    for k in ['input_gradient','gradient_h','gradient_c']:
        norms=np.linalg.norm(z[k],axis=1);axs[1,1].plot(range(len(norms)),norms,label=k)
    axs[1,1].set_yscale('symlog',linthresh=1e-10);axs[1,1].legend(fontsize=8);axs[1,1].set(xlabel='Time',ylabel='Gradient L2 norm')
    fig.suptitle(scope+': LSTM full read-loss BPTT, sequence 0');savefig(b,key,fig)
def gru_state(b,scope,key):
    z=get_probe(b,scope,'recall','gru');fig,axs=plt.subplots(3,2,figsize=(14,10),constrained_layout=True)
    for ax,k in zip(axs.flat,['r','z_keep','candidate','old_term','new_term','h']):heat(ax,z['forward_'+k],k,limits=(0,1) if k in ['r','z_keep'] else None)
    fig.suptitle(scope+': selected GRU, test sequence 0');savefig(b,key,fig)
def scrn_state(b,scope,key):
    z=get_probe(b,scope,'recall','scrn');fig,axs=plt.subplots(2,2,figsize=(14,8),constrained_layout=True)
    for ax,k in zip(axs.flat,['forward_input_context','forward_s','forward_h','gradient_s']):heat(ax,z[k],k)
    fig.suptitle(scope+': SCRN input projection, slow state, fast state, backward sensitivity');savefig(b,key,fig)
def identity_state(b,scope,key):
    fig,axs=plt.subplots(3,2,figsize=(14,10),constrained_layout=True)
    for row,family in enumerate(['tanh','irnn','irnn_small']):
        z=get_probe(b,scope,'recall',family);heat(axs[row,0],z['forward_h'],family+' hidden state');heat(axs[row,1],z['gradient_h'],family+' hidden gradient',cmap='coolwarm')
    fig.suptitle(scope+': selected models, same test sequence 0');savefig(b,key,fig)
def paired(b,scope,key):
    fig,axs=plt.subplots(2,2,figsize=(14,8),constrained_layout=True)
    for row,family in enumerate(['lstm','gru']):
        info=b['paired'][(scope,family)];q=b['tables'][scope+f'/recall-{family}-paired-predictions']
        for split,color in [('test','#247a8a'),('extra_distractors','#ce6838')]:
            f=q[q.split==split];read=f[f.is_query]
            axs[row,0].plot(read.time,read.gold_probability,'o-',label=split,color=color)
            z=get_probe(b,scope,'recall',family,split,info['sequence']);state=z['forward_c'] if family=='lstm' else z['forward_h']
            axs[row,1].plot(range(len(state)),np.linalg.norm(state,axis=1),label=split,color=color)
        axs[row,0].set(title=f"{family}, paired sequence {info['sequence']}",xlabel='Read time',ylabel='Probability of target',ylim=(-.03,1.03));axs[row,0].legend(fontsize=8)
        axs[row,1].set(xlabel='Time',ylabel='Cell-state norm' if family=='lstm' else 'Hidden-state norm');axs[row,1].legend(fontsize=8)
    fig.suptitle(scope+': same commands and targets, changed distractors');savefig(b,key,fig)
def adding_predictions(b,scope,key):
    fig,axs=plt.subplots(2,3,figsize=(14,9),constrained_layout=True)
    for ax,family in zip(axs.flat,FAMILIES):
        m=model(b,scope,'adding',family);v=prediction(b,scope,m,'test')
        ax.scatter(v['target'],v['prediction'],s=14,alpha=.65);lo=min(v['target'].min(),v['prediction'].min());hi=max(v['target'].max(),v['prediction'].max())
        ax.plot([lo,hi],[lo,hi],color='black',ls='--',lw=1);ax.set(title=family,xlabel='Target sum',ylabel='Predicted sum');ax.grid(alpha=.2)
    fig.suptitle(scope+': every test sequence at selected checkpoint');savefig(b,key,fig)
def adding_time(b,scope,key):
    fig,axs=plt.subplots(3,2,figsize=(14,10),constrained_layout=True)
    for row,family in enumerate(['lstm','gru','irnn']):
        z=get_probe(b,scope,'adding',family);d=dataset(b,scope,'adding','test');T=len(z['input']);target=float(d['Y'][0,0])
        axs[row,0].plot(range(T),z['logits'][:,0],label='Output at this time');axs[row,0].axhline(target,color='black',ls='--',label='Final target')
        for t in np.flatnonzero(d['selected_mask'][0]):axs[row,0].axvline(t,color='#d65935',alpha=.45)
        axs[row,0].scatter([T-1],[z['logits'][-1,0]],s=55,color='black',label='Scored final output');axs[row,0].set(title=family,xlabel='Time',ylabel='Scalar output');axs[row,0].legend(fontsize=7)
        heat(axs[row,1],z['input_gradient'],'Final MSE gradient w.r.t. value / marker',cmap='coolwarm')
    fig.suptitle(scope+': adding test sequence 0; loss uses final output only');savefig(b,key,fig)
def make_figures(b):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    task_figures(b)
    jobs=[('original','03','04','05','06','07','08','09','10','11','12','13','14','15','16'),
          ('new','17','18','19','20','21','22','23','24','25','26','27','28','29','30')]
    for scope,*nums in jobs:
        learning(b,scope,'recall',nums[0]+'-'+scope+'-recall-learning');learning(b,scope,'adding',nums[1]+'-'+scope+'-adding-learning')
        results(b,scope,'recall',nums[2]+'-'+scope+'-recall-results');results(b,scope,'adding',nums[3]+'-'+scope+'-adding-results')
        updates(b,scope,nums[4]+'-'+scope+'-update-history');first_update(b,scope,nums[5]+'-'+scope+'-first-update')
        lstm_state(b,scope,nums[6]+'-'+scope+'-lstm-state');lstm_backward(b,scope,nums[7]+'-'+scope+'-lstm-backward')
        gru_state(b,scope,nums[8]+'-'+scope+'-gru-state');scrn_state(b,scope,nums[9]+'-'+scope+'-scrn-state')
        identity_state(b,scope,nums[10]+'-'+scope+'-identity-state');paired(b,scope,nums[11]+'-'+scope+'-paired')
        adding_predictions(b,scope,nums[12]+'-'+scope+'-adding-predictions');adding_time(b,scope,nums[13]+'-'+scope+'-adding-time')
def restore(config):
    out=LAB/'runs'/config['run_name']
    records=pd.read_csv(out/'csv-index.csv').to_dict('records')
    tables={r['scope']+'/'+r['name']:pd.read_csv(ROOT/r['path']) for r in records}
    return {'out':out,'original':read_json(LAB/'training/results.json'),'new':read_json(out/'training/results.json'),
        'roots':{'original':LAB/'training','new':out/'training'},'tables':tables,'csv':records,
        'figures':read_json(out/'figures/index.json'),'probes':{},'paired':{}}
def full_table(frame,label):
    with pd.option_context('display.max_colwidth',None):
        body=frame.to_html(index=False,max_rows=None,max_cols=None,float_format=lambda x:format(x,'.17g'),na_rep='—',escape=True)
    display(HTML('<details><summary>'+label+' · '+format(len(frame),',')+' 列 × '+str(len(frame.columns))+' 欄</summary><div style="max-height:70vh;overflow:auto">'+body+'</div></details>'))
def table(b,scope,name,limit=24,columns=None):
    f=b['tables'][scope+'/'+name];shown=f if columns is None else f[columns]
    with pd.option_context('display.max_rows',limit,'display.max_columns',None,'display.max_colwidth',None,'display.width',180):
        display(shown if len(shown)<=limit else shown.head(limit))
    full_table(f,scope+' / '+name)
    record=next(r for r in b['csv'] if r['scope']==scope and r['name']==name)
    display(Markdown(f"[完整 {record['rows']:,} 列 CSV](../{record['path']})"))
def figures(b,*names):
    for name in names:display(Image(filename=str(ROOT/b['figures'][name])))
def index(b):
    frame=pd.DataFrame(b['csv']);full_table(frame,'全部 CSV')
    display(Markdown(f"[CSV 索引](../{(b['out']/'csv-index.csv').relative_to(ROOT).as_posix()})"))
