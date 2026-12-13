"""Training companion: original twelve models plus a new editable experiment."""
from pathlib import Path
import copy,json,math,sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from IPython.display import display,Image,Markdown,HTML
LAB=Path(__file__).resolve().parent
ROOT=LAB.parents[2]
sys.path.insert(0,str(LAB))
import train_mnist
def read_json(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def prepare(config):
    out=LAB/'runs'/config['run_name'];out.mkdir(parents=True,exist_ok=True)
    original=read_json(LAB/'training/results.json')
    fresh=train_mnist.run(copy.deepcopy(config['training']),out/'training',ROOT/'sources/data/mnist')
    b={'out':out,'original':original,'new':fresh,'roots':{'original':LAB/'training','new':out/'training'},'tables':{},'csv':[],'figures':{}}
    for scope in ['original','new']:export_tables(b,scope)
    make_figures(b)
    (out/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    pd.DataFrame(b['csv']).to_csv(out/'csv-index.csv',index=False)
    (out/'figures/index.json').write_text(json.dumps(b['figures'],ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return b
def put(b,scope,name,frame):
    frame=pd.DataFrame(frame);folder=b['out']/'csv'/scope;folder.mkdir(parents=True,exist_ok=True);p=folder/(name+'.csv');frame.to_csv(p,index=False,float_format='%.17g')
    b['tables'][scope+'/'+name]=frame;b['csv'].append({'scope':scope,'name':name,'rows':len(frame),'columns':len(frame.columns),'path':p.relative_to(ROOT).as_posix()})
def export_tables(b,scope):
    r=b[scope];base=b['roots'][scope];data=np.load(base/'data.npz');models=[];settings=[];histories=[];evaluations=[];updates=[]
    for m in r['models']:
        cfg=m['config'];best=m['best'];e=m['evaluations']['best']
        models.append({'model':m['name'],'parameters':m['parameter_count'],'updates':m['steps'],'best_epoch':best['epoch'],'best_step':best['step'],'validation_CE':best['validation_loss'],'train_CE':e['train']['loss'],'train_accuracy':e['train']['accuracy'],'test_CE':e['test']['loss'],'test_accuracy':e['test']['accuracy'],'hidden_zero_fraction':e['test']['zeros']})
        settings.append({'model':m['name'],**cfg,'hidden_width':r['config']['hidden'],'input_keep':1-cfg.get('input_drop',0),'hidden_keep':1-cfg.get('hidden_drop',0)})
        histories.extend({'model':m['name'],**h} for h in m['history'])
        u=pd.read_csv(base/m['name']/'updates.csv');u.insert(0,'model',m['name']);updates.append(u)
        for stage,splits in m['evaluations'].items():
            for split,vals in splits.items():evaluations.append({'model':m['name'],'stage':stage,'split':split,**vals})
    put(b,scope,'models',models);put(b,scope,'settings',settings);put(b,scope,'history',histories);put(b,scope,'evaluations',evaluations);put(b,scope,'updates',pd.concat(updates,ignore_index=True))
    splits=[]
    for s in ['train','validation','test']:
        for digit,count in enumerate(np.bincount(data[s+'_labels'],minlength=10)):splits.append({'split':s,'digit':digit,'examples':int(count)})
    put(b,scope,'splits',splits)
    selected=r['selection']['model'];M=base/selected;record=np.load(M/'update-00001.npz');layout=read_json(M/'parameter-layout.json')
    names=[]
    for k,shape in layout.items():
        names.extend(k+'['+','.join(map(str,ix))+']' for ix in np.ndindex(tuple(shape)))
    params={'parameter':names,'flat_index':np.arange(len(names))}
    for k in ['before','raw_gradient','regularization_gradient','gradient','update','after','velocity_before','velocity_after','accumulator_before','accumulator_after']:params[k]=record[k]
    put(b,scope,'first-parameters',params)
    put(b,scope,'first-batch',{'batch_row':np.arange(len(record['ids'])),'training_row':record['ids'],'original_train_id':record['source_ids'],'label':record['y']})
    for key in ['x','xd','input_multiplier','z','h','hd','scores','prob','logprob','ds','dh','dz']:
        v=record[key];frame=pd.DataFrame(v,columns=[f'{key}_{i}' for i in range(v.shape[1])]);frame.insert(0,'batch_row',np.arange(len(v)));put(b,scope,'first-'+key,frame)
    pred=np.load(M/'best-test-predictions.npz');frame=pd.DataFrame({'original_test_id':pred['ids'],'label':pred['labels'],'prediction':pred['predictions'],'correct':pred['labels']==pred['predictions']})
    for k in range(10):frame[f'p{k}']=pred['probabilities'][:,k];frame[f'logp{k}']=pred['log_probabilities'][:,k]
    put(b,scope,'selected-test-predictions',frame)
    cm=np.zeros((10,10),int);np.add.at(cm,(pred['labels'],pred['predictions']),1);cf=pd.DataFrame(cm,columns=[f'pred_{k}' for k in range(10)]);cf.insert(0,'true_digit',np.arange(10));put(b,scope,'selected-test-confusion',cf)
    values=np.load(M/'updates.npz');coords=values['coordinate_indices'];traces=values['coordinates'];rows=[]
    for step in range(len(traces)):
        for j,coord in enumerate(coords):
            row={'step':step+1,'parameter':names[int(coord)],'flat_index':int(coord)}
            for ki,key in enumerate(values['coordinate_fields']):row[str(key)]=traces[step,ki,j]
            rows.append(row)
    put(b,scope,'selected-coordinate-history',rows)
    allfiles=[]
    for m in r['models']:
        md=base/m['name']
        for filename in m['full_updates']:
            z=np.load(md/filename)
            for field in z.files:allfiles.append({'model':m['name'],'file':(md/filename).relative_to(ROOT).as_posix(),'array':field,'shape':'x'.join(map(str,z[field].shape)) or 'scalar','values':z[field].size})
    put(b,scope,'complete-update-array-index',allfiles)
def savefig(b,key,fig):
    folder=b['out']/'figures';folder.mkdir(exist_ok=True);p=folder/(key+'.png');fig.savefig(p,dpi=160,bbox_inches='tight');plt.close(fig);b['figures'][key]=p.relative_to(ROOT).as_posix()
def curves(b,scope,key,names,title):
    fig,axs=plt.subplots(2,2,figsize=(13,8),constrained_layout=True)
    for m in b[scope]['models']:
        if m['name'] not in names:continue
        h=m['history'];e=[r['epoch'] for r in h]
        for ax,column in zip(axs.flat,['train_loss','validation_loss','train_accuracy','validation_accuracy']):
            ax.plot(e,[r[column] for r in h],label=m['name'],lw=1.6)
        be=m['best']['epoch'];by=m['best']['validation_loss'];axs[0,1].scatter([be],[by],facecolors='none',edgecolors='black',s=50,zorder=4)
    for ax,label in zip(axs.flat,['Training CE','Validation CE','Training accuracy','Validation accuracy']):
        ax.set(xlabel='Epoch',ylabel=label);ax.grid(alpha=.2)
    axs[0,0].legend(fontsize=8);fig.suptitle(title);savefig(b,key,fig)
def result_bars(b,scope,key):
    f=b['tables'][scope+'/models'];fig,axs=plt.subplots(1,3,figsize=(17,6),constrained_layout=True);y=np.arange(len(f))
    for ax,col,title in zip(axs,['validation_CE','test_accuracy','hidden_zero_fraction'],['Selected validation CE','Test accuracy','Test hidden zero fraction']):
        ax.barh(y,f[col],color='#237b84');ax.set_yticks(y,f['model'],fontsize=9);ax.invert_yaxis();ax.set_title(title);ax.grid(axis='x',alpha=.2)
    savefig(b,key,fig)
def diagnostic(b,scope,key):
    selected=b[scope]['selection']['model'];m=next(m for m in b[scope]['models'] if m['name']==selected);u=b['tables'][scope+'/updates'];u=u[u.model==selected];h=pd.DataFrame(m['history']);fig,axs=plt.subplots(2,2,figsize=(13,8),constrained_layout=True)
    for col in ['raw_gradient_norm','gradient_norm','update_norm']:
        axs[0,0].plot(u.step,u[col],label=col,alpha=.8)
    axs[0,0].set_yscale('log');axs[0,0].legend(fontsize=8);axs[0,0].set(xlabel='Update',ylabel='L2 norm')
    for col in ['train_hidden_zero_fraction','validation_hidden_zero_fraction']:axs[0,1].plot(h.epoch,h[col],label=col)
    axs[0,1].legend(fontsize=8);axs[0,1].set(xlabel='Epoch',ylabel='Exact zero hidden activations')
    coords=b['tables'][scope+'/selected-coordinate-history']
    for name in coords.parameter.unique()[:6]:
        q=coords[coords.parameter==name];axs[1,0].plot(q.step,q.after,label=name)
    axs[1,0].legend(fontsize=7);axs[1,0].set(xlabel='Update',ylabel='Saved parameter coordinates')
    for col in ['train_loss','validation_loss']:axs[1,1].plot(h.epoch,h[col],label=col)
    axs[1,1].axvline(m['best']['epoch'],color='black',ls='--',lw=1);axs[1,1].legend();axs[1,1].set(xlabel='Epoch',ylabel='CE')
    for ax in axs.flat:ax.grid(alpha=.2)
    fig.suptitle(scope+': '+selected);savefig(b,key,fig)
def first_forward(b,scope,key):
    selected=b[scope]['selection']['model'];z=np.load(b['roots'][scope]/selected/'update-00001.npz');fig,axs=plt.subplots(2,2,figsize=(13,7),constrained_layout=True)
    for ax,field,title in zip(axs.flat,['z','h','scores','prob'],['Hidden preactivations','Hidden activations','Output logits','Output probabilities']):
        im=ax.imshow(z[field][:6],aspect='auto',cmap='viridis');fig.colorbar(im,ax=ax,shrink=.8);ax.set(title=title,xlabel='Unit / class',ylabel='First six batch examples')
    fig.suptitle(scope+': '+selected+' first update');savefig(b,key,fig)
def errors(b,scope,key):
    selected=b[scope]['selection']['model'];base=b['roots'][scope];d=np.load(base/'data.npz');p=np.load(base/selected/'best-test-predictions.npz');wrong=np.flatnonzero(p['labels']!=p['predictions'])[:16];fig,axs=plt.subplots(4,4,figsize=(10,10),constrained_layout=True)
    for ax,i in zip(axs.flat,wrong):
        guess=p['predictions'][i];ax.imshow(d['test_images'][i].reshape(28,28),cmap='gray',vmin=0,vmax=255);ax.set_title(f"id {p['ids'][i]}: {p['labels'][i]} -> {guess}\npredicted p={p['probabilities'][i,guess]:.3f}",fontsize=9);ax.axis('off')
    for ax in list(axs.flat)[len(wrong):]:ax.axis('off')
    fig.suptitle(scope+': first test mistakes, '+selected);savefig(b,key,fig)
def confusion(b,scope,key):
    f=b['tables'][scope+'/selected-test-confusion'];m=f.drop(columns='true_digit').to_numpy();fig,axs=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
    for ax,v,title in zip(axs,[m,m/np.maximum(m.sum(1,keepdims=True),1)],['Counts','Per true-class fraction']):
        im=ax.imshow(v,cmap='Blues');fig.colorbar(im,ax=ax,shrink=.8);ax.set_xticks(range(10));ax.set_yticks(range(10));ax.set(xlabel='Predicted digit',ylabel='True digit',title=title)
    savefig(b,key,fig)
def make_figures(b):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    d=np.load(b['roots']['original']/'data.npz');fig,axs=plt.subplots(2,5,figsize=(10,4),constrained_layout=True)
    for digit,ax in enumerate(axs.flat):
        ix=np.flatnonzero(d['validation_labels']==digit)[0];ax.imshow(d['validation_images'][ix].reshape(28,28),cmap='gray',vmin=0,vmax=255);ax.set_title(f"digit {digit}; id {d['validation_ids'][ix]}",fontsize=9);ax.axis('off')
    savefig(b,'01-validation-images',fig)
    names=[m['name'] for m in b['original']['models']]
    curves(b,'original','02-activation-curves',[n for n in names if n in ['sigmoid-sgd','tanh-sgd','relu-sgd','softplus-sgd','maxout-sgd']],'Original: five activations')
    curves(b,'original','03-optimizer-curves',['relu-sgd','relu-momentum','relu-adagrad'],'Original: same ReLU network, three update rules')
    curves(b,'original','04-regularization-curves',['relu-sgd','relu-l2','relu-dropout','relu-augmentation','relu-dropout-momentum'],'Original: regularization and augmentation')
    result_bars(b,'original','05-original-selected-results');diagnostic(b,'original','06-original-update-history');first_forward(b,'original','07-original-first-forward')
    confusion(b,'original','08-original-confusion');errors(b,'original','09-original-mistakes')
    base=b['roots']['original']
    if (base/'relu-dropout/update-00001.npz').exists():
        z=np.load(base/'relu-dropout/update-00001.npz');fig,axs=plt.subplots(2,4,figsize=(12,6),constrained_layout=True)
        for i in range(4):
            axs[0,i].imshow(z['x'][i].reshape(28,28),cmap='gray',vmin=0,vmax=1);axs[0,i].set_title('Original input');axs[1,i].imshow(z['xd'][i].reshape(28,28),cmap='gray',vmin=0,vmax=1/(1-.2));axs[1,i].set_title('Inverted dropout input')
            axs[0,i].axis('off');axs[1,i].axis('off')
        savefig(b,'10-dropout-inputs',fig)
        fig,axs=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
        for ax,field,title in zip(axs,['h','hidden_multiplier','hd'],['Before hidden mask','Hidden multiplier (0 or 2)','After hidden mask']):
            im=ax.imshow(z[field][:8],aspect='auto',cmap='viridis');fig.colorbar(im,ax=ax,shrink=.8);ax.set(title=title,xlabel='Hidden unit',ylabel='Example')
        savefig(b,'11-dropout-hidden',fig)
    if (base/'relu-augmentation/update-00001.npz').exists():
        z=np.load(base/'relu-augmentation/update-00001.npz');u=np.load(base/'relu-augmentation/updates.npz');angles=u['augmentation_angles'][0,:len(z['ids'])];fig,axs=plt.subplots(2,3,figsize=(9,6),constrained_layout=True)
        for col,angle in enumerate([-15.,0.,15.]):
            ids=np.flatnonzero(angles==angle);i=int(ids[0]) if len(ids) else 0;source=d['train_images'][z['ids'][i]].reshape(28,28)/255
            axs[0,col].imshow(source,cmap='gray',vmin=0,vmax=1);axs[1,col].imshow(z['x'][i].reshape(28,28),cmap='gray',vmin=0,vmax=1);axs[0,col].set_title(f"source id {z['source_ids'][i]}");axs[1,col].set_title(f"actual angle {angles[i]:g} degrees")
            axs[0,col].axis('off');axs[1,col].axis('off')
        savefig(b,'12-augmentation',fig)
    curves(b,'new','13-new-activation-curves',['sigmoid-sgd','tanh-sgd','relu-sgd','softplus-sgd','maxout-sgd'],'New CONFIG: five activations')
    result_bars(b,'new','14-new-selected-results');diagnostic(b,'new','15-new-update-history');first_forward(b,'new','16-new-first-forward');confusion(b,'new','17-new-confusion');errors(b,'new','18-new-mistakes')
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
