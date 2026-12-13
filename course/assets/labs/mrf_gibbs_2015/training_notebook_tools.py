"""Tables and figures computed from the actual MRF training runs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from IPython.display import display,Markdown
from notebook_tools import show_table,plain,BLUE,GREEN,ORANGE,RED,GRAY
KIND={'nll':'NLL','pseudolikelihood':'Pseudo-likelihood','svm':'Structured SVM','averaged-perceptron':'Averaged perceptron'}
def read_json(path):return json.loads(Path(path).read_text(encoding='utf8'))
def short(m):
    return {'nll':'NLL','pseudolikelihood':'PL','svm':'SVM','averaged-perceptron':'Avg perc.'}[m['kind']]+('' if m['kind']=='averaged-perceptron' else f" / {m['l2']:g}")
def flat_update_rows(path):
    with np.load(path) as z:
        for i in range(len(z['step'])):
            yield {k:(z[k][i].item() if z[k][i].ndim==0 else json.dumps(z[k][i].tolist(),separators=(',',':'))) for k in z.files}
def training_tables(T,folder):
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
    out=folder/'csv';out.mkdir(exist_ok=True);manifest=[]
    for key,frame in tables.items():
        file=out/(key+'.csv');frame.to_csv(file,index=False,encoding='utf-8-sig');manifest.append(dict(file='csv/'+file.name,rows=len(frame)))
    (folder/'csv-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    return tables,manifest
def show_first_update(T,folder,kind='nll'):
    from scipy.special import logsumexp
    from mrf_training import finite_loss_gradient
    folder=Path(folder);m=next(m for m in T['finite']['models'] if m['name']==T['finite']['selected_by_family'][kind])
    d=np.load(folder/T['finite']['data']);u=np.load(folder/m['directory']/'updates.npz')
    batch=u['batch_indices'][0];w=u['weights_before'][0];wa=u['weights_after'][0];idx=int(batch[0]);phi=d['train_features'][idx];S=d['states'];gold=int(d['train_gold_indices'][idx])
    p=np.exp(phi@w-logsumexp(phi@w));pa=np.exp(phi@wa-logsumexp(phi@wa))
    rows=[]
    for k in range(16):rows.append(dict(index=k,y=' '.join(map(str,S[k])),gold=k==gold,phi_observation=phi[k,0],phi_neighbors=phi[k,1],score_before=phi[k]@w,p_before=p[k],score_after=phi[k]@wa,p_after=pa[k],teacher_probability=d['train_teacher_probabilities'][idx,k],nll_gradient_a=(p[k]-(k==gold))*phi[k,0],nll_gradient_b=(p[k]-(k==gold))*phi[k,1]))
    display(Markdown(f"### 第一批的第一張圖：資料編號 {idx}\n\nx = {d['train_x'][idx].tolist()}；正解 y = {d['train_y'][idx].tolist()}。下表把同一輸入的十六個候選全部列出；最後兩欄是這一張圖對 NLL 梯度的逐候選貢獻。"))
    show_table(pd.DataFrame(rows))
    rows=[]
    for idx in batch:
        ix=np.array([idx]);loss,grad,aux=finite_loss_gradient(kind,d['train_features'][ix],d['train_x'][ix],d['train_y'][ix],d['train_gold_indices'][ix],S,w,0,d['edges'])
        rows.append(dict(example_index=int(idx),unregularized_loss=loss,gradient_a=grad[0],gradient_b=grad[1],oracle_index=int(aux[0])))
    display(Markdown('### 這一整批怎麼合成一次更新\n\n把這一批的梯度取平均，再加上 λw。Adam 保存一階與二階動量，並用步數校正。'))
    show_table(pd.DataFrame(rows))
    show_table(pd.DataFrame([{k:plain(u[k][0]) for k in u.files}]))
    d.close();u.close()
def training_figures(T,folder,out):
    folder=Path(folder);out=Path(out);out.mkdir(parents=True,exist_ok=True);manifest=[]
    def save(fig,name,title):
        fig.savefig(out/name,bbox_inches='tight',facecolor='white');plt.close(fig)
        from PIL import Image
        with Image.open(out/name) as im:w,h=im.size
        manifest.append(dict(filename=name,title=title,width=w,height=h,path=str(out/name),source='actual-training'))
    models=T['finite']['models'];families=['nll','pseudolikelihood','svm','averaged-perceptron']
    fig,axs=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for ax,kind in zip(axs.ravel(),families):
        for m in [v for v in models if v['kind']==kind]:
            c=read_json(folder/m['directory']/'checkpoints.json');ax.plot([v['step'] for v in c],[v['metrics']['valid']['pixel_error_rate'] for v in c],marker='.',label=f"lambda={m['l2']:g}" if kind!='averaged-perceptron' else 'averaged weights')
        ax.set(title=KIND[kind],xlabel='Parameter updates',ylabel='Validation pixel error',ylim=(0,.6));ax.legend(fontsize=9);ax.grid(alpha=.2)
    save(fig,'21-finite-learning-curves.png','四種學法用同一份驗證集挑選檢查點')
    fig,axs=plt.subplots(1,2,figsize=(11,5.5),layout='constrained');labels=[short(m) for m in models];ys=np.arange(len(models))
    for ax,metric,title in zip(axs,['pixel_error_rate','mean_nll'],['Test pixel error at selected checkpoint','Test negative log-likelihood']):
        ax.barh(ys,[m['metrics']['best']['test'][metric] for m in models],color=[BLUE if m['kind']=='nll' else GREEN if m['kind']=='pseudolikelihood' else ORANGE if m['kind']=='svm' else RED for m in models]);ax.set(yticks=ys,yticklabels=labels,title=title,xlabel=metric.replace('_',' '));ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
    save(fig,'22-finite-error-and-confidence.png','硬判斷相同，對正解分配的機率仍可能差很多')
    chosen=[next(m for m in models if m['name']==T['finite']['selected_by_family'][k]) for k in families]
    splits=['test','weak_observation','antiferromagnetic'];fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    for i,m in enumerate(chosen):
        for ax,metric in zip(axs,['pixel_error_rate','mean_nll']):ax.bar(np.arange(3)+(i-1.5)*.19,[m['metrics']['best'][s][metric] for s in splits],.18,label=KIND[m['kind']])
    for ax,metric in zip(axs,['Pixel error','Negative log-likelihood']):ax.set(xticks=range(3),xticklabels=['Same teacher','Weaker observation','Opposite neighbor sign'],ylabel=metric);ax.tick_params(axis='x',labelsize=9);ax.grid(axis='y',alpha=.2)
    axs[0].legend(fontsize=8);save(fig,'23-finite-shifted-teachers.png','換掉生成標籤的規則後，錯誤率與機率品質怎麼變')
    chains=T['sampling']['chains'];fig,axs=plt.subplots(1,2,figsize=(12,7),layout='constrained')
    for ax,key,title in zip(axs,['retained_frequencies','target_probabilities'],['Observed retained frequency','Exact target at final beta']):
        im=ax.imshow(np.array([c[key] for c in chains]),vmin=0,vmax=1,cmap='Blues',aspect='auto')
        ax.set(yticks=range(len(chains)),yticklabels=[c['name'] for c in chains],xticks=[0,6,15],xticklabels=['0 (A)','6 (C)','15 (B)'],xlabel='State index',title=title);ax.tick_params(axis='y',labelsize=8)
    fig.colorbar(im,ax=axs,shrink=.85,label='Probability / frequency');save(fig,'24-long-chain-frequencies.png','十二條長鏈：保留樣本和各自的精確目標放在一起')
    with np.load(folder/T['sampling']['data']) as z:trajectory=z['state_indices'].copy()
    idxs=[next(i for i,c in enumerate(chains) if c['name']==n) for n in ['beta-1.0-all-positive','beta-10.0-all-positive','annealed-all-positive']]
    fig,axs=plt.subplots(3,2,figsize=(12,7),layout='constrained')
    for row,i in enumerate(idxs):
        for col,limit in enumerate([trajectory.shape[1],min(201,trajectory.shape[1])]):
            ax=axs[row,col];ax.plot(np.arange(limit),trajectory[i,:limit],lw=.35 if col==0 else .9,color=BLUE)
            ax.set(title=chains[i]['name']+(' / full run' if col==0 else ' / first 200 sweeps'),yticks=[0,6,15],yticklabels=['A','C','B'],ylabel='State');ax.grid(alpha=.2)
    for ax in axs[-1]:ax.set_xlabel('Completed sweeps')
    save(fig,'25-long-chain-paths.png','同樣從 B 出發：完整軌跡與前兩百輪的放大圖')
    imodels=T['images']['models'];selected=next(m for m in imodels if m['name']==T['images']['selected_image_model'])
    fig,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for m in imodels:
        c=read_json(folder/m['directory']/'checkpoints.json');axs[0].plot([v['step'] for v in c],[v['valid_mean_pl'] for v in c],label=f"lambda={m['l2']:g}")
    axs[0].set(xlabel='Parameter updates',ylabel='Mean validation pseudo-NLL',yscale='log',title='Image model selection');axs[0].legend()
    with np.load(folder/selected['directory']/'updates.npz') as z:
        axs[1].plot(z['step'],z['weights_after'][:,0],label='a: observation',color=BLUE);axs[1].plot(z['step'],z['weights_after'][:,1],label='b: neighbors',color=GREEN)
    axs[1].set(xlabel='Parameter updates',ylabel='Weight',title='Selected model weight path');axs[1].legend()
    save(fig,'26-image-learning.png','圖片模型的驗證曲線與兩個權重的實際更新')
    inputs=np.load(folder/T['images']['inference_inputs']);gold=inputs['y'];noisy=inputs['x'];runs={r['name']:r for r in T['images']['inference']};cache={}
    def get(name):
        if name not in cache:
            with np.load(folder/runs[name]['data']) as z:cache[name]={k:z[k].copy() for k in z.files}
        return cache[name]
    def pred(name,kind,index):
        z=get(name)
        if kind=='last':return z['trajectory'][-1,index]
        if kind=='retained_majority':return z['retained_majority'][index]
        return z['trajectory'][z['best_sweep_indices'][index],index]
    def tile(ax,y,title):
        ax.imshow(y,cmap='gray',vmin=-1,vmax=1,interpolation='nearest');ax.set_title(title,fontsize=9);ax.set_xticks([]);ax.set_yticks([])
        for sp in ax.spines.values():sp.set_visible(True);sp.set_color('#B0B7C3');sp.set_linewidth(.5)
    def measure(y,g):
        error=int(np.sum(y!=g));intersection=int(np.sum((y==1)&(g==1)));union=int(np.sum((y==1)|(g==1)));return error,intersection/union if union else 1.
    testlo,testhi=T['images']['evaluation_slices']['test'];chosenimages=[testlo,testlo+min(3,testhi-testlo-1)]
    cols=[('Clean',None,None),('Noisy input',None,None),('Lecture / ICM last','lecture--icm','last'),('Finite NLL / anneal best','finite-nll--annealing','best_visited'),('Image PL / final sample','image-pseudolikelihood--systematic-gibbs','last'),('Image PL / retained vote','image-pseudolikelihood--systematic-gibbs','retained_majority')]
    fig,axs=plt.subplots(2,6,figsize=(13,5.3),layout='constrained')
    for row,idx in enumerate(chosenimages):
        for col,(label,name,kind) in enumerate(cols):
            y=gold[idx] if col==0 else noisy[idx] if col==1 else pred(name,kind,idx);err,iou=measure(y,gold[idx]);tile(axs[row,col],y,label+(f'\n{err} errors; IoU {iou:.2f}' if col else f'\nTest image {idx-testlo}'))
    save(fig,'27-image-denoising-comparison.png','同一張雜訊圖，換權重、推論方法與輸出方式會得到什麼')
    thinlo,thinhi=T['images']['evaluation_slices']['thin'];fig,axs=plt.subplots(2,4,figsize=(10,5.5),layout='constrained')
    for row,idx in enumerate([thinlo,thinlo+min(1,thinhi-thinlo-1)]):
        for col,label in enumerate(['Clean thin cross','Noisy input','Image PL / final sample','Image PL / retained vote']):
            y=gold[idx] if col==0 else noisy[idx] if col==1 else pred('image-pseudolikelihood--systematic-gibbs','last' if col==2 else 'retained_majority',idx);err,iou=measure(y,gold[idx]);tile(axs[row,col],y,label+f'\nError {err/y.size:.1%}; IoU {iou:.3f}')
    save(fig,'28-thin-lines-disappear.png','細線消失：像素錯誤率與前景 IoU 呈現不同問題')
    comparisons=[('Noisy input',None,None),('Gibbs final','image-pseudolikelihood--systematic-gibbs','last'),('Gibbs vote','image-pseudolikelihood--systematic-gibbs','retained_majority'),('ICM final','image-pseudolikelihood--icm','last'),('Anneal best visited','image-pseudolikelihood--annealing','best_visited')]
    splits=['test','noisier','thin','checkerboard'];fig,axs=plt.subplots(1,2,figsize=(12,5.3),layout='constrained')
    for j,(label,name,kind) in enumerate(comparisons):
        for ax,metric in zip(axs,['pixel_error_rate','mean_foreground_iou']):
            vals=[T['images']['baseline_noisy'][s][metric] if name is None else runs[name]['metrics'][s][kind][metric] for s in splits];ax.bar(np.arange(4)+(j-2)*.16,vals,.15,label=label)
    for ax,label in zip(axs,['Pixel error (lower is better)','Mean foreground IoU (higher is better)']):ax.set(xticks=range(4),xticklabels=['Regular','More noise','Thin lines','Checkerboard'],ylabel=label,ylim=(0,1));ax.tick_params(axis='x',labelsize=9);ax.grid(axis='y',alpha=.2)
    axs[0].legend(fontsize=8);save(fig,'29-image-failure-metrics.png','一般圖形、更多雜訊、細線與棋盤格的完整測試')
    weights=['lecture','finite-nll','image-pseudolikelihood'];fig,axs=plt.subplots(3,2,figsize=(11,8),layout='constrained',sharex=True)
    for row,w in enumerate(weights):
        z=get(w+'--systematic-gibbs');path=z['trajectory'][:,thinlo];errs=np.sum(path!=gold[thinlo],axis=(1,2));best=int(z['best_sweep_indices'][thinlo]);steps=np.arange(len(path))
        axs[row,0].plot(steps,z['scores'][:,thinlo],color=BLUE);axs[row,0].scatter([best],[z['scores'][best,thinlo]],color=RED,zorder=3,label='Best visited score');axs[row,0].set(ylabel='Model score',title=w)
        axs[row,1].plot(steps,errs,color=ORANGE);axs[row,1].scatter([best],[errs[best]],color=RED,zorder=3);axs[row,1].set(ylabel='Pixel errors',title='Same saved trajectory')
    axs[0,0].legend(fontsize=8)
    for ax in axs[-1]:ax.set_xlabel('Completed sweeps')
    save(fig,'30-score-versus-reconstruction.png','沿著同一條實際軌跡，同時追蹤模型分數與重建錯誤')
    steps=sorted(set([0,1,5,min(20,T['config']['inference_sweeps']),T['config']['inference_sweeps']//2,T['config']['inference_sweeps']]))
    fig,axs=plt.subplots(3,len(steps),figsize=(13,7),layout='constrained',squeeze=False)
    for row,w in enumerate(weights):
        z=get(w+'--systematic-gibbs')
        for col,step in enumerate(steps):
            y=z['trajectory'][step,thinlo];err,iou=measure(y,gold[thinlo]);tile(axs[row,col],y,f'Sweep {step}\n{err} errors; IoU {iou:.2f}')
            if col==0:axs[row,col].set_ylabel(w,fontsize=9)
    save(fig,'31-thin-line-evolution.png','把細線的每輪變化攤開看：三組權重、同一組隨機數')
    inputs.close()
    (out/'training-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    return manifest
