"""Figures used by the lesson and Notebook; values are taken from current inputs."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import reuse_models as rm

BASE=Path(__file__).resolve().parent
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
BLUE='#246b9c';ORANGE='#dc7c2d';TEAL='#258079'

def inputs():
    return json.loads((BASE/'results.json').read_text('utf-8'))['groups']

def matrix(ax,a,title,observed=None,vmin=None,vmax=None):
    a=np.asarray(a,dtype=float)
    im=ax.imshow(a,cmap='Blues',vmin=vmin,vmax=vmax,aspect='auto')
    finite=a[np.isfinite(a)];lo=float(finite.min()) if vmin is None else vmin;hi=float(finite.max()) if vmax is None else vmax
    for u in range(a.shape[0]):
        for i in range(a.shape[1]):
            x=a[u,i]
            if np.isfinite(x):
                ax.text(i,u,f'{x:.3f}' if abs(x-round(x))>1e-8 else str(int(round(x))),ha='center',va='center',color='white' if x>lo+.58*(hi-lo) else '#17242b',fontsize=9)
            else:ax.text(i,u,'?',ha='center',va='center',color='#666')
            if observed is not None and not observed[u,i]:
                ax.add_patch(Rectangle((i-.48,u-.48),.96,.96,fill=False,edgecolor=ORANGE,linestyle='--',linewidth=1.5))
    ax.set_xticks(range(a.shape[1]),[f'movie {j+1}' for j in range(a.shape[1])])
    ax.set_yticks(range(a.shape[0]),[f'user {j+1}' for j in range(a.shape[0])]);ax.set_title(title)
    return im

def observed(g):
    a=g['observed_matrix'];r=np.array(a['ratings'],float);h=np.array(a['prediction'])
    f,ax=plt.subplots(1,3,figsize=(12,3.6),gridspec_kw={'width_ratios':[1,1,1.3]})
    matrix(ax[0],r,'Seven observed ratings',vmin=1,vmax=5)
    matrix(ax[1],h,'Original slide predictions',np.isfinite(r),1,5)
    v=np.array(a['squared_errors']);ax[2].bar(range(1,len(v)+1),v,color=BLUE)
    ax[2].set(xlabel='Observed entry (row-major)',ylabel='Squared error',title=f"SSE {a['SSE']:.2f} / {a['observed_count']} entries")
    ax[2].text(.98,.95,f"MSE = {a['MSE']:.6f}\nRMSE = {a['RMSE']:.6f}",transform=ax[2].transAxes,ha='right',va='top')
    f.tight_layout();return f

def tiny(g=None,results=None):
    rr=results or {k:json.loads((BASE/'tiny'/k/'results.json').read_text('utf-8')) for k in ['mf','dnn']}
    shape=np.array(rr['mf']['prediction_grid']).shape
    observed=np.zeros(shape,dtype=bool)
    obs=np.array(rr['mf']['observed_indices'],dtype=int);observed[tuple(obs.T)]=True
    f,ax=plt.subplots(2,2,figsize=(10.6,8))
    for k,c in [('mf',BLUE),('dnn',ORANGE)]:
        history=rr[k]['history'];ax[0,0].semilogy([x['step'] for x in history],[max(x['MSE'],1e-18) for x in history],label=k.upper(),color=c)
    ax[0,0].set(xlabel='Full-batch SGD update',ylabel='Observed-entry MSE',title=f"The same {len(obs)} observations");ax[0,0].legend()
    x=np.arange(len(rr['mf']['missing_predictions']))
    for shift,k,c in [(-.18,'mf',BLUE),(.18,'dnn',ORANGE)]:
        ax[0,1].bar(x+shift,rr[k]['missing_predictions'],width=.36,label=k.upper(),color=c)
    ax[0,1].set_xticks(x,[f'u{u+1},m{i+1}' for u,i in rr['mf']['missing_indices']],rotation=20)
    ax[0,1].set(ylabel='Predicted rating',title=f"{len(rr['mf']['missing_predictions'])} missing entries");ax[0,1].legend(loc='upper left')
    ymax=max(5,max(rr['mf']['missing_predictions']),max(rr['dnn']['missing_predictions']));ax[0,1].set_ylim(0,ymax*1.22)
    for j,k in enumerate(['mf','dnn']):
        grid=np.array(rr[k]['prediction_grid']);vmax=max(5,float(grid.max()))
        matrix(ax[1,j],grid,f"{k.upper()}: observed RMSE {rr[k]['RMSE']:.6f}",observed,1,vmax)
    f.tight_layout();return f

def real_results(g=None,rows=None):
    rows=rows or rm.grouped_results();f,ax=plt.subplots(figsize=(10.5,7.6));y=np.arange(len(rows))
    for shift,split,c in [(-.24,'train',TEAL),(0,'validation',ORANGE),(.24,'test',BLUE)]:
        v=[r[split+'_RMSE_mean'] for r in rows]
        ax.barh(y+shift,v,height=.22,label=split,color=c,xerr=[r[split+'_RMSE_sd_ddof0'] for r in rows] if split=='test' else None)
    ax.set_yticks(y,[r['name'] for r in rows]);ax.invert_yaxis()
    ax.set_xlim(.65,max(r['validation_RMSE_mean'] for r in rows)+.035)
    ax.set(xlabel='RMSE (axis starts at 0.65)',title='Course rating split: three-seed means')
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.055),ncol=3)
    f.tight_layout();return f

def training_curves(g=None,names=None):
    names=names or ['course-random-bias32-no-reg-seed17','course-random-bias32-seed17','course-random-bias32-lambda0.1-seed17']
    f,ax=plt.subplots(1,2,figsize=(11,4))
    for name,c in zip(names,[ORANGE,TEAL,BLUE]):
        _,r=rm.load_model(name)
        for j,split in enumerate(['train','validation']):
            curve=r['curve'];ax[j].plot([v['epoch'] for v in curve],[v[split+'_rmse'] for v in curve],color=c,label=f"lambda={r['config']['lambda']}")
            ax[j].set(xlabel='Epoch',ylabel='RMSE',title=split.capitalize())
            ax[j].axvline(r['best_epoch'],color=c,linestyle=':',alpha=.35)
    handles,labels=ax[1].get_legend_handles_labels()
    f.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,1.0),ncol=3)
    f.suptitle('Same 32 dimensions and bias; selected epochs marked',y=1.08);f.tight_layout(rect=(0,0,1,.88));return f

def normalization(g):
    a=g['normalization'];x=np.arange(len(a['target']))
    f,ax=plt.subplots(1,2,figsize=(10,3.7))
    ax[0].plot(x,a['target_z'],'o-',label='target z',color=BLUE);ax[0].plot(x,a['prediction_z'],'s--',label='predicted z',color=ORANGE)
    ax[1].plot(x,a['target'],'o-',label='rating',color=BLUE);ax[1].plot(x,a['inverse_prediction'],'s--',label='inverse prediction',color=ORANGE)
    for aa in ax:aa.set_xticks(x);aa.set_xlabel('Example');aa.legend()
    ax[0].set_title(f"Normalized RMSE = {a['normalized_RMSE']:.6f}")
    ax[1].set_title(f"Original RMSE = {a['original_RMSE']:.6f}")
    ax[0].set_ylabel('z');ax[1].set_ylabel('rating');f.tight_layout();return f

def decomposition(g=None,name=rm.DEFAULT,rows=None,state='selected'):
    w,info=rm.load_model(name,state);d=rm.load_data(info['protocol'])
    rows=np.asarray(d['test'][:4] if rows is None else rows,dtype=int);u=d['u'][rows];i=d['i'][rows]
    mean=np.full(len(rows),info['training_mean'])
    ub=info['training_scale']*w['bu.weight'][u,0] if info['config']['bias'] else np.zeros(len(rows))
    ib=info['training_scale']*w['bi.weight'][i,0] if info['config']['bias'] else np.zeros(len(rows))
    pred=rm.predict(w,info,u,i,d['genre'])
    interaction=pred-mean-ub-ib
    components=np.column_stack([mean,ub,ib,interaction])
    effect_label={'dot':'dot interaction','mlp':'DNN output','genre':'dot + genre effects'}[info['config']['kind']]
    f,ax=plt.subplots(figsize=(10,4.5));x=np.arange(len(rows));bottompos=np.zeros(len(rows));bottomneg=np.zeros(len(rows))
    for j,(label,c) in enumerate(zip(['training mean','user bias','movie bias',effect_label],['#c3c9ce',BLUE,ORANGE,TEAL])):
        v=components[:,j];bottom=np.where(v>=0,bottompos,bottomneg);ax.bar(x,v,bottom=bottom,label=label,color=c)
        bottompos+=np.maximum(v,0);bottomneg+=np.minimum(v,0)
    prediction=components.sum(1);ax.scatter(x,prediction,c='black',s=20,label='prediction',zorder=4)
    ax.scatter(x,d['y'][rows],marker='x',s=45,c='#7d2151',label='true rating',zorder=4)
    ax.set_xticks(x,[f'row {int(r)}\nu{int(a)} / m{int(b)}' for r,a,b in zip(rows,u,i)])
    ax.set(ylabel='Rating contribution',title=name)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.01),ncol=3,fontsize=8)
    ax.set_ylim(min(bottomneg)-.4,max(max(bottompos),5)*1.28);f.tight_layout();return f

def projection(g=None,arrays=None,record=None):
    a=dict(np.load(BASE/'movie-projection.npz')) if arrays is None else arrays
    r=json.loads((BASE/'movie-projection.json').read_text('utf-8')) if record is None else record
    f,ax=plt.subplots(figsize=(12,6));colors=['#bca35e','#c94b42','#276f9e'];names=['Drama / Musical','Thriller / Horror / Crime',"Adventure / Animation / Children's"]
    for j,(c,name) in enumerate(zip(colors,names)):
        m=a['labels']==j;ax.scatter(a['xy'][m,0],a['xy'][m,1],s=12,alpha=.72,color=c,label=f'{name} ({int(m.sum())})')
    ax.legend(loc='upper left',bbox_to_anchor=(1.01,1),ncol=1,fontsize=9,framealpha=.95)
    ax.set(xlabel='t-SNE dimension 1',ylabel='t-SNE dimension 2',title=f"{r['movie_count']} movies | perplexity {r['perplexity']:g} | top-{r['neighbor_count']} retention {r['mean_neighbor_retention']:.3f}")
    f.tight_layout();return f

def coordinates(g):
    a=g['factorization_coordinates'];f,ax=plt.subplots(1,2,figsize=(9.5,4))
    for aa,points,title in [(ax[0],np.array(a['V']),'Original item vectors'),(ax[1],np.array(a['transformed_V']),'Rescaled item vectors')]:
        aa.scatter(points[:,0],points[:,1],s=80,c=[BLUE,ORANGE,TEAL])
        for j,p in enumerate(points):aa.annotate(f'm{j}',p,xytext=(5,5),textcoords='offset points')
        spread=np.ptp(points,axis=0);margin=np.maximum(spread*.4,.35)
        aa.set_xlim(points[:,0].min()-margin[0],points[:,0].max()+margin[0]);aa.set_ylim(points[:,1].min()-margin[1],points[:,1].max()+margin[1])
        aa.set(xlabel='Coordinate 1',ylabel='Coordinate 2',title=title);aa.set_aspect('equal')
    f.suptitle('The paired user transformation keeps all rating predictions unchanged')
    f.tight_layout();return f

def classifier(g):
    a=g['rating_classifier'];f,ax=plt.subplots(1,2,figsize=(9.5,3.7))
    ax[0].bar(a['ratings'],a['probability'],color=BLUE);ax[0].axvline(a['expected_rating'],ls='--',color=ORANGE,label=f"mean {a['expected_rating']:.3f}")
    ax[0].set(xlabel='Rating',ylabel='Probability',title='Five-class output');ax[0].legend()
    values=[a['expected_squared_error_mean'],a['expected_squared_error_mode']]
    ax[1].bar(['Expected rating','Argmax rating'],values,color=[ORANGE,BLUE])
    for j,v in enumerate(values):ax[1].text(j,v,f'{v:.4f}',ha='center',va='bottom')
    ax[1].set(ylabel='Expected squared error',title='Decision under squared-error loss',ylim=(0,max(values)*1.2));f.tight_layout();return f

def aggregation(g):
    a=g['rmse_aggregation'];f,ax=plt.subplots(1,2,figsize=(9.6,3.8))
    v=np.square(a['errors']);ax[0].bar(range(1,len(v)+1),v,color=[BLUE]*3+[ORANGE]);ax[0].set(xlabel='Rating entry',ylabel='Squared error',title='First batch: 3 entries; last batch: 1')
    vals=[a['micro_RMSE'],a['incorrect_mean_batch_RMSE']]
    ax[1].bar(['sqrt(total SSE / N)','Mean of batch RMSE'],vals,color=[BLUE,ORANGE])
    for j,v in enumerate(vals):ax[1].text(j,v,f'{v:.6f}',ha='center',va='bottom')
    ax[1].set(ylabel='Reported value',ylim=(0,max(vals)*1.2),title='Combine sums before the square root');f.tight_layout();return f

def parameter_budget(g):
    rows=g['parameter_counts']['rows'];x=np.arange(len(rows));f,ax=plt.subplots(figsize=(9,4))
    for shift,key,c,label in [(-.18,'mf_with_bias',BLUE,'MF + bias'),(.18,'dnn_total',ORANGE,'TA DNN 150/50/1')]:
        ax.bar(x+shift,[r[key] for r in rows],width=.36,color=c,label=label)
    ax.set_yscale('log');ax.set_xticks(x,[str(r['k']) for r in rows]);ax.set(xlabel='Latent dimension',ylabel='Parameter count (log scale)',title='Direct ID rows: 6041 users + 3953 movies');ax.legend();f.tight_layout();return f

DRAWINGS={'01-observed':observed,'02-tiny-training':tiny,'03-real-results':real_results,'04-regularization-curves':training_curves,
          '05-normalization':normalization,'06-rating-decomposition':decomposition,'07-movie-projection':projection,
          '08-coordinate-change':coordinates,'09-five-classes':classifier,'10-rmse-batches':aggregation,'11-parameter-budget':parameter_budget}
def make_all(out=BASE):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);g=inputs();manifest=[]
    for name,fn in DRAWINGS.items():
        f=fn(g);path=out/(name+'.png');f.savefig(path,dpi=150,bbox_inches='tight');plt.close(f)
        manifest.append({'file':str(path),'function':fn.__name__})
    (out/'figure-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n','utf-8');return manifest
if __name__=='__main__':
    print(json.dumps(make_all(),indent=2))
