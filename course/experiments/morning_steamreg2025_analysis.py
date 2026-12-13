"""Plot real HW5 CPU results and derive a few small, exact teaching examples."""
from pathlib import Path
import csv,json,math
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from morning_steamreg2025_mechanics import read_rows,numeric_matrix,split_indices

OUT=Path('experiments/output/morning-steamreg2025')
FIG=Path('assets/diagrams/morning-steamreg2025')
FIG.mkdir(parents=True,exist_ok=True)
result=json.loads((OUT/'training-results.json').read_text(encoding='utf-8'))
models={m['name']:m for m in result['models']}
rows=read_rows('train');train_idx,dev_idx=split_indices(len(rows),False)
plt.rcParams.update({'font.size':12,'axes.spines.top':False,'axes.spines.right':False,
                     'figure.dpi':130,'savefig.dpi':130,'font.family':'DejaVu Sans'})
BLUE='#2478a9';ORANGE='#d66a28';GREEN='#27856d';PURPLE='#8358a7'
def save(fig,name):
    fig.savefig(FIG/(name+'.png'),bbox_inches='tight',facecolor='white')
    plt.close(fig)
def loadcsv(name):
    with (OUT/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def history(name):
    r=loadcsv(name+'-history.csv')
    return {k:np.array([float(a[k]) if a[k] not in ('','None') else np.nan for a in r]) for k in r[0]}
def predictions(name):
    r=loadcsv(name+'-dev-predictions.csv')
    return r,np.array([float(a['truth']) for a in r]),np.array([float(a['prediction']) for a in r])
derived={'settings':result['settings'],'errors':{},'shape_example':{},'fresh_reload':{}}
for name in models:
    data,y,p=predictions(name);e=p-y;se=e**2;order=np.argsort(se)[::-1]
    grouped=[]
    for lo,hi in [(0,60),(60,70),(70,80),(80,101)]:
        mask=(y>=lo)&(y<hi)
        grouped.append({'true_score_range':[lo,hi],'n':int(mask.sum()),
                        'rmse':float(np.sqrt(np.mean(se[mask]))),'mean_error':float(e[mask].mean())})
    derived['errors'][name]={'total_squared_error':float(se.sum()),
        'largest_one_squared_error_fraction':float(se[order[:1]].sum()/se.sum()),
        'largest_five_squared_error_fraction':float(se[order[:5]].sum()/se.sum()),
        'groups':grouped,'largest_five':[dict(data[i],squared_error=float(se[i])) for i in order[:5]]}
a=loadcsv('selected_mlp-test-float.csv');b=loadcsv('reloaded/test-float.csv')
derived['fresh_reload']={'rows':len(b),'epoch':375,'max_abs_prediction_difference':
    max(abs(float(x['prediction'])-float(y['prediction'])) for x,y in zip(a,b))}
z=torch.tensor([[-1.],[1.]],dtype=torch.float64)
u=torch.tensor([[-1.],[1.]],dtype=torch.float64)
for name,target in [('matching_column',u),('flattened_target',u[:,0])]:
    w=torch.tensor(.5,dtype=torch.float64,requires_grad=True)
    bias=torch.tensor(.2,dtype=torch.float64,requires_grad=True)
    p=w*z+bias;err=p-target;loss=(err**2).mean();loss.backward()
    derived['shape_example'][name]={'prediction_shape':list(p.shape),'target_shape':list(target.shape),
        'error_shape':list(err.shape),'error':err.detach().tolist(),'mse':loss.item(),
        'dw':w.grad.item(),'db':bias.grad.item()}
(OUT/'analysis.json').write_text(json.dumps(derived,ensure_ascii=False,indent=2),encoding='utf-8')
# 1. Raw feature relationships. Correlations are always on the raw values.
y=numeric_matrix(rows,['metacritic_score']).ravel()[train_idx]
fig,axes=plt.subplots(1,2,figsize=(11.8,4.6),layout='constrained')
for ax,field,color in zip(axes,['pct_pos_total','positive'],[GREEN,BLUE]):
    x=numeric_matrix(rows,[field]).ravel()[train_idx]
    ax.scatter(x,y,s=16,alpha=.45,color=color,edgecolors='none')
    ax.set_xlabel(field);ax.set_ylabel('Metacritic score')
    ax.set_title('600 training rows | raw Pearson r = %.4f'%np.corrcoef(x,y)[0,1])
    ax.set_ylim(43,100);ax.grid(alpha=.18)
    if field=='positive':
        ax.set_xscale('symlog',linthresh=1);ax.set_xlim(0,float(x.max())*1.2);ax.set_xlabel('positive count (symlog axis)')
    else:
        ax.axvline(-1,color=ORANGE,lw=1,ls=':');ax.set_xlim(-6,104)
        ax.text(.03,.06,'-1 is present in the CSV',transform=ax.transAxes,color=ORANGE)
save(fig,'feature-scatter')
# 2. Identical architecture / update count, changed learning rate or one feature.
fig,ax=plt.subplots(figsize=(10.2,5.5),layout='constrained')
for name,label,color in [('default_linear_slow','Default 4, Adam 1e-5',ORANGE),
                        ('default_linear','Default 4, Adam 1e-3',BLUE),
                        ('selected_linear','Replace recommendations with pct_pos_total, Adam 1e-3',GREEN)]:
    h=history(name);ax.plot(h['epoch'],h['dev_raw_rmse'],label=label,color=color,lw=2)
ax.axhline(result['constant_baseline']['dev_rmse'],color='#555',ls='--',label='Predict training mean: 7.0235')
ax.set(xlabel='Epoch (5 parameter updates per epoch)',ylabel='Validation RMSE, original score units',
       title='600 train / 200 validation | same split, seed and batch order',ylim=(3,14),xlim=(0,1000))
ax.grid(alpha=.2);ax.legend(fontsize=10,loc='center right')
save(fig,'linear-curves')
# 3. Post-epoch eval-mode training and validation metrics; all 1001 saved points.
fig,axes=plt.subplots(1,2,figsize=(12,4.9),layout='constrained')
for name,color,label in [('default_mlp',BLUE,'Default 4'),('selected_mlp',GREEN,'Selected 4')]:
    h=history(name)
    for field,ls,suffix in [('train_raw_rmse','--','train'),('dev_raw_rmse','-','validation')]:
        axes[0].plot(h['epoch'],h[field],color=color,ls=ls,lw=1.7,label=label+' '+suffix)
h=history('selected_mlp')
axes[1].plot(h['epoch'],h['train_raw_rmse'],color=GREEN,ls='--',label='Train (eval mode)')
axes[1].plot(h['epoch'],h['dev_raw_rmse'],color=GREEN,label='Validation')
axes[1].scatter([375],[models['selected_mlp']['best_dev_rmse']],color=ORANGE,zorder=5)
axes[1].annotate('Best epoch 375: 3.7934',(375,3.7934019707),xytext=(420,4.04),
                 arrowprops={'arrowstyle':'->','color':ORANGE},fontsize=10,color=ORANGE)
axes[1].annotate('Epoch 1000: 3.9506',(1000,3.9505646935),xytext=(660,4.13),
                 arrowprops={'arrowstyle':'->','color':'#555'},fontsize=10)
axes[0].set(title='MLP 4 -> 32 -> 16 -> 1 | dropout 0.3',xlim=(0,1000),ylim=(3.3,7.6))
axes[1].set(title='Selected 4: zoom into epochs 200-1000',xlim=(200,1000),ylim=(3.62,4.23))
for ax in axes:ax.set(xlabel='Epoch',ylabel='RMSE, original score units');ax.grid(alpha=.2);ax.legend(fontsize=9)
save(fig,'mlp-curves')
# 4. Continuous and exported (rounded) predictions use the very same checkpoint.
names=list(models);labels=['Linear, default, 1e-5','Linear, default, 1e-3','Linear, selected, 1e-3','MLP, default, 1e-3','MLP, selected, 1e-3']
fig,ax=plt.subplots(figsize=(10.6,5.2),layout='constrained')
positions=np.arange(len(names))
for offset,field,label,color in [(-.17,'best_dev_rmse','Continuous prediction',BLUE),
                                (.17,'dev_rmse_after_rounding','np.round -> integer',ORANGE)]:
    vals=[models[n][field] for n in names]
    bars=ax.barh(positions+offset,vals,height=.3,label=label,color=color)
    ax.bar_label(bars,labels=['%.4f'%v for v in vals],padding=3,fontsize=10)
ax.set_yticks(positions,labels);ax.invert_yaxis();ax.set_xlim(0,14)
ax.set(xlabel='RMSE on the same 200 validation rows (lower is better)',title='Rounding changes the predictions being evaluated')
ax.grid(axis='x',alpha=.2);ax.legend(loc='lower right',fontsize=10)
save(fig,'validation-comparison')
# 5. A precisely calculable demonstration of fitting PCA before versus after splitting.
train=np.array([[-2,0],[2,0],[0,-1],[0,1]],float);dev=np.array([[0,8],[0,-8]],float)
fig,axes=plt.subplots(1,2,figsize=(10.2,5.2),layout='constrained')
for ax,axis,title in zip(axes,[0,1],['Fit PCA on 4 training points','Fit PCA on all 6 points']):
    ax.scatter(train[:,0],train[:,1],s=65,color=BLUE,label='Train')
    ax.scatter(dev[:,0],dev[:,1],s=80,marker='x',color=ORANGE,label='Validation')
    if axis==0:ax.axhline(0,color=GREEN,lw=2,label='Retained PC1: x direction')
    else:ax.axvline(0,color=GREEN,lw=2,label='Retained PC1: y direction')
    for point in train:
        proj=point.copy();proj[1-axis]=0
        ax.plot([point[0],proj[0]],[point[1],proj[1]],color='#777',ls=':',lw=1.7)
    ax.set(xlim=(-9,9),ylim=(-9,9),xlabel='x',ylabel='y',title=title,aspect='equal')
    ax.grid(alpha=.18);ax.legend(fontsize=9,loc='upper left')
axes[0].set_title('Fit PCA on 4 training points\nPopulation covariance = diag(2, 0.5)')
axes[1].set_title('Fit PCA on all 6 points\nPopulation covariance = diag(4/3, 65/3)')
save(fig,'pca-fit-scope')
# 6. Each dot is one labeled validation game.
fig,axes=plt.subplots(1,2,figsize=(10.7,5.1),layout='constrained')
for ax,name,color in zip(axes,['selected_linear','selected_mlp'],[BLUE,GREEN]):
    _,y,p=predictions(name)
    ax.scatter(y,p,s=25,alpha=.6,color=color,edgecolors='none')
    ax.plot([45,100],[45,100],color='#555',ls='--',label='Prediction = target')
    ax.set(xlim=(44,100),ylim=(44,100),aspect='equal',xlabel='True score',ylabel='Predicted score',
           title=name.replace('_',' ')+' | RMSE %.4f'%models[name]['best_dev_rmse'])
    ax.grid(alpha=.2);ax.legend(fontsize=10,loc='upper left')
save(fig,'predictions')
# 7. Signed errors within bins of the true score. Bins are an analysis after fitting.
fig,axes=plt.subplots(1,2,figsize=(11.8,4.9),layout='constrained')
for name,label,color in [('default_linear','Default linear',BLUE),('selected_linear','Selected linear',PURPLE),('selected_mlp','Selected MLP',GREEN)]:
    groups=derived['errors'][name]['groups'];x=np.arange(4)
    axes[0].plot(x,[g['rmse'] for g in groups],'o-',label=label,color=color)
    axes[1].plot(x,[g['mean_error'] for g in groups],'o-',label=label,color=color)
counts=[g['n'] for g in groups];ticklabels=[s+'\nn='+str(n) for s,n in zip(['<60','60-69','70-79','80-100'],counts)]
for ax in axes:ax.set_xticks(np.arange(4),ticklabels);ax.set_xlabel('True-score group');ax.grid(alpha=.2);ax.legend(fontsize=10)
axes[0].set(ylabel='Within-group RMSE',title='Where is the error concentrated?')
axes[1].set(ylabel='Mean(prediction - target)',title='Positive = overprediction');axes[1].axhline(0,color='#555',ls='--')
save(fig,'error-breakdown')
print(json.dumps(derived,ensure_ascii=False))
print('figures',len(list(FIG.glob('*.png'))))
