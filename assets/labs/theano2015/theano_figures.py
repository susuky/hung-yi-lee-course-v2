"""Figures for Theano 2015 lessons. Plot functions accept computed records."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
ROOT=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150,'savefig.facecolor':'white'})
BLUE='#2463a6';ORANGE='#df782b';GREEN='#21867a';RED='#bf4050'
def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def finish(fig,path=None):
    if path:fig.savefig(path,bbox_inches='tight',dpi=160)
    return fig
def neuron_plot(record,path=None):
    a=record['states'];step=[r['step'] for r in a]
    fig,axs=plt.subplots(1,3,figsize=(12,3.4),layout='constrained')
    axs[0].plot(step,[r['y'] for r in a],color=BLUE,label='prediction')
    axs[0].axhline(record['input']['target'],ls='--',color=ORANGE,label='target')
    axs[0].set(xlabel='Update',ylabel='Output',title='Sigmoid output');axs[0].legend()
    axs[1].plot(step,[r['cost'] for r in a],color=RED);axs[1].set(xlabel='Update',ylabel='Squared error',title='Loss at the current parameters')
    w=np.array([r['w'] for r in a])
    for j in range(w.shape[1]):axs[2].plot(step,w[:,j],label=f'w{j+1}')
    axs[2].plot(step,[r['b'] for r in a],ls='--',label='bias')
    axs[2].set(xlabel='Update',ylabel='Parameter',title=f"Learning rate = {record['input']['eta']:g}");axs[2].legend()
    return finish(fig,path)
def matrix_panel(ax,a,title,cmap='Blues'):
    a=np.asarray(a);lim=max(1e-9,float(np.abs(a).max()))
    ax.imshow(a,cmap=cmap,aspect='equal',vmin=-lim if cmap=='RdBu_r' else None,vmax=lim)
    for (i,j),v in np.ndenumerate(a):ax.text(j,i,f'{v:.3f}',ha='center',va='center',color='black',bbox={'facecolor':'white','alpha':.78,'pad':2,'edgecolor':'none'})
    ax.set_xticks(range(a.shape[1]),[str(i+1) for i in range(a.shape[1])]);ax.set_yticks(range(a.shape[0]),[str(i+1) for i in range(a.shape[0])])
    ax.set_title(title)
def batch_plot(record,path=None):
    fig,axs=plt.subplots(2,3,figsize=(10,5.4),layout='constrained')
    for ax,key,title in zip(axs.flat,['WX','Z','Y','dZ','dW','db'],['W @ X','Z = W @ X + b[:, None]','Y = sigmoid(Z)','dL / dZ','dL / dW','dL / db']):
        a=np.asarray(record[key]);a=a[:,None] if a.ndim==1 else a
        matrix_panel(ax,a,title,'RdBu_r' if key.startswith('d') else 'Blues')
    fig.suptitle(f"Sum of squared errors / {np.array(record['input']['X']).shape[1]} samples = {record['cost_per_sample']:.6f}")
    return finish(fig,path)
def xor_plot(path=None):
    h=load(ROOT/'training-xor/history.json');e=np.array([x['epoch'] for x in h]);p=np.array([x['outputs'] for x in h])
    fig,axs=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    for j,label in enumerate(['00 -> 0','01 -> 1','10 -> 1','11 -> 0']):axs[0].plot(e,p[:,j],label=label)
    axs[0].set(xlabel='Epoch (4 SGD updates each)',ylabel='Output',title='Four inputs at the same checkpoint');axs[0].legend()
    axs[1].plot(e,[x['bce_mean'] for x in h],color=RED);axs[1].set(xlabel='Epoch',ylabel='Mean BCE',yscale='log',title='100,000 epochs / 400,000 updates')
    return finish(fig,path)
def miku_image_plot(path=None,probabilities=None,threshold=.5):
    p=np.load(ROOT/'training-miku/predictions.npz');raw=np.loadtxt(ROOT/'original-miku-data.txt',dtype=np.float32)
    xs=np.unique(raw[:,0]);ys=np.unique(raw[:,1]);extent=[xs.min(),xs.max(),ys.min(),ys.max()]
    ref=p['grid_reference'].reshape(len(xs),len(ys)).T
    prob=(p['grid_probability'] if probabilities is None else np.asarray(probabilities)).reshape(len(xs),len(ys)).T
    wrong=(prob>=threshold)!=ref.astype(bool)
    fig,axs=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    for ax,a,title,cmap in zip(axs,[ref,prob,wrong],['Original coordinate labels','2-64-64-1 probability',f'Threshold {threshold:g}: wrong coordinates'],['Blues','viridis','Reds']):
        im=ax.imshow(a,origin='lower',extent=extent,cmap=cmap,vmin=0,vmax=1,interpolation='nearest')
        ax.set(title=title,xlabel='x',ylabel='y (image coordinate)');ax.invert_yaxis()
    fig.colorbar(axs[1].images[0],ax=axs[1],shrink=.7,label='P(label = 1)')
    return finish(fig,path)
def miku_curve_plot(path=None):
    h=load(ROOT/'training-miku/history.json');r=load(ROOT/'training-miku/results.json')
    fig,axs=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
    for split,color in [('train',BLUE),('valid',ORANGE)]:
        e=[x['epoch'] for x in h]
        for ax,key in zip(axs,['mse','accuracy']):ax.plot(e,[x[split][key] for x in h],label=split,color=color)
    for ax in axs:ax.axvline(r['best_epoch'],ls=':',color=GREEN,label='selected epoch');ax.set_xlabel('Epoch');ax.legend()
    axs[0].set(ylabel='MSE',title='Checkpoint selected by validation MSE')
    axs[1].set(ylabel='Accuracy',title='Coordinate classification\n(saved threshold = 0.5)')
    return finish(fig,path)
def rnn_plot(record,path=None):
    n=len(record['output']);t=np.arange(1,n+1)
    fig,axs=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
    axs[0].plot(np.arange(n+1),record['hidden_with_initial'],'o-',label='hidden a',color=BLUE)
    axs[0].plot(t,record['output'],'s-',label='linear output y',color=ORANGE)
    if record['input']['last_only']:axs[0].scatter([n],[record['input']['last_target']],marker='x',s=80,color=RED,label='last target')
    else:axs[0].plot(t,record['input']['targets'],'x--',label='targets',color=RED)
    axs[0].set(xlabel='Time',ylabel='Value');axs[0].set_title('Forward values',pad=34);axs[0].legend(loc='lower left',bbox_to_anchor=(0,1.01),ncol=3,fontsize=8,columnspacing=.8,handlelength=1.5,borderaxespad=0,framealpha=1,facecolor='white')
    axs[1].bar(t,record['dz'],color=[BLUE if v>=0 else RED for v in record['dz']]);axs[1].axhline(0,color='gray',lw=.7)
    axs[1].set(xlabel='Time',ylabel='dL / dz at each time',title='Backward signals')
    names=['wi','wh','bh','wo','bo'];a=np.array([[c[k] for k in names] for c in record['parameter_contributions']])
    matrix_panel(axs[2],a,'Time contributions\n(each column sums to one gradient)','RdBu_r')
    axs[2].set_xticks(range(5),names);axs[2].set_ylabel('Time')
    return finish(fig,path)
def mask_plot(record,path=None):
    fig,axs=plt.subplots(1,4,figsize=(12,3.5),layout='constrained')
    for ax,a,title in zip(axs,[record['input']['X'],record['input']['mask'],record['forward'],record['backward_aligned']],['Input (time x batch)','Mask','Forward, with padding held','Backward, aligned to input']):
        matrix_panel(ax,a,title);ax.set_xlabel('Sequence');ax.set_ylabel('Time')
    return finish(fig,path)
def adding_training_plot(path=None):
    fig,axs=plt.subplots(2,2,figsize=(10,8),layout='constrained')
    for j,kind in enumerate(['short','original-length']):
        folder=ROOT/('training-adding-'+kind);h=load(folder/'history.json');r=load(folder/'results.json');d=np.load(folder/'evaluation-data.npz');p=np.load(folder/'predictions.npz')
        steps=[x['step'] for x in h];axs[0,j].plot(steps,[x['valid']['mse'] for x in h],color=BLUE,label='validation MSE')
        axs[0,j].axhline(r['valid']['constant_one_mse'],ls='--',color=ORANGE,label='constant 1 on validation')
        axs[0,j].axvline(r['best_step'],ls=':',color=GREEN,label=f"selected step {r['best_step']}")
        axs[0,j].set(title=('Length 10-14' if j==0 else 'Length 50-54'),xlabel='Update',ylabel='MSE')
        axs[0,j].legend(fontsize=9,facecolor='white',framealpha=1)
        y=d['test_Y'];pr=p['test'];lo=min(float(y.min()),float(pr.min()),1.);hi=max(float(y.max()),float(pr.max()),1.);pad=.05*(hi-lo)
        axs[1,j].scatter(y,pr,s=10,alpha=.35,color=BLUE)
        axs[1,j].plot([lo-pad,hi+pad],[lo-pad,hi+pad],ls=':',color=GREEN,label='perfect prediction')
        axs[1,j].axhline(1,ls='--',color=ORANGE,label='constant 1')
        axs[1,j].set(xlabel='Target sum',ylabel='Prediction',title=f"Test MSE {r['test']['mse']:.6f}",xlim=(lo-pad,hi+pad),ylim=(lo-pad,hi+pad))
        axs[1,j].legend(fontsize=9)
    return finish(fig,path)

def adding_zoom_plot(path=None):
    fig,axs=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    for ax,kind in zip(axs,['short','original-length']):
        folder=ROOT/('training-adding-'+kind);h=load(folder/'history.json');r=load(folder/'results.json');cfg=load(folder/'config.json')
        h=[row for row in h if row['step']>=100]
        ax.plot([row['step'] for row in h],[row['valid']['mse'] for row in h],'o-',color=BLUE,ms=3,label='validation MSE')
        ax.axhline(r['valid']['constant_one_mse'],ls='--',color=ORANGE,label='constant 1, same validation set')
        ax.axvline(r['best_step'],ls=':',color=GREEN,label='selected step')
        ax.set(title=f"Length {cfg['length_low']}-{cfg['length_high_exclusive']-1}: after update 100",
               xlabel='Update',ylabel='Validation MSE')
        ax.legend(fontsize=9,facecolor='white',framealpha=1)
    return finish(fig,path)

def main():
    r=load(ROOT/'results.json')
    jobs=[('01-neuron.png',lambda p:neuron_plot(r['neuron'],p)),
          ('02-xor-training.png',xor_plot),
          ('03-miku-image.png',miku_image_plot),
          ('04-miku-training.png',miku_curve_plot),
          ('05-minibatch.png',lambda p:batch_plot(r['minibatch'],p)),
          ('06-rnn-gradients.png',lambda p:rnn_plot(r['rnn']['all_times'],p)),
          ('07-masked-sequences.png',lambda p:mask_plot(r['masked_batch'],p)),
          ('08-adding-training.png',adding_training_plot),('09-adding-zoom.png',adding_zoom_plot)]
    for name,fn in jobs:
        fig=fn(ROOT/name);plt.close(fig)
    from PIL import Image
    out=[dict(path='assets/labs/theano2015/'+name,width=Image.open(ROOT/name).width,height=Image.open(ROOT/name).height) for name,fn in jobs]
    (ROOT/'figure-manifest.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
    print(json.dumps(out))
if __name__=='__main__':main()
