"""Figures drawn from saved measurements and explicit mathematical examples."""
from pathlib import Path
import json, shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from scipy.special import softmax
from train import make_model

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results';FIG=ROOT/'figures'
COLORS=['#176f68','#377eb8','#9c6b20','#9860a8','#bc5147']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.2,'savefig.facecolor':'white'})
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def save(fig,name):
    fig.savefig(FIG/name,dpi=155,bbox_inches='tight');plt.close(fig)
def run(name):return read(OUT/name/'result.json')

def render():
    FIG.mkdir(exist_ok=True);m=read(OUT/'mechanics.json');manifest=read(OUT/'manifest-all.json')
    data=np.load(ROOT/'data/digits-split.npz');x=data['x'];y=data['y'];test=data['test']
    transforms=np.load(ROOT/'data/transformations.npz')

    fig,axs=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for color,(rate,rows) in zip(COLORS,m['geometry']['curves'].items()):
        t=[r['step'] for r in rows]
        axs[0,0].plot(t,[r['loss'] for r in rows],label='learning rate '+rate,color=color)
        axs[0,1].semilogy(t,[r['gradient_norm'] for r in rows],label=rate,color=color)
    axs[0,0].set(title='Convex quadratic: loss can flatten above zero',xlabel='Updates',ylabel='Loss')
    axs[0,1].set(title='At rate 0.02, the gradient norm stays near 100',xlabel='Updates',ylabel='Full gradient norm')
    v=m['gradient_measurement']['fixed_prediction']
    axs[1,0].plot(v['s'],v['cross_entropy'],'o-',label='Cross-entropy',color=COLORS[0])
    axs[1,0].plot(v['s'],v['class_error'],'s--',label='Classification error',color=COLORS[4])
    axs[1,0].set(title='One correct prediction, different confidence',xlabel='Logit s in [s, 0], true class 0',ylabel='Loss / error')
    axs[1,1].bar(['Individual 1','Individual 2','Mean vector'],[-1,1,0],color=[COLORS[0],COLORS[4],'#555555'])
    axs[1,1].axhline(0,color='black',lw=.8);axs[1,1].set(title='Opposite gradients at the full-loss minimum',ylabel='Gradient at theta = 0')
    axs[0,0].legend();axs[1,0].legend();save(fig,'plateau-and-gradients.png')

    axis=np.linspace(-1.3,1.3,160);xx,yy=np.meshgrid(axis,axis);zz=xx*xx+yy*yy+4*xx*yy
    fig,axs=plt.subplots(1,2,figsize=(11,4.8),layout='constrained')
    cs=axs[0].contourf(xx,yy,zz,levels=24,cmap='RdBu_r');fig.colorbar(cs,ax=axs[0],label='f(x,y)')
    t=np.linspace(-1,1,100)
    axs[0].plot(t,t,color='#111111',label='y = x: positive curvature')
    axs[0].plot(t,-t,'--',color='#111111',label='y = -x: negative curvature')
    axs[0].scatter([0],[0],color='black');axs[0].set(xlabel='x',ylabel='y',aspect='equal',title='x^2 + y^2 + 4xy');axs[0].legend(fontsize=8)
    axs[1].plot(t,t*t,label='Along x or y axis',color=COLORS[1])
    axs[1].plot(t,6*t*t,label='Along (t,t)',color=COLORS[0])
    axs[1].plot(t,-2*t*t,label='Along (t,-t)',color=COLORS[4])
    axs[1].set(title='Coordinate slices miss the downhill direction',xlabel='t',ylabel='Function value');axs[1].legend()
    save(fig,'saddle-directions.png')

    f=m['finite_interpolation'];fig,ax=plt.subplots(figsize=(8,4.4),layout='constrained')
    ax.plot(f['grid'],f['predictions'],color=COLORS[0],label='Four ReLU basis functions')
    ax.scatter(f['x'],f['y'],s=65,color=COLORS[4],zorder=4,label='Four arbitrary targets')
    ax.set(xlabel='x',ylabel='Output',title='Fit the observed points exactly; inspect the spaces between them');ax.legend()
    save(fig,'finite-sample-interpolation.png')

    indices=data['train'][:6];perm=transforms['shared_permutation'];per_image=transforms['per_image_permutation']
    arrays=[x,x[:,perm],np.take_along_axis(x,per_image,axis=1),transforms['gaussian'],x]
    names=['Clean','Same permutation','Per-image permutation','Gaussian input','Fixed random label']
    fig,axs=plt.subplots(5,6,figsize=(12,9),layout='constrained')
    for r,(array,name) in enumerate(zip(arrays,names)):
        for col,index in enumerate(indices):
            ax=axs[r,col];kwargs={'vmin':0,'vmax':1} if r!=3 else {}
            ax.imshow(array[index].reshape(8,8),cmap='gray',**kwargs);ax.set_xticks([]);ax.set_yticks([])
            label=transforms['random_y'][index] if r==4 else y[index]
            ax.set_title('target '+str(label),fontsize=10)
            if col==0:ax.set_ylabel(name,fontsize=10)
    fig.suptitle('Six fixed training examples under each transformation')
    save(fig,'input-transformations.png')

    fig,axs=plt.subplots(1,3,figsize=(16,4.5),layout='constrained')
    variants=list(manifest['memorization'])
    labels=['Clean','Shared pixels','Per-image pixels','Gaussian','Random labels']
    for color,name,label in zip(COLORS,variants,labels):
        r=run(name);h=r['history'];epochs=[v['epoch'] for v in h]
        axs[0].semilogy(epochs,[v['train_ce'] for v in h],label=label,color=color)
        axs[1].plot(epochs,[v['train_accuracy'] for v in h],color=color)
    pos=np.arange(len(variants));train_acc=[run(n)['final']['train']['accuracy'] for n in variants];test_acc=[run(n)['final']['test']['accuracy'] for n in variants]
    axs[2].bar(pos-.17,train_acc,.34,color='#9faab6',label='Train')
    axs[2].bar(pos+.17,test_acc,.34,color=COLORS[0],label='Held-out test')
    axs[2].set_xticks(pos,labels,rotation=35,ha='right');axs[2].set_ylim(0,1.08)
    for i,v in enumerate(test_acc):axs[2].text(i+.17,v+.025,f'{v:.1%}',ha='center',fontsize=9)
    axs[0].set(xlabel='Epoch',ylabel='Training cross-entropy',title='Same architecture and update budget');axs[0].legend(fontsize=8)
    axs[1].set(xlabel='Epoch',ylabel='Training accuracy',title='All five runs reach 1,000 / 1,000')
    axs[2].set(ylabel='Accuracy',title='After 200 epochs');axs[2].legend()
    save(fig,'memorization-results.png')

    fig,axs=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    for color,(rate,item) in zip(COLORS,manifest['noise'].items()):
        r=run(item['run']);h=r['history'];epochs=[v['epoch'] for v in h]
        axs[0].plot(epochs,[v['train_accuracy'] for v in h],color=color,label='replace '+rate)
        axs[0].plot(epochs,[v['dev_accuracy'] for v in h],color=color,ls=':')
        axs[1].plot([v['epoch'] for v in r['csr']],[v['ratio'] for v in r['csr']],'o-',color=color,label=rate)
    axs[0].set(xlabel='Epoch',ylabel='Accuracy',title='Solid: noisy train labels; dotted: clean dev labels',ylim=(0,1.03))
    axs[1].set(xlabel='Epoch',ylabel='Estimated CSR',title='128 fixed dev inputs, radius 0.1 in [0,1]',ylim=(0,1.03))
    axs[0].legend(fontsize=9);axs[1].legend(title='Replacement rate',fontsize=9)
    save(fig,'noise-learning-and-csr.png')

    stored=np.load(OUT/'noise-0.8/csr-final.npz');found=np.flatnonzero(stored['found'])[:4]
    model=make_model();model.load_state_dict(torch.load(OUT/'noise-0.8/final.pt',map_location='cpu',weights_only=True));model.eval()
    with torch.no_grad():new=model(torch.from_numpy(stored['witness'][found])).argmax(1).numpy()
    fig,axs=plt.subplots(3,len(found),figsize=(2.7*len(found),7),squeeze=False,layout='constrained')
    for j,i in enumerate(found):
        original=stored['x'][i].reshape(8,8);witness=stored['witness'][i].reshape(8,8);delta=witness-original
        axs[0,j].imshow(original,cmap='gray',vmin=0,vmax=1)
        axs[0,j].set_title(f'true {y[stored["dev_indices"][i]]}; prediction {stored["base_prediction"][i]}')
        axs[1,j].imshow(witness,cmap='gray',vmin=0,vmax=1);axs[1,j].set_title('new prediction '+str(new[j]))
        axs[2,j].imshow(delta,cmap='RdBu_r',vmin=-.1,vmax=.1);axs[2,j].set_title(f'max |change| = {abs(delta).max():.3f}')
        for ax in axs[:,j]:ax.set_xticks([]);ax.set_yticks([])
    for ax,label in zip(axs[:,0],['Original input','A found witness','Change, range -0.1 to +0.1']):ax.set_ylabel(label)
    fig.suptitle('CSR searches for a changed prediction, with the trained weights held fixed')
    save(fig,'csr-witnesses.png')

    temp=m['distillation']['temperature'];fig,axs=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
    pos=np.arange(3)
    for offset,T,color in [(-.25,1.,COLORS[0]),(0,3.,COLORS[1]),(.25,10.,COLORS[4])]:
        row=next(v for v in temp['rows'] if v['T']==T)
        axs[0].bar(pos+offset,row['teacher'],width=.24,label='T = '+str(int(T)),color=color)
    axs[0].set_xticks(pos,['Class 0','Class 1','Class 2']);axs[0].set(ylabel='Teacher probability',title='Same logits [2, -1, 0.5], different temperatures');axs[0].legend()
    rows=temp['rows'];tt=[v['T'] for v in rows]
    axs[1].loglog(tt,[np.linalg.norm(v['raw_CE_gradient']) for v in rows],'o-',label='Raw CE gradient')
    axs[1].loglog(tt,[np.linalg.norm(v['T2_scaled_gradient']) for v in rows],'s-',label='T^2-scaled CE gradient')
    axs[1].axhline(np.linalg.norm(temp['centered_logit_limit']),color='black',ls=':',label='Centered-logit high-T limit')
    axs[1].set(xlabel='Temperature',ylabel='Student logit gradient norm',title='Why the soft loss is multiplied by T^2');axs[1].legend(fontsize=9)
    save(fig,'temperature-and-gradient.png')

    fig,ax=plt.subplots(figsize=(10,4.7),layout='constrained')
    modes=['hard','soft_T1','distill_T3','logit_L2'];labels=['Hard labels','Teacher CE, T=1','T=3 KL + hard CE','Logit squared error']
    for i,(seed,group) in enumerate(manifest['distillation'].items()):
        counts=[round(group['students'][mode]['test_accuracy']*400) for mode in modes]
        ax.plot(np.arange(4)+(i-1)*.035,counts,'o-',color=COLORS[i],label='Initialization '+str(i+1))
    ax.axhline(393,color='#444444',ls='--',label='Selected teachers: 393 / 400')
    ax.set_xticks(range(4),labels);ax.set(ylabel='Correct test examples / 400',title='Three paired initializations; each student has 4,810 parameters')
    ax.legend(ncol=2,fontsize=9);save(fig,'distillation-measured.png')

    seed=next(iter(manifest['distillation']));group=manifest['distillation'][seed]
    teacher=make_model();teacher.load_state_dict(torch.load(OUT/group['teacher']['run']/'best-dev.pt',weights_only=True,map_location='cpu'))
    models={'teacher':teacher}
    for mode in ['hard','soft_T1']:
        model=make_model(64,1);model.load_state_dict(torch.load(OUT/group['students'][mode]['run']/'best-dev.pt',weights_only=True,map_location='cpu'));models[mode]=model
    probs={}
    for name,model in models.items():
        model.eval()
        with torch.no_grad():probs[name]=torch.softmax(model(torch.from_numpy(x[test])),1).numpy()
    pred={k:v.argmax(1) for k,v in probs.items()}
    corrected=np.flatnonzero((pred['hard']!=y[test])&(pred['soft_T1']==y[test]))
    teacher_wrong=np.flatnonzero(pred['teacher']!=y[test])
    entropy=-(probs['teacher']*np.log(np.maximum(probs['teacher'],1e-30))).sum(1)
    selected=list(dict.fromkeys(corrected[:2].tolist()+teacher_wrong[:1].tolist()+np.argsort(-entropy).tolist()))[:4]
    fig,axs=plt.subplots(2,4,figsize=(14,6),layout='constrained')
    examples=[]
    for col,j in enumerate(selected):
        index=int(test[j]);axs[0,col].imshow(x[index].reshape(8,8),cmap='gray',vmin=0,vmax=1);axs[0,col].set_axis_off()
        axs[0,col].set_title(f'Index {index}; true digit {y[index]}')
        for name,color,offset in [('teacher',COLORS[0],-.24),('hard',COLORS[4],0),('soft_T1',COLORS[1],.24)]:
            axs[1,col].bar(np.arange(10)+offset,probs[name][j],width=.23,label=name,color=color)
        axs[1,col].set_xticks(range(10));axs[1,col].set_ylim(0,1);axs[1,col].set(xlabel='Digit',ylabel='Probability')
        examples.append({'data_index':index,'true_label':int(y[index]),'predictions':{k:int(v[j]) for k,v in pred.items()},'probabilities':{k:v[j].tolist() for k,v in probs.items()}})
    axs[1,0].legend(fontsize=8);fig.suptitle('Selected held-out examples: corrected errors, teacher errors and uncertainty')
    save(fig,'teacher-student-examples.png')
    (OUT/'illustrated-test-examples.json').write_text(json.dumps({'seed':int(seed),'selection':'First two hard-label-student errors corrected by soft_T1, first teacher error, then highest teacher entropy; unique indices.','examples':examples},indent=2),encoding='utf-8')
    summary={'figures':[p.name for p in sorted(FIG.glob('*.png'))],
             'noise_csr_final':{rate:run(v['run'])['csr'][-1] for rate,v in manifest['noise'].items()},
             'noise_selected_epochs':{rate:run(v['run'])['selected_epoch'] for rate,v in manifest['noise'].items()},
             'teacher_parameters':sum(p.numel() for p in teacher.parameters()),'student_parameters':4810,
             'first_seed_example_count':len(examples)}
    (OUT/'plot-summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    assets=ROOT.parent.parent/'assets/experiments/interesting-2017';assets.mkdir(parents=True,exist_ok=True)
    for p in FIG.glob('*.png'):shutil.copy2(p,assets/p.name)
    print(json.dumps(summary,ensure_ascii=False))

if __name__=='__main__':render()
