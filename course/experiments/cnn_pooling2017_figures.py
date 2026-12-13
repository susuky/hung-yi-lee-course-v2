from pathlib import Path
import json, importlib.util
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import torch
B='20261115-twentythird-basic-structure2-2017'
r=json.loads(Path('sources/experiments',B+'-results.json').read_text(encoding='utf-8'))
a=np.load(Path('sources/experiments',B+'-models.npz'))
d=np.load(Path('sources/experiments',B+'-data.npz'))
out=Path('assets/diagrams/20261115-cnn-pooling2017');out.mkdir(parents=True,exist_ok=True)
spec=importlib.util.spec_from_file_location('cnnlesson','experiments/cnn_pooling2017.py')
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.titlesize':15,'axes.labelsize':12,'figure.facecolor':'#fbfaf7','axes.facecolor':'#fbfaf7','axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'#fbfaf7'})
C=['#177e89','#b24c63','#6d5fa3','#d18c2c','#5a6772']
manifest=[]
def save(fig,name,title,kind='computed'):
    fig.savefig(out/(name+'.png'),dpi=130,bbox_inches='tight');plt.close(fig)
    manifest.append({'id':name,'path':str(out/(name+'.png')).replace('\\','/'),'title':title,'kind':kind})
def run(task,kind,seed=7): return next(x for x in r['runs'] if x['task']==task and x['architecture']==kind and x['seed']==seed)
def model(rr):
    m=mod.Model(rr['architecture']);pref=rr['id']+f"__c{rr['selected_step']}__"
    m.load_state_dict({k:torch.from_numpy(a[pref+k]) for k in m.state_dict()});m.eval();return m
def heat(ax,v,xt,yt,title,fmt='.2f',cmap='coolwarm',lim=None):
    v=np.asarray(v); kw={} if lim is None else {'vmin':-lim,'vmax':lim}
    im=ax.imshow(v,cmap=cmap,aspect='auto',**kw);ax.set_xticks(range(len(xt)),xt);ax.set_yticks(range(len(yt)),yt);ax.set_title(title)
    if v.size<90:
        for i in range(v.shape[0]):
            for j in range(v.shape[1]):ax.text(j,i,format(v[i,j],fmt),ha='center',va='center',fontsize=10,color=('white' if sum(c*q for c,q in zip(im.cmap(im.norm(v[i,j]))[:3],[.2126,.7152,.0722]))<.48 else 'black'))
    return im
s=r['mechanisms']['stack'];v=np.array([s['push_candidate'],s['pop_candidate'],s['nothing_candidate'],s['next']])
f,ax=plt.subplots(figsize=(10,4));heat(ax,v,[f'depth {i}' for i in range(5)],['Push (p=0.7)','Pop (p=0.2)','Stay (p=0.1)','Weighted sum'],'Three candidates, then a weighted sum',lim=1);save(f,'01-stack-candidates','Soft stack candidates')
f,ax=plt.subplots(figsize=(10,4));tr=np.array(r['mechanisms']['stack_soft_push_pop_trace'])
for j in range(3):ax.plot(range(len(tr)),tr[:,j],'-o',ms=3,label=f'depth {j}',color=C[j])
ax.set(xlabel='Soft operation (push, pop, push, pop, ...)',ylabel='Stored value',title='An imperfect push followed by pop does not recover the old stack');ax.legend();ax.grid(alpha=.2);save(f,'02-stack-drift','Repeated soft push/pop')
f,axes=plt.subplots(1,2,figsize=(11,3.8));x=np.array([1,2,-1,0,3]);w=np.array([2,-1,.5]);patch=np.lib.stride_tricks.sliding_window_view(x,3)
heat(axes[0],patch,[f'w{i}={w[i]}' for i in range(3)],[f'window {i}' for i in range(3)],'Each row is one input window',fmt='.1f')
heat(axes[1],patch*w,['term 1','term 2','term 3'],['sum = -0.5','sum = 5.0','sum = -0.5'],'Multiply, then sum across the row',fmt='.1f')
f.tight_layout();save(f,'03-cross-correlation','Cross correlation by hand')
f,axes=plt.subplots(1,2,figsize=(11,3.8));z=np.array([-.5,5,-.5]);contrib=patch*z[:,None]
heat(axes[0],contrib,['dL/dw0','dL/dw1','dL/dw2'],['window 0','window 1','window 2'],'Each use of the shared kernel contributes')
axes[1].bar(range(3),contrib.sum(0),color=C[:3]);axes[1].set_xticks(range(3),['w0','w1','w2']);axes[1].axhline(0,color='#888',lw=1);axes[1].set(title='Add contributions: [10, -6, -1]',ylabel='Gradient');f.tight_layout();save(f,'04-shared-gradient','Shared kernel gradient')
f,axes=plt.subplots(1,3,figsize=(12,4))
dense=np.arange(1,64).reshape(7,9);local=np.zeros((7,9));shared=np.zeros((7,9))
for i in range(7):local[i,i:i+3]=np.arange(i*3+1,i*3+4);shared[i,i:i+3]=[1,2,3]
for ax,v,title,cmap in zip(axes,[dense,local,shared],['Dense: all input connections','Local: separate weights','Local + shared: same colors'],['viridis','viridis','viridis']):
    ax.imshow(np.ma.masked_equal(v,0),aspect='auto',cmap=cmap,vmin=0 if cmap=='Blues' else None,vmax=1 if cmap=='Blues' else None);ax.set(xlabel='Input position',ylabel='Output position',title=title);ax.set_xticks(range(9));ax.set_yticks(range(7))
f.tight_layout();save(f,'05-connectivity','Sparse connectivity and shared weights')
f,ax=plt.subplots(figsize=(10,4));length=np.arange(8,129,4)
ax.plot(length,(length-4)*8*6+18,label='Local + global pool',color=C[1]);ax.plot(length,np.full_like(length,66),label='Shared + global pool',color=C[0])
ax.set(xlabel='Input length',ylabel='Trainable parameters',title='Fixed kernel size 5, 8 filters, 2 output classes');ax.legend();ax.grid(alpha=.2);save(f,'06-parameter-growth','Parameter growth')
f,axes=plt.subplots(2,2,figsize=(11,5),sharex=True,sharey=True)
for col,split in enumerate(['train','test_shifted']):
    y=d['translation__'+split+'__y']
    for cl in range(2):
        i=np.flatnonzero(y==cl)[0];axes[cl,col].plot(d['translation__'+split+'__x'][i,0],color=C[cl]);axes[cl,col].set_title(f'{split} · class {cl}');axes[cl,col].axvspan(4 if split=='train' else 36,24 if split=='train' else 56,alpha=.08,color=C[0]);axes[cl,col].set_ylabel('Amplitude')
for ax in axes[1]:ax.set_xlabel('Sample position')
f.tight_layout();save(f,'07-translation-data','Pattern translation data')
f,axes=plt.subplots(1,3,figsize=(12,4),sharey=True)
for ax,kind in zip(axes,['dense','local_global','shared_global']):
    for ci,seed in enumerate([7,19,43]):
        rr=run('translation',kind,seed);ax.plot([c['step'] for c in rr['checkpoints']],[c['metrics']['validation']['ce'] for c in rr['checkpoints']],'-o',ms=3,label=f'seed {seed}',color=C[ci])
    ax.set(title=kind,xlabel='Updates',yscale='log');ax.grid(alpha=.2)
axes[0].set_ylabel('Validation cross entropy');axes[2].legend();f.tight_layout();save(f,'08-translation-learning','Translation task learning curves')
f,ax=plt.subplots(figsize=(10,4.5));kinds=['dense','local_global','shared_global']
for i,k in enumerate(kinds):
    for j,split in enumerate(['test_iid','test_shifted']):
        vals=[run('translation',k,s)['selected'][split]['accuracy']*100 for s in [7,19,43]]
        xpos=i+(-.16 if j==0 else .16);ax.scatter(np.full(3,xpos)+np.array([-.035,0,.035]),vals,s=55,color=C[j],label=split if i==0 else None,zorder=3)
        ax.plot([xpos-.08,xpos+.08],[np.mean(vals)]*2,color=C[j],lw=3)
ax.set_xticks(range(3),['Dense\n1,074 parameters','Local, unshared\n2,898 parameters','Shared convolution\n66 parameters'])
ax.set(ylim=(0,105),ylabel='Accuracy (%)',title='The same patterns, tested in a new part of the input');ax.axhline(50,color='#aaa',ls=':');ax.legend(loc='lower right');ax.grid(axis='y',alpha=.2);save(f,'09-translation-results','Translation accuracy across all seeds')
f,ax=plt.subplots(figsize=(9,4));rr=run('translation','shared_global');pref=rr['id']+f"__c{rr['selected_step']}__"
heat(ax,a[pref+'conv.weight'][:,0,:],range(5),[f'filter {i}' for i in range(8)],'Learned filters, seed 7');save(f,'10-learned-filters','Learned convolution filters')
f,axes=plt.subplots(2,2,figsize=(11,6));pair=np.zeros((2,1,64),np.float32);pair[0,0,12:17]=mod.MOTIFS[0];pair[1,0,44:49]=mod.MOTIFS[0]
with torch.no_grad():
    for row,kind in enumerate(['shared_global','local_global']):
        m=model(run('translation',kind));tx=torch.from_numpy(pair)
        if kind=='shared_global':h=torch.relu(m.conv(tx)).numpy()
        else:h=torch.relu(torch.einsum('bpk,pfk->bfp',tx[:,0].unfold(1,5,1),m.weight)+m.bias.T[None]).numpy()
        axes[row,0].imshow(np.concatenate([h[0,:2],h[1,:2]],axis=0),aspect='auto',cmap='viridis');axes[row,0].set(title=kind+' · first two filters',ylabel='Left f0/f1, right f0/f1',xlabel='Output position')
        feats=m.features(tx).numpy();axes[row,1].plot(feats[0],'-o',label='left',color=C[0]);axes[row,1].plot(feats[1],'--x',label='right',color=C[1]);axes[row,1].set(title='Global maximum of each filter',xlabel='Filter index',ylabel='Activation');axes[row,1].legend()
f.tight_layout();save(f,'11-feature-translation','Feature maps before and after translation')
f,axes=plt.subplots(1,2,figsize=(11,4))
for j,kind in enumerate(['shared_global','shared_flatten']):
    for si,seed in enumerate([7,19,43]):
        rr=run('position',kind,seed);axes[0].plot([c['step'] for c in rr['checkpoints']],[c['metrics']['validation']['ce'] for c in rr['checkpoints']],color=C[j],alpha=.7,label=kind if si==0 else None)
    vals=[run('position',kind,s)['selected']['test']['accuracy']*100 for s in [7,19,43]];axes[1].scatter(np.array([-.05,0,.05])+j,vals,color=C[j],s=60)
axes[0].set(xlabel='Updates',ylabel='Validation CE',yscale='log',title='Task: predict left versus right');axes[0].legend(fontsize=9)
axes[1].set(xticks=[0,1],xticklabels=['Global pool','Flatten'],ylim=(0,105),ylabel='Test accuracy (%)',title='Every seed: 50% versus 100%');f.tight_layout();save(f,'12-position-results','When the label is position')
f,axes=plt.subplots(1,4,figsize=(11,4));vx=np.zeros((4,8,2),np.float32)
for i,st in enumerate([1,2,4,5]):
    vx[i,st,0]=1;vx[i,st+1,1]=1;axes[i].imshow(vx[i],cmap='Blues',vmin=0,vmax=1,aspect='auto');axes[i].set(xticks=[0,1],xticklabels=['token 0','token 1'],yticks=range(8),ylabel='Vocabulary ID',title=f'IDs {st}, {st+1}\nclass {int(st>=4)}')
f.tight_layout();save(f,'13-vocabulary-input','Four one hot token pairs')
f,axes=plt.subplots(1,2,figsize=(11,4))
with torch.no_grad():
    for ax,kind in zip(axes,['vocab_channels','vocab_axis_pool']):
        m=model(run('vocabulary',kind));v=m.features(torch.from_numpy(vx)).numpy();heat(ax,v,range(8),['1,2 → 0','2,3 → 0','4,5 → 1','5,6 → 1'],kind)
f.tight_layout();save(f,'14-vocabulary-features','The wrong axis erases word identity')
f,axes=plt.subplots(1,2,figsize=(11,4))
for j,kind in enumerate(['vocab_channels','vocab_axis_pool']):
    for si,seed in enumerate([7,19,43]):
        rr=run('vocabulary',kind,seed);axes[0].plot([c['step'] for c in rr['checkpoints']],[c['metrics']['validation']['ce'] for c in rr['checkpoints']],color=C[j],alpha=.7,label=kind if si==0 else None)
    axes[1].scatter(np.array([-.05,0,.05])+j,[run('vocabulary',kind,s)['selected']['test']['accuracy']*100 for s in [7,19,43]],color=C[j],s=60)
axes[0].set(xlabel='Updates',ylabel='Validation CE',yscale='log',title='Fit the same four finite patterns');axes[0].legend(fontsize=9)
axes[1].set(xticks=[0,1],xticklabels=['IDs as channels','Slide + pool over IDs'],ylim=(0,105),ylabel='Accuracy (%)',title='100% versus 50%');f.tight_layout();save(f,'15-vocabulary-results','Vocabulary axis experiment')
f,axes=plt.subplots(2,1,figsize=(10,4.8))
for ax,n,k,st,p,title in [(axes[0],7,3,3,0,'N=7, kernel=3, stride=3, valid: 2 windows'),(axes[1],6,3,2,0,'TensorFlow SAME: N=6, stride=2 → 3 windows, 1 zero on right')]:
    count=2 if n==7 else 3;values=np.arange(1,n+1);extended=np.r_[values,0] if n==6 else values
    for i in range(count):
        a0=i*st;ax.broken_barh([(a0,k)],(i-.32,.64),facecolors=C[i],alpha=.65)
        for j in range(k):ax.text(a0+j+.5,i,str(extended[a0+j]),ha='center',va='center',color='white',weight='bold')
    ax.set(xlim=(0,7),ylim=(-.7,count-.3),xticks=np.arange(8),yticks=[],xlabel='Input / padded positions',title=title)
f.tight_layout();save(f,'16-stride-padding','Stride and padding windows')
f,axes=plt.subplots(1,2,figsize=(11,4));p=r['mechanisms']['pooling']['operators'];names=['max','average','lecture_l2','rms','l2_norm']
axes[0].barh(range(5),[p[n]['value'] for n in names],color=C);axes[0].set_yticks(range(5),['max','mean','norm / 4','RMS','L2 norm']);axes[0].set(title='Input [1, -2, 3, 0]',xlabel='Output')
heat(axes[1],[p[n]['gradient'] for n in names],['x0','x1','x2','x3'],names,'Gradient of one pooled output')
f.tight_layout();save(f,'17-pooling-gradient','Pooling values and gradients')
f,axes=plt.subplots(1,2,figsize=(11,4));q=np.linspace(-2,2,401);branches=np.array([q+1,-2*q-.5,.3*q-.8])
for j,b in enumerate(branches):axes[0].plot(q,b,lw=1,ls='--',color=C[j],label=f'branch {j}')
axes[0].plot(q,branches.max(0),color='#222',lw=3,label='maxout');axes[0].set(title='Three affine branches',xlabel='x',ylabel='Output');axes[0].legend(fontsize=9)
axes[1].plot(q,np.maximum(q-3,-q-3),color=C[0],lw=3,label='max(x - 3, -x - 3)');axes[1].axhline(0,color='#999',lw=1);axes[1].set(title='All branches can be negative',xlabel='x',ylabel='Output',ylim=(-3.5,.5));axes[1].legend(fontsize=9);f.tight_layout();save(f,'18-maxout','Maxout can be negative')
f,axes=plt.subplots(1,2,figsize=(11,4));counts=[832,51264,3212288,10250];labels=['Conv1','Conv2','Dense1024','Output10']
axes[0].bar(labels,counts,color=C[:4]);axes[0].set(yscale='log',ylabel='Parameters (log scale)',title='TA CNN: 3,274,634 parameters')
for i,c in enumerate(counts):axes[0].text(i,c*1.12,f'{c:,}',ha='center',fontsize=10)
axes[1].pie(counts,labels=None,colors=C[:4],startangle=100,wedgeprops={'width':.45},textprops={'fontsize':10});axes[1].text(0,0,f'{counts[2]/sum(counts):.1%}\nDense1024',ha='center',va='center')
f.tight_layout();save(f,'19-ta-parameters','Where the TA CNN parameters are')
f,ax=plt.subplots(figsize=(10,5));rows=[x for x in r['mechanisms']['ta_cnn_shape_trace'] if x['layer'] not in ['ReLU']]
ax.axis('off');table=ax.table(cellText=[[x['layer'],' × '.join(str(v) for v in x['shape']),f"{x['parameters']:,}"] for x in rows],colLabels=['Layer','Tensor shape (batch 2)','Parameters'],loc='center',cellLoc='left',colWidths=[.25,.45,.25]);table.auto_set_font_size(False);table.set_fontsize(12);table.scale(1,1.7)
for (i,j),cell in table.get_celld().items():cell.set_facecolor('#e4efed' if i==0 else '#fbfaf7');cell.set_edgecolor('#d4d9d6')
ax.set_title('Executed forward pass of the 2017 TA architecture',pad=18);save(f,'20-ta-shapes','TA CNN tensor dimensions')
Path('sources/notes',B+'-computed-figures.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'figures':len(manifest),'paths':[x['path'] for x in manifest]},ensure_ascii=False))
