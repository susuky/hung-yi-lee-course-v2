"""Figures from saved arrays for the Train+Test as RNN lesson. No training."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import torch
from train_test_rnn2019 import ROOT,OUT,make_input,read_eval_tapes,load_data,slice_tape

ASSET=ROOT/'assets/experiments/train-test-rnn-meta-2019'
ASSET.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':13,
    'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','savefig.facecolor':'white'})
COLORS={'lstm':'#7c3aed','tc':'#64748b','attention':'#0284c7','snail':'#ea580c','prototype':'#15803d'}
NAMES={'lstm':'LSTM','tc':'TC only','attention':'Attention only','snail':'Compact SNAIL','prototype':'Prototype'}
manifest=[]
def save(name,fig,data):
    fig.tight_layout()
    p=ASSET/(name+'.png');fig.savefig(p,dpi=140,bbox_inches='tight');plt.close(fig)
    w,h=Image.open(p).size
    manifest.append(dict(id=name,path=str(p.relative_to(ROOT)).replace('\\','/'),width=w,height=h,data=data,native_reviewed=False))
def heat_text_color(im,value):
    rgb=np.array(im.cmap(im.norm(value))[:3])
    linear=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
    luminance=float(linear@np.array([.2126,.7152,.0722]))
    return '#111827' if (luminance+.05)/.05 >= 1.05/(luminance+.05) else 'white'

def heat(ax,a,title,xt=None,yt=None,vmin=None,vmax=None,cmap='viridis',numbers=False):
    im=ax.imshow(a,aspect='auto',cmap=cmap,vmin=vmin,vmax=vmax)
    ax.set_title(title)
    if xt is not None:ax.set_xticks(np.arange(len(xt)),xt)
    if yt is not None:ax.set_yticks(np.arange(len(yt)),yt)
    if numbers:
        lo=np.min(a) if vmin is None else vmin;hi=np.max(a) if vmax is None else vmax
        for i in range(a.shape[0]):
            for j in range(a.shape[1]):
                ax.text(j,i,f'{a[i,j]:.3f}',ha='center',va='center',fontsize=10,
                    color=heat_text_color(im,a[i,j]))
    return im
def main():
    E,_=load_data();tapes=read_eval_tapes()
    mech=np.load(OUT/'mechanisms.npz');mr=json.loads((OUT/'mechanisms.json').read_text(encoding='utf-8'))
    results=json.loads((OUT/'results.json').read_text(encoding='utf-8'))
    analysis=json.loads((OUT/'analysis.json').read_text(encoding='utf-8'))
    base=np.load(OUT/'baselines.npz')
    order=np.load(OUT/'order-followup.npz')
    orj=json.loads((OUT/'order-followup.json').read_text(encoding='utf-8'))
    src=np.load(ROOT/'experiments/output/metric-meta-learning-2019/data.npz')
    tape=slice_tape(tapes['test'],slice(0,1))
    x,y=make_input(E,tape,1)
    # Episode's support order is visible, rather than sorted by its answer.
    full=tape['order'][0];ids=full[full%5<1]//5
    fig,axs=plt.subplots(1,6,figsize=(11.7,2.8))
    for j,c in enumerate(ids):
        img=src['images_uint8'][tape['classes'][0,c],tape['images'][0,c,0]]
        axs[j].imshow(img,cmap='gray',vmin=0,vmax=255);axs[j].set_title('Support '+str(j+1))
        axs[j].set_xlabel('Local label '+str(c));axs[j].set_xticks([]);axs[j].set_yticks([])
    c=int(y[0]);axs[-1].imshow(src['images_uint8'][tape['classes'][0,c],tape['images'][0,c,5]],cmap='gray',vmin=0,vmax=255)
    axs[-1].set_title('Query');axs[-1].set_xlabel('Label hidden');axs[-1].set_xticks([]);axs[-1].set_yticks([])
    save('01-episode',fig,'evaluation-tapes.npz/test episode0,1shot; original Omniglot images')
    fig,ax=plt.subplots(1,2,figsize=(11,4),gridspec_kw={'width_ratios':[3.5,1.2]})
    im=heat(ax[0],x.numpy()[0,:,:32],'32 visual features',yt=['S1','S2','S3','S4','S5','Query'],vmin=-.5,vmax=.5,cmap='coolwarm')
    fig.colorbar(im,ax=ax[0],shrink=.8)
    heat(ax[1],x.numpy()[0,:,32:],'5 label coordinates',xt=range(5),yt=['S1','S2','S3','S4','S5','Query'],vmin=0,vmax=1,cmap='Blues')
    save('02-input-matrix',fig,'evaluation-tapes.npz/test episode0,1shot; normalized embeddings')
    fig,axs=plt.subplots(1,3,figsize=(13,4.6))
    for ax,key,title in zip(axs[:2],['hidden','cell'],['Hidden state h','Cell state c']):
        a=mech['lstm_example_'+key][0]
        im=heat(ax,a,title,yt=['S1','S2','S3','S4','S5','Query'],vmin=-.7,vmax=.7,cmap='coolwarm');ax.set_xlabel('Unit');fig.colorbar(im,ax=ax,shrink=.7)
    norms=np.linalg.norm(mech['lstm_example_input_gradient'][0],axis=1)
    axs[2].bar(np.arange(6),norms,color=['#0284c7']*5+['#ea580c'])
    axs[2].set_xticks(range(6),['S1','S2','S3','S4','S5','Q']);axs[2].set_title('Gradient from query loss');axs[2].set_ylabel('Input gradient L2 norm')
    fig.suptitle('Untrained LSTM, seed103; loss only at the last token',y=1.03)
    save('03-lstm-state-and-gradient',fig,'mechanisms.npz/lstm_example')
    fig,axs=plt.subplots(1,2,figsize=(9,4))
    for ax,key,title in zip(axs,['delayed_current_truth','delayed_input_label'],['Target of the current image','Label supplied as input']):
        heat(ax,mech[key],title,xt=['A','B'],yt=['xA at t1','xB at t2','xA at t3','xB at t4'],vmin=0,vmax=1,cmap='Blues',numbers=True)
    save('04-delayed-labels',fig,'mechanisms.npz/delayed_*')
    fig,axs=plt.subplots(1,3,figsize=(11,3.7))
    heat(axs[0],mech['lrua_memory'],'Memory rows',xt=['dim0','dim1'],yt=['slot0','slot1','slot2'],vmin=-1,vmax=1,cmap='coolwarm',numbers=True)
    axs[1].bar(np.arange(3),mech['lrua_cosine'],color='#64748b');axs[1].set_xticks(range(3),['slot0','slot1','slot2']);axs[1].set_title('Cosine with key (0.6,0.8)');axs[1].set_ylim(-1,1)
    axs[2].bar(np.arange(3),mech['lrua_read_weight'],color='#0284c7');axs[2].set_xticks(range(3),['slot0','slot1','slot2']);axs[2].set_title('Softmax read weights');axs[2].set_ylim(0,.65)
    for i,v in enumerate(mech['lrua_read_weight']):axs[2].text(i,v+.02,f'{v:.3f}',ha='center')
    save('05-memory-read',fig,'mechanisms.npz/lrua_*')
    fig,axs=plt.subplots(1,3,figsize=(11,3.7))
    for ax,key,title in zip(axs,['lrua_memory','lrua_after_erase','lrua_memory_after'],['Before writing','Erase least-used slot0','After adding weighted key']):
        heat(ax,mech[key],title,xt=['dim0','dim1'],yt=['slot0','slot1','slot2'],vmin=-1,vmax=1.2,cmap='coolwarm',numbers=True)
    fig.suptitle('Write weights = 0.25 * previous read + 0.75 * least-used = (0.775,0.200,0.025)',fontsize=11,y=1.03)
    save('06-memory-write',fig,'mechanisms.npz/lrua_*')
    fig,axs=plt.subplots(1,2,figsize=(10.5,4.7))
    for ax,key,title in zip(axs,['tc_from1_reach','tc_from2_reach'],['Dilations 1,2,4,8,16','Dilations 2,4,8,16,32']):
        heat(ax,mech[key][-1],title,vmin=0,vmax=1,cmap='Blues');ax.set_xlabel('Reachable input position');ax.set_ylabel('Output position')
        ax.set_xticks([0,5,10,15,20,25]);ax.set_yticks([0,5,10,15,20,25])
    save('07-tc-reachability',fig,'mechanisms.npz/tc_*_reach')
    fig,axs=plt.subplots(1,3,figsize=(12,3.8))
    heat(axs[0],mech['attention_causal'],'Causal attention weights',xt=['S-A','S-B','Query'],yt=['S-A','S-B','Query'],vmin=0,vmax=1,cmap='Blues',numbers=True)
    axs[1].bar([0,1],mech['attention_read'][-1],color=['#0284c7','#ea580c']);axs[1].set_xticks([0,1],['A','B']);axs[1].set_ylim(0,.7);axs[1].set_title('Read with zero query value')
    axs[2].bar([0,1],mech['matching_support_only'],color=['#0284c7','#ea580c']);axs[2].set_xticks([0,1],['A','B']);axs[2].set_ylim(0,.7);axs[2].set_title('Softmax over support only')
    for ax,vals in [(axs[1],mech['attention_read'][-1]),(axs[2],mech['matching_support_only'])]:
        for i,v in enumerate(vals):ax.text(i,v+.025,f'{v:.3f}',ha='center')
    save('08-attention-read',fig,'mechanisms.npz/attention_* and matching_support_only')
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    vals=mech['snail_omniglot_table'];err=mech['snail_omniglot_ci']
    for i,ax in enumerate(axs):
        for row,(name,col,off) in enumerate([('MAML','#64748b',-.13),('SNAIL','#ea580c',.13)]):
            ix=np.array([i*2,i*2+1]);ax.errorbar(np.arange(2)+off,vals[row,ix],yerr=err[row,ix],fmt='o',capsize=5,color=col,label=name)
        ax.set_xticks([0,1],['1-shot','5-shot']);ax.set_title(['5-way Omniglot','20-way Omniglot'][i]);ax.set_ylabel('Accuracy (%)')
        ax.grid(axis='y',alpha=.2);ax.legend()
    save('09-source-omniglot',fig,'SNAIL v3 p6 Table1; reported95% confidence intervals where available')
    fig,ax=plt.subplots(figsize=(9.5,4))
    for i,name in enumerate(['LSTM','MANN']):
        ax.plot(mech['mann_occurrence'],mech['mann_vs_lstm'][i],marker='o',lw=2,label=name,color=['#7c3aed','#0284c7'][i])
    ax.set_xticks(mech['mann_occurrence']);ax.set_xlabel('Occurrence of this class within the stream');ax.set_ylabel('Accuracy (%)');ax.set_ylim(0,105);ax.legend();ax.grid(alpha=.2)
    save('10-source-occurrences',fig,'MANN v1 p5 Table1,5classes/episode,one-hot labels')
    fig,ax=plt.subplots(figsize=(9.5,4))
    method=list(COLORS)[:4];n=[next(r['parameters'] for r in results['runs'] if r['method']==m) for m in method]
    ax.bar([NAMES[m] for m in method],n,color=[COLORS[m] for m in method])
    for i,v in enumerate(n):ax.text(i,v+130,f'{v:,}',ha='center')
    ax.set_ylim(0,10500);ax.set_ylabel('Trainable memory-head parameters')
    save('11-parameter-counts',fig,'results.json/parameter_spec')
    fig,axs=plt.subplots(2,2,figsize=(11.5,7.2))
    for ax,m in zip(axs.flat,method):
        for seed,style in zip([17,29,43],['-',':','--']):
            z=np.load(OUT/f'{m}-seed-{seed}.npz')['loss'];smooth=np.convolve(z,np.ones(50)/50,mode='valid')
            ax.plot(np.arange(50,len(z)+1),smooth,ls=style,color=COLORS[m],label=f'seed{seed}')
        ax.axhline(np.log(5),color='#94a3b8',lw=1);ax.set_title(NAMES[m]);ax.set_xlabel('Adam updates');ax.set_ylabel('Query CE, trailing50 mean');ax.legend(fontsize=9);ax.grid(alpha=.2)
    save('12-training-loss',fig,'all12 NPZ/loss; trailing50-step mean')
    fig,axs=plt.subplots(1,2,figsize=(11.5,4.7))
    for ax,k in zip(axs,[1,5]):
        for m in method:
            allv=[]
            for seed in (17,29,43):
                r=next(r for r in results['runs'] if r['method']==m and r['seed']==seed)
                step=[h['step'] for h in r['history']];v=np.array([h[f'dev_{k}shot']['accuracy']*100 for h in r['history']]);allv.append(v)
                ax.plot(step,v,color=COLORS[m],alpha=.2,lw=1)
            ax.plot(step,np.mean(allv,axis=0),color=COLORS[m],lw=2.2,label=NAMES[m])
        ax.set_title(f'Validation,5-way {k}-shot');ax.set_xlabel('Updates');ax.set_ylabel('Accuracy (%)');ax.grid(alpha=.2);ax.legend(fontsize=9)
    save('13-validation-curves',fig,'results.json/history; thin eachseed,thick3seedmean')
    fig,axs=plt.subplots(1,2,figsize=(12,4.8))
    for ax,k in zip(axs,[1,5]):
        means=[];stds=[]
        for m in method:
            v=analysis['aggregate'][m][f'{k}shot_normal'];means.append(v['mean']*100);stds.append(v['sample_std']*100)
        means.append(analysis['baselines'][f'test_{k}shot']['accuracy']*100);stds.append(0)
        names=method+['prototype'];ax.bar(np.arange(5),means,yerr=stds,capsize=4,color=[COLORS[m] for m in names])
        for i,v in enumerate(means):ax.text(i,v+max(stds[i],1)+1,f'{v:.1f}',ha='center',fontsize=10)
        ax.set_xticks(range(5),[NAMES[m] for m in names],rotation=20,ha='right');ax.set_ylim(0,95);ax.set_title(f'Test,5-way {k}-shot');ax.set_ylabel('Accuracy (%)');ax.axhline(20,color='#94a3b8',ls='--',lw=1)
    save('14-test-results',fig,'analysis.json/aggregate and prototype baseline; error bars3seed sampleSD')
    fig,ax=plt.subplots(figsize=(10,4.7));ks=np.arange(1,6)
    for m in method:
        rs=[r for r in analysis['runs'] if r['method']==m]
        vs=np.array([[r['shot_curve'][str(k)]['accuracy'] for k in ks] for r in rs])*100
        mean=vs.mean(0);sd=vs.std(0,ddof=1);ax.plot(ks,mean,marker='o',label=NAMES[m],color=COLORS[m]);ax.fill_between(ks,mean-sd,mean+sd,color=COLORS[m],alpha=.1)
    ax.plot(ks,[analysis['baselines'][f'test_{k}shot']['accuracy']*100 for k in ks],marker='s',color=COLORS['prototype'],label='Prototype')
    ax.set_xticks(ks);ax.set_xlabel('Support images per class (K)');ax.set_ylabel('Test accuracy (%)');ax.set_ylim(0,90);ax.legend(ncol=3);ax.grid(alpha=.2)
    save('15-shot-curve',fig,'analysis.json/shot_curve; same1000query images for allK')
    conds=['normal','query_only','zero_labels','reverse','permute_labels']
    vals=np.array([[analysis['aggregate'][m][f'5shot_{c}']['mean']*100 for c in conds] for m in method])
    fig,ax=plt.subplots(figsize=(11,4.4));im=heat(ax,vals,'5-shot test accuracy: keep weights fixed',xt=['Full context','Query only','Labels zero','Reverse order','Rename labels'],yt=[NAMES[m] for m in method],vmin=0,vmax=60,cmap='Blues')
    for i in range(4):
        for j in range(5):ax.text(j,i,f'{vals[i,j]:.1f}%',ha='center',va='center',color=heat_text_color(im,vals[i,j]))
    fig.colorbar(im,ax=ax,label='Accuracy (%)',shrink=.8)
    save('16-context-interventions',fig,'analysis.json/aggregate,5shot,3seedmean')
    fig,axs=plt.subplots(1,2,figsize=(11,4.4))
    for ax,which,title in zip(axs,['order','label'],['Reverse support order','Rename all local labels']):
        for i,m in enumerate(method):
            rs=[r for r in analysis['runs'] if r['method']==m]
            vals=[r['conditions']['5shot_reverse']['mean_probability_l1_from_normal'] if which=='order' else r['permutation']['5shot']['mean_probability_l1'] for r in rs]
            ax.scatter([i]*3,vals,color=COLORS[m],s=42)
            ax.plot([i-.15,i+.15],[np.mean(vals)]*2,color=COLORS[m],lw=3)
        ax.set_xticks(range(4),[NAMES[m] for m in method],rotation=18,ha='right');ax.set_title(title);ax.set_ylabel('Mean probability L1 change');ax.grid(axis='y',alpha=.2)
    save('17-order-and-renaming',fig,'analysis.json; label probabilities mapped back to original indices beforecomparison')
    d=np.load(OUT/'snail-seed-17-diagnostics.npz');w=d['trace_block6_weight'][0,-1]
    local=d['trace_input'][0,:-1,32:].argmax(-1);target=int(d['trace_target'][0])
    fig,axs=plt.subplots(2,1,figsize=(11.5,6),gridspec_kw={'height_ratios':[1.4,1]})
    axs[0].bar(np.arange(26),w,color=[COLORS['snail'] if c==target else '#94a3b8' for c in local]+['#7c3aed'])
    axs[0].set_xticks(range(26),[str(c) for c in local]+['Q']);axs[0].set_xlabel('Support token, labeled by its local class; Q=query self');axs[0].set_ylabel('Attention weight');axs[0].set_title(f'Final attention,compact SNAIL seed17,first test episode; target={target}')
    mass=d['trace_last_attention_class_mass'][0]
    axs[1].bar(range(5),mass,color=[COLORS['snail'] if c==target else '#94a3b8' for c in range(5)])
    axs[1].set_xticks(range(5));axs[1].set_xlabel('Local class');axs[1].set_ylabel('Sum of support attention');axs[1].set_ylim(0,max(mass)*1.25)
    for i,v in enumerate(mass):axs[1].text(i,v+.005,f'{v:.3f}',ha='center')
    save('18-query-attention',fig,'snail-seed-17-diagnostics.npz/trace,first testepisode')
    fig,axs=plt.subplots(1,2,figsize=(10.5,4))
    for ax,k,title in zip(axs,['first_read','final'],['First attention:query read','Full two-attention head:query logits']):
        a=order['attention_'+k+'_normal'][0];b=order['attention_'+k+'_reversed'][0]
        ax.plot(a,'o-',label='Original');ax.plot(b,'x--',label='Reversed');ax.set_title(title);ax.set_xlabel('Coordinate');ax.legend();ax.grid(alpha=.2)
    save('19-layer-order-effect',fig,'order-followup.npz/attention,first of20testepisodes')
    fig,ax=plt.subplots(figsize=(9.5,4.6))
    bins=np.linspace(min(base['geometry_same_cosine'].min(),base['geometry_different_cosine'].min()),1,31)
    ax.hist(base['geometry_same_cosine'],bins=bins,alpha=.55,label='Same class',color='#0284c7')
    ax.hist(base['geometry_different_cosine'],bins=bins,alpha=.55,label='Different classes',color='#ea580c')
    ax.set_xlabel('Cosine between normalized frozen features');ax.set_ylabel('Count');ax.legend();ax.set_title('1000 training-class pairs in each group')
    save('20-feature-geometry',fig,'baselines.npz/geometry_*')
    fig,ax=plt.subplots(figsize=(9.5,4.6));idx=np.arange(5)
    dev=np.array(orj['dev_target_counts'])/500*100;test=np.array(orj['test_target_counts'])/1000*100
    ax.bar(idx-.18,dev,.36,label='Validation(500)',color='#0284c7');ax.bar(idx+.18,test,.36,label='Test(1000)',color='#ea580c')
    for i in range(5):ax.text(i-.18,dev[i]+.4,f'{dev[i]:.1f}',ha='center',fontsize=10);ax.text(i+.18,test[i]+.4,f'{test[i]:.1f}',ha='center',fontsize=10)
    ax.set_xticks(idx);ax.set_xlabel('Local target label');ax.set_ylabel('Frequency (%)');ax.set_ylim(0,28);ax.legend();ax.axhline(20,color='#94a3b8',ls='--',lw=1)
    save('21-local-label-counts',fig,'order-followup.json; fixeddev/test targets,notglobalclasscounts')
    (OUT/'figures.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Saved',len(manifest),'figures',flush=True)
if __name__=='__main__':main()
