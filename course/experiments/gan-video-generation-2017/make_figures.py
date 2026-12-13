from pathlib import Path
import json,math
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from core import risk_curves,gdl,psnr,gradient_path_example,make_batch,load_models,rollout,evaluate

COLORS=['#206e74','#c66442','#b18a2e','#596d9c']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.facecolor':'#fffdf8','figure.facecolor':'#fffdf8','savefig.facecolor':'#fffdf8','axes.labelcolor':'#24323c','text.color':'#24323c','axes.titleweight':'bold'})

def build(output='figures'):
    out=Path(output);out.mkdir(parents=True,exist_ok=True);values={};files=[]
    def save(fig,name):
        fig.savefig(out/(name+'.png'),dpi=150,bbox_inches='tight');plt.close(fig);files.append(name+'.png')
    def image(ax,array,title):
        ax.imshow(np.asarray(array),cmap='gray',vmin=-1,vmax=1,interpolation='nearest');ax.set_title(title,fontsize=10);ax.set_xticks([]);ax.set_yticks([])
    fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    for ax,p in zip(axes,[0.5,0.7]):
        d=risk_curves(p);ax.plot(d['q'],d['mse'],label='Expected squared error',color=COLORS[0]);ax.plot(d['q'],d['mae'],label='Expected absolute error',color=COLORS[1]);ax.axvline(p,linestyle=':',color=COLORS[0]);ax.set(title=f'P(Y = 1) = {p}',xlabel='Prediction q',ylabel='Expected loss');ax.legend(fontsize=9);ax.grid(alpha=.2)
    save(fig,'01-conditional-risk');values['scalar_risk']={'p05_mse_q0':0.5,'p05_mse_q05':0.25,'p05_mse_q1':0.5,'p07_mean':0.7,'p07_mse_at_mean':0.21,'p07_median':1,'p07_mae_at_median':0.3}
    x,_,pair=make_batch(1,6712);left=pair[0,0,0].numpy();right=pair[0,1,0].numpy();mean=(left+right)/2
    fig,axes=plt.subplots(1,3,figsize=(9,3.4),layout='constrained')
    for ax,arr,title in zip(axes,[left,right,mean],['Possible future: left','Possible future: right','Pixelwise conditional mean']):image(ax,arr,title)
    save(fig,'02-two-futures-mean');values['two_future_risk']={'mean_expected_mse':float(((mean-left)**2).mean()/2+((mean-right)**2).mean()/2),'left_expected_mse':float(((left-right)**2).mean()/2)}
    truth=np.array([0,0,1,1.],float);cases={'Aligned':truth,'Blurred':np.array([0,.25,.75,1.]),'Inverted':1-truth,'Shifted':np.array([0,1,1,1.])}
    fig,axes=plt.subplots(1,4,figsize=(12,3),layout='constrained');values['edge_cases']={}
    for ax,(name,a) in zip(axes,cases.items()):
        edge=float(np.abs(np.abs(np.diff(a))-np.abs(np.diff(truth))).sum());sse=float(((a-truth)**2).sum());values['edge_cases'][name]={'pixels':a.tolist(),'gdl_sum':edge,'squared_error_sum':sse};ax.plot(truth,'o--',label='Target',color='#777777');ax.plot(a,'o-',label='Prediction',color=COLORS[0]);ax.set(ylim=(-.15,1.15),title=f'{name}\nGDL={edge:g}; SSE={sse:g}',xticks=range(4),xlabel='Pixel index');ax.grid(alpha=.2)
    axes[0].legend(fontsize=8);save(fig,'03-gradient-magnitudes')
    target=torch.zeros((1,1,10,10),dtype=torch.float64);pred=target.clone();pred[...,0,:]=.2;mask=target.clone();mask[...,0,:]=1
    all_mse=float(((pred-target)**2*mask).mean());active_mse=float(((pred-target)**2*mask).sum()/mask.sum());all_psnr=psnr(pred,target,1,mask,'all');active_psnr=psnr(pred,target,1,mask,'active');values['mask']={'active_pixels':10,'all_pixels':100,'masked_all_mse':all_mse,'active_mse':active_mse,'masked_all_psnr':all_psnr,'active_psnr':active_psnr,'difference_db':all_psnr-active_psnr}
    fig,axes=plt.subplots(1,3,figsize=(11,3.4),layout='constrained');axes[0].imshow(mask[0,0],cmap='Blues',vmin=0,vmax=1);axes[0].set(title='10 active pixels / 100',xticks=[],yticks=[]);axes[1].bar(['Divide by 100','Divide by 10'],[all_mse,active_mse],color=COLORS[:2]);axes[1].set(title='Same squared-error sum',ylabel='MSE');axes[2].bar(['Divide by 100','Divide by 10'],[all_psnr,active_psnr],color=COLORS[:2]);axes[2].set(title='A 10 dB denominator effect',ylabel='PSNR (dB)');save(fig,'04-mask-denominator')
    fig,axes=plt.subplots(1,4,figsize=(10,3.1),layout='constrained')
    for i,ax in enumerate(axes):image(ax,x[0,i].numpy(),f'Observed frame {i+1}')
    save(fig,'05-four-frame-input')
    coarse=torch.nn.functional.avg_pool2d(torch.tensor(mean)[None,None],2)[0,0].numpy();ups=np.repeat(np.repeat(coarse,2,0),2,1);residual=mean-ups
    fig,axes=plt.subplots(1,4,figsize=(11,3.4),layout='constrained')
    for ax,arr,title in zip(axes,[coarse,ups,residual,mean],['8 x 8 coarse estimate','Upsample to 16 x 16','Residual: fine - coarse','Sum = fine estimate']):image(ax,arr,title)
    save(fig,'06-pyramid-residual');values['residual_identity_max_error']=float(np.max(np.abs(ups+residual-mean)))
    grad=gradient_path_example();values['gradient_path']=grad
    fig,axes=plt.subplots(1,2,figsize=(9,3.7),layout='constrained');axes[0].bar(['Connected','Detached score'],[grad['loss_connected'],grad['loss_detached']],color=COLORS[:2]);axes[0].set(title='Identical displayed loss',ylabel='Loss');axes[1].bar(['Connected','Detached score'],[grad['gradient_connected'],grad['gradient_detached']],color=COLORS[:2]);axes[1].set(title='Different parameter gradient',ylabel='d loss / d w');save(fig,'07-gradient-path')
    prob=np.linspace(.001,.999,200);fig,ax=plt.subplots(figsize=(8,4),layout='constrained');ax.plot(prob,-prob,label='min log(1-D): derivative = -D',color=COLORS[1]);ax.plot(prob,prob-1,label='min -log D: derivative = D-1',color=COLORS[0]);ax.set(xlabel='D(fake)',ylabel='Derivative with respect to D logit',title='Generator receives a larger logit gradient when D rejects fake');ax.legend(fontsize=9);ax.grid(alpha=.2);save(fig,'08-generator-logit-gradient');values['logit_grad_at_d001']={'saturating':-.01,'nonsaturating':-.99}
    fig,axes=plt.subplots(1,2,figsize=(9,3.7),layout='constrained');sizes=np.array([4,8,16,32]);axes[0].plot(sizes,.2*sizes*sizes,'o-',color=COLORS[0]);axes[0].set(title='Sum of absolute errors',xlabel='Image side length',ylabel='Loss');axes[1].plot(sizes,np.full(4,.2),'o-',color=COLORS[1]);axes[1].set(title='Mean absolute error',xlabel='Image side length',ylabel='Loss',ylim=(0,.4));save(fig,'09-loss-reduction');values['reduction']={'sizes':sizes.tolist(),'constant_absolute_error':.2,'sum':(.2*sizes*sizes).tolist(),'mean':[.2]*4}
    dist=np.zeros(65);dist[32]=1;states={0:dist.copy()};sharp=dist.copy();sharp_states={0:sharp.copy()}
    for t in range(1,17):dist=(np.roll(dist,1)+np.roll(dist,-1))/2;sharp=np.roll(sharp,1);states[t]=dist.copy();sharp_states[t]=sharp.copy()
    times=[0,1,2,4,8,16];fig,axes=plt.subplots(2,6,figsize=(13,4.5),layout='constrained')
    for j,t in enumerate(times):
        for row,ar in enumerate([states[t],sharp_states[t]]):axes[row,j].bar(np.arange(65)-32,ar,color=COLORS[row]);axes[row,j].set(xlim=(-18,18),ylim=(0,1.05),title=f't = {t}');axes[row,j].set_xticks([-16,0,16])
    axes[0,0].set_ylabel('Average both futures');axes[1,0].set_ylabel('Choose one future');save(fig,'10-recursive-spread');values['recursive_distribution']={str(t):{'mass':float(states[t].sum()),'variance':float(np.sum(states[t]*(np.arange(65)-32)**2))} for t in times}
    a=np.array([1,0,1,0,1,0,1,0.]);b=1-a;low=(a[::2]+a[1::2])/2;average=(a+b)/2
    fig,axes=plt.subplots(1,4,figsize=(11,3),layout='constrained')
    for ax,ar,title in zip(axes,[a,b,average,low],['High resolution A','High resolution B','Average of A and B','Same low resolution']):ax.imshow(ar[None,:],cmap='gray',vmin=0,vmax=1,aspect='auto',interpolation='nearest');ax.set(title=title,xticks=[],yticks=[])
    save(fig,'11-superresolution-ambiguity');values['superresolution_toy']={'high_a':a.tolist(),'high_b':b.tolist(),'low':low.tolist(),'mean_sse_to_a':float(((average-a)**2).sum()),'b_sse_to_a':float(((b-a)**2).sum())}
    t=np.arange(140);trend=.25*np.sin(t*.10)+.08*np.sin(t*.035);detail=.035*np.sin(t*1.2)+.018*np.cos(t*2.1);signal=trend+detail;scaled=trend*np.std(signal)/np.std(trend)
    fig,axes=plt.subplots(2,1,figsize=(10,5.5),layout='constrained');axes[0].plot(t,signal,label='Illustrative detailed signal',color='#777777',alpha=.7);axes[0].plot(t,trend,label='Smooth trend',color=COLORS[0]);axes[0].plot(t,scaled,label='Variance rescaling',color=COLORS[1],linestyle='--');axes[0].legend(fontsize=9);axes[0].set(ylabel='Coefficient value',title='Variance matching rescales an existing trajectory');axes[1].plot(t,detail,color=COLORS[2],label='Residual detail');axes[1].set(xlabel='Frame index',ylabel='Residual',title='A residual supplies variations absent from the smooth trend');axes[1].legend(fontsize=9);save(fig,'12-spectral-residual-toy');values['speech_toy']={'smooth_std':float(np.std(trend)),'detailed_std':float(np.std(signal)),'rescaled_std':float(np.std(scaled)),'rescaled_mse':float(np.mean((scaled-signal)**2))}
    if Path('results/reference/models.pt').exists():
        models,settings=load_models();log=json.loads(Path('results/reference/training-log.json').read_text());metrics=json.loads(Path('results/reference/metrics.json').read_text());values['training']=metrics
        labels={'mse':'MSE','l1_gdl':'L1 + GDL','l1_gdl_adv':'L1 + GDL + adversarial'}
        fig,axes=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
        for name,color in zip(models,COLORS):
            for ax,key,title in zip(axes,['expected_mse','nearest_mode_mse','pixel_softness'],['Expected error over both futures','Distance to closest valid future','Pixel softness (zero for black too)']):ax.plot([z['step'] for z in log],[z['evaluation'][name][key] for z in log],label=labels[name],color=color);ax.set(xlabel='Training step',title=title);ax.grid(alpha=.2)
        axes[0].legend(fontsize=9);save(fig,'13-training-curves')
        xx,_,pp=make_batch(3,6712);fig,axes=plt.subplots(3,6,figsize=(12,6.8),layout='constrained')
        for row in range(3):
            arrays=[pp[row,0,0],pp[row,1,0],pp[row,:,0].mean(0)]+[m(xx)[row,0].detach() for m in models.values()]
            for ax,ar,title in zip(axes[row],arrays,['Possible left','Possible right','Conditional mean']+list(labels.values())):image(ax,ar.numpy(),title)
        save(fig,'14-trained-predictions')
        fig,axes=plt.subplots(3,6,figsize=(12,6.8),layout='constrained');times=[1,2,4,8,12,16]
        for row,(name,m) in enumerate(models.items()):
            rr=rollout(m,xx[:1],16)
            for j,t in enumerate(times):image(axes[row,j],rr[0,t-1,0].numpy(),f'{labels[name]}\nt = {t}')
        save(fig,'15-trained-rollouts')
        one=metrics['one_step'];fig,axes=plt.subplots(1,2,figsize=(9,3.8),layout='constrained');axes[0].bar(['D during D step','G during D step'],[one['d_parameter_change'],one['g_change_during_d_step']],color=COLORS[:2]);axes[1].bar(['G during G step','D during G step'],[one['g_parameter_change'],one['d_change_during_g_step']],color=COLORS[:2]);axes[0].set(title='Update D',ylabel='Parameter displacement norm');axes[1].set(title='Update G through frozen D',ylabel='Parameter displacement norm');save(fig,'16-alternating-update')
    (out/'numeric-results.json').write_text(json.dumps(values,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');return {'figures':files,'numeric_results':str(out/'numeric-results.json')}

if __name__=='__main__':print(json.dumps(build(),ensure_ascii=False))
