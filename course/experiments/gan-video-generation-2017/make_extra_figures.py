from pathlib import Path
import json
import numpy as np
import torch
from torch.nn import functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from core import load_models,make_batch,rollout
from make_figures import COLORS

def build(output='figures'):
    out=Path(output);out.mkdir(parents=True,exist_ok=True);values={};files=[]
    def save(fig,name):
        fig.savefig(out/(name+'.png'),dpi=150,bbox_inches='tight');plt.close(fig);files.append(name+'.png')
    def image(ax,a,title):
        ax.imshow(np.asarray(a),cmap='gray',vmin=-1,vmax=1,interpolation='nearest');ax.set_title(title,fontsize=10);ax.set_xticks([]);ax.set_yticks([])
    base,_=load_models();warm,_=load_models('results/warm-start/models.pt');x,_,pair=make_batch(3,6712)
    fig,axes=plt.subplots(3,5,figsize=(11,6.8),layout='constrained')
    for row in range(3):
        arrays=[pair[row,0,0],pair[row,1,0],base['mse'](x)[row,0].detach()]+[m(x)[row,0].detach() for m in warm.values()]
        for ax,a,title in zip(axes[row],arrays,['Possible left','Possible right','MSE initialization','Then L1 + GDL','Then L1 + GDL + adversarial']):image(ax,a.numpy(),title)
    save(fig,'17-warm-start-predictions')
    logs=json.loads(Path('results/warm-start/training-log.json').read_text());fig,axes=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
    for name,color,label in zip(warm,COLORS,['L1 + GDL','L1 + GDL + adversarial']):
        for ax,key,title in zip(axes,['expected_mse','nearest_mode_mse','mean_pixel_value'],['Expected error over both futures','Distance to closest valid future','Mean intensity (-1 is all black)']):
            ax.plot([r['step'] for r in logs],[r['evaluation'][name][key] for r in logs],label=label,color=color);ax.set(xlabel='Additional updates after MSE',title=title);ax.grid(alpha=.2)
    axes[0].legend(fontsize=9);save(fig,'18-warm-start-curves')
    fig,axes=plt.subplots(2,6,figsize=(12,4.8),layout='constrained')
    for row,(name,m) in enumerate(warm.items()):
        rr=rollout(m,x[:1],16)
        for j,t in enumerate([1,2,4,8,12,16]):image(axes[row,j],rr[0,t-1,0].numpy(),('L1 + GDL' if row==0 else 'L1 + GDL + adv')+f'\nt = {t}')
    save(fig,'19-warm-start-rollouts');values['warm_start']=json.loads(Path('results/warm-start/metrics.json').read_text())
    inp=torch.arange(8,dtype=torch.float64).reshape(1,4,1,2);output=F.pixel_shuffle(inp,2);values['pixel_shuffle']={'input_channels':inp[0,:,0,:].tolist(),'output':output[0,0].tolist(),'input_shape':list(inp.shape),'output_shape':list(output.shape)}
    fig,axes=plt.subplots(1,2,figsize=(9,3.5),layout='constrained')
    for ax,a,title in zip(axes,[inp[0,:,0,:].numpy(),output[0,0].numpy()],['Four channels, each 1 x 2','One channel, 2 x 4']):
        ax.imshow(a,cmap='YlGnBu',vmin=0,vmax=7)
        for i in range(a.shape[0]):
            for j in range(a.shape[1]):ax.text(j,i,str(int(a[i,j])),ha='center',va='center',color='white' if a[i,j]>3 else '#24323c',fontsize=18)
        ax.set(title=title,xticks=[],yticks=[])
    save(fig,'20-pixel-shuffle')
    W=torch.tensor([[1.,0.],[0.,1.],[-1.,1.]],dtype=torch.float64);R=torch.linalg.solve(W.T@W,W.T);o=torch.tensor([1.,2.,0.],dtype=torch.float64,requires_grad=True);target=torch.tensor([1.,2.],dtype=torch.float64);c=R@o;loss=(c-target).square().sum()/2;grad=torch.autograd.grad(loss,o)[0]
    numerical=[]
    for i in range(3):
        p=o.detach().clone();m=p.clone();p[i]+=1e-6;m[i]-=1e-6
        numerical.append(float((((R@p-target).square().sum()/2)-((R@m-target).square().sum()/2))/(2e-6)))
    values['trajectory']={'W':W.tolist(),'R':R.tolist(),'o':o.detach().tolist(),'generated_c':c.detach().tolist(),'target':target.tolist(),'loss':float(loss.detach()),'gradient':grad.tolist(),'finite_difference':numerical,'max_difference':float(np.max(np.abs(grad.numpy()-numerical)))}
    fig,axes=plt.subplots(1,2,figsize=(9,3.7),layout='constrained');axes[0].plot([1,2],target,'o-',label='Target static trajectory',color=COLORS[0]);axes[0].plot([1,2],c.detach(),'s--',label='R times acoustic outputs',color=COLORS[1]);axes[0].set(title='Static and delta predictions meet in R',xlabel='Time index',xticks=[1,2],ylabel='Feature value');axes[0].legend(fontsize=9);axes[1].bar(['Static 1','Static 2','Difference'],grad.numpy(),color=COLORS[:3]);axes[1].set(title='Gradient returns to all three outputs',ylabel='d generation loss / d output');save(fig,'21-trajectory-gradient')
    values['speech_loss_scale']={'expected_generation_loss':.1,'expected_adversarial_loss':.8,'omega':.3,'effective_coefficient':.3*.1/.8,'current_generation_loss':.12,'current_adversarial_loss':.7,'total':.12+(.3*.1/.8)*.7}
    a=torch.tensor([[[1.,2.],[3.,4.]],[[0.,1.],[0.,1.]]],dtype=torch.float64);b=a+torch.tensor([[[.5,0.],[0.,-.5]],[[0.,1.],[0.,0.]]],dtype=torch.float64)
    values['feature_loss']={'target':a.tolist(),'pred':b.tolist(),'sum_squared_error':float((a-b).square().sum()),'spatial_mean_sum_channels':float((a-b).square().sum()/4),'mean_all_entries':float((a-b).square().mean())}
    (out/'extra-numeric-results.json').write_text(json.dumps(values,indent=2)+'\n',encoding='utf-8')
    return {'figures':files,'numeric_results':str(out/'extra-numeric-results.json')}
if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(build()))
