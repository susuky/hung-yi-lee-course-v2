from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/output/spatial-transformer-2017'
FIG=ROOT/'assets/figures/spatial-transformer-2017'
torch.set_num_threads(2)
DTYPE=torch.float64
U=np.array([[1.,2.,0.],[0.,4.,8.],[2.,1.,3.]])
A_RC=np.array([[0.,.5,.6],[1.,0.,.4]])

def bilinear_rc(u,r,c):
    """One-based row/column coordinates, zero outside the image."""
    H,W=u.shape
    value=0.
    for i in range(1,H+1):
        for j in range(1,W+1):
            value += u[i-1,j-1]*max(0.,1-abs(r-i))*max(0.,1-abs(c-j))
    return float(value)

def sample_theta_rc(theta,q=np.array([2.,2.,1.])):
    r,c=theta@q
    return bilinear_rc(U,r,c)

def theta_rc_to_xy(theta,hin,win,hout,wout):
    """align_corners=True; all dimensions in this lesson exceed one."""
    target=np.array([[0.,(hout-1)/2,(hout+1)/2],
                     [(wout-1)/2,0.,(wout+1)/2],
                     [0.,0.,1.]])
    source=np.array([[0.,2/(win-1),-(win+1)/(win-1)],
                     [2/(hin-1),0.,-(hin+1)/(hin-1)],
                     [0.,0.,1.]])
    homogeneous=np.vstack([theta,[0.,0.,1.]])
    return (source@homogeneous@target)[:2]

def warp(u,theta,output_hw=None,mode='bilinear',padding='zeros',align_corners=True):
    h,w = output_hw if output_hw is not None else u.shape[-2:]
    grid=F.affine_grid(theta,(u.shape[0],u.shape[1],h,w),align_corners=align_corners)
    return F.grid_sample(u,grid,mode=mode,padding_mode=padding,align_corners=align_corners),grid

def point_calculation():
    r,c=A_RC@np.array([2.,2.,1.])
    weights=np.array([[(2-r)*(3-c),(2-r)*(c-2)],[(r-1)*(3-c),(r-1)*(c-2)]])
    values=U[0:2,1:3]
    value=sample_theta_rc(A_RC)
    dr=(3-c)*(U[1,1]-U[0,1])+(c-2)*(U[1,2]-U[0,2])
    dc=(2-r)*(U[0,2]-U[0,1])+(r-1)*(U[1,2]-U[1,1])
    value_gradient=np.outer([dr,dc],[2.,2.,1.])
    loss_gradient=(value-4.)*value_gradient
    step=.005
    updated=A_RC-step*loss_gradient
    after=sample_theta_rc(updated)
    theta=torch.tensor(A_RC,dtype=DTYPE,requires_grad=True)
    q=torch.tensor([2.,2.,1.],dtype=DTYPE)
    rc=theta@q
    grid=torch.stack([rc[1]-2,rc[0]-2]).reshape(1,1,1,2)
    image=torch.tensor(U,dtype=DTYPE).reshape(1,1,3,3)
    image.requires_grad_(True)
    v=F.grid_sample(image,grid,align_corners=True,padding_mode='zeros',mode='bilinear')[0,0,0,0]
    loss=.5*(v-4.)**2
    loss.backward()
    fd=np.empty((2,3));eps=1e-6
    for i in range(2):
        for j in range(3):
            plus=A_RC.copy();minus=A_RC.copy()
            plus[i,j]+=eps;minus[i,j]-=eps
            fd[i,j]=(.5*(sample_theta_rc(plus)-4.)**2-.5*(sample_theta_rc(minus)-4.)**2)/(2*eps)
    return {'input':U.tolist(),'theta_rc':A_RC.tolist(),'query':[2,2,1],
        'source_rc':[r,c],'neighbors':values.tolist(),'weights':weights.tolist(),'value':value,
        'coordinate_gradient':[dr,dc],'value_gradient_theta':value_gradient.tolist(),
        'target':4.,'loss_before':.5*(value-4.)**2,'loss_gradient_theta':loss_gradient.tolist(),
        'torch_gradient_theta':theta.grad.tolist(),'finite_difference_gradient_theta':fd.tolist(),
        'finite_difference_max_difference':float(np.max(np.abs(fd-loss_gradient))),
        'input_gradient':image.grad[0,0].tolist(),'learning_rate':step,'theta_after':updated.tolist(),
        'source_rc_after':(updated@np.array([2.,2.,1.])).tolist(),'value_after':after,'loss_after':.5*(after-4.)**2}

def full_grid_calculation():
    theta_np=theta_rc_to_xy(A_RC,3,3,3,3)
    image=torch.tensor(U,dtype=DTYPE).reshape(1,1,3,3)
    v,grid=warp(image,torch.tensor(theta_np,dtype=DTYPE)[None])
    manual=np.empty((3,3))
    for i in range(3):
        for j in range(3):
            r,c=A_RC@np.array([i+1.,j+1.,1.])
            manual[i,j]=bilinear_rc(U,r,c)
    modes={}
    outside=torch.tensor([[[[1.4,0.]]]],dtype=DTYPE)
    for padding in ('zeros','border','reflection'):
        modes[padding]=float(F.grid_sample(image,outside,align_corners=True,padding_mode=padding))
    channels=torch.cat([image,2*image+1],dim=1)
    same_grid=F.grid_sample(channels,torch.tensor([[[[.4,-.4]]]],dtype=DTYPE),align_corners=True)
    endpoint={}
    for align in (True,False):
        endpoint[str(align)]=F.grid_sample(image,torch.tensor([[[[-1.,-1.],[1.,1.]]]],dtype=DTYPE),
                                          align_corners=align,padding_mode='zeros')[0,0].tolist()
    return {'theta_normalized_xy':theta_np.tolist(),'grid_shape':list(grid.shape),'grid':grid[0].tolist(),
            'torch_output':v[0,0].tolist(),'manual_output':manual.tolist(),
            'manual_vs_torch_max_difference':float(np.max(np.abs(v[0,0].numpy()-manual))),
            'outside_grid_xy':[1.4,0.],'outside_padding_values':modes,
            'shared_grid_two_channels':same_grid[0,:,0,0].tolist(),
            'normalized_endpoints':endpoint}

class TinySTN(nn.Module):
    """9->6 localisation and 9->2 classifier; 60+20 trainable numbers."""
    def __init__(self):
        super().__init__()
        self.localizer=nn.Linear(9,6,dtype=DTYPE)
        self.classifier=nn.Linear(9,2,dtype=DTYPE)
        with torch.no_grad():
            self.localizer.weight.zero_()
            self.localizer.bias.copy_(torch.tensor([.8,0.,.12,0.,.8,-.08],dtype=DTYPE))
            self.classifier.weight.copy_(torch.tensor([[.3,-.2,.1,-.1,.2,-.3,.15,0.,-.05],
                                                       [-.2,.1,-.1,.3,-.1,.2,-.05,.1,.15]],dtype=DTYPE))
            self.classifier.bias.copy_(torch.tensor([.05,-.02],dtype=DTYPE))
    def forward(self,x):
        theta=self.localizer(x.flatten(1)).reshape(-1,2,3)
        transformed,grid=warp(x,theta)
        logits=self.classifier(transformed.flatten(1))
        return logits,theta,transformed,grid

def one_end_to_end_step():
    x=torch.tensor(np.stack([U/8,np.fliplr(U).copy()/8]),dtype=DTYPE)[:,None]
    labels=torch.tensor([0,1])
    model=TinySTN()
    logits,theta,crops,grid=model(x)
    theta.retain_grad()
    loss=F.cross_entropy(logits,labels)
    before_weights=model.localizer.weight.detach().clone()
    loss.backward()
    record={'images':x[:,0].tolist(),'labels':labels.tolist(),'theta_before':theta.detach().tolist(),
       'crops_before':crops.detach()[:,0].tolist(),'logits_before':logits.detach().tolist(),
       'probabilities_before':logits.detach().softmax(1).tolist(),'loss_before':float(loss.detach()),
       'theta_gradient':theta.grad.tolist(),'localizer_weight_gradient':model.localizer.weight.grad.tolist(),
       'localizer_bias_gradient':model.localizer.bias.grad.tolist(),
       'classifier_weight_gradient':model.classifier.weight.grad.tolist(),
       'parameter_counts':{'localizer':60,'classifier':20,'total':sum(p.numel() for p in model.parameters())},
       'learning_rate':.1}
    with torch.no_grad():
        for p in model.parameters(): p-=.1*p.grad
        logits2,theta2,crops2,_=model(x)
    record.update({'theta_after':theta2.tolist(),'crops_after':crops2[:,0].tolist(),
         'logits_after':logits2.tolist(),'loss_after':float(F.cross_entropy(logits2,labels)),
         'localizer_weight_change_norm':float(torch.linalg.vector_norm(model.localizer.weight-before_weights))})
    return record

def translation_fit():
    a=torch.linspace(-1,1,31,dtype=DTYPE)
    yy,xx=torch.meshgrid(a,a,indexing='ij')
    source=(torch.exp(-((xx+.3)**2/.035+(yy-.12)**2/.10))+
            .6*torch.exp(-((xx-.2)**2/.07+(yy+.28)**2/.025)))[None,None]
    target_theta=torch.tensor([[[1.,0.,.24],[0.,1.,-.18]]],dtype=DTYPE)
    target,_=warp(source,target_theta)
    shift=nn.Parameter(torch.zeros(2,dtype=DTYPE))
    opt=torch.optim.Adam([shift],lr=.035)
    history=[]
    for step in range(121):
        theta=torch.stack([torch.stack([shift.new_tensor(1),shift.new_tensor(0),shift[0]]),
                           torch.stack([shift.new_tensor(0),shift.new_tensor(1),shift[1]])])[None]
        prediction,_=warp(source,theta)
        loss=(prediction-target).square().mean()
        history.append({'step':step,'tx':float(shift[0].detach()),'ty':float(shift[1].detach()),'mse':float(loss.detach())})
        if step<120:
            opt.zero_grad();loss.backward();opt.step()
    return {'target_shift':[.24,-.18],'history':history,'learned_shift':shift.detach().tolist(),
            'source':source[0,0].tolist(),'target':target[0,0].detach().tolist(),
            'prediction':prediction[0,0].detach().tolist(),'loss':'mean squared pixel error','steps':120,
            'optimized_parameters':2,'optimizer':'Adam','learning_rate':.035}

def make_plots(r):
    FIG.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
    fig,axs=plt.subplots(1,2,figsize=(10,4.6))
    axs[0].imshow(U,cmap='YlGnBu',vmin=0,vmax=8,extent=(.5,3.5,3.5,.5))
    for i in range(3):
        for j in range(3): axs[0].text(j+1,i+1,f'{U[i,j]:g}',ha='center',va='center',color='white' if U[i,j]>=4 else '#172c38')
    axs[0].plot(2.4,1.6,'o',ms=10,color='#b52d22')
    axs[0].set(xlabel='column c',ylabel='row r',xticks=[1,2,3],yticks=[1,2,3],title='Read source at (r, c) = (1.6, 2.4)')
    weights=np.array(r['point']['weights'])
    axs[1].imshow(weights,cmap='YlOrRd',vmin=0,vmax=.4)
    for i in range(2):
        for j in range(2):
            axs[1].text(j,i,f'w={weights[i,j]:.2f}\nU={U[i,j+1]:g}\nproduct={weights[i,j]*U[i,j+1]:.2f}',
                        ha='center',va='center',fontsize=12)
    axs[1].set(xticks=[0,1],xticklabels=['column 2','column 3'],yticks=[0,1],yticklabels=['row 1','row 2'],
               title='Four contributions add up to 3.84')
    fig.tight_layout();fig.savefig(FIG/'bilinear-four-neighbors.webp');plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(11,4.2))
    for ax,data,title in zip(axs,[U,np.array(r['grid']['torch_output']),np.array(r['grid']['manual_output'])],
                             ['Input U','PyTorch output','Manual bilinear output']):
        ax.imshow(data,cmap='YlGnBu',vmin=0,vmax=8)
        for i in range(3):
            for j in range(3):ax.text(j,i,f'{data[i,j]:.2f}',ha='center',va='center',color='white' if data[i,j]>=4 else '#172c38')
        ax.set(title=title,xticks=[0,1,2],xticklabels=[1,2,3],yticks=[0,1,2],yticklabels=[1,2,3],xlabel='column',ylabel='row')
    fig.tight_layout();fig.savefig(FIG/'full-grid-values.webp');plt.close(fig)
    x=np.linspace(1.1,2.9,301)
    bilinear=[bilinear_rc(U,1.6,c) for c in x]
    nearest=[U[1,int(np.floor(c+.5))-1] for c in x]
    fig,ax=plt.subplots(figsize=(9,4.7))
    ax.plot(x,bilinear,label='Bilinear, fixed row 1.6',color='#196b83',lw=2.2)
    ax.plot(x,nearest,label='Nearest: round row and column',color='#b54b33',ls='--',lw=2)
    ax.plot([2.4],[3.84],'o',color='#196b83');ax.annotate('local slope = 1.6',xy=(2.4,3.84),xytext=(2.05,2.1),arrowprops={'arrowstyle':'->'})
    ax.set(xlabel='Source column c',ylabel='Sampled value');ax.grid(alpha=.2);ax.legend()
    fig.tight_layout();fig.savefig(FIG/'nearest-versus-bilinear.webp');plt.close(fig)
    a=torch.linspace(-1,1,41,dtype=DTYPE)
    yy,xx=torch.meshgrid(a,a,indexing='ij')
    canvas=(torch.exp(-((xx+.23)**2/.018+(yy+.1)**2/.11))+.8*torch.exp(-((xx-.12)**2/.10+(yy-.3)**2/.02)))[None,None]
    cases=[('Identity',[[1,0,0],[0,1,0]]),('Read x + 0.4',[[1,0,.4],[0,1,0]]),
           ('Read 0.5 x, 0.5 y',[[.5,0,0],[0,.5,0]]),('Read 2 x, 2 y',[[2,0,0],[0,2,0]])]
    fig,axs=plt.subplots(1,4,figsize=(12,3.6))
    for ax,(title,matrix) in zip(axs,cases):
        v,_=warp(canvas,torch.tensor([matrix],dtype=DTYPE))
        ax.imshow(v[0,0],cmap='magma',vmin=0,vmax=1.7,extent=(-1,1,1,-1));ax.set(title=title,xlabel='output x',ylabel='output y')
    fig.tight_layout();fig.savefig(FIG/'inverse-warp-direction.webp');plt.close(fig)
    e=r['end_to_end'];fig,axs=plt.subplots(2,3,figsize=(9,6.2))
    for i in range(2):
        for j,(key,label) in enumerate([('images','Input'),('crops_before','Before update'),('crops_after','After update')]):
            axs[i,j].imshow(e[key][i],cmap='YlGnBu',vmin=0,vmax=1)
            axs[i,j].set(title=f'Image {i+1}: {label}',xticks=[],yticks=[])
    fig.suptitle(f"One classification step: loss {e['loss_before']:.6f} → {e['loss_after']:.6f}")
    fig.tight_layout();fig.savefig(FIG/'one-end-to-end-step.webp');plt.close(fig)
    t=r['translation_fit'];fig,axs=plt.subplots(1,4,figsize=(12.5,3.7))
    for ax,key,title in zip(axs[:3],['source','target','prediction'],['Source','Target','Learned translation']):
        ax.imshow(t[key],cmap='magma',vmin=0,vmax=1.5,extent=(-1,1,1,-1))
        ax.set(title=title,xlabel='x',ylabel='y')
    axs[3].semilogy([a['step'] for a in t['history']],[a['mse'] for a in t['history']],color='#196b83')
    axs[3].set(title='Pixel MSE',xlabel='Adam step',ylabel='MSE');axs[3].grid(alpha=.2)
    fig.tight_layout();fig.savefig(FIG/'translation-learning.webp');plt.close(fig)

def run():
    r={'runtime':{'torch':torch.__version__,'numpy':np.__version__,'device':'cpu','dtype':'float64'},
       'point':point_calculation(),'grid':full_grid_calculation(),
       'end_to_end':one_end_to_end_step(),'translation_fit':translation_fit()}
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'results.json').write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    make_plots(r)
    return r

if __name__=='__main__':
    r=run()
    print(json.dumps({k:r[k] for k in ('runtime','point','grid','end_to_end')},indent=2))
    t=r['translation_fit']
    print(json.dumps({k:t[k] for k in ('target_shift','learned_shift','steps','optimizer','learning_rate')}|
                     {'initial_mse':t['history'][0]['mse'],'final_mse':t['history'][-1]['mse']},indent=2))
