"""Figures generated from saved inputs and actual training outputs."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
BASE=Path(__file__).resolve().parent;OUT=BASE/'figures';TR=BASE/'training'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'savefig.bbox':'tight'})
BLUE='#18649a';ORANGE='#cf681d';GREEN='#227b65';GRAY='#79838c'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def save(fig,name):
    OUT.mkdir(parents=True,exist_ok=True);fig.savefig(OUT/name,dpi=150);plt.close(fig)
def short(n):return n.replace('logistic-std-lambda','LR lambda=').replace('logistic-raw-control','LR raw').replace('gaussian-ridge','Gaussian ridge=').replace('gaussian-pinv','Gaussian pinv')
def make_all(groups=None):
    g=groups or read(BASE/'results.json')['groups'];dr=read(TR/'data-report.json');ev=read(TR/'evaluation.json');dg=read(TR/'diagnostics.json')
    a=np.load(TR/'data.npz');X=a['X'];header=dr['headers'];groupsmeta=dr['groups']
    fig,ax=plt.subplots(figsize=(13,3.6));one=X[0,6:][None,:];ax.imshow(one,cmap='Blues',vmin=0,vmax=1,aspect='auto',extent=[6,106,0,1])
    for k,cols in groupsmeta.items():
        if len(cols)>1:
            ax.axvline(cols[0],color='white',lw=2);ax.text(np.mean(cols)+.5,-.12,k.replace('_','\n'),ha='center',va='top',fontsize=9)
    ax.set_xticks([]);ax.set_yticks([]);ax.set_title('Original training row 1: one active category in each group',pad=52)
    ax.text(.5,1.14,'   '.join(f'{header[j]}={X[0,j]}' for j in range(6)),transform=ax.transAxes,ha='center',fontsize=10)
    fig.subplots_adjust(bottom=.3,top=.65);save(fig,'01-feature-map.png')
    n=g['normalization'];raw=np.array(n['X']);test=np.array(n['test']);z=np.array(n['train_z']);zt=np.array(n['test_z_train']);zp=np.array(n['test_z_pooled'])
    fig,axs=plt.subplots(1,2,figsize=(11,4.2))
    axs[0].scatter(raw[:,0],raw[:,1],s=75,color=BLUE,label='training');axs[0].scatter(test[:,0],test[:,1],s=120,marker='*',color=ORANGE,label='new sample')
    axs[0].set(xlabel='Feature 1',ylabel='Feature 2',title='Original coordinates');axs[0].legend()
    axs[1].scatter(z[:,0],z[:,1],s=75,color=BLUE,label='training transform');axs[1].scatter(zt[:,0],zt[:,1],s=130,marker='*',color=ORANGE,label='new sample: saved transform')
    axs[1].scatter(zp[:,0],zp[:,1],s=75,marker='X',color=GREEN,label='new sample: refitted transform')
    axs[1].set(xlabel='Standardized feature 1',ylabel='Standardized feature 2',title='Changing the transform moves the sample')
    axs[1].legend(loc='upper left',bbox_to_anchor=(1.01,1));fig.tight_layout();save(fig,'02-normalization.png')
    r=g['logistic'];xx=np.array(r['X']);yy=np.array(r['y']);lo=xx.min(0);hi=xx.max(0);pad=np.maximum((hi-lo)*.25,.5);x0,x1=np.meshgrid(np.linspace(lo[0]-pad[0],hi[0]+pad[0],160),np.linspace(lo[1]-pad[1],hi[1]+pad[1],160))
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for ax,t,title,loss in zip(axs,[r['theta'],r['updated_theta']],['Before one update','After one update'],[r['loss'],r['updated_loss']]):
        zz=x0*t[0]+x1*t[1]+t[2];p=1/(1+np.exp(-zz));ax.contourf(x0,x1,p,levels=np.linspace(0,1,11),cmap='RdBu_r',vmin=0,vmax=1,alpha=.6);ax.contour(x0,x1,zz,levels=[0],colors='black')
        ax.scatter(xx[:,0],xx[:,1],c=yy,cmap='RdBu_r',vmin=0,vmax=1,edgecolor='black',s=110)
        for j,(u,v) in enumerate(xx):ax.text(u+.1,v+.1,str(j+1))
        ax.set(title=f'{title}\nmean BCE={loss:.6f}',xlabel='x1',ylabel='x2')
    fig.tight_layout();save(fig,'03-one-update.png')
    r=g['gaussian_fit'];pts_all=np.array(r['X0']+r['X1']);lo=pts_all.min(0);hi=pts_all.max(0);pad=np.maximum((hi-lo)*.25,.5);x0,x1=np.meshgrid(np.linspace(lo[0]-pad[0],hi[0]+pad[0],180),np.linspace(lo[1]-pad[1],hi[1]+pad[1],180));z=x0*r['w'][0]+x1*r['w'][1]+r['b']
    fig,ax=plt.subplots(figsize=(7,5));im=ax.contourf(x0,x1,1/(1+np.exp(-z)),levels=np.linspace(0,1,11),cmap='RdBu_r',vmin=0,vmax=1,alpha=.6)
    for key,c,label,mu in [('X0',BLUE,'class 0',r['mu0']),('X1',ORANGE,'class 1',r['mu1'])]:
        pts=np.array(r[key]);ax.scatter(pts[:,0],pts[:,1],color=c,edgecolor='black',s=90,label=label);ax.scatter(*mu,marker='x',s=130,color='black')
        e,U=np.linalg.eigh(np.array(r['shared_covariance']));angle=np.degrees(np.arctan2(U[1,1],U[0,1]));ax.add_patch(Ellipse(mu,2*np.sqrt(e[1]),2*np.sqrt(e[0]),angle=angle,fill=False,color=c,lw=2))
    ax.contour(x0,x1,z,levels=[0],colors='black');ax.set(xlabel='x1',ylabel='x2',title='Shared covariance -> a linear log-odds boundary');ax.legend(loc='upper left');fig.colorbar(im,ax=ax,label='P(class 1 | x)');save(fig,'04-gaussian.png')
    spec=np.array(dr['standardized_covariance_eigenvalues'])[::-1]
    fig,axs=plt.subplots(1,2,figsize=(11,4.3));axs[0].semilogy(np.arange(1,len(spec)+1),np.maximum(spec,1e-16),'.',color=BLUE)
    axs[0].axhline(1e-10,color=ORANGE,ls='--',label='rank threshold 1e-10');axs[0].set(xlabel='Direction (largest first)',ylabel='Covariance eigenvalue',title=f'Training split: rank {dr["centered_rank_at_1e-10"]} / 106');axs[0].legend()
    r=g['singular_onehot'];xx=np.array(r['X1']+r['X0']);axs[1].plot([-.15,1.15],[1.15,-.15],color=GRAY);axs[1].scatter(xx[:,0],xx[:,1],s=150,color=BLUE)
    axs[1].arrow(.5,.5,.3,.3,width=.01,color=ORANGE,length_includes_head=True);axs[1].text(.8,.85,'zero-variation\ndirection (1,1)',ha='center')
    axs[1].set(xlim=(-.25,1.3),ylim=(-.25,1.3),xlabel='category A',ylabel='category B',title='Every row obeys x1 + x2 = 1');axs[1].set_aspect('equal');fig.tight_layout();save(fig,'05-zero-directions.png')

    lrrows=[r for r in ev['models'] if r['name'].startswith('logistic-')];fig,axs=plt.subplots(1,2,figsize=(12,4.3))
    for r in lrrows:
        h=read(TR/r['name']/'history.json');steps=[x['step'] for x in h];loss=[x['validation']['bce'] for x in h]
        axs[0].plot(steps,loss,label=short(r['name']))
        if 'raw' not in r['name']:axs[1].plot(steps,loss,label=short(r['name']))
    axs[0].set(xlabel='Gradient updates',ylabel='Validation BCE',title='Same 1,500-update budget')
    axs[1].set(xlabel='Gradient updates',ylabel='Validation BCE',title='Standardized models: closer view');zoom_values=[r['evaluation']['best']['validation']['bce'] for r in lrrows if 'raw' not in r['name']];axs[1].set_ylim(min(zoom_values)-.005,max(zoom_values)+.04)
    axs[0].legend(fontsize=9);axs[1].legend(fontsize=9);fig.tight_layout();save(fig,'06-training-curves.png')
    rows=ev['models'];labels=[short(r['name']) for r in rows];v=[r['evaluation']['best']['validation']['accuracy']*100 for r in rows];t=[r['evaluation']['best']['official_test']['accuracy']*100 for r in rows]
    yy=np.arange(len(rows));fig,ax=plt.subplots(figsize=(10,6.5));ax.barh(yy-.17,v,height=.32,color=BLUE,label='validation');ax.barh(yy+.17,t,height=.32,color=ORANGE,label='official test (after selection)')
    ax.set_yticks(yy,labels);ax.invert_yaxis();lo=min(v+t)-2;hi=max(v+t)+2;ax.set(xlim=(lo,hi),xlabel='Accuracy (%)',title='Nine fixed configurations')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.14),ncol=2,fontsize=9)
    for i,(q,s) in enumerate(zip(v,t)):ax.text(q+.05,i-.17,f'{q:.2f}',va='center',fontsize=8);ax.text(s+.05,i+.17,f'{s:.2f}',va='center',fontsize=8)
    save(fig,'07-model-results.png')
    rows=[r for r in ev['models'] if r['name'].startswith('logistic-std')];names=[r['name'].split('lambda')[1] for r in rows];fig,axs=plt.subplots(1,2,figsize=(11,4.1))
    for split,col in [('train',GRAY),('validation',BLUE),('official_test',ORANGE)]:
        vals=[r['evaluation']['best'][split]['bce'] for r in rows];axs[0].plot(names,vals,'o-',label=split,color=col)
    norms=[np.linalg.norm(np.load(TR/r['name']/'best.npz')['w']) for r in rows];axs[1].bar(names,norms,color=BLUE)
    axs[0].set(xlabel='L2 lambda',ylabel='Unpenalized BCE',title='Prediction loss across regularization strengths');axs[0].legend()
    axs[1].set(xlabel='L2 lambda',ylabel='Weight norm',title='The penalty shrinks the fitted coefficients');fig.tight_layout();save(fig,'08-regularization.png')
    rows=dg['importance'];names=[r['group'].replace('_',' ') for r in rows];ypos=np.arange(len(rows));fig,axs=plt.subplots(1,2,figsize=(12,6.5),sharey=True)
    axs[0].barh(ypos,[r['mean_bce_increase'] for r in rows],color=BLUE);axs[1].barh(ypos,[100*r['mean_accuracy_drop'] for r in rows],xerr=[100*r['std_accuracy_drop'] for r in rows],color=ORANGE,capsize=3)
    axs[0].set_yticks(ypos,names);axs[0].invert_yaxis();axs[0].set(xlabel='Mean BCE increase',title='Permutation: probability loss');axs[1].set(xlabel='Accuracy drop (percentage points)',title='Permutation: decisions at threshold 0.5')
    fig.suptitle('One original attribute at a time; five paired permutations');fig.tight_layout();save(fig,'09-importance.png')
    sel=ev['selection']['best'];rr=next(r for r in ev['models'] if r['name']==sel)['evaluation']['best']['official_test'];cm=np.array([[rr['TN'],rr['FP']],[rr['FN'],rr['TP']]])
    fig,axs=plt.subplots(1,2,figsize=(10.5,4.3));axs[0].imshow(cm,cmap='Blues',vmin=0,vmax=cm.max())
    for (i,j),val in np.ndenumerate(cm):axs[0].text(j,i,str(val),ha='center',va='center',color='white' if val>.55*cm.max() else '#17212a',fontsize=16)
    axs[0].set(xticks=[0,1],yticks=[0,1],xticklabels=['predict 0','predict 1'],yticklabels=['truth 0','truth 1'],title=f'Official test: {rr["correct"]} / {rr["n"]} correct')
    cr=dg['calibration_official_test'];axs[1].plot([0,1],[0,1],'--',color=GRAY);axs[1].scatter([r['mean_probability'] for r in cr],[r['positive_fraction'] for r in cr],s=[25+np.sqrt(r['n'])*2 for r in cr],color=BLUE)
    axs[1].set(xlim=(0,1),ylim=(0,1),xlabel='Mean predicted probability',ylabel='Observed positive fraction',title='Ten probability bins (size follows count)');fig.tight_layout();save(fig,'10-calibration.png')
    ids=[1,3,12];cases=[next(r for r in dg['examples'] if r['id']==i) for i in ids];keys=['bias']+list(groupsmeta)
    mat=np.array([[r['bias']]+[r['group_logit_contributions'][k] for k in keys[1:]] for r in cases]).T
    fig,ax=plt.subplots(figsize=(7.2,8));lim=max(abs(mat.min()),abs(mat.max()));im=ax.imshow(mat,cmap='RdBu_r',vmin=-lim,vmax=lim,aspect='auto')
    for (i,j),v in np.ndenumerate(mat):ax.text(j,i,f'{v:+.3f}',ha='center',va='center',color='white' if abs(v)>.6*lim else '#17212a',fontsize=10)
    ax.set_yticks(np.arange(len(keys)),[k.replace('_',' ') for k in keys]);ax.set_xticks(np.arange(len(cases)),[f'id {r["id"]}\np={r["probability"]:.4f}\ntruth={r["truth"]}' for r in cases])
    ax.set_title('Add each column to recover its logit');fig.colorbar(im,ax=ax,label='Logit contribution');save(fig,'11-case-contributions.png')
    r=g['naive_prior'];fig,ax=plt.subplots(figsize=(8,4));pos=np.arange(2);width=.34
    ax.bar(pos-width/2,r['posterior'],width,color=BLUE,label='prior x likelihoods');ax.bar(pos+width/2,r['normalized_posterior_product'],width,color=ORANGE,label='product of per-feature posteriors')
    ax.set(xticks=pos,xticklabels=['class 1','class 0'],ylim=(0,1),ylabel='Normalized class score',title='Effect of repeating the class prior')
    for j in range(2):
        ax.text(j-width/2,r['posterior'][j]+.025,f'{r["posterior"][j]:.3f}',ha='center');ax.text(j+width/2,r['normalized_posterior_product'][j]+.025,f'{r["normalized_posterior_product"][j]:.3f}',ha='center')
    ax.legend(loc='upper left',bbox_to_anchor=(1.01,1),ncol=1);save(fig,'12-naive-prior.png')
    return sorted(OUT.glob('*.png'))
if __name__=='__main__':print(json.dumps([p.name for p in make_all()]))
