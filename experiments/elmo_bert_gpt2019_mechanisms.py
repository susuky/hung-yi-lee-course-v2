"""Hand-sized computations for ELMo, BERT and GPT (2019).
All inputs are explicit below. No language-model training is performed here.
"""
from pathlib import Path
import json, math
import numpy as np
import torch
from torch.nn import functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/output/elmo-bert-gpt-2019'
FIG=ROOT/'assets/diagrams/elmo-bert-gpt-2019'

def plain(x):
    if isinstance(x,torch.Tensor):return x.detach().cpu().tolist()
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [plain(v) for v in x]
    if isinstance(x,(np.integer,np.floating)):return x.item()
    return x

def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(plain(data),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def scalar_mix():
    h=torch.tensor([[1.,0.],[0.,2.],[2.,1.]],dtype=torch.float64)
    logits=torch.log(torch.tensor([.2,.3,.5],dtype=torch.float64)).requires_grad_()
    gamma=torch.tensor(1.5,dtype=torch.float64,requires_grad=True)
    target=torch.tensor([1.,-1.],dtype=torch.float64)
    weights=logits.softmax(0);mean=(weights[:,None]*h).sum(0);z=gamma*mean
    loss=.5*((z-target)**2).sum();loss.backward()
    analytic=gamma.detach()*weights.detach()*((h-mean.detach())@(z.detach()-target))
    return plain({'layers':h,'logits':logits,'weights':weights,'gamma':gamma,'target':target,'mixture':z,
                  'loss':loss,'logit_gradient':logits.grad,'analytic_logit_gradient':analytic,'gamma_gradient':gamma.grad})

def attention():
    x=torch.tensor([[1.,0.],[0.,1.],[1.,1.],[-1.,.5]],dtype=torch.float64)
    wq=torch.tensor([[1.,.5],[-.5,1.]],dtype=torch.float64)
    wk=torch.tensor([[.5,1.],[1.,-.5]],dtype=torch.float64)
    wv=torch.tensor([[1.,-.25],[.5,1.]],dtype=torch.float64)
    def calc(v,causal=False):
        scores=(v@wq)@(v@wk).T/math.sqrt(2)
        if causal:scores=scores.masked_fill(torch.ones(4,4,dtype=torch.bool).triu(1),float('-inf'))
        weights=scores.softmax(-1)
        return scores,weights,weights@(v@wv)
    scores,full,yfull=calc(x)
    _,causal,ycausal=calc(x,True)
    gradients={}
    for name,flag in [('bidirectional',False),('causal',True)]:
        v=x.clone().requires_grad_()
        y=calc(v,flag)[2]
        y[1].square().sum().backward()
        gradients[name]=v.grad
    changed=x.clone();changed[2:]+=torch.tensor([[2.,-1.],[-1.,2.]],dtype=torch.float64)
    permutation=torch.tensor([2,0,3,1])
    permuted=calc(x[permutation])[2]
    position=torch.tensor([[0.,0.],[.1,.3],[.2,.6],[.3,.9]],dtype=torch.float64)
    equiv=float((permuted-yfull[permutation]).abs().max())
    with_position=float((calc(x[permutation]+position)[2]-calc(x+position)[2][permutation]).abs().max())
    return plain({'x':x,'wq':wq,'wk':wk,'wv':wv,'raw_scores':scores,'full_weights':full,'causal_weights':causal,
                  'full_output':yfull,'causal_output':ycausal,'position_1_loss_gradients':gradients,
                  'changed_x':changed,'changed_full_output':calc(changed)[2],'changed_causal_output':calc(changed,True)[2],
                  'prefix_positions':[0,1],
                  'full_prefix_max_change':(calc(changed)[2][:2]-yfull[:2]).abs().max(),
                  'causal_prefix_max_change':(calc(changed,True)[2][:2]-ycausal[:2]).abs().max(),
                  'permutation':permutation,'position_vectors':position,'no_position_equivariance_error':equiv,
                  'fixed_position_permutation_difference':with_position})

def masking():
    # Six positions, four vocabulary classes. Loss on positions 1 and 4 only.
    logits=torch.tensor([[.4,.2,-.5,.1],[.1,1.2,-.4,.7],[.5,.1,.3,-.2],
                         [-.2,.3,.8,.1],[.8,-.1,.4,1.1],[.1,-.4,.2,.6]],dtype=torch.float64,requires_grad=True)
    target=torch.tensor([0,2,1,2,3,1]);selected=torch.tensor([1,4])
    loss=F.cross_entropy(logits[selected],target[selected]);loss.backward()
    return plain({'logits':logits,'target':target,'selected_zero_based':selected,'probabilities':logits.softmax(-1),
                  'loss':loss,'logit_gradient':logits.grad,
                  'expected_counts_per_1000_tokens':{'not_selected':850,'selected_mask':120,'selected_random':15,'selected_unchanged':15},
                  'count_note':'Expected proportions, or an intentionally stratified 1000-token demonstration. A random sample fluctuates.'})

def qa():
    start=np.array([.3,.5,.2]);end=np.array([.1,.2,.7])
    h=np.column_stack([np.log(start),np.log(end)])
    sw=np.array([1.,0.]);ew=np.array([0.,1.])
    start_logits=h@sw;end_logits=h@ew
    matrix=np.outer(start,end)
    valid=np.triu(matrix)
    idx=np.unravel_index(np.argmax(valid),valid.shape)
    bad_start=np.array([.1,.2,.7]);bad_end=np.array([.6,.3,.1])
    bad_joint=np.outer(bad_start,bad_end);valid_bad=np.triu(bad_joint)
    constrained=np.unravel_index(np.argmax(valid_bad),valid_bad.shape)
    start_full=np.r_[.2,bad_start];end_full=np.r_[.5,bad_end]
    null_score=float(np.log(start_full[0])+np.log(end_full[0]))
    best_score=float(np.log(valid_bad[constrained]))
    logits=torch.tensor(np.vstack([start_logits,end_logits]),dtype=torch.float64,requires_grad=True)
    loss=F.cross_entropy(logits,torch.tensor([1,2]),reduction='sum');loss.backward()
    return plain({'document_tokens':['d1','d2','d3'],'context_vectors':h,'start_vector':sw,'end_vector':ew,
                  'start_probabilities':start,'end_probabilities':end,'joint_products':matrix,'valid_products':valid,
                  'best_span_one_based':[idx[0]+1,idx[1]+1],'loss':loss,'logit_gradient':logits.grad,
                  'contradictory_example':{'start_probabilities':bad_start,'end_probabilities':bad_end,
                                          'independent_argmax_one_based':[int(bad_start.argmax()+1),int(bad_end.argmax()+1)],
                                          'all_products':bad_joint,'valid_products':valid_bad,
                                          'best_valid_span_one_based':[constrained[0]+1,constrained[1]+1]},
                  'squad2_example':{'unnormalized_start_weights_cls_first':start_full,
                                   'unnormalized_end_weights_cls_first':end_full,
                                   'start_probabilities_cls_first':start_full/start_full.sum(),
                                   'end_probabilities_cls_first':end_full/end_full.sum(),
                                   'null_score':null_score,'best_non_null_score':best_score,
                                   'best_minus_null':best_score-null_score,
                                   'rule':'Predict non-null iff best_non_null > null_score + tau (BERT paper section 4.3).',
                                   'decisions':[{'tau':tau,'answer':'d3' if best_score>null_score+tau else 'no answer'} for tau in [0.,-.5]]}})

def conditional_product():
    # Rows are X=0,1; columns Y=0,1.
    qx=np.array([[.8,.2],[.2,.8]])
    qy=np.array([[.7,.3],[.4,.6]])
    product=qx*qy;joint=product/product.sum()
    actual_x=joint/joint.sum(0,keepdims=True)
    actual_y=joint/joint.sum(1,keepdims=True)
    return plain({'qx_given_y':qx,'qy_given_x':qy,'unnormalized_product':product,'normalizer':product.sum(),
                  'normalized_product_joint':joint,'joint_implied_qx_given_y':actual_x,'joint_implied_qy_given_x':actual_y,
                  'cross_odds_ratio_from_qx':(.8/.2)/(.2/.8),'cross_odds_ratio_from_qy':(.6/.4)/(.3/.7),
                  'explanation':'A defined product energy has valid normalized conditionals; they include every factor that depends on the changed token.'})

def plots(result,fig=FIG):
    fig.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':11,'figure.dpi':150})
    a=result['attention'];f,axs=plt.subplots(2,2,figsize=(9.5,7),layout='constrained')
    for ax,key,title in zip(axs[0],['full_weights','causal_weights'],['All positions visible','Causal: future positions blocked']):
        m=np.array(a[key]);im=ax.imshow(m,vmin=0,vmax=1,cmap='Blues')
        for i in range(4):
            for j in range(4):ax.text(j,i,f'{m[i,j]:.2f}',ha='center',va='center',color='white' if m[i,j]>.5 else 'black',fontsize=9)
        ax.set(title=title,xlabel='Key position',ylabel='Query position',xticks=range(4),yticks=range(4))
    f.colorbar(im,ax=axs[0].tolist(),label='Attention weight',shrink=.85)
    gradients=[np.array(a['position_1_loss_gradients'][k]) for k in ['bidirectional','causal']]
    lim=max(abs(g).max() for g in gradients)
    for ax,g,title in zip(axs[1],gradients,['Full attention: gradient reaches the future','Causal: later input gradients are zero']):
        im2=ax.imshow(g,vmin=-lim,vmax=lim,cmap='RdBu_r',aspect='auto')
        for i in range(4):
            for j in range(2):ax.text(j,i,f'{g[i,j]:.3f}',ha='center',va='center',color='white' if abs(g[i,j])>.6*lim else 'black',fontsize=9)
        ax.set(title=title,xlabel='Input dimension',ylabel='Input position',xticks=[0,1],yticks=range(4))
    f.colorbar(im2,ax=axs[1].tolist(),label='d ||output at position 1||² / d input',shrink=.85)
    f.savefig(fig/'06-visible-context.png');plt.close(f)
    m=result['masking'];f,axs=plt.subplots(1,2,figsize=(10.5,3.8),layout='constrained')
    counts=m['expected_counts_per_1000_tokens']
    axs[0].bar(['Unselected','MASK','Random','Unchanged'],list(counts.values()),color=['#aaaaaa','#0072b2','#e69f00','#009e73'])
    for i,n in enumerate(counts.values()):axs[0].text(i,n+15,str(n),ha='center')
    axs[0].set(title='Expected events per 1,000 tokens',ylabel='Token positions',ylim=(0,1000))
    grad=np.array(m['logit_gradient']);lim=abs(grad).max()
    im=axs[1].imshow(grad,cmap='RdBu_r',vmin=-lim,vmax=lim,aspect='auto')
    for i in range(6):
        for j in range(4):axs[1].text(j,i,f'{grad[i,j]:.2f}',ha='center',va='center',color='white' if abs(grad[i,j])>.65*lim else 'black',fontsize=8)
    axs[1].set(title='Only selected logits receive direct loss gradient',xlabel='Vocabulary class',ylabel='Position (0-based)',xticks=range(4),yticks=range(6))
    f.colorbar(im,ax=axs[1],label='d loss / d logit')
    f.savefig(fig/'07-masked-loss.png');plt.close(f)
    q=result['qa'];f,axs=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
    matrices=[np.array(q['joint_products']),np.array(q['contradictory_example']['all_products'])]
    for ax,mat,title in zip(axs[:2],matrices,['Lecture probabilities','Independent maxima give (3, 1)']):
        shown=mat.copy();shown[np.tril_indices(3,-1)]=np.nan
        im=ax.imshow(shown,vmin=0,vmax=.4,cmap='Blues')
        for i in range(3):
            for j in range(3):
                if j>=i:ax.text(j,i,f'{mat[i,j]:.3f}',ha='center',va='center',color='white' if mat[i,j]>.2 else 'black')
                else:ax.text(j,i,'invalid',ha='center',va='center',fontsize=9,color='#777777')
        ax.set(title=title,xlabel='End position',ylabel='Start position',xticks=range(3),yticks=range(3),xticklabels=[1,2,3],yticklabels=[1,2,3])
    f.colorbar(im,ax=axs[:2].tolist(),label='Start probability × end probability',shrink=.8)
    sq=q['squad2_example'];vals=[sq['null_score'],sq['best_non_null_score']]
    axs[2].bar(['[CLS] / null','Best valid'],vals,color=['#d55e00','#0072b2'])
    for i,v in enumerate(vals):axs[2].text(i,v-.08,f'{v:.4f}',ha='center',va='top')
    axs[2].set(title='Compare scores, then apply tau',ylabel='Sum of unnormalized logits',ylim=(-3.1,0))
    f.savefig(fig/'08-answer-spans.png');plt.close(f)
    c=result['conditional_product'];f,axs=plt.subplots(1,3,figsize=(10.8,3.8),layout='constrained')
    for ax,key,title in zip(axs,['qx_given_y','normalized_product_joint','joint_implied_qx_given_y'],
                            ['Supplied q(X | Y)','Normalized product joint','Its actual P(X | Y)']):
        mat=np.array(c[key]);im=ax.imshow(mat,vmin=0,vmax=1,cmap='Blues')
        for i in range(2):
            for j in range(2):ax.text(j,i,f'{mat[i,j]:.4f}',ha='center',va='center',color='white' if mat[i,j]>.5 else 'black')
        ax.set(title=title,xlabel='Y',ylabel='X',xticks=[0,1],yticks=[0,1])
    f.colorbar(im,ax=axs.tolist(),label='Probability',shrink=.85)
    f.savefig(fig/'09-conditionals-and-joint.png');plt.close(f)

def run():
    result={'scalar_mix':scalar_mix(),'attention':attention(),'masking':masking(),'qa':qa(),'conditional_product':conditional_product()}
    save(OUT/'mechanisms.json',result);plots(result)
    print(json.dumps({'scalar_mix':result['scalar_mix'],'mask_loss':result['masking']['loss'],
                      'causal_prefix_change':result['attention']['causal_prefix_max_change'],
                      'qa_best':result['qa']['best_span_one_based'],'null':result['qa']['squad2_example']},ensure_ascii=False),flush=True)
    return result

if __name__=='__main__':run()
