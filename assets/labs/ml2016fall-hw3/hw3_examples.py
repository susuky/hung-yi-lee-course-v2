"""Exact, editable small examples for the original 2016 Fall HW3.
All inputs are teaching examples; assignment images are handled separately.
"""
from pathlib import Path
import json
import numpy as np

def plain(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [plain(v) for v in x]
    return x

def softmax(z):
    z=np.asarray(z,dtype=float)
    a=np.exp(z-z.max(axis=-1,keepdims=True))
    return a/a.sum(axis=-1,keepdims=True)

def log_softmax(z):
    z=np.asarray(z,dtype=float)
    a=z-z.max(axis=-1,keepdims=True)
    return a-np.log(np.exp(a).sum(axis=-1,keepdims=True))

def sigmoid(z):
    return np.exp(-np.logaddexp(0,-np.asarray(z,dtype=float)))

def finite_difference(f,theta,h=1e-5):
    theta=np.asarray(theta,dtype=float);g=np.empty_like(theta)
    for i in range(len(theta)):
        a=theta.copy();b=theta.copy();a[i]+=h;b[i]-=h
        g[i]=(f(a)-f(b))/(2*h)
    return g

def rgb_layout():
    flat=np.array([255,128,0,64,0,64,128,255,32,96,160,224],dtype=np.uint8)
    chw=flat.reshape(3,2,2);hwc=chw.transpose(1,2,0)
    points=[(0,0,0),(0,31,31),(1,0,0),(2,31,31),(1,7,11)]
    return {'origin':'Self-authored 2x2 RGB example following original PDF p12.',
            'flat':flat,'chw':chw,'hwc':hwc,'normalized_chw':chw.astype(float)/255,
            'cifar_shape':[3,32,32],'cifar_flat_size':3072,
            'cifar_offsets':[{'channel':c,'row':r,'column':s,'offset':c*1024+r*32+s} for c,r,s in points]}

def softmax_example(logits=None,target=1,eta=.2):
    z=np.log([.6,.3,.1]) if logits is None else np.asarray(logits,dtype=float)
    p=softmax(z);e=p.copy();e[target]-=1
    H=np.diag(p)-np.outer(p,p);new=z-eta*e
    return {'origin':'Self-authored three-class analogue of ten-class cross entropy.',
            'logits':z,'target':target,'eta':eta,'probability':p,
            'loss':-log_softmax(z)[target],'gradient':e,'hessian':H,
            'new_logits':new,'new_probability':softmax(new),'new_loss':-log_softmax(new)[target]}

def pseudo_selection(threshold=.75,top_k=2,unlabeled_weight=.5):
    teacher=np.array([[.8,.15,.05],[.45,.4,.15],[.1,.3,.6],[.05,.05,.9],[.34,.33,.33]])
    student=np.array([[.6,.3,.1],[.2,.5,.3],[.2,.2,.6],[.1,.2,.7],[.3,.3,.4]])
    logits=np.log(student);labels=teacher.argmax(axis=1);confidence=teacher.max(axis=1)
    losses=-log_softmax(logits)[np.arange(len(labels)),labels]
    error=student.copy();error[np.arange(len(labels)),labels]-=1
    selected=np.flatnonzero(confidence>=threshold)
    ranking=np.argsort(-confidence,kind='stable');top=ranking[:top_k]
    weighted=(confidence*losses).sum()/confidence.sum()
    selected_gradient=np.zeros_like(error)
    if len(selected):selected_gradient[selected]=error[selected]/len(selected)
    label_p=np.array([[.7,.2,.1],[.1,.8,.1]]);label_y=np.array([0,1])
    labelled_loss=-np.log(label_p[np.arange(2),label_y]).mean()
    return {'origin':'Self-authored implementation of the three selection options in original PDF p7.',
            'teacher_probabilities':teacher,'student_probabilities':student,'student_logits':logits,
            'pseudo_labels':labels,'confidence':confidence,'threshold':threshold,'selected':selected,
            'ranking':ranking,'top_k':top_k,'top_k_selected':top,
            'per_example_loss':losses,'all_mean_loss':losses.mean(),
            'selected_mean_loss':losses[selected].mean() if len(selected) else None,
            'weighted_numerator':float(confidence@losses),'weight_sum':confidence.sum(),
            'confidence_weighted_mean':weighted,
            'all_mean_gradient':error/len(labels),'selected_mean_gradient':selected_gradient,
            'confidence_weighted_gradient':confidence[:,None]*error/confidence.sum(),
            'labelled_probability':label_p,'labelled_targets':label_y,
            'labelled_mean_loss':labelled_loss,'unlabeled_weight':unlabeled_weight,
            'mixed_loss':labelled_loss+unlabeled_weight*weighted,
            'mixed_unlabelled_gradient':unlabeled_weight*confidence[:,None]*error/confidence.sum(),
            'target_convention':'Teacher probabilities, argmax labels and confidence weights are fixed during this student update.'}

def wrong_pseudo_label(eta=.4):
    z=np.log([.8,.15,.05]);true_label=1;pseudo_label=0;p=softmax(z)
    grad=p.copy();grad[pseudo_label]-=1;new=z-eta*grad
    return {'origin':'Self-authored labelled diagnostic; known true label is used only to inspect a deliberately wrong pseudo label.',
            'logits':z,'eta':eta,'true_label':true_label,'pseudo_label':pseudo_label,
            'gradient':grad,'new_logits':new,'before_probability':p,'after_probability':softmax(new),
            'pseudo_loss_before':-log_softmax(z)[pseudo_label],'pseudo_loss_after':-log_softmax(new)[pseudo_label],
            'true_loss_before':-log_softmax(z)[true_label],'true_loss_after':-log_softmax(new)[true_label]}

CONV_X=np.arange(1,17,dtype=float).reshape(4,4)/10
CONV_THETA=np.array([.2,-.1,.3,.4,-.6,.2,-.1,.3,.1,-.3,.2,.1,-.2,.1,.1,-.2,.2,.05,-.1,.1])
def conv_pool_core(theta,x=CONV_X,target=2):
    theta=np.asarray(theta,dtype=float);x=np.asarray(x,dtype=float)
    K=theta[:4].reshape(2,2);b=theta[4];W=theta[5:17].reshape(3,4);c=theta[17:]
    z=np.array([[np.sum(x[r:r+2,s:s+2]*K)+b for s in range(3)] for r in range(3)])
    a=np.maximum(z,0);pooled=np.empty((2,2));winners=[]
    for r in range(2):
        for s in range(2):
            patch=a[r:r+2,s:s+2];idx=int(patch.argmax());rr,ss=divmod(idx,2)
            pooled[r,s]=patch[rr,ss];winners.append([r+rr,s+ss])
    h=pooled.ravel();logits=W@h+c;p=softmax(logits);e=p.copy();e[target]-=1
    dW=np.outer(e,h);dc=e;dh=W.T@e;da=np.zeros((3,3))
    for v,(r,s) in zip(dh,winners):da[r,s]+=v
    dz=da*(z>0);dK=np.zeros((2,2));dx=np.zeros_like(x)
    for r in range(3):
        for s in range(3):
            dK+=dz[r,s]*x[r:r+2,s:s+2];dx[r:r+2,s:s+2]+=dz[r,s]*K
    g=np.r_[dK.ravel(),dz.sum(),dW.ravel(),dc]
    return {'kernel':K,'conv_bias':b,'head_W':W,'head_bias':c,'preactivation':z,'relu':a,
            'pooled':pooled,'winning_relu_coordinates':winners,'logits':logits,'probability':p,
            'loss':-log_softmax(logits)[target],'logit_gradient':e,'pool_gradient':dh,
            'relu_gradient':da,'preactivation_gradient':dz,'input_gradient':dx,'gradient':g}
def conv_pool_example(eta=.1):
    theta=CONV_THETA.copy();before=conv_pool_core(theta);after_theta=theta-eta*before['gradient']
    fd=finite_difference(lambda q:conv_pool_core(q)['loss'],theta)
    return {'origin':'Self-authored 20-parameter Conv-ReLU-max-pool-linear-softmax example.',
            'input':CONV_X,'target':2,'theta':theta,'eta':eta,'before':before,
            'finite_difference':fd,'gradient_max_difference':np.max(np.abs(fd-before['gradient'])),
            'new_theta':after_theta,'after':conv_pool_core(after_theta)}

AE_X=np.array([[.2,.8],[.7,.1]])
AE_THETA=np.array([.4,-.2,-.1,.3,.05,-.05,.2,.4,-.3,.1,0,.1])
def ae_core(theta,x=AE_X):
    theta=np.asarray(theta,dtype=float);x=np.asarray(x,dtype=float)
    W=theta[:4].reshape(2,2);b=theta[4:6];V=theta[6:10].reshape(2,2);c=theta[10:]
    z=x@W.T+b;h=np.tanh(z);v=h@V.T+c;r=sigmoid(v);res=r-x
    dv=res*r*(1-r)/x.size;dV=dv.T@h;dc=dv.sum(axis=0)
    dz=(dv@V)*(1-h*h);dW=dz.T@x;db=dz.sum(axis=0)
    g=np.r_[dW.ravel(),db,dV.ravel(),dc]
    return {'encoder_W':W,'encoder_b':b,'decoder_W':V,'decoder_b':c,'encoder_pre':z,'code':h,
            'decoder_pre':v,'reconstruction':r,'residual':res,'loss':.5*np.mean(res**2),
            'decoder_pre_gradient':dv,'encoder_pre_gradient':dz,'gradient':g}
def autoencoder_example(eta=.2):
    theta=AE_THETA.copy();before=ae_core(theta);new=theta-eta*before['gradient']
    fd=finite_difference(lambda q:ae_core(q)['loss'],theta)
    return {'origin':'Self-authored 2-2-2 autoencoder with twelve parameters; loss is half squared error averaged over samples AND coordinates.',
            'input':AE_X,'theta':theta,'eta':eta,'before':before,'new_theta':new,'after':ae_core(new),
            'finite_difference':fd,'gradient_max_difference':np.max(np.abs(fd-before['gradient']))}

HEAD_THETA=np.array([.2,-.1,-.3,.4,.1,.2,.05,-.05,.1])
def transfer_core(theta,x=AE_X,targets=(1,2)):
    theta=np.asarray(theta,dtype=float);W=theta[:4].reshape(2,2);b=theta[4:6]
    C=theta[6:12].reshape(3,2);d=theta[12:];h=np.tanh(x@W.T+b);z=h@C.T+d
    p=softmax(z);e=p.copy();e[np.arange(len(x)),targets]-=1;e/=len(x)
    dz=(e@C)*(1-h*h);g=np.r_[(dz.T@x).ravel(),dz.sum(axis=0),(e.T@h).ravel(),e.sum(axis=0)]
    return {'code':h,'logits':z,'probabilities':p,'targets':targets,
            'loss':-log_softmax(z)[np.arange(len(x)),targets].mean(),'gradient':g}
def transfer_example(pretrain_eta=.2,finetune_eta=.1):
    a=autoencoder_example(pretrain_eta);theta=np.r_[a['new_theta'][:6],HEAD_THETA]
    before=transfer_core(theta);all_new=theta-finetune_eta*before['gradient']
    head_gradient=before['gradient'].copy();head_gradient[:6]=0;head_new=theta-finetune_eta*head_gradient
    fd=finite_difference(lambda q:transfer_core(q)['loss'],theta)
    return {'origin':'Self-authored transfer example: copy six pretrained encoder parameters, replace decoder by a nine-parameter classifier.',
            'input':AE_X,'pretrain_eta':pretrain_eta,'finetune_eta':finetune_eta,'theta':theta,'before':before,
            'finetuned_theta':all_new,'finetuned':transfer_core(all_new),
            'frozen_encoder_gradient':head_gradient,'head_only_theta':head_new,'head_only':transfer_core(head_new),
            'finite_difference':fd,'gradient_max_difference':np.max(np.abs(fd-before['gradient']))}

def code_geometry():
    codes=np.array([[-2.,0.],[-1.5,.5],[2.,0.],[1.5,.5],[-.8,.2],[1.,.1],[0.,1.]])
    labelled_ids=np.array([0,1,2,3]);labels=np.array([0,0,1,1])
    initial=np.array([[-1.,0.],[1.,0.]]);centers=initial.copy();history=[]
    for step in range(4):
        distances=((codes[:,None,:]-centers[None,:,:])**2).sum(axis=2);assign=distances.argmin(axis=1)
        next_centers=np.array([codes[assign==k].mean(axis=0) for k in range(2)])
        history.append({'iteration':step,'centers_before':centers.copy(),'squared_distances':distances,
                        'assignments':assign.copy(),'centers_after':next_centers.copy()})
        if np.array_equal(next_centers,centers):break
        centers=next_centers
    prototypes=np.array([codes[labelled_ids[labels==k]].mean(axis=0) for k in range(2)])
    query=codes[4:];cos=(query@prototypes.T)/(np.linalg.norm(query,axis=1)[:,None]*np.linalg.norm(prototypes,axis=1))
    euclid=((query[:,None,:]-prototypes[None,:,:])**2).sum(axis=2)
    cluster_labels=[]
    for k in range(2):
        vote=np.bincount(labels[assign[labelled_ids]==k],minlength=2);cluster_labels.append(int(vote.argmax()))
    return {'origin':'Self-authored latent-code example; class IDs come from labelled points, not cluster indices.',
            'codes':codes,'labelled_ids':labelled_ids,'labels':labels,'initial_centers':initial,
            'kmeans_history':history,'cluster_class_map':cluster_labels,
            'unlabelled_cluster_predictions':np.array(cluster_labels)[assign[4:]],
            'class_prototypes':prototypes,'query_codes':query,'cosine_similarity':cos,
            'squared_euclidean':euclid,'cosine_predictions':cos.argmax(axis=1),'euclidean_predictions':euclid.argmin(axis=1),
            'tie_rule':'Choose the first class/cluster when exact scores tie.'}

def validation_and_submission(threshold=.8):
    p=np.array([[.9,.05,.05],[.1,.8,.1],[.05,.05,.9],[.8,.1,.1],[.1,.2,.7],
                [.2,.6,.2],[.6,.3,.1],[.1,.1,.8],[.2,.7,.1],[.4,.35,.25]])
    y=np.array([0,1,2,1,2,1,0,0,1,2]);pred=p.argmax(axis=1);conf=p.max(axis=1);selected=conf>=threshold
    cm=np.zeros((3,3),dtype=int)
    for a,b in zip(y,pred):cm[a,b]+=1
    edges=np.array([0.,.5,.8,1.]);bins=[]
    for i in range(3):
        pick=(conf>=edges[i])&((conf<edges[i+1]) if i<2 else (conf<=edges[i+1]))
        ids=np.flatnonzero(pick)
        bins.append({'lower':edges[i],'upper':edges[i+1],'ids':ids,'count':len(ids),
                     'accuracy':float((pred[pick]==y[pick]).mean()) if len(ids) else 0.,
                     'mean_confidence':float(conf[pick].mean()) if len(ids) else 0.})
    ece=sum(v['count']/len(y)*abs(v['accuracy']-v['mean_confidence']) for v in bins)
    ids=np.array([42,7,19]);classes=np.array([2,0,1])
    csv='ID,class\n'+''.join(f'{i},{c}\n' for i,c in zip(ids,classes))
    return {'origin':'Self-authored labelled validation example and three-row submission example; no assignment test labels.',
            'probabilities':p,'true_labels':y,'predictions':pred,'confidence':conf,'confusion':cm,
            'accuracy':float((pred==y).mean()),'threshold':threshold,'selected_ids':np.flatnonzero(selected),
            'coverage':float(selected.mean()),'selected_accuracy':float((pred[selected]==y[selected]).mean()) if selected.any() else None,
            'calibration_bins':bins,'ece':ece,'submission_ids':ids,'submission_classes':classes,'csv':csv}

def model_sizes():
    layers=[('conv1',3,12,3,32),('conv2',12,24,3,16),('conv3',24,16,3,8)]
    conv=[{'name':n,'in_channels':a,'out_channels':b,'kernel':k,'input_side':s,
           'conv_output_side':s,'pool_output_side':s//2,'parameters':b*a*k*k+b} for n,a,b,k,s in layers]
    enc=sum(v['parameters'] for v in conv);head=256*64+64+64*10+10
    decoder=[{'name':n,'in_channels':a,'out_channels':b,'parameters':a*b*9+b}
             for n,a,b in [('dec1',16,24),('dec2',24,12),('dec3',12,3)]]
    return {'origin':'Author architecture planned for the three comparable CNN experiments.',
            'encoder':conv,'code_shape':[16,4,4],'code_dimension':256,'encoder_parameters':enc,
            'classifier_head_parameters':head,'classifier_parameters':enc+head,
            'decoder':decoder,'decoder_parameters':sum(x['parameters'] for x in decoder),
            'autoencoder_parameters':enc+sum(x['parameters'] for x in decoder)}

def evaluate():
    return {'rgb_layout':rgb_layout(),'softmax':softmax_example(),'pseudo_selection':pseudo_selection(),
            'wrong_pseudo_label':wrong_pseudo_label(),'conv_pool':conv_pool_example(),
            'autoencoder':autoencoder_example(),'transfer':transfer_example(),'code_geometry':code_geometry(),
            'validation_submission':validation_and_submission(),'model_sizes':model_sizes()}

if __name__=='__main__':
    out=Path(__file__).with_name('results.json');result=plain(evaluate())
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:({q:v[q] for q in ['loss','accuracy','gradient_max_difference','classifier_parameters','autoencoder_parameters'] if q in v}) for k,v in result.items()},ensure_ascii=False))
    print('saved',out)
