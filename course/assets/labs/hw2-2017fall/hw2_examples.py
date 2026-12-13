"""Hand calculations for the 2017 Fall HW2. Edit function inputs, then rerun."""
from pathlib import Path
import json,math
import numpy as np
def sigmoid(z):
    z=np.asarray(z,dtype=float);out=np.empty_like(z);p=z>=0
    out[p]=1/(1+np.exp(-z[p]));a=np.exp(z[~p]);out[~p]=a/(1+a);return out
def bce(z,y):return np.logaddexp(0,z)-np.asarray(y)*z
def fd(f,x,eps=1e-5):
    x=np.asarray(x,dtype=float);out=np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        hi=x.copy();lo=x.copy();hi[idx]+=eps;lo[idx]-=eps;out[idx]=(f(hi)-f(lo))/(2*eps)
    return out
def pack(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {k:pack(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [pack(v) for v in x]
    return x
def encoding():
    categories=['Private','State-gov','?'];raw=[['39','State-gov','Male'],['28','Private','Female'],['50','?','Male']]
    X=np.array([[int(a),int(s=='Male')]+[int(w==c) for c in categories] for a,w,s in raw])
    return {'raw':raw,'columns':['age','sex']+categories,'X':X,'onehot_sums':X[:,2:].sum(1),'parameter_count_with_bias':X.shape[1]+1}
def normalization():
    X=np.array([[20,1000],[40,3000],[60,5000]],float);test=np.array([[100,9000]],float)
    mu=X.mean(0);sd=X.std(0);allx=np.concatenate([X,test]);ma=allx.mean(0);sa=allx.std(0)
    w=np.array([.6,-.2]);b=-.1
    return {'X':X,'test':test,'train_mu':mu,'train_sd':sd,'train_z':(X-mu)/sd,'test_z_train':(test-mu)/sd,
            'pooled_mu':ma,'pooled_sd':sa,'test_z_pooled':(test-ma)/sa,'w':w,'b':b,
            'p_using_train_transform':sigmoid((test-mu)/sd@w+b),'p_using_refitted_transform':sigmoid((test-ma)/sa@w+b),
            'raw_w':w/sd,'raw_b':b-mu@(w/sd),'raw_equivalent_logit':test@(w/sd)+b-mu@(w/sd)}
def logistic():
    X=np.array([[1,2],[-1,1],[2,-1]],float);y=np.array([1,0,1.]);theta=np.array([.2,-.3,.1]);eta=.2
    z=X@theta[:2]+theta[2];p=sigmoid(z);r=p-y;each=np.column_stack([X*r[:,None],r]);g=each.mean(0)
    def loss(t):return bce(X@t[:2]+t[2],y).mean()
    after=theta-eta*g
    return {'X':X,'y':y,'theta':theta,'eta':eta,'logits':z,'probabilities':p,'per_sample_bce':bce(z,y),
            'loss':loss(theta),'per_sample_gradient':each,'gradient_mean':g,'gradient_sum':each.sum(0),
            'finite_difference':fd(loss,theta),'updated_theta':after,'updated_probabilities':sigmoid(X@after[:2]+after[2]),'updated_loss':loss(after)}
def reduction():
    x=logistic();g=x['gradient_mean'];gs=x['gradient_sum'];t=x['theta'];eta=.2;n=len(x['y'])
    return {'batch_size':n,'mean_gradient':g,'sum_gradient':gs,'eta_mean':eta,'eta_sum_equivalent':eta/n,
            'update_mean':t-eta*g,'update_sum_same_eta':t-eta*gs,'update_sum_scaled_eta':t-(eta/n)*gs,
            'official_batch_size':32,'official_lr':.1,'sum_equivalent_mean_lr':3.2,
            'ta_slide_batch_size':25,'TA_X_shape':[25,106],'w_shape':[106],'b_shape':[1],'logit_shape':[25]}
def broadcast_shapes():
    p=np.array([.2,.7,.6]);y=np.array([[0],[1],[1]])
    return {'p':p,'y_column':y,'wrong_residual':p-y,'right_residual':p-y.reshape(-1),
            'wrong_shape':list((p-y).shape),'right_shape':list((p-y.reshape(-1)).shape)}
def stable_loss():
    z=np.array([-1000,-2,0,2,1000.]);y=np.array([1,0,1,1,0.]);p=sigmoid(z);cp=np.clip(p,1e-8,1-1e-8)
    return {'z':z,'y':y,'p':p,'stable_bce':bce(z,y),'stable_derivative':p-y,
            'clip_epsilon':1e-8,'clipped_probability_bce':-y*np.log(cp)-(1-y)*np.log1p(-cp),
            'clip_before_log_note':'Clipping the sigmoid result prevents log(0); sign branching avoids overflow inside exp.'}
def regularization():
    base=logistic();X,y,t=base['X'],base['y'],base['theta'];lam=.1;eta=.2
    def f(v):return bce(X@v[:2]+v[2],y).mean()+lam*np.sum(v[:2]**2)/2
    penalty=lam*np.sum(t[:2]**2)/2;g=base['gradient_mean']+np.r_[lam*t[:2],0.]
    scale=np.array([10.,.5]);raw_w=t[:2]/scale
    return {'X':X,'y':y,'theta':t,'lambda':lam,'convention':'mean BCE + lambda/2 * sum(w^2); bias excluded',
            'data_loss':base['loss'],'penalty':penalty,'total_loss':f(t),'gradient':g,'finite_difference':fd(f,t),
            'eta':eta,'updated_theta':t-eta*g,'updated_total_loss':f(t-eta*g),
            'scale':scale,'raw_equivalent_w':raw_w,'same_numeric_lambda_raw_penalty':lam*np.sum(raw_w**2)/2,
            'equivalent_raw_coordinate_penalty':lam*np.sum((scale*raw_w)**2)/2}

def gaussian_fit():
    X1=np.array([[2,1],[4,1],[2,3],[4,3]],float);X0=np.array([[-1,0],[1,0]],float)
    n1,n0=len(X1),len(X0);mu1=X1.mean(0);mu0=X0.mean(0)
    S1=(X1-mu1).T@(X1-mu1)/n1;S0=(X0-mu0).T@(X0-mu0)/n0
    S=(n1*S1+n0*S0)/(n1+n0);inv=np.linalg.inv(S);w=inv@(mu1-mu0);b=-.5*mu1@inv@mu1+.5*mu0@inv@mu0+np.log(n1/n0)
    test=np.array([[1,1],[2,1],[0,0]],float);z=test@w+b
    def ld(x,mu):
        return -.5*(2*np.log(2*np.pi)+np.linalg.slogdet(S)[1]+np.einsum('ni,ij,nj->n',x-mu,inv,x-mu))
    l1=ld(test,mu1)+np.log(n1/(n1+n0));l0=ld(test,mu0)+np.log(n0/(n1+n0))
    return {'X1':X1,'X0':X0,'n1':n1,'n0':n0,'mu1':mu1,'mu0':mu0,'cov1_MLE':S1,'cov0_MLE':S0,
            'shared_covariance':S,'inverse':inv,'w':w,'b':b,'test':test,'logits':z,'p1':sigmoid(z),
            'joint_log_density1':l1,'joint_log_density0':l0,'joint_log_odds':l1-l0,
            'posterior_from_log_densities':np.exp(l1-np.logaddexp(l1,l0))}
def shared_79_61():
    S1=np.array([[4,1],[1,2]],float);S0=np.array([[1,-.5],[-.5,3]],float)
    return {'n1':79,'n0':61,'N':140,'cov1':S1,'cov0':S0,'weighted':(79*S1+61*S0)/140,
            'unweighted_average':(S1+S0)/2,'source':'TA p10 counts 79 and 61; the two numeric covariance matrices are this lesson example.'}
def quadratic_boundary():
    mu1=np.array([2,0.]);mu0=np.array([0,0.]);S1=np.diag([2.,1.]);S0=np.eye(2)
    x=np.array([[0,0],[1,0],[2,0],[3,0],[-1,0]],float);i1=np.linalg.inv(S1);i0=np.linalg.inv(S0)
    A=-.5*(i1-i0);w=i1@mu1-i0@mu0;b=-.5*mu1@i1@mu1+.5*mu0@i0@mu0-.5*np.log(np.linalg.det(S1)/np.linalg.det(S0))
    z=np.einsum('ni,ij,nj->n',x,A,x)+x@w+b
    return {'mu1':mu1,'mu0':mu0,'cov1':S1,'cov0':S0,'prior1':.5,'prior0':.5,
            'quadratic_A':A,'linear_w':w,'b':b,'x':x,'z':z,'p1':sigmoid(z),'why_linear_when_shared':'A is zero when the two covariance matrices are equal.'}
def singular_onehot():
    X1=np.array([[1,0],[1,0],[0,1]],float);X0=np.array([[1,0],[0,1],[0,1]],float)
    m1=X1.mean(0);m0=X0.mean(0);S=((X1-m1).T@(X1-m1)+(X0-m0).T@(X0-m0))/6
    pinv=np.linalg.pinv(S);w=pinv@(m1-m0);b=-.5*(m1+m0)@w;query=np.eye(2);ridge=.1;wr=np.linalg.solve(S+ridge*np.eye(2),m1-m0)
    shift=4.
    return {'X1':X1,'X0':X0,'mu1':m1,'mu0':m0,'covariance':S,'eigenvalues':np.linalg.eigvalsh(S),'rank':np.linalg.matrix_rank(S),
            'null_vector':[1.,1.],'null_product':S@np.ones(2),'pseudoinverse':pinv,'w_pinv':w,'b':b,'queries':query,
            'logits_pinv':query@w+b,'p1_pinv':sigmoid(query@w+b),'ridge':ridge,'w_ridge':wr,'p1_ridge':sigmoid(query@wr),
            'shift':shift,'shifted_w':w+shift,'shifted_b':b-shift,'shifted_logits':query@(w+shift)+b-shift}
def naive_prior():
    prior=np.array([.8,.2]);likelihood=np.array([[.3,.3],[.8,.8]])
    scores=prior*likelihood.prod(1);posterior=scores/scores.sum()
    feature_post=prior[:,None]*likelihood;feature_post/=feature_post.sum(0,keepdims=True)
    wrong=feature_post.prod(1);wrong_post=wrong/wrong.sum();corrected=wrong/prior;corrected/=corrected.sum()
    return {'class_order':[1,0],'prior':prior,'likelihood_feature_by_class':likelihood,'joint_scores':scores,'posterior':posterior,
            'each_feature_posterior':feature_post,'posterior_product_scores':wrong,'normalized_posterior_product':wrong_post,
            'corrected_from_posteriors':corrected,'correct_prediction':int([1,0][posterior.argmax()]),'wrong_prediction':int([1,0][wrong_post.argmax()]),
            'condition':'features conditionally independent given the class'}
def threshold_decisions():
    p=np.array([.49,.5,.51,.8,.1,.9,.3,.7]);y=np.array([0,1,1,0,0,1,1,0])
    def metrics(pred):
        tp=int(((pred==1)&(y==1)).sum());tn=int(((pred==0)&(y==0)).sum());fp=int(((pred==1)&(y==0)).sum());fn=int(((pred==0)&(y==1)).sum())
        return {'prediction':pred,'TP':tp,'TN':tn,'FP':fp,'FN':fn,'accuracy':(tp+tn)/len(y),'FP1_FN3_cost':fp+3*fn}
    return {'p':p,'y':y,'thresholds':{str(t):metrics((p>=t).astype(int)) for t in [.25,.5,.75]},
            'original_numpy_around':metrics(np.around(p).astype(int)),'costs':{'false_positive':1,'false_negative':3},'bayes_cost_threshold':.25,
            'majority_accuracy':max(np.bincount(y))/len(y),'tie_conventions':{'>=.5':1,'np.around(.5)':int(np.around(.5))}}
def group_permutation():
    X=np.array([[20,1,0],[40,0,1],[60,1,0],[80,0,1]],float);w=np.array([.01,.4,-.2]);b=-.5;perm=np.array([1,3,0,2])
    group=X.copy();group[:,1:]=X[perm,1:];bad=X.copy();bad[:,1]=X[perm,1]
    return {'X':X,'w':w,'b':b,'permutation':perm,'categorical_group':[1,2],'original_p':sigmoid(X@w+b),
            'joint_group_permuted_X':group,'joint_group_permuted_p':sigmoid(group@w+b),'joint_onehot_sums':group[:,1:].sum(1),
            'single_dummy_permuted_X':bad,'single_dummy_onehot_sums':bad[:,1:].sum(1)}
def schedule():
    n=32561;ratio=.1;k=int(np.floor(n*ratio));steps=k//32;labels=list(range(50,1000,50))
    return {'N':n,'percentage':ratio,'logistic_train':k,'logistic_validation':n-k,'generative_train':n-k,'generative_validation':k,
            'batch_size':32,'batches_per_logistic_epoch':steps,'rows_used_each_epoch':steps*32,'dropped_rows_each_epoch':k%32,
            'epoch_loop_start':1,'epoch_loop_stop_exclusive':1000,'completed_epochs':999,'total_updates':999*steps,
            'save_labels':labels,'completed_epochs_at_save':[x-1 for x in labels],'updates_at_save':[(x-1)*steps for x in labels],
            'final_saved_completed_epochs':949,'first_printed_loss_denominator':50*k,'first_interval_processed_rows':49*steps*32}
def kaggle_accuracy():
    npublic=8140;nprivate=8141;correctpublic=7000;correctprivate=7100
    ap=correctpublic/npublic;av=correctprivate/nprivate
    return {'public_n':npublic,'private_n':nprivate,'total_n':npublic+nprivate,
            'toy_public_correct':correctpublic,'toy_private_correct':correctprivate,'toy_public_accuracy':ap,'toy_private_accuracy':av,
            'toy_pooled_accuracy':(correctpublic+correctprivate)/(npublic+nprivate),'toy_unweighted_mean_accuracy':(ap+av)/2,
            'one_test_answer_percentage_points':100/(npublic+nprivate),'id_first':1,'id_last':16281,
            'note':'The public/private row membership is not provided; these correct counts are a calculation example.'}
FUNCTIONS=[encoding,normalization,logistic,reduction,broadcast_shapes,stable_loss,regularization,gaussian_fit,shared_79_61,
           quadratic_boundary,singular_onehot,naive_prior,threshold_decisions,group_permutation,schedule,kaggle_accuracy]
def main():
    result={'dtype':'float64','groups':{f.__name__:pack(f()) for f in FUNCTIONS}}
    path=Path(__file__).with_name('results.json');path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'groups':len(result['groups']),'path':str(path)},ensure_ascii=False));return result
if __name__=='__main__':main()
