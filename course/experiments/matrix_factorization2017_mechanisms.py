"""Small numeric mechanisms accompanying the 2017 MF lesson."""
from pathlib import Path
import json,math
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/output/matrix-factorization-2017/mechanisms';OUT.mkdir(parents=True,exist_ok=True)
X=np.array([[5,3,0,1],[4,3,0,1],[1,1,0,5],[1,0,4,4],[0,1,5,4]],float)
mask=np.ones_like(X);missing=[(0,2),(1,2),(2,2),(3,1),(4,0)]
for u,i in missing:mask[u,i]=0
P=np.array([[.2,2.1],[.2,1.8],[1.3,.7],[1.9,.2],[2.2,0.]])
Q=np.array([[0,2.2],[.1,1.5],[1.9,-.3],[2.2,.5]])
printed=np.array([-.4,-.3,2.2,.6,.1]);pred=P@Q.T
interval=[]
for u,i in missing:
    corners=np.stack([(P[u]+sp*.05)*(Q[i]+sq*.05) for sp in [-1,1] for sq in [-1,1]])
    interval.append([corners.min(0).sum(),corners.max(0).sum()])
interval=np.array(interval)
U,S,Vh=np.linalg.svd(X,full_matrices=False);svd2=(U[:,:2]*S[:2])@Vh[:2]
A=np.diag([4.,.25]);rot=np.array([[1,-1],[1,1]])/np.sqrt(2)
Pscaled=P@A;Qscaled=Q@np.linalg.inv(A).T
norms=np.array([(P*P).sum()+(Q*Q).sum(),(Pscaled*Pscaled).sum()+(Qscaled*Qscaled).sum(),((P@rot)**2).sum()+((Q@rot)**2).sum()])
def masked_loss_grad(th,k,known,lam):
    p=th[:5*k].reshape(5,k);q=th[5*k:].reshape(4,k)
    err=(p@q.T-X)*known;n=known.sum()
    mse=float((err*err).sum()/n);reg=float((th*th).sum())
    grad=np.r_[((2/n)*err@q+2*lam*p).ravel(),((2/n)*err.T@p+2*lam*q).ravel()]
    return mse+lam*reg,grad,mse,reg
fits=[]
for mode,known,lam in [('masked',mask,0.),('masked-ridge',mask,.02),('zero-filled',np.ones_like(mask),0.)]:
    for seed in [17,29,43]:
        rng=np.random.default_rng(seed);theta=rng.normal(0,.1,18);m=np.zeros(18);v=np.zeros(18)
        ts=[theta.copy()];gs=[];ls=[];ms=[];vs=[]
        for t in range(1,1501):
            loss,g,mse,reg=masked_loss_grad(theta,2,known,lam)
            m=.9*m+.1*g;v=.999*v+.001*g*g
            theta=theta-.03*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)
            ts.append(theta.copy());gs.append(g);ls.append([loss,mse,reg]);ms.append(m.copy());vs.append(v.copy())
        finalp=theta[:10].reshape(5,2);finalq=theta[10:].reshape(4,2);pr=finalp@finalq.T
        np.savez_compressed(OUT/f'{mode}-{seed}.npz',theta=np.stack(ts),gradient=np.stack(gs),loss=np.array(ls),adam_m=np.stack(ms),adam_v=np.stack(vs),prediction=pr,known=known,lam=np.array(lam))
        fits.append({'mode':mode,'seed':seed,'updates':1500,'objective':masked_loss_grad(theta,2,known,lam)[0],'observed_rmse':float(np.sqrt((((pr-X)*mask)**2).sum()/mask.sum())),'unobserved_predictions':[float(pr[u,i]) for u,i in missing]})
# Two observations share one user's embedding. All gradients use the pre-update values.
th=np.array([.2,2.1,0.,2.2,.1,1.5,.1,-.2,.3])
def batch(th,lam=.02):
    p=th[:2];q=th[2:6].reshape(2,2);bu=th[6];bi=th[7:]
    yhat=q@p+bu+bi;e=yhat-np.array([5.,3.])
    reg=float((p*p).sum()+.5*(q*q).sum()+bu*bu+.5*(bi*bi).sum())
    loss=float(np.mean(e*e)+lam*reg)
    gp=q.T@e+2*lam*p;gq=e[:,None]*p[None,:]+lam*q
    gb=e.sum()+2*lam*bu;gbi=e+lam*bi
    return loss,np.r_[gp,gq.ravel(),gb,gbi],yhat,reg
loss,grad,yhat,reg=batch(th);fd=np.zeros_like(th)
for j in range(len(th)):
    d=np.zeros_like(th);d[j]=1e-6;fd[j]=(batch(th+d)[0]-batch(th-d)[0])/(2e-6)
after=th-.1*grad
wrong_overwrite=Q[1]*(3.57-3) # last observation only, deliberately wrong scatter overwrite
# An observed zero contributes a gradient; a missing entry has weight zero.
zero_target=np.array([0.,5.]);same_prediction=np.array([2.,4.])
zero_example={'with_zero_observed_loss':float(np.mean((same_prediction-zero_target)**2)),'with_first_missing_loss':float((same_prediction[1]-5)**2),'grad_observed':(same_prediction-zero_target).tolist(),'grad_missing':[0.,float(2*(same_prediction[1]-5))]}
# Disconnected observation graph: every scaling has zero loss on the two diagonal observations.
c=np.geomspace(.25,4,81);disconnected=np.stack([np.array([1.,2*t])[:,None]@np.array([1.,2/t])[None,:] for t in c])
# Conditional ALS row update for user A and three observed items.
qa=Q[[0,1,3]];ya=X[0,[0,1,3]];alslam=.2
als=np.linalg.solve(qa.T@qa+alslam*np.eye(2),qa.T@ya)
als_gradient=2*qa.T@(qa@als-ya)+2*alslam*als
# LSA uses an actually observed zero count for a word absent from a processed document.
term=np.array([[5,3,0,1],[4,0,0,1],[1,1,0,5],[1,0,0,4],[0,1,5,4]],float)
idf=np.log(term.shape[1]/(term>0).sum(1));tfidf=term*idf[:,None]
tu,ts,tv=np.linalg.svd(tfidf,full_matrices=False)
lsa=(tu[:,:2]*ts[:2])@tv[:2];word=tu[:,:2]*np.sqrt(ts[:2]);doc=tv[:2].T*np.sqrt(ts[:2])
def cosine(z):
    norms=np.linalg.norm(z,axis=1);return (z@z.T)/np.outer(norms,norms)
# Rating rescaling: original RMSE equals scale times normalized RMSE.
truth=np.array([1.,2.,4.,5.]);forecast=np.array([.5,2.5,3.,6.])
scaled=(forecast-1)/4;target=(truth-1)/4
clip_raw=np.clip(forecast,1,5)
np.savez_compressed(OUT/'mechanisms.npz',X=X,mask=mask,P=P,Q=Q,printed_missing=printed,rounded_predictions=pred,rounding_intervals=interval,S=S,svd2=svd2,P_scaled=Pscaled,Q_scaled=Qscaled,rotation=rot,norms=norms,hand_theta=th,hand_prediction=yhat,hand_gradient=grad,hand_fd=fd,hand_after=after,disconnected_c=c,disconnected_predictions=disconnected,als=als,als_gradient=als_gradient,term=term,idf=idf,tfidf=tfidf,lsa=lsa,word_coordinates=word,document_coordinates=doc,term_singular_values=ts,raw_doc_cosine=cosine(tfidf.T),lsa_doc_cosine=cosine(doc))
result={'source_rounding':{'printed_predictions':printed.tolist(),'from_displayed_factors':[float(pred[u,i]) for u,i in missing],'possible_rounded_factor_intervals':interval.tolist(),'all_printed_inside_intervals':bool(np.all((printed>=interval[:,0])&(printed<=interval[:,1]))),'interpretation':'Each displayed coordinate is treated as rounded within +/-0.05; intervals show compatibility, not recovery of the lecturer original weights.'},
'original_full_matrix_svd':{'singular_values':S.tolist(),'rank2_squared_error':float(((svd2-X)**2).sum()),'discarded_singular_value_energy':float((S[2:]**2).sum())},
'transform':{'max_prediction_difference':float(np.max(np.abs(Pscaled@Qscaled.T-pred))),'factor_squared_norms_original_scaled_rotated':norms.tolist()},
'toy_fits':fits,'toy_updates':sum(x['updates'] for x in fits),
'hand_step':{'loss_before':loss,'prediction':yhat.tolist(),'gradient':grad.tolist(),'max_fd_difference':float(np.max(np.abs(fd-grad))),'learning_rate':.1,'theta_after':after.tolist(),'loss_after':batch(after)[0],'wrong_last_only_P_gradient_no_reg':wrong_overwrite.tolist()},
'zero_vs_missing':zero_example,
'zero_initialization':{'loss':masked_loss_grad(np.zeros(18),2,mask,0)[0],'gradient_norm':float(np.linalg.norm(masked_loss_grad(np.zeros(18),2,mask,0)[1]))},
'als':{'lambda':alslam,'solution':als.tolist(),'stationarity_max':float(np.abs(als_gradient).max())},
'lsa':{'tfidf':'tf * log(number_of_documents/document_frequency)','singular_values':ts.tolist(),'rank2_squared_error':float(((lsa-tfidf)**2).sum()),'nonzero_count':int((term>0).sum())},
'rating_scale':{'raw_rmse':float(np.sqrt(np.mean((forecast-truth)**2))),'normalized_rmse':float(np.sqrt(np.mean((scaled-target)**2))),'factor':4.,'clipped_rmse':float(np.sqrt(np.mean((clip_raw-truth)**2)))}}
(OUT/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False),flush=True)
