"""HW6: small calculations with every input and intermediate saved."""
from pathlib import Path
import numpy as np
import json,itertools
def scalar(x):return float(x)
def sigmoid(x):return 1/(1+np.exp(-x))
def softmax(x):
 x=np.asarray(x,float);e=np.exp(x-x.max());return e/e.sum()
def fd(fun,x,eps=1e-5):
 x=np.asarray(x,float);g=np.zeros_like(x)
 for index in np.ndindex(x.shape):
  a=x.copy();b=x.copy();a[index]+=eps;b[index]-=eps;g[index]=(fun(a)-fun(b))/(2*eps)
 return g
def dimensions():
 n,d=415,600*600*3
 layers=[784,128,64,32,64,128,784]
 p=[(a+1)*b for a,b in zip(layers[:-1],layers[1:])]
 return {'n':n,'d':d,'X_float64_bytes':n*d*8,'pixel_covariance_float64_bytes':d*d*8,'gram_float64_bytes':n*n*8,'layers':layers,'layer_parameters':p,'total_parameters':sum(p),'reconstruction_train':130000,'reconstruction_valid':10000,'minibatch':256,'steps_per_epoch':(130000+255)//256,'steps_50epochs':50*((130000+255)//256)}
def pca_toy():
 mean=np.array([100,120,140,50,60,70.])
 v1=np.array([1,1,0,0,0,0.])/np.sqrt(2);v2=np.array([0,0,1,-1,0,0.])/np.sqrt(2)
 a=np.array([-3,-1,1,3.]);b=np.array([1,-1,-1,1.])
 X=mean+a[:,None]*v1+b[:,None]*v2
 mean=X.mean(0);C=X-mean;U,S,VT=np.linalg.svd(C,full_matrices=False)
 for j in range(len(S)):
  significant=np.flatnonzero(np.abs(VT[j])>np.max(np.abs(VT[j]))*1e-10)
  if VT[j,significant[0]]<0:VT[j]*=-1;U[:,j]*=-1
 V=VT[:2];scores=C@V.T;recon=mean+scores[:,:1]@V[:1]
 cov=C.T@C/(len(X)-1);gram=C@C.T
 eigenvalues=np.linalg.eigvalsh(cov)[::-1]
 zero_scale=np.finfo(float).eps*len(cov)*max(1.,np.max(np.abs(eigenvalues)))
 eigenvalues[np.abs(eigenvalues)<=zero_scale]=0.
 return {'X':X.tolist(),'mean':mean.tolist(),'centered':C.tolist(),'singular_values':S.tolist(),'covariance':cov.tolist(),'gram':gram.tolist(),'eigenvalues':eigenvalues.tolist(),'components':V.tolist(),'scores':scores.tolist(),'evr':(S*S/(S*S).sum()).tolist(),'wrong_unsquared_share':(S/S.sum()).tolist(),'top1_reconstruction':recon.tolist(),'top1_mse':scalar(np.mean((X-recon)**2)),'top1_residual_sse':scalar(np.sum((X-recon)**2)),'sign_flip_reconstruction':(mean+(-scores[:,:1])@(-V[:1])).tolist(),'top2_reconstruction':(mean+scores@V).tolist(),'gram_eigenvalues':np.linalg.eigvalsh(gram).tolist()}

def display_values():
 v=np.array([-2.,0.,3.]);display=(255*(v-v.min())/(v.max()-v.min())).astype(np.uint8)
 rec=np.array([-20.,12.4,260.])
 return {'eigenvector':v.tolist(),'minmax_display':display.tolist(),'raw_reconstruction':rec.tolist(),'clip_round_display':np.clip(np.rint(rec),0,255).astype(np.uint8).tolist(),'minmax_of_reconstruction_for_comparison':(255*(rec-rec.min())/(rec.max()-rec.min())).astype(np.uint8).tolist()}
def word_windows():
 words=['我','沒有','去','台北','車站']
 pairs=[{'center_position':i,'context_position':j,'center':words[i],'context':words[j]} for i in range(len(words)) for j in range(max(0,i-2),min(len(words),i+3)) if i!=j]
 counts=np.array([8,4,2,1.]);noise=counts**.75;noise/=noise.sum()
 freq=counts/counts.sum();t=.01
 paper_drop=np.clip(1-np.sqrt(t/freq),0,1)
 gensim_keep=np.minimum((np.sqrt(freq/t)+1)*t/freq,1)
 return {'tokens':words,'fixed_window_radius':2,'pairs':pairs,'pair_count':len(pairs),'counts':counts.tolist(),'unigram':freq.tolist(),'noise_power':.75,'noise_distribution':noise.tolist(),'sampling_threshold':t,'paper_discard_probability':paper_drop.tolist(),'gensim_keep_probability':gensim_keep.tolist(),'dynamic_window_distance_inclusion':{'1':1.,'2':.5}}
def sgns():
 A=np.array([[.1,.2],[-.3,.4],[.5,-.2],[.2,.1]])
 B=np.array([[.3,-.1],[-.2,.2],[.4,.5],[-.3,-.4]])
 examples=[{'center':1,'positive':2,'negative':[0,0,3]},{'center':2,'positive':1,'negative':[0,3,0]}]
 theta=np.concatenate([A.ravel(),B.ravel()])
 def calc(t,grad=False):
  a=t[:8].reshape(4,2);b=t[8:].reshape(4,2);ga=np.zeros_like(a);gb=np.zeros_like(b);rows=[];loss=0.
  for ex in examples:
   c=ex['center'];ids=[ex['positive']]+ex['negative'];y=np.array([1,0,0,0.]);z=b[ids]@a[c];p=sigmoid(z);terms=np.logaddexp(0,z)-y*z;err=p-y
   local_a=err[:,None]*b[ids];local_b=err[:,None]*a[c]
   ga[c]+=local_a.sum(0)
   for j,bi in enumerate(ids):gb[bi]+=local_b[j]
   loss+=terms.sum();rows.append({'center':c,'output_indices':ids,'targets':y.tolist(),'logits':z.tolist(),'sigmoid':p.tolist(),'loss_terms':terms.tolist(),'input_contributions':local_a.tolist(),'output_contributions':local_b.tolist()})
  loss/=len(examples);g=np.concatenate([ga.ravel(),gb.ravel()])/len(examples)
  return (loss,g,rows) if grad else loss
 loss,gradient,rows=calc(theta,True);eta=.2;after=theta-eta*gradient
 numerical=fd(calc,theta)
 return {'input_vectors':A.tolist(),'output_vectors':B.tolist(),'examples':examples,'reduction':'mean over 2 center-positive examples; sum 1 positive + 3 negatives within each','rows':rows,'loss':loss,'gradient_input':gradient[:8].reshape(4,2).tolist(),'gradient_output':gradient[8:].reshape(4,2).tolist(),'finite_difference':numerical.tolist(),'fd_max_error':scalar(abs(gradient-numerical).max()),'eta':eta,'updated_input':after[:8].reshape(4,2).tolist(),'updated_output':after[8:].reshape(4,2).tolist(),'updated_loss':calc(after),'all_sigmoid_scores_center1':sigmoid(B@A[1]).tolist()}

def tsne_toy():
 X=np.array([[0.,0.],[.2,0.],[2.,1.],[2.,1.3]])
 sigma=.7;n=len(X)
 dist=((X[:,None,:]-X[None,:,:])**2).sum(2)
 cond=np.zeros((n,n))
 for i in range(n):
  mask=np.arange(n)!=i;cond[i,mask]=softmax(-dist[i,mask]/(2*sigma*sigma))
 P=(cond+cond.T)/(2*n);Y=np.array([[.1,.2],[-.2,.15],[.3,-.1],[-.15,-.25]])
 def calc(y):
  y=y.reshape(n,2);d=y[:,None,:]-y[None,:,:];num=1/(1+(d*d).sum(2));np.fill_diagonal(num,0);Q=num/num.sum();mask=P>0
  loss=float(np.sum(P[mask]*np.log(P[mask]/Q[mask])))
  grad=4*np.sum(((P-Q)*num)[:,:,None]*d,axis=1)
  return loss,grad,Q,num
 loss,g,Q,num=calc(Y);diff=fd(lambda y:calc(y)[0],Y);eta=.5
 perplexity=np.exp(-np.sum(np.where(cond>0,cond*np.log(np.maximum(cond,1e-300)),0),axis=1))
 return {'X':X.tolist(),'sigma_std':sigma,'squared_distances':dist.tolist(),'conditional_probabilities':cond.tolist(),'P':P.tolist(),'perplexity_each_row':perplexity.tolist(),'Y':Y.tolist(),'student_weights':num.tolist(),'Q':Q.tolist(),'KL':loss,'gradient':g.tolist(),'finite_difference':diff.tolist(),'fd_max_error':scalar(abs(g-diff).max()),'eta':eta,'updated_Y':(Y-eta*g).tolist(),'updated_KL':calc(Y-eta*g)[0],'translation_gradient_sum':g.sum(0).tolist()}
def cosine_vs_distance():
 a=np.array([1.,2.,-1.]);b=np.array([2.,1.,1.]);an=a/np.linalg.norm(a);bn=b/np.linalg.norm(b)
 c=float(an@bn)
 return {'a':a.tolist(),'b':b.tolist(),'a_unit':an.tolist(),'b_unit':bn.tolist(),'cosine':c,'unit_squared_distance':float(np.sum((an-bn)**2)),'two_minus_two_cosine':2-2*c,'raw_euclidean_distance':float(np.linalg.norm(a-b))}
def kmeans_steps():
 X=np.array([[0.,0.],[0.,2.],[2.,0.],[8.,8.],[8.,10.],[10.,8.]])
 C=np.array([[0.,0.],[8.,8.]])
 initial=C.copy();history=[]
 for step in range(3):
  d=((X[:,None,:]-C[None,:,:])**2).sum(2);lab=d.argmin(1)
  nextC=np.stack([X[lab==j].mean(0) for j in range(2)])
  history.append({'step':step,'centers_before':C.tolist(),'squared_distances':d.tolist(),'labels':lab.tolist(),'assignment_inertia':float(d[np.arange(len(X)),lab].sum()),'centers_after':nextC.tolist(),'after_center_update_inertia':float(((X-nextC[lab])**2).sum())})
  C=nextC
 return {'X':X.tolist(),'initial_centers':initial.tolist(),'history':history}
def pair_decisions():
 labels=np.array([0,0,1,1,0,1])
 cases=[(7,0,1),(8,0,2),(9,2,5),(10,4,3),(11,1,4)]
 rows=[{'ID':i,'image1_index':a,'image2_index':b,'Ans':int(labels[a]==labels[b])} for i,a,b in cases]
 flipped=1-labels
 return {'labels':labels.tolist(),'flipped_labels':flipped.tolist(),'cases':rows,'flipped_answers':[int(flipped[a]==flipped[b]) for _,a,b in cases],'csv':'ID,Ans\n'+''.join(f"{r['ID']},{r['Ans']}\n" for r in rows)}
def f1_original():
 pred=np.array([1,1,1,1,0,0,0,0,0,0]);truth=np.array([1,0,0,0,0,0,0,0,0,1])
 tp=int(np.sum((pred==1)&(truth==1)));fp=int(np.sum((pred==1)&(truth==0)));fn=int(np.sum((pred==0)&(truth==1)));tn=int(np.sum((pred==0)&(truth==0)))
 return {'pred':pred.tolist(),'truth':truth.tolist(),'TP':tp,'FP':fp,'FN':fn,'TN':tn,'precision':tp/(tp+fp),'recall':tp/(tp+fn),'F1':2*tp/(2*tp+fp+fn),'accuracy':(tp+tn)/len(pred),'all_positive_F1':2*2/(2*2+8),'all_negative_F1':0.0,'all_negative_precision_note':'全預測負例時 precision 分母 TP+FP=0，本例以 0 回報；F1 直接以 2TP/(2TP+FP+FN) 計算，分母為 2，值為 0。','always_negative_accuracy':.8}
def same_pair_f1():
 truth=np.array([0,0,0,1,1,1]);pred=np.array([0,0,1,1,1,0])
 rows=[];tp=fp=fn=tn=0
 for a,b in itertools.combinations(range(len(truth)),2):
  y=int(truth[a]==truth[b]);z=int(pred[a]==pred[b]);kind='TP' if y and z else 'FN' if y else 'FP' if z else 'TN'
  rows.append({'a':a,'b':b,'truth_same':y,'pred_same':z,'kind':kind})
 counts={k:sum(r['kind']==k for r in rows) for k in ['TP','FP','FN','TN']}
 return {'true_dataset':truth.tolist(),'cluster':pred.tolist(),'pairs':rows,**counts,'F1':2*counts['TP']/(2*counts['TP']+counts['FP']+counts['FN']),'individual_best_label_alignment_accuracy':max(np.mean(truth==pred),np.mean(truth==1-pred))}
def similarity_rules():
 a=np.array([1.,0.]);b=np.array([2.,0.]);c=np.array([0.,1.])
 rows=[]
 for n,x in [('b',b),('c',c)]:
  dist=float(np.linalg.norm(a-x));cos=float(a@x/(np.linalg.norm(a)*np.linalg.norm(x)))
  rows.append({'name':n,'vector':x.tolist(),'distance':dist,'cosine':cos,'distance_le_1_1':int(dist<=1.1),'cosine_ge_0_9':int(cos>=.9)})
 chain=np.array([0.,.75,1.5])
 return {'anchor':a.tolist(),'comparisons':rows,'threshold_chain':chain.tolist(),'threshold_distance':1.,'AB_same':True,'BC_same':True,'AC_same':False,'note':'pairwise threshold relation need not be transitive; a cluster partition is transitive'}

def autoencoder_gradient():
 X=np.array([[.2,.7,.1],[.8,.1,.6]])
 We=np.array([[.2,.1],[.3,-.2],[.1,.4]])
 be=np.array([.15,.25]);Wd=np.array([[.2,-.1,.3],[-.4,.2,.1]]);bd=np.array([.1,-.2,.05])
 t=np.concatenate([We.ravel(),be,Wd.ravel(),bd])
 def calc(theta,details=False):
  we=theta[:6].reshape(3,2);b=theta[6:8];wd=theta[8:14].reshape(2,3);d=theta[14:17]
  pre=X@we+b;H=np.maximum(pre,0);Z=H@wd+d;Y=sigmoid(Z)
  loss=float(np.mean((Y-X)**2));dz=2*(Y-X)/X.size*Y*(1-Y)
  gwd=H.T@dz;gbd=dz.sum(0);dh=dz@wd.T;dp=dh*(pre>0)
  gwe=X.T@dp;gbe=dp.sum(0);g=np.concatenate([gwe.ravel(),gbe,gwd.ravel(),gbd])
  return (loss,g,pre,H,Z,Y,dz) if details else loss
 loss,g,pre,H,Z,Y,dz=calc(t,True);numerical=fd(calc,t);eta=.1;after=t-eta*g
 return {'X':X.tolist(),'We':We.tolist(),'be':be.tolist(),'Wd':Wd.tolist(),'bd':bd.tolist(),'pre_relu':pre.tolist(),'hidden':H.tolist(),'logits':Z.tolist(),'reconstruction':Y.tolist(),'MSE_mean_all6':loss,'gradient_logits':dz.tolist(),'gradient':g.tolist(),'finite_difference':numerical.tolist(),'fd_max_error':scalar(abs(g-numerical).max()),'eta':eta,'updated_parameters':after.tolist(),'updated_loss':calc(after),'bce_mean_for_same_outputs':float(np.mean(np.logaddexp(0,Z)-X*Z)),'bce_gradient_logits':((Y-X)/X.size).tolist()}
def mse_batch_reduction():
 X=np.array([[0.,1.,0.],[1.,0.,1.]]);Y=np.array([[.1,.7,.2],[.8,.4,.9]])
 sq=(X-Y)**2;grad=2*(Y-X)/X.size
 return {'X':X.tolist(),'Y':Y.tolist(),'squared_error':sq.tolist(),'mean_all6':float(sq.mean()),'sum_per_image_then_mean2':float(sq.sum(1).mean()),'gradient_mean_all6':grad.tolist(),'factor_between_reductions':3}
def reconstruction_vs_clustering():
 X=np.array([[-10.,-1.],[0.,-1.],[10.,-1.],[-10.,1.],[0.,1.],[10.,1.]])
 y=np.array([0,0,0,1,1,1]);px=np.array([0,0,1,0,0,1]);py=y.copy()
 def pairs_f1(pred):
  truths=[];ans=[]
  for i,j in itertools.combinations(range(6),2):truths.append(int(y[i]==y[j]));ans.append(int(pred[i]==pred[j]))
  truths=np.array(truths);ans=np.array(ans)
  tp=int(np.sum((truths==1)&(ans==1)));fp=int(np.sum((truths==0)&(ans==1)));fn=int(np.sum((truths==1)&(ans==0)))
  return {'truths':truths.tolist(),'predicted':ans.tolist(),'TP':tp,'FP':fp,'FN':fn,'F1':2*tp/(2*tp+fp+fn)}
 recx=np.column_stack([X[:,0],np.zeros(6)]);recy=np.column_stack([np.zeros(6),X[:,1]])
 return {'X':X.tolist(),'true_dataset':y.tolist(),'x_feature_cluster':px.tolist(),'y_feature_cluster':py.tolist(),'x_reconstruction':recx.tolist(),'y_reconstruction':recy.tolist(),'x_MSE':float(np.mean((X-recx)**2)),'y_MSE':float(np.mean((X-recy)**2)),'variance_share_x':float(np.var(X[:,0])/np.var(X,axis=0).sum()),'x_pair_result':pairs_f1(px),'y_pair_result':pairs_f1(py)}
def transform_new_data():
 train=np.array([[0.,0.],[2.,0.],[0.,2.],[2.,2.]])
 new=np.array([[10.,10.],[12.,10.]])
 mu=train.mean(0);V=np.array([[1.,0.]])
 trained=(new-mu)@V.T;refitted=(new-new.mean(0))@V.T
 centroids=np.array([[0.],[10.]])
 return {'train':train.tolist(),'new':new.tolist(),'train_mean':mu.tolist(),'fixed_component':V.tolist(),'trained_transform':trained.tolist(),'refit_on_new_mean':new.mean(0).tolist(),'incorrect_refit_transform':refitted.tolist(),'fixed_centroids':centroids.tolist(),'pred_with_fixed_transform':((trained[:,None,:]-centroids[None,:,:])**2).sum(2).argmin(1).tolist(),'pred_after_refit':((refitted[:,None,:]-centroids[None,:,:])**2).sum(2).argmin(1).tolist()}
def main():
 examples={f.__name__:f() for f in [dimensions,pca_toy,display_values,word_windows,sgns,tsne_toy,cosine_vs_distance,kmeans_steps,pair_decisions,f1_original,same_pair_f1,similarity_rules,autoencoder_gradient,mse_batch_reduction,reconstruction_vs_clustering,transform_new_data]}
 out=Path(__file__).resolve().parent/'examples.json';out.write_text(json.dumps({'scope':'original slide F1 example plus explicitly constructed teaching examples','groups':examples},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print(json.dumps({'groups':len(examples),'pca_evr':examples['pca_toy']['evr'],'sgns_loss':examples['sgns']['loss'],'sgns_updated':examples['sgns']['updated_loss'],'tsne_KL':examples['tsne_toy']['KL'],'tsne_updated':examples['tsne_toy']['updated_KL'],'ae_MSE':examples['autoencoder_gradient']['MSE_mean_all6'],'ae_updated':examples['autoencoder_gradient']['updated_loss'],'fixed_F1':examples['f1_original']['F1'],'mse_partition_counterexample':examples['reconstruction_vs_clustering']},ensure_ascii=False),flush=True)
 return examples
if __name__=='__main__':main()
