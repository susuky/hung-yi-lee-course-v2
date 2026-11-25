"""Small numerical examples for the original 2017 Fall HW5 and its TA deck.
Run: python hw5_examples.py. All arrays and intermediate calculations are saved.
"""
from pathlib import Path
import json,math
import numpy as np
OUT=Path(__file__).resolve().parent
def js(v):
    if isinstance(v,np.ndarray):return js(v.tolist())
    if isinstance(v,np.generic):return js(v.item())
    if isinstance(v,dict):return {k:js(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [js(x) for x in v]
    if isinstance(v,float) and not math.isfinite(v):return None
    return v
def rmse(y,p):return float(np.sqrt(np.mean((np.asarray(y)-np.asarray(p))**2)))
def observed_matrix():
    R=np.array([[5,np.nan,4],[np.nan,3,np.nan],[2,np.nan,2],[4,2,np.nan]])
    H=np.array([[4.7,2.7,3.9],[3.2,3.5,3.7],[1.9,2.5,2.2],[4.1,1.8,1.2]])
    mask=np.isfinite(R);err=H[mask]-R[mask]
    Z=np.nan_to_num(R)
    return dict(source="Main slides 5 and 7",ratings=R.tolist(),prediction=H,observed_indices=np.argwhere(mask),observed_count=int(mask.sum()),errors=err,squared_errors=err**2,SSE=float(err@err),MSE=float(np.mean(err**2)),RMSE=rmse(R[mask],H[mask]),incorrect_zero_filled_SSE=float(np.sum((Z-H)**2)),missing_predictions=H[~mask])
def lookup_merge():
    E=np.array([[.2,-.4],[.5,.3],[-.1,.6]])
    F=np.array([[.7,-.2],[.4,.8],[.1,.5]])
    u=np.array([[0],[0],[2]]);i=np.array([[1],[2],[0]])
    a=E[u];b=F[i];x=a.reshape(3,2);y=b.reshape(3,2)
    ones=np.ones((2,5));zeros=np.zeros((2,5))
    return dict(E=E,F=F,user_ids=u,item_ids=i,embedding_user=a,embedding_item=b,embedding_shape=list(a.shape),flattened_user=x,flattened_item=y,flattened_shape=list(x.shape),dot=np.sum(x*y,axis=1,keepdims=True),add=x+y,concatenate=np.concatenate([x,y],axis=1),source_add_ones_zeros=ones+zeros)
def mf_sgd():
    p=np.array([.2,-.4]);q=np.array([.5,.3]);bu=.1;bi=-.2;target=4.;eta=.01
    pred=float(p@q+bu+bi);e=pred-target
    gp=2*e*q;gq=2*e*p;gb=2*e
    pn=p-eta*gp;qn=q-eta*gq;bun=bu-eta*gb;bin=bi-eta*gb
    qwrong=q-eta*(2*e*pn)
    return dict(p=p,q=q,bu=bu,bi=bi,target=target,eta=eta,dot=float(p@q),prediction=pred,error=e,loss=e*e,grad_p=gp,grad_q=gq,grad_bu=gb,grad_bi=gb,new_p=pn,new_q=qn,new_bu=bun,new_bi=bin,new_prediction=float(pn@qn+bun+bin),new_loss=float((pn@qn+bun+bin-target)**2),incorrect_q_using_updated_p=qwrong)
def shared_batch():
    P=np.array([[.2,-.4],[.1,.3],[-.2,.5]])
    Q=np.array([[.5,.3],[-.1,.7],[.4,-.2]])
    bu=np.array([.1,-.2,.05]);bi=np.array([-.2,.3,.1])
    u=np.array([0,0,1]);i=np.array([0,1,1]);r=np.array([4.,2.,5.]);eta=.01
    pred=np.sum(P[u]*Q[i],axis=1)+bu[u]+bi[i];d=2*(pred-r)/len(r)
    gp=np.zeros_like(P);gq=np.zeros_like(Q);gb=np.zeros_like(bu);gc=np.zeros_like(bi)
    np.add.at(gp,u,d[:,None]*Q[i]);np.add.at(gq,i,d[:,None]*P[u]);np.add.at(gb,u,d);np.add.at(gc,i,d)
    pn=P-eta*gp;qn=Q-eta*gq;bn=bu-eta*gb;cn=bi-eta*gc
    return dict(P=P,Q=Q,bu=bu,bi=bi,user_ids=u,item_ids=i,ratings=r,eta=eta,prediction=pred,MSE=float(np.mean((pred-r)**2)),loss_derivative=d,user_contributions=d[:,None]*Q[i],item_contributions=d[:,None]*P[u],grad_P=gp,grad_Q=gq,grad_bu=gb,grad_bi=gc,new_P=pn,new_Q=qn,new_bu=bn,new_bi=cn,new_predictions=np.sum(pn[u]*qn[i],1)+bn[u]+cn[i],unused_user_row_gradient=gp[2])
def bias_decomposition():
    mu=3.;P=np.array([[.2,-.4],[.1,.3]]);Q=np.array([[.5,.3],[-.1,.7]])
    bu=np.array([.5,-.2]);bi=np.array([-.3,.4])
    dot=P@Q.T
    return dict(mu=mu,P=P,Q=Q,bu=bu,bi=bi,dot=dot,user_bias_grid=np.broadcast_to(bu[:,None],(2,2)),item_bias_grid=np.broadcast_to(bi[None,:],(2,2)),ta_raw_prediction=dot+bu[:,None]+bi[None,:],centered_model_prediction=mu+dot+bu[:,None]+bi[None,:],source="TA raw model has no explicit global mean; centered teaching models add the fitted training mean.")
def normalization():
    train=np.array([1.,2.,3.,4.,5.]);mu=train.mean();sd=train.std(ddof=0)
    y=np.array([1.,3.,5.]);z=np.array([-1.,.2,1.]);yt=(y-mu)/sd
    pred=mu+sd*z;gz=2*(z-yt)/len(y)
    return dict(train=train,mean=mu,std=sd,minmax=(train-1)/4,standardized=(train-mu)/sd,target=y,target_z=yt,prediction_z=z,inverse_prediction=pred,normalized_MSE=np.mean((z-yt)**2),original_MSE=np.mean((pred-y)**2),normalized_gradient_z=gz,original_loss_gradient_z=sd**2*gz,original_RMSE=rmse(y,pred),normalized_RMSE=rmse(yt,z),inverse_minmax=np.array([0,.5,1.])*4+1)
def parameter_counts():
    nu=6041;ni=3953;rows=nu+ni
    table=[]
    for k in [2,8,32,6666,7777]:
        emb=rows*k;mf=emb+rows;head=(2*k+1)*150+(150+1)*50+(50+1)
        table.append(dict(k=k,embedding=emb,mf_with_bias=mf,dnn_head=head,dnn_total=emb+head,mf_float32_MiB=mf*4/2**20,dnn_float32_MiB=(emb+head)*4/2**20))
    return dict(user_rows=nu,item_rows=ni,total_rows=rows,rows=table,mean_is_fixed_not_parameter=True)
def dnn_update():
    x=np.array([.2,-.4,.5,.3])
    W1=np.array([[.1,-.2,.3],[.4,.2,-.1],[-.3,.5,.2],[.2,-.4,.1]])
    b1=np.array([.1,.2,.05]);W2=np.array([[.2,-.3],[.4,.1],[-.2,.5]])
    b2=np.array([.1,.2]);w3=np.array([.6,-.4]);b3=.3;r=4.;eta=.01
    a1=x@W1+b1;h1=np.maximum(a1,0);a2=h1@W2+b2;h2=np.maximum(a2,0);p=float(h2@w3+b3);g=2*(p-r)
    da2=g*w3*(a2>0);da1=(W2@da2)*(a1>0);dx=W1@da1
    grads=dict(x=dx,W1=np.outer(x,da1),b1=da1,W2=np.outer(h1,da2),b2=da2,w3=g*h2,b3=g)
    old=dict(x=x,W1=W1,b1=b1,W2=W2,b2=b2,w3=w3,b3=b3)
    new={k:v-eta*grads[k] for k,v in old.items()}
    npred=float(np.maximum(np.maximum(new['x']@new['W1']+new['b1'],0)@new['W2']+new['b2'],0)@new['w3']+new['b3'])
    return dict(parameters=old,target=r,eta=eta,preactivation1=a1,hidden1=h1,preactivation2=a2,hidden2=h2,prediction=p,loss=(p-r)**2,gradients=grads,new_parameters=new,new_prediction=npred,new_loss=(npred-r)**2,source="Self-contained 4→3→2→1 hand calculation, same concat/ReLU/linear operations as TA p12; layer widths reduced for arithmetic.")

def two_towers():
    p=np.array([.2,-.4]);q=np.array([.5,.3])
    A=np.array([[.3,-.2],[.5,.4]]);a=np.array([.3,.1])
    B=np.array([[.4,.2],[-.1,.6]]);b=np.array([.1,.05])
    hp=np.maximum(p@A+a,0);hq=np.maximum(q@B+b,0)
    return dict(user=p,movie=q,user_matrix=A,user_bias=a,movie_matrix=B,movie_bias=b,user_hidden=hp,movie_hidden=hq,two_tower_dot=float(hp@hq),plain_dot=float(p@q),source="Alternative architecture suggested in TA p7; illustrative weights.")
def rating_classifier():
    p=np.array([.05,.10,.20,.35,.30]);r=np.arange(1,6)
    mean=float(p@r);mode=int(r[np.argmax(p)]);mse_mean=float(p@((r-mean)**2));mse_mode=float(p@((r-mode)**2))
    z=np.log(p);target=5;g=p.copy();g[target-1]-=1
    return dict(probability=p,ratings=r,expected_rating=mean,argmax_rating=mode,expected_squared_error_mean=mse_mean,expected_squared_error_mode=mse_mode,logits=z,true_rating=target,zero_based_target=target-1,crossentropy=-math.log(p[target-1]),logit_gradient=g)
def regularization_scale():
    target=4.;scale=2.;lam_y=.8
    lam_z=lam_y/scale**2
    w_y=scale*target/(scale**2+lam_y)
    w_z=(target/scale)/(1+lam_z)
    w_same=(target/scale)/(1+lam_y)
    return dict(target=target,scale=scale,lambda_original_loss=lam_y,lambda_normalized_loss=lam_z,minimizer_original=w_y,minimizer_rescaled=w_z,minimizer_reusing_same_lambda=w_same,prediction_original=scale*w_y,prediction_rescaled=scale*w_z,prediction_same_lambda=scale*w_same,explanation="For the same parameter w with prediction scale*w, L_original=scale^2*L_normalized when lambda_normalized=lambda_original/scale^2.")
def embedding_extraction():
    table=np.array([[.1],[.2],[.3]])
    one=np.array([[.7,.8]])
    both=np.array([[.9]])
    return dict(table_N3_d1=table,keras_get_weights_list_shape=list(np.array([table]).shape),original_squeeze_shape=list(np.array([table]).squeeze().shape),direct_weight0_shape=list([table][0].shape),N1_d2_table=one,N1_d2_squeeze_shape=list(np.array([one]).squeeze().shape),N1_d1_squeeze_shape=list(np.array([both]).squeeze().shape),explicit_reshape_3_1=np.array([table]).reshape(3,1),source="TA p13; direct get_weights()[0] preserves the N by d matrix.")
def genres_and_join():
    movie_ids=np.array([12,2,7,20]);emb=np.array([[1.,0.],[0.,1.],[1.,1.],[-1.,.5]])
    metadata={2:('Toy A',"Adventure|Children's|Fantasy"),7:('Mixed B','Drama|Crime'),12:('Love C','Drama|Romance'),20:('Scare D','Horror|Thriller')}
    groups=[['Drama','Musical'],['Thriller','Horror','Crime'],['Adventure','Animation',"Children's"]]
    candidates=[];labels=[];genre_names=sorted({g for _,s in metadata.values() for g in s.split('|')});features=[]
    for mid in movie_ids:
        gs=metadata[int(mid)][1].split('|');cc=[j for j,g in enumerate(groups) if set(gs)&set(g)]
        candidates.append(cc);labels.append(cc[0] if cc else -1);features.append([1/len(gs) if g in gs else 0 for g in genre_names])
    perm=np.array([2,0,3,1])
    return dict(movie_ids=movie_ids,embedding=emb,metadata={str(k):list(v) for k,v in metadata.items()},groups=groups,all_matching_groups=candidates,color_rule="first matching group, in displayed group order",color_labels=labels,genre_names=genre_names,averaged_multihot=np.array(features),permuted_ids=movie_ids[perm],permuted_embedding=emb[perm],permuted_labels=np.array(labels)[perm])
def factorization_coordinates():
    U=np.array([[.2,.4],[-.3,.5]]);V=np.array([[1.,0.],[0.,1.],[1.,1.]])
    A=np.diag([2.,.5]);Ua=U@A;Va=V@np.linalg.inv(A).T
    R=np.array([[0.,-1.],[1.,0.]])
    distances=lambda a: np.sqrt(np.sum((a[:,None,:]-a[None,:,:])**2,axis=2))
    return dict(U=U,V=V,A=A,transformed_U=Ua,transformed_V=Va,prediction=U@V.T,transformed_prediction=Ua@Va.T,movie_distances=distances(V),rescaled_movie_distances=distances(Va),orthogonal_R=R,rotated_movie_distances=distances(V@R),rotated_prediction=(U@R)@(V@R).T)
def rmse_aggregation():
    e=np.array([1.,-2.,0.,3.]);parts=[e[:3],e[3:]]
    rr=np.array([np.sqrt(np.mean(x*x)) for x in parts])
    y=np.array([1.,2.,5.]);p=np.array([-.5,2.4,5.8]);clip=np.clip(p,1,5)
    return dict(errors=e,batch_sizes=[3,1],batch_RMSE=rr,micro_RMSE=float(np.sqrt(np.mean(e*e))),incorrect_mean_batch_RMSE=float(rr.mean()),correct_from_batch_SSE=float(np.sqrt((3*rr[0]**2+rr[1]**2)/4)),target=y,prediction=p,clipped=clip,raw_RMSE=rmse(y,p),clipped_RMSE=rmse(y,clip))
def id_mapping():
    users=[796,3203,4387];movies=[594,1270,1907]
    um={x:i for i,x in enumerate(users)};mm={x:i for i,x in enumerate(movies)}
    records=[(91,3203,1270),(4,796,1907),(203,4387,594)]
    predictions=[3.2,4.1,2.8];perm=[2,0,1]
    return dict(raw_users=users,raw_movies=movies,user_map={str(k):v for k,v in um.items()},movie_map={str(k):v for k,v in mm.items()},test_rows=records,mapped_pairs=[[um[u],mm[m]] for _,u,m in records],output_rows=[[row[0],p] for row,p in zip(records,predictions)],shuffled_test=[records[j] for j in perm],shuffled_output=[[records[j][0],predictions[j]] for j in perm],direct_index_user_rows=max(users)+1,compact_user_rows=len(users),user_metadata_zip_string="02460",source="Self-contained nonconsecutive IDs; output retains TestDataID and input order.")
GROUPS=[observed_matrix,lookup_merge,mf_sgd,shared_batch,bias_decomposition,normalization,parameter_counts,dnn_update,two_towers,rating_classifier,regularization_scale,embedding_extraction,genres_and_join,factorization_coordinates,rmse_aggregation,id_mapping]
def main():
    data={f.__name__:js(f()) for f in GROUPS}
    (OUT/'results.json').write_text(json.dumps({'groups':data,'scope':'16 original-source and self-contained arithmetic examples','training_scope':'No saved real model retrained.'},ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8')
    print(json.dumps({k:len(v) for k,v in data.items()}))
    return data
if __name__=='__main__':main()
