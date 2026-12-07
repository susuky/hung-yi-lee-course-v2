"""Hand-computable examples for the 2016 Fall document-clustering assignment."""
from pathlib import Path
import collections, itertools, json, math, re
import numpy as np
ROOT=Path(__file__).resolve().parent
PATTERN=r"(?u)\b\w\w+\b"
def serial(o):
 if isinstance(o,np.ndarray):return o.tolist()
 if isinstance(o,np.generic):return o.item()
 raise TypeError(type(o))
def normalize(x):
 x=np.asarray(x,dtype=float);n=np.linalg.norm(x,axis=-1,keepdims=True)
 return np.divide(x,n,out=np.zeros_like(x),where=n!=0)
def sigmoid(x):return 1/(1+np.exp(-x))
def fd(fun,x,h=1e-6):
 x=np.array(x,dtype=float);g=np.zeros_like(x)
 for j in range(x.size):
  xp=x.copy();xm=x.copy();xp.flat[j]+=h;xm.flat[j]-=h;g.flat[j]=(fun(xp)-fun(xm))/(2*h)
 return g
def count_matrix(docs,vocab=None):
 tokens=[re.findall(PATTERN,s.lower()) for s in docs]
 vocab=sorted(set(w for row in tokens for w in row)) if vocab is None else list(vocab)
 count=np.array([[row.count(w) for w in vocab] for row in tokens],dtype=float)
 return tokens,vocab,count
def tokens_and_counts():
 docs=['C++ and C# use .NET; SQL JOIN joins tables.','SQL joins SQL tables.','Tables join SQL.']
 tokens,v,c=count_matrix(docs)
 a=collections.Counter(tokens[1]);b=collections.Counter(list(reversed(tokens[1])))
 return {'documents':docs,'pattern':PATTERN,'tokens':tokens,'vocabulary':v,'counts':c,'reverse_order_same_counts':a==b,'discarded_single_letter_tokens':['C','C'],'dot_net_token':'net'}
def tfidf_versions():
 docs=['the sql sql query','the sql join','the python code','the python python code']
 tok,v,c=count_matrix(docs);n=len(docs);df=(c>0).sum(0)
 course=np.log(n/df);unsmooth=np.log(n/df)+1;smooth=np.log((1+n)/(1+df))+1
 return {'documents':docs,'vocabulary':v,'counts':c,'document_frequency':df,'course_idf':course,'sklearn_smooth_false_idf':unsmooth,'sklearn_default_idf':smooth,'course_tfidf':c*course,'default_tfidf_before_l2':c*smooth,'default_tfidf_l2':normalize(c*smooth),'the_index':v.index('the'),'new_document':'SQL QUERY mystery','new_counts':np.array([['sql','query','mystery'].count(w) for w in v]),'new_tfidf_l2':normalize(np.array([['sql','query','mystery'].count(w) for w in v])*smooth)}
def cosine_geometry():
 a=np.array([3.,4.,0.]);b=np.array([6.,8.,0.]);c=np.array([0.,4.,3.])
 an,bn,cn=normalize(a),normalize(b),normalize(c)
 return {'a':a,'b':b,'c':c,'normalized':np.stack([an,bn,cn]),'raw_a_b_squared_distance':float(np.sum((a-b)**2)),'cosine_a_b':float(an@bn),'cosine_a_c':float(an@cn),'normalized_a_c_squared_distance':float(np.sum((an-cn)**2)),'two_minus_two_cosine':float(2-2*(an@cn)),'zero_normalized':normalize([0.,0.,0.])}
def kmeans_steps():
 x=np.array([[0.,0.],[0.,2.],[2.,0.],[8.,8.],[8.,10.],[10.,8.]])
 centers=np.array([[0.,0.],[0.,2.]]);history=[]
 for step in range(5):
  d=((x[:,None,:]-centers[None,:,:])**2).sum(2);labels=np.argmin(d,axis=1)
  new=np.array([x[labels==j].mean(0) for j in range(2)])
  history.append({'step':step,'centers_before':centers.copy(),'squared_distances':d,'labels':labels.copy(),'inertia_before_update':float(d[np.arange(len(x)),labels].sum()),'centers_after':new.copy(),'inertia_after_update_same_labels':float(((x-new[labels])**2).sum())})
  if np.array_equal(new,centers):break
  centers=new
 return {'points':x,'initial_centers':[[0,0],[0,2]],'tie_rule':'smallest cluster index','history':history,'final_centers':centers,'final_labels':labels,'final_inertia':float(((x-centers[labels])**2).sum())}
def initialization_and_scale():
 x=np.array([0.,2.,5.,9.]);d=(x-x[0])**2;p=d/d.sum();u=.2;chosen=int(np.searchsorted(np.cumsum(p),u,side='right'))
 small=kmeans_steps();z=small['final_labels'];c=small['final_centers'];xx=small['points']
 return {'vanilla_kmeans_plus_plus':{'x':x,'first_index':0,'D_squared':d,'probability':p,'uniform':u,'chosen_index':chosen,'chosen_value':float(x[chosen]),'scope':'one vanilla D-squared draw; sklearn greedy initializer tries several candidates'},'scale_factor':10,'original_inertia':float(((xx-c[z])**2).sum()),'scaled_inertia':float(((10*xx-10*c[z])**2).sum()),'cluster_assignments_same_after_scaling':bool(np.array_equal(np.argmin(((xx[:,None]-c[None,:])**2).sum(2),1),np.argmin(((10*xx[:,None]-10*c[None,:])**2).sum(2),1)))}
def lsa_vs_pca():
 x=np.array([[9.,-2.],[11.,-2.],[9.,2.],[11.,2.]])
 mean=x.mean(0);centered=x-mean
 _,S,Vt=np.linalg.svd(x,full_matrices=False);_,Sc,Vtc=np.linalg.svd(centered,full_matrices=False)
 def orient(v):
  v=v.copy()
  if v[np.argmax(np.abs(v))]<0:v=-v
  return v
 v_lsa=orient(Vt[0]);v_pca=orient(Vtc[0])
 lsa=(x@v_lsa)[:,None]*v_lsa
 pca=mean+(centered@v_pca)[:,None]*v_pca
 centered_total=float(np.sum(centered*centered))
 return {'X':x,'mean':mean,'uncentered_gram':x.T@x,'centered_gram':centered.T@centered,'lsa_direction':v_lsa,'pca_direction':v_pca,'lsa_scores':x@v_lsa,'pca_scores':centered@v_pca,'lsa_reconstruction':lsa,'pca_reconstruction':pca,'lsa_squared_error':float(((x-lsa)**2).sum()),'pca_squared_error':float(((x-pca)**2).sum()),'lsa_retained_uncentered_energy':float(S[0]**2/np.sum(S*S)),'lsa_explained_centered_variance_ratio':float(np.sum((centered@v_lsa)**2)/centered_total),'pca_explained_variance_ratio':float(Sc[0]**2/centered_total)}
def autoencoder_step():
 x=np.array([[.6,.8,0.],[0.,.6,.8]]);E=np.array([[.2,-.1,.3],[-.4,.1,.2]]);b=np.array([.1,.15]);D=np.array([[.3,-.2],[-.1,.4],[.2,.1]]);c=np.array([-.1,.05,0.]);eta=.05
 p=np.concatenate([E.ravel(),b,D.ravel(),c])
 def unpack(p):return p[:6].reshape(2,3),p[6:8],p[8:14].reshape(3,2),p[14:17]
 def forward(p):
  E,b,D,c=unpack(p);a=x@E.T+b;h=np.maximum(a,0);y=h@D.T+c
  return a,h,y,float(np.mean(np.sum((y-x)**2,1)))
 a,h,y,L=forward(p);dy=2*(y-x)/len(x);gD=dy.T@h;gc=dy.sum(0);da=(dy@D)*(a>0);gE=da.T@x;gb=da.sum(0)
 g=np.concatenate([gE.ravel(),gb,gD.ravel(),gc]);new=p-eta*g;an,hn,yn,Ln=forward(new)
 return {'X':x,'encoder_weight':E,'encoder_bias':b,'decoder_weight':D,'decoder_bias':c,'preactivation':a,'hidden':h,'reconstruction':y,'loss':L,'parameter_order':'E row-major, b, D row-major, c','parameters':p,'gradient':g,'finite_difference':fd(lambda q:forward(q)[3],p),'eta':eta,'updated_parameters':new,'updated_hidden':hn,'updated_reconstruction':yn,'updated_loss':Ln,'loss_definition':'sum feature squared errors, mean over the two documents'}
def sgns_step():
 U=np.array([[.2,-.1],[0.,.3],[-.2,.1],[.4,.2],[-.1,-.3]])
 V=np.array([[.1,.2],[.3,-.4],[-.2,.5],[.4,.1],[0.,-.2]])
 center=0;positive=1;negative=[2,3,2];eta=.1;p=np.concatenate([U.ravel(),V.ravel()])
 def forward(p):
  uu=p[:10].reshape(5,2);vv=p[10:].reshape(5,2);s=np.array([uu[center]@vv[j] for j in [positive]+negative]);L=float(np.logaddexp(0,-s[0])+np.logaddexp(0,s[1:]).sum());return s,L
 scores,L=forward(p);d=sigmoid(scores)-np.array([1,0,0,0]);gU=np.zeros_like(U);gV=np.zeros_like(V)
 for j,ds in zip([positive]+negative,d):gU[center]+=ds*V[j];gV[j]+=ds*U[center]
 g=np.concatenate([gU.ravel(),gV.ravel()]);new=p-eta*g;sn,Ln=forward(new)
 return {'input_vectors':U,'output_vectors':V,'center':center,'positive_context':positive,'negative_contexts':negative,'scores':scores,'sigmoid':sigmoid(scores),'loss':L,'gradient_input':gU,'gradient_output':gV,'parameter_order':'all U row-major then all V row-major','parameters':p,'gradient':g,'finite_difference':fd(lambda q:forward(q)[1],p),'eta':eta,'updated_parameters':new,'updated_scores':sn,'updated_loss':Ln,'repeated_negative_output2_contribution_count':2}

def mean_and_paragraph_vector():
 vocab=['sql','join','table','python'];vec=np.array([[1.,0.],[0.,1.],[1.,1.],[-1.,0.]])
 words=['sql','join','sql'];ix=[vocab.index(w) for w in words];mean=vec[ix].mean(0)
 d=np.array([.2,-.1]);V=np.array([[.4,-.2],[-.3,.5],[.1,.2]])
 target=[1,0,0];p=np.concatenate([d,V.ravel()]);eta=.1
 def forward(p):
  dd=p[:2];vv=p[2:].reshape(3,2);s=vv@dd
  L=float(np.sum(np.logaddexp(0,s)-np.array(target)*s));return s,L
 scores,L=forward(p);delta=sigmoid(scores)-target
 gd=delta@V;gV=delta[:,None]*d;g=np.concatenate([gd,gV.ravel()])
 sn,Ln=forward(p-eta*g)
 return {'vocabulary':vocab,'word_vectors':vec,'tokens':words,'mean_vector':mean,'reversed_mean':vec[list(reversed(ix))].mean(0),'paragraph_document_vector':d,'paragraph_output_vectors':V,'target_positive_word_index':0,'negative_word_indices':[1,2],'scores':scores,'loss':L,'parameters':p,'parameter_order':'document vector d then output V row-major','gradient':g,'finite_difference':fd(lambda q:forward(q)[1],p),'eta':eta,'updated_parameters':p-eta*g,'updated_loss':Ln,'updated_scores':sn,'scope':'PV-DBOW sampled logistic loss for one document; a document ID is not its topic class'}
def metrics(tp,fp,fn,tn,beta=.25):
 b=beta*beta;den=(1+b)*tp+fp+b*fn
 return {'TP':int(tp),'FP':int(fp),'FN':int(fn),'TN':int(tn),'precision':tp/(tp+fp) if tp+fp else 0.,'recall':tp/(tp+fn) if tp+fn else 0.,'Fbeta':(1+b)*tp/den if den else 0.,'accuracy':(tp+tn)/(tp+fp+fn+tn)}
def compare_pairs(y,z,pairs=None,beta=.25):
 pairs=list(itertools.combinations(range(len(y)),2)) if pairs is None else list(pairs)
 rows=[]
 for i,j in pairs:
  t=y[i]==y[j];p=z[i]==z[j];rows.append({'i':int(i),'j':int(j),'true_same':bool(t),'pred_same':bool(p)})
 tp=sum(r['true_same'] and r['pred_same'] for r in rows);fp=sum(not r['true_same'] and r['pred_same'] for r in rows)
 fn=sum(r['true_same'] and not r['pred_same'] for r in rows);tn=len(rows)-tp-fp-fn
 return rows,metrics(tp,fp,fn,tn,beta)
def pair_fbeta():
 y=[0,0,0,1,1,2];z=[0,0,1,1,1,2];pairs,m=compare_pairs(y,z)
 wrong=(1+.25)**2*m['precision']*m['recall']/(.25**2*m['precision']+m['recall'])
 return {'true_topic':y,'cluster':z,'all_pairs':pairs,'beta':.25,'metrics':m,'different_beta':{str(b):metrics(m['TP'],m['FP'],m['FN'],m['TN'],b) for b in [.25,.5,1,2]},'integer_F025':17*m['TP']/(17*m['TP']+16*m['FP']+m['FN']),'printed_slide_formula_value':wrong,'printed_slide_formula_at_P_R_one':(1+.25)**2/(1+.25**2),'correct_at_P_R_one':1.}
def contingency_and_rows():
 y=np.array([0,0,0,1,1,2]);z=np.array([0,0,1,1,1,2]);mat=np.zeros((3,3),dtype=int)
 for a,b in zip(y,z):mat[a,b]+=1
 comb=lambda x:int(np.sum(x*(x-1)//2));tp=comb(mat);pp=comb(mat.sum(0));pos=comb(mat.sum(1));total=len(y)*(len(y)-1)//2
 rows,m=compare_pairs(y,z,[(0,0),(0,1),(1,0),(0,3),(3,4),(4,5)])
 remapped=np.array([7,12,99])[z];_,perm=compare_pairs(y,remapped)
 return {'topics':y,'clusters':z,'contingency':mat,'cluster_sizes':mat.sum(0),'topic_sizes':mat.sum(1),'all_unordered_metrics':metrics(tp,pp-tp,pos-tp,total-pp-pos+tp),'provided_row_example':rows,'provided_row_metrics':m,'permuted_cluster_ids':remapped,'permuted_all_pair_metrics':perm,'self_pair_always_positive':rows[0]['pred_same']}
def cluster_count():
 y=[0]*4+[1]*4;zs={'one_cluster':[0]*8,'two_correct':[0]*4+[1]*4,'four_pure':[0,0,1,1,2,2,3,3],'eight_singletons':list(range(8))}
 rec={name:{'clusters':z,'metrics':compare_pairs(y,z)[1]} for name,z in zs.items()}
 n=20000;total=n*(n-1)//2;positive=20*(1000*999//2)
 return {'true_topics':y,'partitions':rec,'course_all_distinct_pairs':{'n':n,'pairs':total,'same_topic_pairs':positive,'all_negative':metrics(0,0,positive,total-positive),'all_positive':metrics(positive,total-positive,0,0)},'provided_5m_base_rates':{'rows':5000000,'positive':250692,'negative':4749308,'positive_rate':250692/5000000}}
def tsne_step():
 x=np.array([[0.,0.],[1.,0.],[0.,2.],[3.,2.]])
 y=np.array([[0.,0.],[.5,.1],[-.2,.4],[.6,.8]]);sigma=1.
 d=((x[:,None]-x[None,:])**2).sum(2);a=np.exp(-d/(2*sigma*sigma));np.fill_diagonal(a,0)
 cond=a/a.sum(1,keepdims=True);P=(cond+cond.T)/(2*len(x))
 def forward(flat):
  yy=flat.reshape(y.shape);dd=((yy[:,None]-yy[None,:])**2).sum(2);w=1/(1+dd);np.fill_diagonal(w,0);q=w/w.sum()
  mask=P>0;L=float(np.sum(P[mask]*np.log(P[mask]/q[mask])));return dd,w,q,L
 dd,w,Q,L=forward(y.ravel());g=4*np.sum(((P-Q)*w)[:,:,None]*(y[:,None]-y[None,:]),axis=1);eta=.1
 _,_,Qn,Ln=forward((y-eta*g).ravel())
 return {'high_X':x,'low_Y':y,'sigma':sigma,'high_squared_distances':d,'conditional':cond,'P':P,'low_squared_distances':dd,'student_weights':w,'Q':Q,'KL':L,'gradient':g,'finite_difference':fd(lambda p:forward(p)[3],y.ravel()).reshape(y.shape),'eta':eta,'updated_Y':y-eta*g,'updated_Q':Qn,'updated_KL':Ln,'scope':'exact four-point t-SNE, fixed sigma rather than perplexity binary search'}
def keyword_weights():
 docs=['the the the sql sql','the the the sql join','the the the python code','the the the python python code']
 tok,v,c=count_matrix(docs);df=(c>0).sum(0);idf=np.log(len(docs)/df);smooth=np.log((1+len(docs))/(1+df))+1
 groups=np.array([0,0,1,1]);rows=[]
 for k in [0,1]:
  raw=c[groups==k].sum(0);course=(c*idf)[groups==k].sum(0);default=normalize(c*smooth)[groups==k].mean(0)
  rows.append({'cluster':k,'raw_counts':raw,'course_tfidf_sum':course,'default_l2_tfidf_mean':default})
 return {'documents':docs,'vocabulary':v,'counts':c,'df':df,'course_idf':idf,'smooth_idf':smooth,'groups':groups,'cluster_rows':rows,'the_index':v.index('the'),'stopword_removal_columns':[w for w in v if w!='the']}
def csv_contract():
 titles=['SQL JOIN','Python import','SQL query','C++ vector'];z=[2,0,2,1]
 rows=[[99,2,0],[3,0,1],[501,3,3],[4,1,0]]
 answers=[[i,int(z[x]==z[y])] for i,x,y in rows]
 reordered=[rows[i] for i in [2,0,3,1]]
 return {'titles':titles,'clusters':z,'header':['ID','x_ID','y_ID'],'input_rows':rows,'output_header':['ID','Ans'],'output_rows':answers,'reordered_input_rows':reordered,'reordered_output_rows':[[i,int(z[x]==z[y])] for i,x,y in reordered],'ids_are_input_ID_not_row_number':True}
def zero_and_frozen_transform():
 train=['sql query','sql join','python code'];_,v,c=count_matrix(train);df=(c>0).sum(0);idf=np.log((1+len(train))/(1+df))+1
 new=['unknown unknown','sql sql'];_,_,cnt=count_matrix(new,v);weighted=normalize(cnt*idf);centers=np.array([[.6,.8],[.2,.1]])
 q=np.zeros(2);dist=((centers-q)**2).sum(1)
 _,v2,c2=count_matrix(train+new,v);df2=(c2>0).sum(0);refitidf=np.log((1+len(train+new))/(1+df2))+1
 return {'training_documents':train,'vocabulary':v,'training_df':df,'fitted_idf':idf,'new_documents':new,'new_count_rows':cnt,'transform_with_fitted_idf':weighted,'if_refit_new_idf':refitidf,'zero_vector':q,'centers':centers,'zero_to_centers_squared_distance':dist,'assigned_cluster':int(np.argmin(dist)),'scope':'zero-vector convention and fitting once before predicting; the real HW4 fits all20000 unlabeled titles'}
def main():
 functions=[tokens_and_counts,tfidf_versions,cosine_geometry,kmeans_steps,initialization_and_scale,lsa_vs_pca,autoencoder_step,sgns_step,mean_and_paragraph_vector,pair_fbeta,contingency_and_rows,cluster_count,tsne_step,keyword_weights,csv_contract,zero_and_frozen_transform]
 rec={'scope':'self-authored exact small examples tied to the2016FallHW4 concepts','examples':{f.__name__:f() for f in functions}}
 (ROOT/'results.json').write_text(json.dumps(rec,ensure_ascii=False,indent=2,default=serial)+'\n',encoding='utf-8')
 print('saved',len(functions),'groups')
 for k,v in rec['examples'].items():
  if 'gradient' in v and 'finite_difference' in v:print(k,'gradient_max_error',float(np.max(np.abs(v['gradient']-v['finite_difference']))))
 return rec
if __name__=='__main__':main()
