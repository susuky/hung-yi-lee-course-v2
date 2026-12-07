"""Small explicit numerical examples for the 2020 black-box Mockingjay defense lesson."""
from pathlib import Path
import ast,json
import numpy as np

def serial(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,np.generic):return x.item()
 if isinstance(x,dict):return {k:serial(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [serial(v) for v in x]
 return x

def state(x,w,b,y):
 x=np.asarray(x,float);w=np.asarray(w,float);z=float(x@w+b);p=float(1/(1+np.exp(-z)));error=p-y
 return {'x':x,'w':w,'b':b,'true_label':y,'logit':z,'probability_bonafide':p,'prediction':int(p>=.5),'loss':float(np.logaddexp(0,z)-y*z),'dL_dlogit':error,'gradient_input':error*w,'gradient_w':error*x,'gradient_b':error}

def b01(C):
 x=np.array(C['x'],float);w=np.array(C['w'],float);y=C['y'];b=C['b'];eps=C['epsilon']
 a=state(x,w,b,y);target=state(x,w,b,1-y)
 delta=eps*np.sign(a['gradient_input']);targeted=-eps*np.sign(target['gradient_input'])
 return {'input':C,'clean':a,'wrong_label_objective':target,'untargeted_delta':delta,'targeted_descent_delta':targeted,'adversarial':state(x+delta,w,b,y),'target_loss_after':state(x+targeted,w,b,1-y)['loss'],'L_infinity':float(abs(delta).max())}

def states_for_targets(x,C,y):
 return {name:state(x,model['w'],model['b'],y) for name,model in C.items()}

def b02(C):
 x=np.array(C['x'],float);cur=x+np.array(C['delta0'],float);eps=C['epsilon'];src=C['source'];steps=[]
 for k in range(C['steps']):
  old=state(cur,src['w'],src['b'],C['y']);sign=np.sign(old['gradient_input']);candidate=cur+C['alpha']*sign;new=np.clip(candidate,x-eps,x+eps)
  steps.append({'step':k+1,'before':old,'gradient_sign':sign,'candidate':candidate,'lower':x-eps,'upper':x+eps,'projected':new,'delta':new-x,'L_infinity':float(abs(new-x).max()),'source_after':state(new,src['w'],src['b'],C['y']),'targets_after':states_for_targets(new,C['targets'],C['y'])});cur=new
 return {'input':C,'source_clean':state(x,src['w'],src['b'],C['y']),'targets_clean':states_for_targets(x,C['targets'],C['y']),'steps':steps,'final_x':cur}

def context_matrix(T,radius):
 A=np.zeros((T,T))
 for t in range(T):
  js=[j for j in range(max(0,t-radius),min(T,t+radius+1)) if j!=t]
  A[t,js]=1/len(js)
 return A

def masked_case(C,E,D,q,A,kind):
 X=np.array(C['X'],float);sel=C['selected'];corrupt=X.copy()
 if kind=='zero':corrupt[sel]=0
 elif kind=='replace':corrupt[sel]=X[C['replacement_rows']]
 context=A@corrupt;H=context@E;pred=H@D+q;difference=pred-X;gpred=np.zeros_like(pred);gpred[sel]=np.sign(difference[sel])/(len(sel)*X.shape[1])
 loss=float(abs(difference[sel]).mean());gH=gpred@D.T;gcontext=gH@E.T
 grads={'E':context.T@gH,'D':H.T@gpred,'q':gpred.sum(axis=0)}
 return {'case':kind,'corrupted':corrupt,'context':context,'H':H,'prediction':pred,'selected_target':X[sel],'selected_prediction':pred[sel],'selected_difference':difference[sel],'selected_abs_error':abs(difference[sel]),'loss':loss,'gradient_prediction':gpred,'gradient_H':gH,'gradient_context':gcontext,'gradient_corrupted_input':A.T@gcontext,'gradients':grads}

def head_state(X,y,E,w,b):
 H=X@E;z=H@w+b;p=1/(1+np.exp(-z));errors=(p-y)/len(y)
 return {'features':H,'logits':z,'probabilities':p,'labels':y,'per_sample_losses':np.logaddexp(0,z)-y*z,'loss':float(np.mean(np.logaddexp(0,z)-y*z)),'gradient_logits':errors,'gradient_w':H.T@errors,'gradient_b':float(errors.sum()),'gradient_E_if_unfrozen':X.T@(errors[:,None]*w[None,:])}

def b03(C):
 E=np.array(C['E'],float);D=np.array(C['D'],float);q=np.array(C['q'],float);A=context_matrix(len(C['X']),C['context_radius']);trace=[]
 for k in range(C['pretrain_steps']):
  cases={name:masked_case(C,E,D,q,A,name) for name in C['case_weights']}
  grad={key:sum(C['case_weights'][name]*run['gradients'][key] for name,run in cases.items()) for key in ['E','D','q']}
  loss=sum(C['case_weights'][name]*run['loss'] for name,run in cases.items());before={'E':E.copy(),'D':D.copy(),'q':q.copy()}
  E=E-C['pretrain_lr']*grad['E'];D=D-C['pretrain_lr']*grad['D'];q=q-C['pretrain_lr']*grad['q']
  after_loss=sum(weight*masked_case(C,E,D,q,A,name)['loss'] for name,weight in C['case_weights'].items())
  trace.append({'step':k+1,'before':before,'cases':cases,'weighted_loss':loss,'weighted_gradients':grad,'after':{'E':E.copy(),'D':D.copy(),'q':q.copy()},'weighted_loss_after':after_loss})
 X=np.array(C['head_X'],float);y=np.array(C['head_y'],float);w=np.array(C['head_w'],float);b=C['head_b'];head=[]
 for k in range(C['head_steps']):
  s=head_state(X,y,E,w,b);before={'w':w.copy(),'b':b};w=w-C['head_lr']*s['gradient_w'];b=b-C['head_lr']*s['gradient_b'];after=head_state(X,y,E,w,b)
  head.append({'step':k+1,'parameters_before':before,**s,'parameters_after':{'w':w.copy(),'b':b},'loss_after':after['loss'],'probabilities_after':after['probabilities'],'encoder_parameter_update':np.zeros_like(E)})
 return {'input':C,'context_matrix':A,'selection_fraction':len(C['selected'])/len(C['X']),'pretraining':trace,'frozen_encoder':E,'classifier_training':head,'encoder_after_classifier_training':E.copy()}

def b04(C):
 x=np.array(C['input'],float);clean=np.array(C['clean'],float);gauss=np.array(C['gaussian_kernel'],float);gauss/=gauss.sum();padded=np.pad(x,1,mode='edge');rows=[];outputs={k:np.zeros_like(x) for k in ['mean','gaussian','median']};S={k:np.zeros((x.size,x.size)) for k in ['mean','gaussian']};H,W=x.shape
 for i in range(H):
  for j in range(W):
   patch=padded[i:i+3,j:j+3];ordered=np.sort(patch.ravel());values={'mean':float(patch.mean()),'gaussian':float((patch*gauss).sum()),'median':float(ordered[4])}
   rows.append({'position':[i,j],'patch':patch.copy(),'sorted_values':ordered,'mean_contributions':patch/9,'gaussian_contributions':patch*gauss,'outputs':values})
   for method,value in values.items():outputs[method][i,j]=value
   for a in range(3):
    for b in range(3):
     r=min(max(i+a-1,0),H-1);c=min(max(j+b-1,0),W-1)
     S['mean'][i*W+j,r*W+c]+=1/9;S['gaussian'][i*W+j,r*W+c]+=gauss[a,b]
 weights=np.array(C['weights'],float).ravel()
 scores={'clean':state(clean.ravel(),weights,C['b'],C['y']),'unfiltered':state(x.ravel(),weights,C['b'],C['y'])}
 scores.update({name:state(values.ravel(),weights,C['b'],C['y']) for name,values in outputs.items()})
 return {'input':C,'gaussian_normalized':gauss,'edge_padded':padded,'all_windows':rows,'output_matrices':outputs,'linear_filter_matrices':S,'matrix_product_outputs':{name:(mat@x.ravel()).reshape(x.shape) for name,mat in S.items()},'classifier_scores':scores}

def load_author_function(path):
 source=Path(path).read_text(encoding='utf8');tree=ast.parse(source);node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='compute_lnsr')
 module=ast.Module(body=[node],type_ignores=[]);scope={'np':np};exec(compile(module,str(path),'exec'),scope);return scope['compute_lnsr']

def norm_record(clean,delta,author):
 c=np.asarray(clean,float);d=np.asarray(delta,float);a=c+d
 sf=np.linalg.svd(c,compute_uv=False);sd=np.linalg.svd(d,compute_uv=False);fn=float(np.sqrt(np.sum(d*d)));fd=float(np.sqrt(np.sum(c*c)))
 sn=float(sd[0]);den=float(sf[0])
 return {'clean':c,'adversarial':a,'difference':d,'clean_singular_values':sf,'difference_singular_values':sd,'flat_vector_L2_numerator':fn,'flat_vector_L2_denominator':fd,'flat_vector_L2_ratio':fn/fd,'spectral_numerator':sn,'spectral_denominator':den,'spectral_ratio':sn/den,'author_compute_lnsr':float(author(c,a)),'author_unnormalized':float(author(c,a,norm_L2=False))}

def b05(C,author):
 clean=[np.array(x,float) for x in C['clean_pairs']];delta=[np.array(x,float) for x in C['delta_pairs']];W=np.array(C['W'],float);layers=[]
 for i in range(C['layers']+1):
  pairs=[norm_record(c,d,author) for c,d in zip(clean,delta)];fr=[x['flat_vector_L2_ratio'] for x in pairs];sr=[x['spectral_ratio'] for x in pairs]
  pooled_num=float(np.sqrt(sum((d*d).sum() for d in delta)));pooled_den=float(np.sqrt(sum((c*c).sum() for c in clean)))
  layers.append({'layer':i,'pairs':pairs,'N':len(pairs),'vector_L2_sum':sum(fr),'vector_L2_mean':float(np.mean(fr)),'spectral_sum':sum(sr),'spectral_mean':float(np.mean(sr)),'author_run_over_layer_mean':float(np.mean([x['author_compute_lnsr'] for x in pairs])),'pooled_vector_ratio':pooled_num/pooled_den})
  clean=[x@W for x in clean];delta=[x@W for x in delta]
 d=C['denominator_example'];c=np.array(d['clean'],float);n=np.array(d['delta'],float);scale=d['feature_scale']
 denominator={'clean':c,'delta':n,'absolute_difference_L2':float(np.linalg.norm(n)),'initial_ratio':float(np.linalg.norm(n)/np.linalg.norm(c)),'scaled_clean_fixed_delta_ratio':float(np.linalg.norm(n)/np.linalg.norm(scale*c)),'scale_both_ratio':float(np.linalg.norm(scale*n)/np.linalg.norm(scale*c)),'scale':scale}
 return {'input':C,'single_matrix_comparison':norm_record(C['single_clean'],C['single_delta'],author),'layer_records':layers,'denominator_example':denominator}

def confusion(y,pred):
 y=np.asarray(y,int);pred=np.asarray(pred,int);tp=int(((y==1)&(pred==1)).sum());tn=int(((y==0)&(pred==0)).sum());fp=int(((y==0)&(pred==1)).sum());fn=int(((y==1)&(pred==0)).sum())
 return {'TP_bonafide_pass':tp,'TN_spoof_rejected':tn,'FP_spoof_pass':fp,'FN_bonafide_rejected':fn,'total':len(y),'accuracy':(tp+tn)/len(y),'bonafide_recall':tp/(tp+fn),'spoof_recall':tn/(tn+fp),'balanced_accuracy':.5*(tp/(tp+fn)+tn/(tn+fp)),'spoof_pass_rate':fp/(tn+fp),'bonafide_reject_rate':fn/(tp+fn)}

def b06(C):
 X=np.array(C['X'],float);y=np.array(C['y'],int);w=np.array(C['source']['w'],float);b=C['source']['b'];p=1/(1+np.exp(-(X@w+b)));grad=(p-y)[:,None]*w[None,:];rows=[]
 all_models={'source':C['source'],**C['targets']}
 for eps in C['epsilons']:
  delta=eps*np.sign(grad);adv=X+delta;models={}
  for name,m in all_models.items():
   z=adv@np.array(m['w'],float)+m['b'];prob=1/(1+np.exp(-z));pred=(prob>=.5).astype(int)
   models[name]={'logits':z,'probabilities':prob,'predictions':pred,'metrics':confusion(y,pred)}
  rows.append({'epsilon':eps,'delta':delta,'adversarial_inputs':adv,'models':models})
 return {'input':C,'clean_source_probabilities':p,'per_example_input_gradients':grad,'grid':rows,'imbalanced_majority_example':confusion(C['imbalanced_labels'],C['imbalanced_predictions'])}

def run_all(C,author_path):
 author=load_author_function(author_path)
 return serial({'B01':b01(C['B01']),'B02':b02(C['B02']),'B03':b03(C['B03']),'B04':b04(C['B04']),'B05':b05(C['B05'],author),'B06':b06(C['B06']),'environment':{'numpy':np.__version__}})

if __name__=='__main__':
 root=Path(__file__).resolve().parents[3]
 data=Path(__file__).parent/'data'
 for mode in ['default','custom']:
  C=json.loads((data/f'input-{mode}.json').read_text(encoding='utf8'))
  R=run_all(C,root/'sources/code/blackbox-mockingjay-original/observe_lnsr.py')
  (data/f'output-{mode}.json').write_text(json.dumps(R,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
  print(mode,'complete',len(R)-1,'groups; LNSR comparison:',R['B05']['single_matrix_comparison']['flat_vector_L2_ratio'],R['B05']['single_matrix_comparison']['spectral_ratio'])
