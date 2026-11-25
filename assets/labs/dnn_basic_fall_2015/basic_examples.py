"""2015 Fall Basic DNN fixed examples; all inputs supplied in data.json.
W is output-by-input; X is sample-by-feature. Uses only NumPy/Python.
"""
from pathlib import Path
import json, math, argparse
import numpy as np
ROOT=Path(__file__).resolve().parent
def array(x):return np.asarray(x,dtype=np.float64)
def sigmoid(x):
    x=array(x);return np.exp(-np.logaddexp(0.,-x))
def clean(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    return x
def network_layers(d):
    return [(array(d[f'W{k}']),array(d[f'b{k}'])) for k in range(1,4)]
def forward(d,activation=True):
    a=array(d['X']);steps=[]
    for layer,(W,b) in enumerate(network_layers(d),1):
        products=a[:,None,:]*W[None,:,:];z=products.sum(axis=2)+b
        out=sigmoid(z) if activation else z
        steps.append({'layer':layer,'input':a,'W':W,'b':b,'products':products,'z':z,'output':out})
        a=out
    return {'layers':steps,'output':a}
def groups_foundations(D):
    out={}
    def put(k,result):out[str(k)]={'inputs':D[str(k)],'outputs':result}
    d=D['1'];im=np.asarray(d['image'],dtype=int);rows=[]
    for r in range(im.shape[0]):
        for c in range(im.shape[1]):rows.append({'index':r*im.shape[1]+c,'row':r,'column':c,'value':int(im[r,c])})
    hot=[]
    for label in d['labels']:
        v=[int(k==label) for k in d['class_order']];hot.append({'label':label,'class_index':d['class_order'].index(label),'vector':v})
    put(1,{'flat':im.ravel(),'coordinates':rows,'original_input_dimension':math.prod(d['original_shape']),'one_hot':hot})
    d=D['2'];X=array(d['X']);w=array(d['weights']);products=X*w;z=products.sum(1)+d['bias']
    put(2,{'weighted_terms':products,'z':z,'sigmoid':sigmoid(z),'augmented_X':np.c_[X,np.ones(len(X))],'augmented_w':np.r_[w,d['bias']],'curve':[{'z':v,'sigmoid':float(sigmoid(v)),'derivative':float(sigmoid(v)*(1-sigmoid(v)))} for v in d['z_grid']]})
    d=D['3'];z=array(d['logits']);y=sigmoid(z);idx=int(np.argmax(y))
    put(3,{'outputs':y,'sum_outputs':float(y.sum()),'maximum':float(y[idx]),'argmax_index':idx,'predicted_label':d['class_order'][idx],'tied_indices':np.flatnonzero(y==y[idx]),'threshold_predictions':(y>=d['threshold']).astype(int)})
    d=D['4'];X=array(d['X']);Y=np.asarray(d['y']);phi=np.c_[np.ones(len(X)),X];tr=[]
    for w in d['linear_candidates']:
        scores=phi@array(w);p=(scores>=0).astype(int);tr.append({'theta_bias_first':w,'scores':scores,'prediction':p,'correct':int(np.sum(p==Y)),'accuracy':float(np.mean(p==Y))})
    put(4,{'affine_features':phi,'positive_feature_sum':phi[Y==1].sum(0),'negative_feature_sum':phi[Y==0].sum(0),'equal_sums':bool(np.array_equal(phi[Y==1].sum(0),phi[Y==0].sum(0))),'candidate_lines':tr})
    d=D['5'];X=np.asarray(d['X'],dtype=int);notx=1-X;up=(notx.sum(1)>=d['and_threshold']).astype(int);down=(X.sum(1)>=d['and_threshold']).astype(int);pred=((up+down)>=d['or_threshold']).astype(int)
    put(5,{'not_inputs':notx,'upper_and':up,'lower_and':down,'or_sum':up+down,'xnor_output':pred,'xor_output':1-pred})
    d=D['6'];X=array(d['X']);W=array(d['W']);b=array(d['b']);v=array(d['v']);products=X[:,None,:]*W[None,:,:];z=products.sum(2)+b;h=sigmoid(z);outterms=h*v;u=outterms.sum(1)+d['c'];y=sigmoid(u)
    put(6,{'hidden_weighted_terms':products,'hidden_logits':z,'hidden':h,'hidden_sum':h.sum(1),'output_weighted_terms':outterms,'output_logit':u,'output':y,'predictions':(y>=d['threshold']).astype(int),'correct':int(np.sum((y>=d['threshold']).astype(int)==np.asarray(d['y']))),'parameter_count':int(W.size+b.size+v.size+1)})
    put(7,forward(D['7']))
    d=D['8'];X=array(d['X']);W=array(d['W']);b=array(d['b']);single=np.stack([W@x+b for x in X],axis=1);batch=W@X.T+b[:,None]
    put(8,{'X_columns':X.T,'individual_affine_columns':single,'batch_affine_columns':batch,'individual_outputs':sigmoid(single),'batch_outputs':sigmoid(batch),'maximum_difference':float(np.max(np.abs(single-batch)))})
    d=D['9'];ref=D[d['reference_group']];flat=[];layout=[]
    for layer,(W,b) in enumerate(network_layers(ref),1):
        for i in range(W.shape[0]):
            for j in range(W.shape[1]):
                layout.append({'index':len(flat),'parameter':f'W{layer}[{i},{j}]','value':float(W[i,j])});flat.append(float(W[i,j]))
        for i,v in enumerate(b):layout.append({'index':len(flat),'parameter':f'b{layer}[{i}]','value':float(v)});flat.append(float(v))
    put(9,{'theta':flat,'layout':layout,'parameter_count':len(flat),'layer_counts':[int(W.size+b.size) for W,b in network_layers(ref)],'original_single_layer_count':(d['original_input']+1)*d['original_output']})
    d=D['10'];pred=array(d['predictions']);target=array(d['targets']);e=pred-target;ss=(e*e).sum(1);norm=np.sqrt(ss);R=len(pred);g_l2=np.divide(e,norm[:,None],out=np.zeros_like(e),where=norm[:,None]!=0)/R;g_mse=2*e/R
    put(10,{'residuals':e,'squared_components':e*e,'squared_norm_per_example':ss,'norm_per_example':norm,'mean_l2':float(norm.mean()),'mean_squared_l2':float(ss.mean()),'gradient_mean_l2_wrt_output':g_l2,'gradient_mean_squared_l2_wrt_output':g_mse,'zero_norm_convention':'gradient set to zero at exact zero residual; all default residuals nonzero'})
    d=D['11'];X=array(d['X']);y=array(d['y']);rows=[]
    for i,(w,b) in enumerate(d['candidates']):
        p=w*X+b;e=p-y;loss=float(np.abs(e).mean()) if d['cost_kind']=='mean_l2' else float((e*e).mean());rows.append({'index':i,'w':w,'b':b,'prediction':p,'residual':e,'cost':loss})
    idx=min(range(len(rows)),key=lambda j:rows[j]['cost']);put(11,{'candidates':rows,'argmin_index':idx,'selected_theta':d['candidates'][idx],'minimum_cost':rows[idx]['cost']})
    d=D['12'];ref=D[d['reference_group']];pairs=network_layers(ref);Weq=pairs[0][0];beq=pairs[0][1]
    for W,b in pairs[1:]:Weq=W@Weq;beq=W@beq+b
    linear=forward(ref,False);nonlinear=forward(ref,True);direct=array(ref['X'])@Weq.T+beq
    put(12,{'equivalent_W':Weq,'equivalent_b':beq,'linear_layers':linear['layers'],'direct_output':direct,'linear_maximum_difference':float(np.max(np.abs(direct-array(linear['output'])))),'sigmoid_network_output':nonlinear['output']})
    return out
def run(data):
    from optimization_examples import groups_optimization
    groups=groups_foundations(data['groups']);groups.update(groups_optimization(data['groups']))
    return clean({'schema_version':1,'precision':'float64','groups':groups})
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,default=ROOT/'data.json');ap.add_argument('--output',type=Path,default=ROOT/'results.json');a=ap.parse_args()
    d=json.loads(a.data.read_text(encoding='utf-8'));r=run(d);a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');print(json.dumps({'groups':len(r['groups']),'output':str(a.output)}))
