"""48 complete fixed examples; every input is read from data.json."""
from pathlib import Path
import copy
import itertools
import json
import math
import numpy as np
import rnn_core as c

LAB=Path(__file__).resolve().parent
A=c.array
def source_table_count(value):
 if isinstance(value,dict):
  return sum(1 if key.startswith('table') and key[5:].isdigit() else source_table_count(item)
             for key,item in value.items())
 if isinstance(value,list):return sum(source_table_count(item) for item in value)
 return 0

def one_hot(ids,K):return np.eye(K)[np.asarray(ids,dtype=int)]
def flat(p):return c.flatten_parameters(p)
def graph_v(d,weights=None,detach=()):
 return c.vanilla_graph(one_hot(d['input_ids'],len(d['vocabulary'])),d['params'],d['h_initial'],
   d['target_ids'],loss_weights=weights,detach_before=detach)
def graph_l(d,**kw):return c.lstm_graph(d['X'],d['params'],d['h_initial'],d['c_initial'],d['targets'],**kw)
def graph_g(d,**kw):return c.gru_graph(d['X'],d['params'],d['h_initial'],d['targets'],**kw)
def graph_s(d,adaptive=False):
 return c.scrn_graph(d['X'],d['params'],d['h_initial'],d['s_initial'],
   alpha=d.get('alpha',.95),targets=d['targets'],adaptive=adaptive)
def forward_hidden(X,params,h_initial):
 P=c.variables(params);h=c.tensor(h_initial);steps=[]
 for x0 in X:
  x=c.tensor(x0);hp=h;z=P['Wx']@x+P['Wh']@hp+P['b'];h=z.tanh()
  steps.append({'x':x,'previous':hp,'z':z,'h':h})
 return h,steps,P
def values(steps):return [{k:v.value for k,v in s.items()}for s in steps]
def decode(params,h_initial,max_steps):
 h=A(h_initial);input_id=0;rows=[]
 for t in range(max_steps):
  x=one_hot([input_id],len(params['Wx'][0]))[0]
  h=np.tanh(A(params['Wx'])@x+A(params['Wh'])@h+A(params['b']))
  z=A(params['Wy'])@h+A(params['by']);p=c.softmax(z);choice=c.first_argmax(p)
  rows.append({'time':t,'input_id':input_id,'h':h.copy(),'logits':z,'probabilities':p,'output_id':choice,'eos':choice==2})
  if choice==2:break
  input_id=choice+1
 return {'steps':rows,'output_ids':[x['output_id']for x in rows],'stopped_at_eos':bool(rows[-1]['eos'])}
def controlled_lstm(d,co):
 ideal=float(d['c_initial']);actual=float(d['c_initial']);rows=[]
 for t,(x1,x2,x3) in enumerate(d['X']):
  z_i=co['input_x2']*x2+co['input_bias'];z_f=co['forget_x2']*x2+co['forget_bias'];z_o=co['output_x3']*x3+co['output_bias']
  i,f,o=map(lambda z:float(c.sigmoid(z)),[z_i,z_f,z_o])
  ii=float(x2>0);ff=float(x2>=0);oo=float(x3>0)
  oldi,olda=ideal,actual;ideal=ff*ideal+ii*x1;actual=f*actual+i*x1
  rows.append({'time':t,'x':[x1,x2,x3],'gate_preactivations':[z_i,z_f,z_o],
   'finite_gates':[i,f,o],'ideal_gates':[ii,ff,oo],'ideal_c_before':oldi,
   'ideal_c_after':ideal,'ideal_output':oo*ideal,'finite_c_before':olda,
   'finite_c_after':actual,'finite_output':o*actual,'output_difference':o*actual-oo*ideal})
 return {'steps':rows,'initial_cell':d['c_initial'],'candidate_and_output_activation':'identity'}

def all_prefix_sequences(d):
 vocab=d['vocabulary'];K=len(vocab);eos=K-1;max_content=d['max_content_tokens']
 rows=[]
 def visit(prefix,prob):
  p=d['rows'][''.join(vocab[x]for x in prefix)]
  rows.append({'sequence':prefix+[eos],'probability':prob*p[eos],'log_probability':math.log(prob*p[eos])})
  if len(prefix)<max_content:
   for k in range(eos):visit(prefix+[k],prob*p[k])
 visit([],1.)
 rows.sort(key=lambda x:(-x['probability'],x['sequence']))
 beamruns=[]
 for width in d['beam_sizes']:
  beam=[{'sequence':[],'probability':1.,'finished':False}];trace=[]
  for t in range(max_content+1):
   candidates=[]
   for b in beam:
    if b['finished']:candidates.append(dict(b));continue
    prefix=b['sequence'];p=d['rows'][''.join(vocab[x]for x in prefix)]
    allowed=range(K)if t<max_content else [eos]
    for k in allowed:
     candidates.append({'sequence':prefix+[k],'probability':b['probability']*p[k],'finished':k==eos})
   candidates.sort(key=lambda x:(-x['probability'],x['sequence']))
   beam=candidates[:width];trace.append({'step':t,'candidates':candidates,'retained':copy.deepcopy(beam)})
  beamruns.append({'width':width,'trace':trace,'best':beam[0]})
 return {'all_eos_sequences':rows,'total_mass_up_to_limit':sum(x['probability']for x in rows),
 'longer_sequence_mass':1-sum(x['probability']for x in rows),'beams':beamruns,
 'limit_rule':'At depth=max_content, only the EOS child is retained; its original probability is not renormalized.'}

def cliff(w,b,steps,initial,target,backward=False):
 wt=c.Tensor(w);bt=c.Tensor(b);x=c.Tensor(initial);x0=x;rows=[]
 for t in range(steps):
  prev=x;s=prev.sigmoid();x=wt*s+bt
  rows.append({'time':t,'previous':prev.value.copy(),'sigmoid_previous':s.value.copy(),'state':x.value.copy(),
               'local_derivative':w*float(s.value*(1-s.value))})
 y=x.sigmoid();loss=(y-target).power(2)
 if backward:loss.backward()
 return {'states':rows,'output':float(y.value),'loss':float(loss.value),
 'gradient':[float(wt.grad),float(bt.grad)],'initial_gradient':float(x0.grad)}

def quadratic_runs(d):
 H=A(d['H']);b=A(d['linear']);eta=d['eta'];mu=d['momentum'];out=[]
 optimum=np.linalg.solve(H,-b)
 for kind in ['gd','cm','nag']:
  theta=A(d['theta']);v=A(d['velocity']);rows=[]
  for t in range(d['steps']):
   before=theta.copy();vp=v.copy();look=theta+mu*v if kind=='nag'else theta.copy()
   g=H@look+b
   if kind=='gd':v=-eta*g
   else:v=mu*v-eta*g
   theta=theta+v
   rows.append({'step':t,'theta_before':before,'velocity_before':vp,'gradient_point':look,
    'gradient':g,'velocity_after':v.copy(),'theta_after':theta.copy(),
    'loss_before':float(.5*before@H@before+b@before),
    'loss_after':float(.5*theta@H@theta+b@theta),'error_after':theta-optimum})
  out.append({'method':kind,'steps':rows})
 eig=np.linalg.eigvalsh(H)
 return {'optimum':optimum,'hessian_eigenvalues':eig,
 'nag_effective_momentum_by_eigendirection':mu*(1-eta*eig),'runs':out}

def adaptive_runs(d):
 out=[]
 for method in ['adagrad','karpathy_adagrad','rmsprop_first_gradient','rmsprop_zero_ema']:
  theta=A(d['theta']);acc=np.zeros_like(theta);rows=[]
  for t,g0 in enumerate(d['gradients']):
   g=A(g0);before=theta.copy();acc_before=acc.copy()
   if method.startswith('rmsprop'):
    acc=g*g if method=='rmsprop_first_gradient'and t==0 else d['rho']*acc+(1-d['rho'])*g*g
   else:acc=acc+g*g
   denom=np.sqrt(acc+d['epsilon'])if method=='karpathy_adagrad'else np.sqrt(acc)+d['epsilon']
   delta=-d['eta']*g/denom;theta=theta+delta
   rows.append({'step':t,'theta_before':before,'gradient':g,'accumulator_before':acc_before,
    'accumulator_after':acc.copy(),'denominator':denom,'change':delta,'theta_after':theta.copy()})
  out.append({'method':method,'steps':rows})
 return {'runs':out,'epsilon_location':'Karpathy sqrt(accumulator+epsilon); other new examples sqrt(accumulator)+epsilon',
 'printed_sigma0':d['gradients'][0],'corrected_sigma0':np.abs(d['gradients'][0]),
 'printed_negative_first_gradient_effect':'Using sigma0=g0 makes the first displacement -eta even for negative gradients.'}

def build(data):
 O=data['original'];D=data['added'];groups=[]
 def put(num,id_,inputs,outputs):
  groups.append({'number':num,'id':id_,'lesson':'memory'if num<=24 else'training','inputs':copy.deepcopy(inputs),'outputs':c.jsonable(outputs)})
 # 1--8: recurrence and shared sequence interfaces.
 q=O['carry'];a,b=q['first'],q['second'];carry=0;rows=[];place=0;digits=[]
 while a or b or carry:
  da,db=a%q['base'],b%q['base'];total=da+db+carry
  digit=total%q['base'];new=total//q['base']
  rows.append({'place':place,'first_digit':da,'second_digit':db,'carry_before':carry,'sum':total,'output':digit,'carry_after':new})
  digits.append(digit);a//=q['base'];b//=q['base'];carry=new;place+=1
 put(1,'decimal-carry',q,{'steps':rows,'least_significant_first':digits,'value':sum(v*q['base']**i for i,v in enumerate(digits))})
 q=O['hello'];scores=A(q['displayed_scores']);p=c.softmax(scores);targets=[q['vocabulary'].index(x)for x in q['targets']]
 grads=p.copy();grads[np.arange(len(targets)),targets]-=1
 loss=-np.log(p[np.arange(len(targets)),targets])
 put(2,'original-hello-softmax',q,{'probabilities':p,'target_indices':targets,'ce_each':loss,'sum_ce':loss.sum(),'mean_ce':loss.mean(),'logit_gradient_sum_ce':grads})
 hello=D['hello'];g=graph_v(hello)
 put(3,'declared-hello-forward',hello,c.evaluate_graph(g,False))
 g=graph_v(hello);js=[]
 for t,s in enumerate(g['steps']):
  step=c.vanilla_graph([s['x'].value],hello['params'],s['h_previous'].value)
  js.append({'time':t,'state_jacobian':c.jacobian(step['steps'][0]['h'],step['initial']['h']),
    'input_jacobian':c.jacobian(step['steps'][0]['h'],step['inputs'][0])})
 influences=[c.jacobian(g['steps'][-1]['h'],x)for x in g['inputs']]
 put(4,'local-state-jacobians',hello,{'local':js,'final_hidden_wrt_each_input':influences,
  'repeated_l_hidden_difference':g['steps'][3]['h'].value-g['steps'][2]['h'].value})
 q=D['resets'];first=c.vanilla_graph(one_hot(q['first_ids'],4),hello['params'],hello['h_initial'])
 hp=first['steps'][-1]['h'].value
 reset=c.vanilla_graph(one_hot(q['second_ids'],4),hello['params'],q['second_h_initial'])
 continued=c.vanilla_graph(one_hot(q['second_ids'],4),hello['params'],hp)
 put(5,'sentence-state-reset',{'model':hello,'split':q},{'first':c.evaluate_graph(first,False),'reset_second':c.evaluate_graph(reset,False),
 'continued_second':c.evaluate_graph(continued,False),'second_final_hidden_difference':continued['steps'][-1]['h'].value-reset['steps'][-1]['h'].value})
 q=D['jordan'];elman=c.vanilla_graph(q['X'],q['params'],q['h_initial'],q['targets']);runs={}
 for mode in ['soft_feedback','teacher_feedback']:
  p=q['params'];y=A(q['y_initial']);rows=[]
  for t,x in enumerate(q['X']):
   feedback=A(q['teacher_feedback'][t])if mode=='teacher_feedback'else y
   z=A(p['Wx'])@A(x)+A(p['Wh'])@feedback+A(p['b']);h=np.tanh(z)
   logits=A(p['Wy'])@h+A(p['by']);y=c.softmax(logits)
   rows.append({'time':t,'feedback':feedback.copy(),'z':z,'h':h,'logits':logits,'probabilities':y.copy(),'ce':-math.log(y[q['targets'][t]])})
  runs[mode]=rows
 put(6,'elman-jordan-feedback',q,{'elman':c.evaluate_graph(elman,False),'jordan':runs})
 q=D['bidirectional'];_,fw,_=forward_hidden(q['X'],q['forward'],q['h_forward'])
 _,rev,_=forward_hidden(q['X'][::-1],q['reverse'],q['h_reverse']);bw=rev[::-1];rows=[]
 for t,(f,b)in enumerate(zip(fw,bw)):
  joined=np.concatenate([f['h'].value,b['h'].value]);z=A(q['classifier_W'])@joined+A(q['classifier_b']);p=c.softmax(z)
  rows.append({'time':t,'forward_h':f['h'].value,'backward_h':b['h'].value,'concatenated':joined,'logits':z,'probabilities':p,'ce':-math.log(p[q['targets'][t]])})
 put(7,'bidirectional-context',q,{'forward_steps':values(fw),'reverse_processing_order':values(rev),'aligned_outputs':rows})
 q=D['stacked'];_,low,_=forward_hidden(q['X'],q['lower'],q['h_lower'])
 upper=c.vanilla_graph([s['h'].value for s in low],q['upper'],q['h_upper'],q['targets'])
 put(8,'stacked-recurrence',q,{'lower':values(low),'upper':c.evaluate_graph(upper,False)})
 # 9--15: decoding and alignment.
 q=D['encoder_decoder'];h,enc,_=forward_hidden(q['source_X'],q['encoder'],q['encoder_h_initial'])
 teacher=c.vanilla_graph(one_hot(q['teacher_input_ids'],4),q['decoder'],h,q['targets'])
 put(9,'encoder-decoder-eos',q,{'encoder':values(enc),'context':h.value,
 'teacher_forcing':c.evaluate_graph(teacher,False),'greedy':decode(q['decoder'],h.value,q['maximum_steps'])})
 q=D['image_decoder'];pre=A(q['projection_W'])@A(q['image'])+A(q['projection_b']);h=np.tanh(pre)
 put(10,'image-conditioned-decoder',q,{'image_preactivation':pre,'initial_hidden':h,'greedy':decode(q['decoder'],h,q['maximum_steps'])})
 put(11,'sequence-joint-and-search',D['prefix_probabilities'],all_prefix_sequences(D['prefix_probabilities']))
 q=D['temperature'];rows=[]
 for temp in q['temperatures']:
  p=c.softmax(A(q['scores'])/temp);cdf=np.cumsum(p);ids=[int(np.searchsorted(cdf,u,side='right'))for u in q['uniforms']]
  rows.append({'temperature':temp,'probabilities':p,'cdf':cdf,'uniforms':q['uniforms'],'sampled_indices':ids,
   'entropy':float(-np.sum(p*np.log(p))),'sample_log_probability':float(np.log(p[ids]).sum())})
 put(12,'temperature-categorical',q,{'runs':rows,'sampling_rule':'choose first cumulative probability strictly greater than U'})
 q=O['ctc'];out=[]
 for path in q['paths']:
  merged=[x for i,x in enumerate(path)if i==0 or x!=path[i-1]]
  collapsed=[x for x in merged if x!=q['blank']]
  removed=[x for x in path if x!=q['blank']];wrong=[x for i,x in enumerate(removed)if i==0 or x!=removed[i-1]]
  out.append({'path':path,'merge_adjacent_first':merged,'collapsed':collapsed,'remove_then_merge':wrong})
 put(13,'original-ctc-collapse',q,{'paths':out})
 q=D['ctc'];put(14,'ctc-all-paths',q,{'targets':[dict(target=t,**c.ctc_exact(q['probabilities'],t))for t in q['targets']]})
 q=D['phone_words'];rows=[];T=len(q['posterior']);p=A(q['posterior'])
 for word,phones in q['dictionary'].items():
  for boundary in range(1,T):
   path=[phones[0]]*boundary+[phones[1]]*(T-boundary)
   terms=p[np.arange(T),path];score=q['word_priors'][word]*float(np.prod(terms))
   rows.append({'word':word,'boundary':boundary,'phone_path':path,'emission_terms':terms,'prior':q['word_priors'][word],'score':score,'log_score':math.log(score)})
 best=max(range(len(rows)),key=lambda i:rows[i]['score'])
 collapsed=[x for i,x in enumerate(q['frame_output'])if i==0 or x!=q['frame_output'][i-1]]
 put(15,'phone-and-word-decoding',q,{'frame_argmax':p.argmax(1),'word_candidates':rows,'best_candidate_index':best,'best':rows[best],
 'adjacent_repeat_collapse':collapsed})
 # 16--24: explicit cell states and source tables.
 q=D['lstm'];one=copy.deepcopy(q);one['X']=one['X'][:1];one['targets']=one['targets'][:1]
 put(16,'lstm-one-step-components',one,c.evaluate_graph(graph_l(one),False))
 for num,key in [(17,'lstm_five'),(18,'lstm_nine')]:
  put(num,'original-lstm-five-steps'if num==17 else'original-lstm-nine-steps',
   {'sequence':O[key],'gate_coefficients':O['gate_coefficients']},controlled_lstm(O[key],O['gate_coefficients']))
 put(19,'standard-lstm-sequence',D['lstm'],c.evaluate_graph(graph_l(D['lstm']),False))
 q=D['lstm'];g=graph_l(q);J=[];H=len(q['h_initial'])
 for t,s in enumerate(g['steps']):
  one=copy.deepcopy(q);one['X']=[q['X'][t]];one['targets']=[q['targets'][t]]
  one['h_initial']=s['h_previous'].value;one['c_initial']=s['c_previous'].value
  og=graph_l(one);z=c.concatenate([og['steps'][0]['h'],og['steps'][0]['c']])
  J.append(np.column_stack([c.jacobian(z,og['initial']['h']),c.jacobian(z,og['initial']['c'])]))
 product=np.eye(2*H)
 for j in J:product=j@product
 z=c.concatenate([g['steps'][-1]['h'],g['steps'][-1]['c']])
 total=np.column_stack([c.jacobian(z,g['initial']['h']),c.jacobian(z,g['initial']['c'])])
 carry=np.prod([s['f'].value for s in g['steps']],axis=0)
 put(20,'cell-direct-and-total-paths',q,{'state_order':[f'h{i}'for i in range(H)]+[f'c{i}'for i in range(H)],'one_step_state_jacobians':J,
 'product':product,'total_jacobian':total,'direct_carry_diagonal':carry,'total_cell_from_initial_cell':total[H:,H:],
 'other_paths':total[H:,H:]-np.diag(carry)})
 put(21,'peephole-current-cell',D['peephole'],c.evaluate_graph(graph_l(D['peephole'],peephole=True),False))
 put(22,'coupled-input-forget',D['coupled'],c.evaluate_graph(graph_l(D['coupled'],coupled=True),False))
 q=D['counts'];d,h,k,L=q['input'],q['hidden'],q['output'],q['layers'];base=d*h+h*h+h
 counts=[
 {'model':'Elman','components':{'input':d*h,'recurrent':h*h,'hidden_bias':h,'output':k*h,'output_bias':k}},
 {'model':'Jordan','components':{'input':d*h,'output_feedback':h*k,'hidden_bias':h,'output':k*h,'output_bias':k}},
 {'model':'bidirectional','components':{'forward_cell':base,'reverse_cell':base,'concatenated_output':k*2*h,'output_bias':k}},
 {'model':'stacked','components':{'first_cell':base,'higher_cells':(L-1)*(h*h+h*h+h),'output':k*h,'output_bias':k}},
 {'model':'LSTM','components':{'four_input_matrices':4*d*h,'four_recurrent_matrices':4*h*h,'four_biases':4*h,'output':k*h,'output_bias':k}}]
 for x in counts:x['total']=sum(x['components'].values())
 put(23,'recurrent-parameter-counts',q,{'counts':counts})
 q=O['source_tables']['sst1990'];metric=[]
 for row in q['table2']['rows']:
  metric.append({'database':row[0],'symbols':row[1],'correct_minus_insert':row[2]-row[3],'printed_accuracy':row[6],
   'printed_rounding_difference':row[2]-row[3]-row[6]})
 put(24,'early-speech-source-tables',q,{'tables':q,'accuracy_identities':metric,
 'weights_per_second':56026/.016,'prefix_tree_node_reduction':1-3058/6366,
 'rounded_accuracy_error_relative_increase':((100-50.5)-(100-65.5))/(100-65.5)})
 # 25--32: complete BPTT and finite-time Jacobians.
 q=D['shared_power'];rows=[]
 for w,n in itertools.product(q['weights'],q['steps']):
  y=q['initial']*w**n;each=q['initial']*w**(n-1);der=n*each
  second=q['initial']*n*(n-1)*w**(n-2)if n>1 else 0.
  loss=.5*(y-q['target'])**2
  rows.append({'w':w,'steps':n,'y':y,'per_edge_dy_dw':[each]*n,'dy_dw':der,'d2y_dw2':second,
   'loss':loss,'loss_gradient':(y-q['target'])*der,'loss_hessian':der*der+(y-q['target'])*second})
 put(25,'shared-power-gradient',q,{'cases':rows})
 result=c.evaluate_graph(graph_v(hello),True);eta=D['bptt']['eta']
 result['sgd_eta']=eta;result['parameters_after_sgd']={k:A(v)-eta*A(result['parameter_gradients'][k])for k,v in hello['params'].items()}
 result['parameter_layout']=c.parameter_layout(hello['params'])
 put(26,'full-bptt-forty-parameters',{'model':hello,'eta':eta,'reduction':'sum'},result)
 contributions=[]
 for t in range(len(hello['target_ids'])):
  weights=np.eye(len(hello['target_ids']))[t];r=c.evaluate_graph(graph_v(hello,weights),True)
  contributions.append({'loss_time':t,'loss':r['loss'],'gradients':r['parameter_gradients'],'input_gradients':r['input_gradients'],'initial_gradients':r['initial_gradients']})
 summed={k:sum(A(x['gradients'][k])for x in contributions)for k in hello['params']}
 put(27,'per-loss-gradient-paths',hello,{'terms':contributions,'summed_parameter_gradients':summed})
 q=D['bptt'];chunk=c.evaluate_graph(graph_v(hello,detach=q['detach_before']),True);horizons=[]
 for horizon in q['horizons']:
  parts=[];summed={k:np.zeros_like(v,dtype=float)for k,v in hello['params'].items()}
  for t in range(len(hello['target_ids'])):
   start=max(0,t-horizon+1);weights=np.eye(len(hello['target_ids']))[t]
   r=c.evaluate_graph(graph_v(hello,weights,[start]if start>0 else[]),True)
   for k in summed:summed[k]+=A(r['parameter_gradients'][k])
   parts.append({'loss_time':t,'earliest_parameter_time':start,'gradient':r['parameter_gradients']})
  horizons.append({'horizon':horizon,'per_loss':parts,'total_parameter_gradients':summed})
 put(28,'truncated-bptt-boundaries',{'model':hello,'settings':q},{'chunk_detached':chunk,'horizons':horizons})
 q=D['bptt'];parts=[]
 for ids,targets in zip(q['batch_input_ids'],q['batch_targets']):
  r=c.evaluate_graph(c.vanilla_graph(one_hot(ids,4),hello['params'],hello['h_initial'],targets),True)
  parts.append({'length':len(ids),'result':r})
 total_tokens=sum(p['length']for p in parts);sumloss=sum(p['result']['loss']for p in parts)
 grads_token={k:sum(A(p['result']['parameter_gradients'][k])for p in parts)/total_tokens for k in hello['params']}
 grads_sentence={k:sum(A(p['result']['parameter_gradients'][k])/p['length']for p in parts)/len(parts)for k in hello['params']}
 put(29,'masked-minibatch-denominators',{'model':hello,'batch_inputs':q['batch_input_ids'],'batch_targets':q['batch_targets']},
 {'sequences':parts,'padded_mask':[[1]*p['length']+[0]*(max(x['length']for x in parts)-p['length'])for p in parts],
  'effective_tokens':total_tokens,'sum_ce':sumloss,'token_mean_ce':sumloss/total_tokens,
  'mean_of_sentence_mean_ce':sum(p['result']['loss']/p['length']for p in parts)/len(parts),
  'token_mean_gradient':grads_token,'sentence_mean_gradient':grads_sentence})
 g=graph_v(hello);Wh=A(hello['params']['Wh']);rows=[];product=np.eye(len(hello['h_initial']))
 for t,s in enumerate(g['steps']):
  derivative=1-s['h'].value**2;J=np.diag(derivative)@Wh;product=J@product
  rows.append({'time':t,'activation_derivative':derivative,'forward_J':J,'backward_J_transpose':J.T,'cumulative_J':product.copy()})
 put(30,'nonlinear-jacobian-product',hello,{'steps':rows,'direct_final_wrt_initial':c.jacobian(g['steps'][-1]['h'],g['initial']['h'])})
 q=D['spectral'];cases=[]
 for name,M0 in q['matrices'].items():
  M=A(M0);eig=np.linalg.eigvals(M);rows=[]
  for n in q['powers']:
   power=np.linalg.matrix_power(M,n);rows.append({'power':n,'matrix':power,'spectral_norm':np.linalg.norm(power,2),'applied_vector':power@A(q['vector'])})
  cases.append({'name':name,'eigenvalues_real':eig.real,'eigenvalues_imag':eig.imag,'spectral_radius':max(abs(eig)),'powers':rows})
 put(31,'spectral-and-nonnormal',q,{'cases':cases})
 q=D['new_matrix_histogram'];M=A(q['matrix']);rows=[]
 for n in q['powers']:
  power=np.linalg.matrix_power(M,n);rows.append({'power':n,'matrix':power,'negative_entries':int((power<0).sum()),'positive_entries':int((power>0).sum()),
  'max_absolute':float(abs(power).max()),'spectral_norm':float(np.linalg.norm(power,2))})
 put(32,'original-gradient-histograms',{'original':O['histograms'],'new_explicit_matrix':q},
 {'original_counts':O['histograms']['counts'],'original_count_sums':np.sum(O['histograms']['counts'],axis=1),'new_matrix_powers':rows})
 # 33--40: optimization and gates.
 q=D['cliff'];rows=[]
 for w,b in q['points']:
  r=cliff(w,b,q['steps'],q['initial'],q['target'],True);grad=A(r['gradient']);clipped=c.clip_gradient(grad,q['clip'])['clipped']
  raw=A([w,b])-q['eta']*grad;bounded=A([w,b])-q['eta']*clipped
  r.update(parameters=[w,b],raw_next=raw,clipped_gradient=clipped,clipped_next=bounded,
   raw_next_loss=cliff(*raw,q['steps'],q['initial'],q['target'])['loss'],
   clipped_next_loss=cliff(*bounded,q['steps'],q['initial'],q['target'])['loss']);rows.append(r)
 ws=np.linspace(4.6,5.4,21);bs=np.linspace(-2.8,-2,21);W,B=np.meshgrid(ws,bs);state=np.full_like(W,q['initial'])
 for _ in range(q['steps']):state=W*c.sigmoid(state)+B
 put(33,'pascanu-cliff',q,{'points':rows,'grid_w':ws,'grid_b':bs,'grid_loss':(c.sigmoid(state)-q['target'])**2})
 q=D['clipping'];rows=[]
 for kind in ['global','coordinate']:
  r=c.clip_gradient(q['gradient'],q['threshold'],kind);r['theta_after']=A(q['theta'])-q['eta']*r['clipped'];r['kind']=kind;rows.append(r)
 put(34,'global-versus-coordinate-clip',q,{'methods':rows})
 put(35,'gd-cm-nag-quadratic',D['quadratic'],quadratic_runs(D['quadratic']))
 put(36,'adagrad-and-rmsprop',D['adaptive'],adaptive_runs(D['adaptive']))
 put(37,'lstm-full-bptt',D['lstm'],c.evaluate_graph(graph_l(D['lstm']),True))
 put(38,'peephole-backward',D['peephole'],c.evaluate_graph(graph_l(D['peephole'],peephole=True),True))
 put(39,'gru-cho-forward-backward',D['gru'],c.evaluate_graph(graph_g(D['gru']),True))
 q=D['gru'];converted=copy.deepcopy(q);H=len(q['h_initial'])
 for k in ['Wx','Wh','b']:
  v=A(converted['params'][k]);v[H:2*H]*=-1;converted['params'][k]=v.tolist()
 keep=c.evaluate_graph(graph_g(q),True);write=c.evaluate_graph(graph_g(converted,convention='write'),True)
 after=c.evaluate_graph(graph_g(q,reset='after'),True)
 put(40,'gru-conventions-and-reset-order',{'Cho':q,'Colah_complemented_parameters':converted},
 {'Cho_keep':keep,'Colah_write':write,'reset_after_same_numbers':after,
 'keep_write_final_difference':A(keep['steps'][-1]['forward']['h'])-A(write['steps'][-1]['forward']['h']),
 'before_after_final_difference':A(keep['steps'][-1]['forward']['h'])-A(after['steps'][-1]['forward']['h'])})
 # 41--48: slow context, identity initialization and original comparisons.
 q=D['scrn'];r=c.evaluate_graph(graph_s(q),True);p=q['params'];alpha=q['alpha'];R=A(p['R']);P=A(p['P']);B=A(p['B']);Am=A(p['A']);S=len(q['s_initial']);H=len(q['h_initial'])
 block=np.block([[R,alpha*P],[np.zeros((S,H)),alpha*np.eye(S)]])
 inp=np.vstack([Am+(1-alpha)*P@B,(1-alpha)*B]);bias=np.r_[p['bh'],np.zeros(S)];checks=[]
 for t,s in enumerate(r['steps']):
  v=s['forward'];old=np.r_[v['h_previous'],v['s_previous']];pre=block@old+inp@A(q['X'][t])+bias
  checks.append({'time':t,'augmented_preactivation':pre,'state':np.r_[c.sigmoid(pre[:H]),pre[H:]],'direct_state':np.r_[v['h'],v['s']]})
 r.update(augmented_old_state_matrix=block,augmented_input_matrix=inp,augmented_bias=bias,substitution_steps=checks,
  source_pattern_same_numeric_P=np.block([[R,P],[np.zeros((S,H)),alpha*np.eye(S)]]))
 put(41,'scrn-current-context',q,r)
 q=D['scrn_adaptive'];r=c.evaluate_graph(graph_s(q,True),True);r['learned_decay']=c.sigmoid(q['params']['beta'])
 put(42,'scrn-adaptive-decay',q,r)
 q=D['irnn'];runs=[]
 for scale in q['scales']:
  W=c.Tensor(scale*np.eye(len(q['h_initial'])));Wx=c.Tensor(q['Wx']);bias=c.Tensor(q['b']);h=c.Tensor(q['h_initial']);hi=h;rows=[]
  for t,x in enumerate(q['X']):
   hp=h;z=W@hp+Wx@c.Tensor(x)+bias;h=z.relu();rows.append({'time':t,'previous':hp,'z':z,'h':h})
  loss=c.Tensor(q['terminal_upstream'])@h;loss.backward()
  runs.append({'scale':scale,'steps':[{'time':s['time'],'previous':s['previous'].value,'z':s['z'].value,'h':s['h'].value,
    'active':s['z'].value>0,'g_h':s['h'].grad,'g_z':s['z'].grad}for s in rows],
   'terminal_linear_objective':loss.value,'gradient_W':W.grad,'gradient_Wx':Wx.grad,'gradient_bias':bias.grad,
   'initial_gradient':hi.grad,'no_input_final_hidden':A(q['h_initial'])*scale**len(q['X']),
   'no_input_initial_gradient':A(q['terminal_upstream'])*scale**len(q['X'])})
 put(43,'irnn-active-identity',q,{'runs':runs,'zero_derivative_convention':0})
 q=D['adding'];v=A(q['values']);mask=A(q['masks']);targets=(v*mask).sum(1);errors=q['constant_prediction']-targets
 put(44,'adding-task-population-baseline',q,{'targets':targets,'errors':errors,'finite_sample_mse':np.mean(errors**2),
 'population_mean':1.,'population_variance':1/6,'paper_minus_population':q['paper_baseline']-1/6,
 'target_derivative_wrt_values':mask})
 q=D['regularizer'];rows=[];Ddiag=1-A(q['hidden'])**2;v=A(q['upstream'])
 for mode in ['norm_ratio','squared_norm_ratio']:
  W=c.Tensor(q['W']);transport=W.T@c.Tensor(Ddiag*v);norm2=transport.power(2).sum();base=float(v@v)
  ratio=(norm2/base).power(.5)if mode=='norm_ratio'else norm2/base
  reg=(ratio-1).power(2);reg.backward();combined=A(q['task_gradient'])+q['coefficient']*W.grad
  clipped=c.clip_gradient(combined.ravel(),q['clip'])
  rows.append({'mode':mode,'activation_derivative':Ddiag,'transported_upstream':transport.value,'ratio':ratio.value,
   'regularizer':reg.value,'immediate_W_gradient':W.grad,'task_plus_regularizer_gradient':combined,
   'clip_factor':clipped['factor'],'clipped_gradient':clipped['clipped'].reshape(combined.shape)})
 put(45,'pascanu-immediate-regularizer',q,{'versions':rows,'frozen_quantities':['hidden','upstream']})
 q=O['source_tables']['pascanu_sutskever'];put(46,'pascanu-sutskever-source-tables',q,
 {'source_records':q,'table_count':source_table_count(q)})
 q=O['source_tables']['variants'];put(47,'variant-source-tables',q,
 {'source_records':q,'table_count':source_table_count(q)})
 q=D['delayed'];runs=[]
 for kind,p in q['params'].items():
  if kind=='lstm':g=c.lstm_graph(q['X'],p,q['h_initial'],q['c_initial'],q['targets'],loss_weights=q['loss_weights'])
  elif kind=='gru':g=c.gru_graph(q['X'],p,q['h_initial'],q['targets'],loss_weights=q['loss_weights'])
  elif kind=='scrn':g=c.scrn_graph(q['X'],p,q['h_initial'],q['s_initial'],q['scrn_alpha'],q['targets'],loss_weights=q['loss_weights'])
  else:g=c.vanilla_graph(q['X'],p,q['h_initial'],q['targets'],activation='relu'if kind.startswith('irnn')else'tanh',loss_weights=q['loss_weights'])
  r=c.evaluate_graph(g,True);r['model']=kind;r['first_input_gradient_norm']=np.linalg.norm(r['input_gradients'][0]);runs.append(r)
 put(48,'delayed-recall-six-cells',q,{'models':runs})
 return {'schema':data['schema'],'groups':groups,'group_count':len(groups),
 'metadata':{'dtype':'float64','vector_convention':'column','time_index':'zero-based','gate_order_lstm':['i','f','g','o'],
 'gate_order_gru':['r','z_keep','candidate'],'relu_derivative_at_zero':0,'source_scope':'Original values and added complete inputs remain separate.'}}

def run_examples(data_path=None,output_dir=None,data=None):
 if data is None:data=json.loads(Path(data_path or LAB/'data.json').read_text(encoding='utf-8'))
 result=build(data)
 if output_dir is not None:
  out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
  (out/'data.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
  (out/'results.json').write_text(json.dumps(c.jsonable(result),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 return c.jsonable(result)

if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser();parser.add_argument('--data',default=str(LAB/'data.json'));parser.add_argument('--output',default=str(LAB))
 args=parser.parse_args();r=run_examples(args.data,args.output)
 print(json.dumps({'groups':len(r['groups']),'output':args.output},ensure_ascii=False))
