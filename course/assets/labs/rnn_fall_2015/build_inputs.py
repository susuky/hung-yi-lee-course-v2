"""Create the explicit, editable fixed-example inputs (no model training)."""
from pathlib import Path
import json
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
LAB=Path(__file__).resolve().parent
P='20261123-rnn-fall-2015-full'
rng=np.random.default_rng(20151030)
def rnd(shape,scale=.25):return np.round(rng.normal(0,scale,shape),3).tolist()
def vanilla(D,H,K):
 return {'Wx':rnd((H,D)),'Wh':rnd((H,H)),'b':rnd((H,),.1),'Wy':rnd((K,H)),'by':rnd((K,),.1)}
def lstm(D,H,K):
 p={'Wx':rnd((4*H,D)),'Wh':rnd((4*H,H)),'b':rnd((4*H,),.1),'Wy':rnd((K,H)),'by':rnd((K,),.1)}
 p['b'][H:2*H]=[.7,.9][:H]
 return p
def gru(D,H,K):
 return {'Wx':rnd((3*H,D)),'Wh':rnd((3*H,H)),'b':rnd((3*H,),.1),'Wy':rnd((K,H)),'by':rnd((K,),.1)}
def scrn(D,H,S,K):
 return {'B':rnd((S,D)),'A':rnd((H,D)),'R':rnd((H,H)),'P':rnd((H,S)),
 'U':rnd((K,H)),'V':rnd((K,S)),'bh':rnd((H,),.1),'by':rnd((K,),.1)}
def read(name):return json.loads((ROOT/'sources/notes'/name).read_text(encoding='utf-8'))
web=read(P+'-author-web-and-early-speech-reading.json')
ps=read(P+'-author-pascanu-sutskever-reading.json')
vr=read(P+'-root-variant-primary-reading.json')
sst=next(x for x in web['sources']if x['id']=='rnn-fall-2015-sst1990')
kp=next(x for x in web['sources']if x['id']=='lm2017-karpathy2015-blog')
chart=json.loads((ROOT/'sources/text'/(P+'-mlds2015-rnn-training-v6-charts.json')).read_text(encoding='utf-8'))
original={
 'carry':{'first':144,'second':177,'base':10,'source':'mlds2015-rnn-v4','pages':[2,3,4,5]},
 'hello':dict(kp['original_hello'],source='lm2017-karpathy2015-blog',figure='charseq'),
 'ctc':{'source':'mlds2015-rnn-v4','page':24,'blank':'φ',
 'paths':[['好','φ','φ','棒','φ','φ','φ','φ'],['好','φ','φ','棒','φ','棒','φ','φ']]},
 'lstm_five':{'X':[[3,1,0],[4,1,0],[2,0,0],[1,0,1],[3,-1,0]],'c_initial':0.,
  'source':'mlds2015-rnn-v4','pages':[35,36,37,38,39,40]},
 'lstm_nine':{'X':[[1,0,0],[3,1,0],[2,0,0],[4,1,0],[2,0,0],[1,0,1],[3,-1,0],[6,1,0],[1,0,1]],
 'c_initial':0.,'displayed_pre_cell':[0,0,3,3,7,7,7,0,6],
 'displayed_output':[0,0,0,0,0,7,0,0,6],'source':'mlds2015-rnn-v4','page':34},
 'gate_coefficients':{'input_x2':100.,'input_bias':-10.,'forget_x2':100.,'forget_bias':10.,'output_x3':100.,'output_bias':-10.,'candidate':'x1','cell_output':'identity'},
 'histograms':{'powers':[1,2,5,10,20,50],'source':chart['source'],'page':15,
  'categories':[float(q['value'])for q in chart['charts'][0]['series'][0]['cat']],
  'counts':[[int(q['value'])for q in x['series'][0]['val']]for x in chart['charts']],
  'scope':'Original cached bars. Matrix entries and bin-boundary definitions are not supplied in the original slide.'},
 'source_tables':{
  'sst1990':{k:sst[k]for k in ['title','pdf','phone_map','table2','table3','conditions']},
  'pascanu_sutskever':[{k:v for k,v in s.items()if k.startswith('table') or k in ['id','title','pdf','source_differences','formulas']}for s in ps['sources']],
  'variants':[{k:v for k,v in s.items()if k.startswith('table') or k in ['id','title','pdf','experiment_context','mechanism','equations']}for s in vr['papers']]
 }
}
hello={'vocabulary':['h','e','l','o'],'input_ids':[0,1,2,2],'target_ids':[1,2,2,3],
 'h_initial':[.1,-.05,.02],'params':{
 'Wx':[[.2,-.1,.4,.05],[-.3,.25,.15,-.2],[.1,.35,-.25,.3]],
 'Wh':[[.4,.1,-.2],[-.1,.3,.2],[.15,-.25,.35]],
 'b':[.02,-.04,.03],
 'Wy':[[.3,-.2,.1],[-.1,.4,.25],[.2,.15,-.3],[-.25,.05,.4]],
 'by':[.01,-.02,.03,0.]}}
lstm_p=lstm(2,2,3);peephole_p=json.loads(json.dumps(lstm_p));peephole_p.update(pi=[.2,-.15],pf=[-.1,.25],po=[.3,-.2])
idx=[2,3,4,5,6,7]
coupled_p={k:np.asarray(v)[idx].tolist()if k in ['Wx','Wh','b']else v for k,v in lstm_p.items()}
gru_p=gru(2,2,3);scrn_p=scrn(2,2,2,3);scrn_adapt=json.loads(json.dumps(scrn_p));scrn_adapt['beta']=[1.2,-.4]
decoder={'Wx':[[0,.15,-.1,0],[0,.05,.1,0]],'Wh':[[.5,0],[0,.25]],'b':[-.1,.02],
 'Wy':[[2,.2],[-1,1],[0,0]],'by':[0,-.2,.1]}
six={}
for kind in ['tanh','lstm','gru','scrn','irnn','irnn_small']:
 if kind=='lstm':p=lstm(3,2,3)
 elif kind=='gru':p=gru(3,2,3)
 elif kind=='scrn':p=scrn(3,2,2,3)
 else:
  p=vanilla(3,2,3)
  if kind.startswith('irnn'):
   p['Wh']=(np.eye(2)*(1 if kind=='irnn'else .01)).tolist();p['b']=[0.,0.]
 six[kind]=p
added={
 'seed':20151030,'hello':hello,
 'resets':{'first_ids':[0,1],'second_ids':[2,2],'second_h_initial':[0,0,0]},
 'jordan':{'X':[[.3,-.2],[.1,.5],[-.4,.2]],'params':vanilla(2,2,2),
  'h_initial':[.1,-.1],'y_initial':[.6,.4],'teacher_feedback':[[.6,.4],[1,0],[0,1]],
  'targets':[0,1,0]},
 'bidirectional':{'X':[[.2,-.1],[.4,.3],[-.2,.5]],'forward':vanilla(2,2,3),'reverse':vanilla(2,2,3),
 'h_forward':[.1,0],'h_reverse':[-.1,.2],'classifier_W':rnd((3,4)),'classifier_b':[.02,-.01,.03],'targets':[1,0,2]},
 'stacked':{'X':[[.2,-.1],[.4,.3],[-.2,.5]],'lower':vanilla(2,2,3),'upper':vanilla(2,2,3),
 'h_lower':[0,.1],'h_upper':[-.05,.05],'targets':[0,2,1]},
 'encoder_decoder':{'source_X':[[1,0],[0,1],[.5,.5]],'encoder':vanilla(2,2,3),
 'encoder_h_initial':[0,0],'decoder':decoder,'decoder_vocabulary':['BOS','a','b','EOS'],'output_vocabulary':['a','b','EOS'],
 'teacher_input_ids':[0,1,2],'targets':[0,1,2],'maximum_steps':6},
 'image_decoder':{'image':[.2,.8,-.3],'projection_W':[[.5,1,-.2],[-.2,.4,.3]],'projection_b':[.1,-.05],
 'decoder':decoder,'input_vocabulary':['BOS','a','b','EOS'],'output_vocabulary':['a','b','EOS'],'maximum_steps':6},
 'prefix_probabilities':{'vocabulary':['A','B','EOS'],'rows':{'':[.55,.35,.10],'A':[.10,.45,.45],'B':[.05,.05,.90],
 'AA':[.10,.10,.80],'AB':[.15,.10,.75],'BA':[.10,.10,.80],'BB':[.05,.05,.90]},
 'max_content_tokens':2,'beam_sizes':[1,2,3]},
 'temperature':{'scores':[1,2.2,-3,4.1],'temperatures':[.5,1,2],'uniforms':[.05,.25,.60,.95]},
 'ctc':{'probabilities':[[.2,.5,.3],[.5,.25,.25],[.15,.2,.65],[.4,.1,.5]],'vocabulary':['blank','好','棒'],'targets':[[1,2],[2,2]]},
 'phone_words':{'phones':['a','b'],'posterior':[[.8,.2],[.45,.55],[.55,.45],[.2,.8]],
 'dictionary':{'AB':[0,1],'BA':[1,0],'AA':[0,0]},'word_priors':{'AB':.5,'BA':.3,'AA':.2},
 'frame_output':['好','好','好','棒','棒','棒','棒','棒']},
 'lstm':{'X':[[.3,-.2],[.1,.5],[-.4,.2]],'h_initial':[.1,-.05],'c_initial':[.2,-.1],'params':lstm_p,'targets':[1,0,2]},
 'peephole':{'X':[[.3,-.2],[.1,.5],[-.4,.2]],'h_initial':[.1,-.05],'c_initial':[.2,-.1],'params':peephole_p,'targets':[1,0,2]},
 'coupled':{'X':[[.3,-.2],[.1,.5],[-.4,.2]],'h_initial':[.1,-.05],'c_initial':[.2,-.1],'params':coupled_p,'targets':[1,0,2]},
 'counts':{'input':4,'hidden':3,'output':4,'layers':2,'context':2},
 'shared_power':{'weights':[.8,1.,1.2],'steps':[1,2,5,10,20],'initial':1.,'target':.7},
 'bptt':{'reduction':'sum','eta':.07,'detach_before':[2],'horizons':[1,2,4],
 'batch_input_ids':[[0,1,2,2],[1,2]],'batch_targets':[[1,2,2,3],[2,3]]},
 'spectral':{'powers':[0,1,2,5,10,20,50],
 'matrices':{'diagonal_decay':[[.8,0],[0,.5]],'jordan_unit':[[1,1],[0,1]],
 'nonnormal_decay':[[.8,4],[0,.8]],'expanding':[[1.15,0],[0,.7]]},
 'vector':[0,1]},
 'new_matrix_histogram':{'matrix':rnd((4,4),.35),'powers':[1,2,5,10,20,50]},
 'cliff':{'initial':.5,'steps':50,'target':.7,'points':[[4.8,-2.4],[5.,-2.5],[5.2,-2.6],[5.,-2.4],[5.,-2.6]],'eta':.05,'clip':1.},
 'clipping':{'gradient':[3.,-4.,.5,-.25],'threshold':2.,'theta':[.2,-.1,.3,.4],'eta':.1},
 'quadratic':{'H':[[5.,2.],[2.,2.]],'linear':[-1.,.5],'theta':[1.5,-1.],'velocity':[.1,-.2],
 'eta':.08,'momentum':.7,'steps':8},
 'adaptive':{'gradients':[[-2.,.5],[1.,-.25],[.5,2.],[-.25,-1.],[.1,0.],[2.,-.5]],
 'theta':[.3,-.2],'eta':.1,'rho':.9,'epsilon':1e-8},
 'gru':{'X':[[.3,-.2],[.1,.5],[-.4,.2]],'h_initial':[.1,-.05],'params':gru_p,'targets':[1,0,2]},
 'scrn':{'X':[[.3,-.2],[.1,.5],[-.4,.2]],'h_initial':[.1,-.05],'s_initial':[.2,-.1],
 'alpha':.95,'params':scrn_p,'targets':[1,0,2]},
 'scrn_adaptive':{'X':[[.3,-.2],[.1,.5],[-.4,.2]],'h_initial':[.1,-.05],'s_initial':[.2,-.1],
 'params':scrn_adapt,'targets':[1,0,2]},
 'irnn':{'X':[[0.,0.],[.2,-.4],[0.,0.],[-.6,.3],[0.,0.]],'h_initial':[.3,.1],
 'Wx':[[1.,.2],[-.1,1.]],'scales':[1.,.01],'b':[0.,0.],'terminal_upstream':[.7,-.2]},
 'adding':{'values':[[.1,.7,.2,.8,.4,.5],[.8,.2,.1,.9,.6,.3],[.4,.3,.8,.2,.7,.1]],
 'masks':[[0,1,0,0,0,1],[1,0,0,0,1,0],[0,0,1,0,0,1]],'constant_prediction':1.,
 'paper_baseline':.1767,'population_mean':1.,'population_variance':'1/6'},
 'regularizer':{'W':[[.8,.3],[-.2,1.1]],'hidden':[.2,-.4],'upstream':[.6,-.8],
 'coefficient':.15,'task_gradient':[[.3,-.2],[.1,.4]],'clip':.5},
 'delayed':{'X':[[1,0,0],[0,1,0],[0,0,0],[0,.2,0],[0,0,1]],
 'h_initial':[.1,.05],'c_initial':[0,0],'s_initial':[0,0],'targets':[0,0,0,0,0],
 'loss_weights':[0,0,0,0,1],'scrn_alpha':.95,'params':six}
}
for p in [added['bidirectional']['forward'],added['bidirectional']['reverse'],added['stacked']['lower'],added['encoder_decoder']['encoder']]:
 for key in ['Wy','by']:p.pop(key)
data={'schema':'rnn-fall-2015.fixed.v1','description':'Original source values and explicitly added complete examples are separate. Float64, column-vector equations; source pages use physical PDF indexing.',
 'original':original,'added':added}
p=LAB/'data.json';p.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(p.as_posix(),p.stat().st_size)
