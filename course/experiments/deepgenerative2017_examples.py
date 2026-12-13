"""Deterministic worked examples accompanying the complete Spring 2017 lecture."""
from pathlib import Path
import math,itertools,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/output/deepgenerative2017'
def softmax(a):
 a=np.asarray(a,dtype=float);e=np.exp(a-a.max());return e/e.sum()
def kl(p,q):
 return float(sum(x*math.log(x/y) for x,y in zip(p,q) if x))
def js(p,q):
 m=(np.asarray(p)+np.asarray(q))/2;return .5*kl(p,m)+.5*kl(q,m)
def fd(fun,x,h=1e-5):
 g=[]
 for i in range(len(x)):
  d=np.zeros_like(x);d[i]=h;g.append(float((fun(x+d)-fun(x-d))/(2*h)))
 return g
def numeric():
 g={}
 init=[.6,.4];trans=np.array([[.5,.5],[.01,.99]])
 paths=[]
 for seq in itertools.product(range(2),repeat=3):
  prob=init[seq[0]]*trans[seq[0],seq[1]]*trans[seq[1],seq[2]]
  paths.append({'sequence':list(seq),'probability':float(prob),'nll':float(-math.log(prob))})
 g['autoregressive']={'initial':init,'transition':trans.tolist(),'paths':paths,'sum':sum(p['probability'] for p in paths),'mode':max(paths,key=lambda x:x['probability']),'greedy_ties_choose_zero':[0,0,0],'greedy_probability':.15,'prefix_one_probability':.4,'prefix_one_remaining_steps':2}
 probs=np.array([.6,.3,.1]);temps={}
 for t in [.5,1.,2.]:temps[str(t)]=softmax(np.log(probs)/t).tolist()
 g['sampling']={'probabilities':probs.tolist(),'temperature':temps,'argmax_then_replace10_uniform_other':[.9,.05,.05],'expected_nonargmax_model_sampling':.4,'expected_nonargmax_replacement':.1}
 mu=np.array([.5,-.25]);ell=np.log([.25,4.]);eps=np.array([2.,-.5]);W=np.array([[.3,-.2],[.1,.4]]);b=np.array([.05,-.1]);x=np.array([.7,-.3])
 theta=np.r_[mu,ell,W.ravel(),b]
 def calc(th):
  m,l,w,bb=th[:2],th[2:4],th[4:8].reshape(2,2),th[8:]
  sig=np.exp(l/2);z=m+sig*eps;y=w@z+bb;err=y-x
  rec=.5*(err@err)+len(x)*.5*math.log(2*math.pi)
  k=.5*np.sum(m*m+np.exp(l)-1-l)
  return rec+k,z,y,rec,k
 loss,z,y,rec,k=calc(theta);gz=W.T@(y-x)
 grad=np.r_[gz+mu,gz*eps*np.exp(ell/2)*.5+.5*(np.exp(ell)-1),np.outer(y-x,z).ravel(),y-x]
 g['vae_sample_gradient']={'parameter_order':['mu0','mu1','ell0','ell1','W00','W01','W10','W11','b0','b1'],'parameters':theta.tolist(),'epsilon':eps.tolist(),'target':x.tolist(),'standard_deviation':np.exp(ell/2).tolist(),'z':z.tolist(),'decoder_mean':y.tolist(),'gaussian_nll_identity_covariance':rec,'kl':k,'loss':loss,'analytic_gradient':grad.tolist(),'central_difference':fd(lambda th:calc(th)[0],theta),'learning_rate':.05,'updated_parameters':(theta-.05*grad).tolist(),'updated_loss':calc(theta-.05*grad)[0],'wrong_logvariance_used_as_logsd_z':(mu+np.exp(ell)*eps).tolist()}
 def elbo(c,q):
  prior=np.array([.5,.5]);c=np.array(c);q=np.array(q);joint=prior*c;ev=joint.sum();posterior=joint/ev
  lower=float(np.sum(q*np.log(joint/q)))
  return {'decoder_p_x_given_z':c.tolist(),'prior':prior.tolist(),'q':q.tolist(),'p_x':float(ev),'log_p_x':float(np.log(ev)),'posterior':posterior.tolist(),'elbo':lower,'posterior_kl':kl(q,posterior),'prior_kl':kl(q,prior),'expected_log_likelihood':float(np.sum(q*np.log(c)))}
 g['elbo_tightness']={'restricted_before':elbo([.9,.1],[.5,.5]),'restricted_after':elbo([.6,.3],[.5,.5]),'exact_q_before':elbo([.9,.1],[.9,.1]),'frozen_exact_q_after_decoder_update':elbo([.95,.2],[.9,.1]),'refitted_q_after':elbo([.95,.2],[.95/1.15,.2/1.15])}
 target=np.array([[1,1,1,1],[0,0,1,0],[0,1,0,0],[1,0,0,0]],dtype=float)
 extension=target.copy();extension[3,1]=1
 isolated=target.copy();isolated[3,3]=1
 g['pixel_structure']={'target':target.tolist(),'stroke_extension':extension.tolist(),'isolated_dot':isolated.tolist(),'sum_square_error_extension':float(((extension-target)**2).sum()),'sum_square_error_isolated':float(((isolated-target)**2).sum()),'pixel_mean':((extension+isolated)/2).tolist(),'mean_expected_sum_square_error':float((((extension-isolated)/2)**2).sum())}
 p=np.array([.5,.3,.2]);q=np.array([.2,.5,.3]);d=p/(p+q)
 value=float(np.sum(p*np.log(d)+q*np.log(1-d)))
 rho=.8;dr=rho*p/(rho*p+(1-rho)*q)
 g['optimal_discriminator']={'p':p.tolist(),'q':q.tolist(),'balanced_D':d.tolist(),'value_sum_expectations':value,'JS':js(p,q),'minus_log4_plus_2JS':-math.log(4)+2*js(p,q),'balanced_mean_BCE':-value/2,'optimal_accuracy':float(.5*np.maximum(p,q).sum()),'real_prior':rho,'unequal_prior_D':dr.tolist(),'equal_distributions_D_with_prior':rho}
 z0=2.;th=.25;w=1.5;bias=math.log(.13/.87)-w*z0*th
 def D(t):return 1/(1+math.exp(-(w*z0*t+bias)))
 d0=D(th);gns=z0*w*(d0-1);gs=-z0*w*d0;lr=.05
 g['generator_update']={'z':z0,'theta':th,'D_weight':w,'D_bias':bias,'D_before':d0,'non_saturating_loss':-math.log(d0),'non_saturating_gradient':gns,'saturating_loss':math.log(1-d0),'saturating_gradient':gs,'learning_rate':lr,'non_saturating_theta_after':th-lr*gns,'saturating_theta_after':th-lr*gs,'D_after_non_saturating':D(th-lr*gns),'D_after_saturating':D(th-lr*gs),'finite_difference_non_saturating':fd(lambda t:-math.log(D(t[0])),np.array([th]))[0],'D_parameters_frozen':[w,bias]}
 shifts=[2.,1.,.5,.1,.01,0.]
 g['parallel_lines']={'uniform_y_support':[0,1],'p_x_coordinate':0,'rows':[{'q_x_coordinate':s,'JS':math.log(2) if s else 0.,'W1':abs(s),'critic_real_mean':0.,'critic_fake_mean':-s,'critic_gap':s} for s in shifts],'critic':'f(x,y)=-x; Lipschitz constant 1 under Euclidean distance','step_from_2_eta_point2':1.8,'unconstrained_critic_scale10_gap_at_shift2':20.}
 a=np.array([1.,0.]);b2=np.array([0.,1.]);long=np.array([[1.,2.],[2.,2.],[3.,2.]]);short=np.array([[0.,-1.],[1.,-1.],[2.,-1.]])
 direction=long.mean(0)-short.mean(0)
 g['latent_movement']={'endpoints':[a.tolist(),b2.tolist()],'rows':[{'alpha':t,'z':((1-t)*a+t*b2).tolist(),'squared_norm':float(np.sum(((1-t)*a+t*b2)**2))} for t in [0,.25,.5,.75,1]],'independent_normal_dim10_endpoint_expected_norm_squared':10.,'independent_normal_dim10_midpoint_expected_norm_squared':5.,'long_codes':long.tolist(),'short_codes':short.tolist(),'long_minus_short_direction':direction.tolist(),'base':[.2,-.3],'base_plus_direction':(np.array([.2,-.3])+direction).tolist(),'base_plus_half_direction':(np.array([.2,-.3])+.5*direction).tolist()}
 pj=np.array([.5,0,0,.5]);qj=np.full(4,.25);dj=pj/(pj+qj)
 g['conditional_matching']={'pair_order':[[0,0],[0,1],[1,0],[1,1]],'real_joint':pj.tolist(),'ignores_condition_joint':qj.tolist(),'real_image_marginal':[.5,.5],'generator_image_marginal':[.5,.5],'D_optimal_joint':dj.tolist(),'JS_joint':js(pj,qj),'JS_image_marginal':0.,'optimal_joint_accuracy':float(.5*np.maximum(pj,qj).sum()),'condition_match_rate':.5}
 mappings=[]
 for perm in itertools.permutations([10,20,30]):
  forward=dict(zip([1,2,3],perm));inverse={v:k for k,v in forward.items()}
  mappings.append({'forward':[forward[i] for i in [1,2,3]],'inverse':[inverse[i] for i in [10,20,30]],'x_cycle_error':sum(abs(inverse[forward[i]]-i) for i in [1,2,3])/3,'y_cycle_error':sum(abs(forward[inverse[i]]-i) for i in [10,20,30])/3,'target_marginal':[1/3]*3})
 g['cycle_permutations']={'source':[1,2,3],'target':[10,20,30],'mappings':mappings,'bijections':len(mappings),'all_marginals_exact':True}
 offsets={0};layers=[]
 for dilation in [1,2,4]:
  offsets=offsets|{i+dilation for i in offsets};layers.append({'dilation':dilation,'past_offsets':sorted(offsets),'receptive_field_size':len(offsets)})
 g['causal_receptive_field']={'kernel_width':2,'layers':layers,'next_sample_target_offset':1,'samples_per_second':[8000,16000],'one_second_required_outputs':[8000,16000]}
 prior=np.array([.2,.5,.3]);mean=np.array([-2.,0.,2.]);sd=np.array([.5,1.,.5]);obs=1.5
 density=np.exp(-.5*((obs-mean)/sd)**2)/(np.sqrt(2*np.pi)*sd);joint=prior*density
 g['gaussian_mixture']={'weights':prior.tolist(),'means':mean.tolist(),'standard_deviations':sd.tolist(),'observed_x':obs,'component_density':density.tolist(),'weighted_density':joint.tolist(),'mixture_density':float(joint.sum()),'component_posterior':(joint/joint.sum()).tolist(),'mixture_mean':float(prior@mean),'mixture_variance':float(prior@(sd*sd+mean*mean)-(prior@mean)**2)}
 logits=np.array([-1.,0.,1.]);cw=np.array([.2,.5,1.1]);sp=softmax(logits);reward=float(cw@sp);grad=sp*(reward-cw)
 g['softmax_critic']={'logits':logits.tolist(),'critic_weights':cw.tolist(),'soft_probabilities':sp.tolist(),'soft_critic_score':reward,'generator_loss':-reward,'gradient':grad.tolist(),'central_difference':fd(lambda l:-cw@softmax(l),logits),'hard_argmax':int(np.argmax(logits)),'hard_critic_score':float(cw[np.argmax(logits)]),'hard_central_difference':fd(lambda l:-cw[np.argmax(l)],logits),'gradient_sum':float(grad.sum())}
 return g
def main():
 OUT.mkdir(parents=True,exist_ok=True);g=numeric()
 (OUT/'numeric.json').write_text(json.dumps({'groups':g,'count':len(g),'provenance':'Lecture-linked original worked examples; parameters fixed in experiments/deepgenerative2017_examples.py; all logs natural unless labeled bits.'},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 for k,v in g.items():print(k,json.dumps(v,ensure_ascii=False))
if __name__=='__main__':main()
