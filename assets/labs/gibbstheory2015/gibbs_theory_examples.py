"""2015 Gibbs theory: exact kernels, complete proof arithmetic, saved sampling."""
from pathlib import Path
import argparse,json
import numpy as np

STATES=np.array([[0,0],[0,1],[1,0],[1,1]],dtype=int)
LABELS=['00','01','10','11']
DEFAULT_CITY=np.array([[2/3,1/6,1/6],[1/2,0,1/2],[1/2,1/2,0]],float)
DEFAULT_JOINT=np.array([[.4,.1],[.2,.3]],float)
CLASSROOM_COUNTS=np.array([[5915,2025,2060],[6016,2002,1982],[5946,2016,2038]],int)

def native(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,np.generic):return x.item()
 if isinstance(x,dict):return {k:native(v)for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [native(v)for v in x]
 return x

def tv(a,b):return float(np.abs(np.asarray(a)-np.asarray(b)).sum()/2)

def stationary(k):
 n=len(k);a=np.concatenate([k.T-np.eye(n),np.ones((1,n))],axis=0)
 b=np.r_[np.zeros(n),1.]
 return np.linalg.lstsq(a,b,rcond=None)[0]

def laws(k,start,steps):
 mu=np.eye(len(k))[start];out=[mu.copy()]
 for _ in range(steps):mu=mu@k;out.append(mu.copy())
 return np.asarray(out)

def kernels(joint):
 p=np.asarray(joint,float);p=p/p.sum()
 p1=p[1,:]/p.sum(axis=0);p2=p[:,1]/p.sum(axis=1)
 k1=np.zeros((4,4));k2=k1.copy();parallel=k1.copy();greedy=k1.copy()
 for i,(a,b)in enumerate(STATES):
  for j,(c,d)in enumerate(STATES):
   q1=p1[b]if c else 1-p1[b]
   q2=p2[a]if d else 1-p2[a]
   if b==d:k1[i,j]=q1
   if a==c:k2[i,j]=q2
   parallel[i,j]=q1*q2
  c=int(p1[b]>.5);d=int(p2[c]>.5)
  greedy[i,2*c+d]=1.
 return p,p1,p2,k1,k2,k1@k2,parallel,greedy

def markov_sample(k,start,steps,seed,out,name):
 rng=np.random.default_rng(seed);uniforms=rng.random(steps);state=start
 samples=np.empty(steps,dtype=np.int16);trace=[]
 for t,u in enumerate(uniforms):
  before=state;state=int(np.searchsorted(np.cumsum(k[state]),u,side='right'))
  samples[t]=state
  if t<8:trace.append({'step':t+1,'before':before,'u':float(u),'after':state})
 path=out/f'{name}.npz'
 np.savez_compressed(path,uniforms=uniforms,samples=samples,initial=np.array(start))
 counts=np.bincount(samples,minlength=len(k));pi=stationary(k)
 checkpoints=[]
 for n in sorted(set([min(x,steps)for x in [10,100,1000,10000,steps]])):
  c=np.bincount(samples[:n],minlength=len(k));checkpoints.append({'n':n,'counts':c,'frequency':c/n,'tv':tv(c/n,pi)})
 return {'name':name,'initial':start,'seed':seed,'updates':steps,'counting':'one post-transition state per step; initial excluded; no burn-in or thinning','path':path.name,'counts':counts,'frequency':counts/steps,'tv':tv(counts/steps,pi),'first_eight':trace,'checkpoints':checkpoints}

def gibbs_sample(joint,start,steps,seed,out,name):
 p,p1,p2,*_=kernels(joint);rng=np.random.default_rng(seed)
 uniforms=rng.random((steps,2));state=STATES[start].copy()
 samples=np.empty(steps,dtype=np.int16);intermediate=np.empty((steps,2),dtype=np.int16);probabilities=np.empty((steps,2));trace=[]
 for t,(u1,u2)in enumerate(uniforms):
  before=state.copy();probabilities[t,0]=p1[state[1]]
  state[0]=int(u1<probabilities[t,0]);intermediate[t,0]=2*state[0]+state[1]
  probabilities[t,1]=p2[state[0]];state[1]=int(u2<probabilities[t,1]);intermediate[t,1]=2*state[0]+state[1]
  samples[t]=2*state[0]+state[1]
  if t<8:trace.append({'sweep':t+1,'before':before,'uniforms':[u1,u2],'p_one':probabilities[t].copy(),'intermediate_ids':intermediate[t].copy(),'after':state.copy()})
 path=out/f'{name}.npz'
 np.savez_compressed(path,uniforms=uniforms,p_one=probabilities,intermediate=intermediate,samples=samples,initial=np.array(start))
 counts=np.bincount(samples,minlength=4);checkpoints=[]
 for n in sorted(set([min(x,steps)for x in [10,100,1000,10000,steps]])):
  c=np.bincount(samples[:n],minlength=4);checkpoints.append({'n':n,'counts':c,'frequency':c/n,'tv':tv(c/n,p.ravel())})
 return {'name':name,'initial':start,'seed':seed,'sweeps':steps,'coordinate_updates':2*steps,'counting':'one state after coordinate 2 per sweep; initial excluded; no burn-in or thinning','path':path.name,'counts':counts,'frequency':counts/steps,'tv':tv(counts/steps,p.ravel()),'first_eight':trace,'checkpoints':checkpoints}

def evaluate(out,steps=10000,joint=None,slow_eps=(.1,.01,.001),seed_offset=0):
 out=Path(out);out.mkdir(parents=True,exist_ok=True);joint=DEFAULT_JOINT if joint is None else np.asarray(joint,float)
 city=DEFAULT_CITY;city_pi=np.array([.6,.2,.2]);city_laws={str(i):laws(city,i,20)for i in range(3)}
 city_group={'states':['A','B','C'],'transition_rows_current_columns_next':city,'stationary':city_pi,
  'stationary_incoming_terms':city_pi[:,None]*city,'stationary_next':city_pi@city,
  'two_step_kernel':city@city,'two_step_minimum':float((city@city).min()),
  'positive_two_step_mixture_weight':3*float((city@city).min()),
  'laws':city_laws,'tv_laws':{k:[tv(v,city_pi)for v in a]for k,a in city_laws.items()},
  'diary_path':['A','B','C','A','A'],'diary_conditional_probability':float(city[0,1]*city[1,2]*city[2,0]*city[0,0]),
  'classroom_note_counts':CLASSROOM_COUNTS,'classroom_frequencies':CLASSROOM_COUNTS/10000,
  'classroom_tv':[tv(row/10000,city_pi)for row in CLASSROOM_COUNTS],
  'original_note_source':'sources/text/gibbstheory2015-pptx.json slide 4; seeds and day-zero convention unspecified in source',
  'sample_runs':[markov_sample(city,i,steps,seed+seed_offset,out,f'city-start-{i}')for i,seed in enumerate([17,29,41])]}
 p,p1,p2,k1,k2,k,parallel,greedy=kernels(joint);pi=p.ravel()
 manual=[];state=np.array([0,0])
 for t,pair in enumerate([[.25,.65],[.7,.1]]):
  before=state.copy();q1=float(p1[state[1]]);state[0]=int(pair[0]<q1);middle=state.copy();q2=float(p2[state[0]]);state[1]=int(pair[1]<q2)
  manual.append({'sweep':t+1,'before':before,'u':pair,'p_one':[q1,q2],'after_first':middle,'after_second':state.copy()})
 group_gibbs={'joint':p,'states':STATES,'p_z1_one_given_z2':p1,'p_z2_one_given_z1':p2,
  'coordinate_one_kernel':k1,'coordinate_two_kernel':k2,'sweep_kernel':k,'stationary':pi,
  'pi_after_first':pi@k1,'pi_after_second':pi@k2,'pi_after_sweep':pi@k,
  'minimum_sweep_transition':float(k.min()),'manual_two_sweeps':manual,
  'sample_runs':[gibbs_sample(p,start,steps,seed+seed_offset,out,f'gibbs-start-{start}')for start,seed in [(0,53),(3,67)]]}
 destination=3
 contributions=pi*k[:,destination]
 marginal_z2=p.sum(axis=0);after_eliminate_z1=marginal_z2*p1*p2[1]
 group_proof={'destination':[1,1],'contributions_in_state_order':contributions,
  'group_by_old_z2':after_eliminate_z1,'p_z1prime_one_old_z2':marginal_z2*p1,
  'p_z1prime_one':float((marginal_z2*p1).sum()),'final_p_z2prime_one_given_z1prime_one':float(p2[1]),
  'sum':float(contributions.sum()),'target':float(p[1,1]),
  'all_destination_contributions':pi[:,None]*k,'all_destination_sums':pi@k}
 par_pi=stationary(parallel);greedy_laws=pi@greedy
 group_scan={'parallel_old_values_kernel':parallel,'pi_after_parallel':pi@parallel,'parallel_stationary':par_pi,
  'parallel_tv_after_one_from_pi':tv(pi@parallel,pi),'parallel_stationary_tv':tv(par_pi,pi),
  'greedy_kernel':greedy,'pi_after_greedy':greedy_laws,'greedy_tv':tv(greedy_laws,pi),
  'flow_asymmetry_sequential':pi[:,None]*k-(pi[:,None]*k).T,
  'max_sequential_flow_asymmetry':float(np.max(np.abs(pi[:,None]*k-(pi[:,None]*k).T))),
  'random_scan_kernel':(k1+k2)/2,'random_scan_stationary_next':pi@((k1+k2)/2)}
 flip=np.array([[0.,1.],[1.,0.]]);lazy=(np.eye(2)+flip)/2
 group_conditions={'identity_three':np.eye(3),'identity_examples':[[1,0,0],[0,1,0],[0,0,1],[.2,.3,.5]],
  'hard_support_states':[[0,0],[1,1]],'hard_support_pi':[.5,.5],'single_site_hard_kernel':np.eye(2),
  'two_site_block_kernel':np.full((2,2),.5),'periodic_kernel':flip,'periodic_stationary':[.5,.5],
  'periodic_laws':laws(flip,0,8),'periodic_time_average_first_8_post_updates':laws(flip,0,8)[1:].mean(axis=0),
  'lazy_kernel':lazy,'lazy_laws':laws(lazy,0,3)}
 slow=[]
 times=[0,1,2,10,100,1000,10000]
 for j,e in enumerate(slow_eps):
  q=np.array([[(1-e)/2,e/2],[e/2,(1-e)/2]])
  _,_,_,_,_,qk,_,_=kernels(q);exact=[]
  for n in times:
   dist=np.eye(4)[0]@np.linalg.matrix_power(qk,n);closed=(1+e)/2 if n==0 else .5*(1-2*e)**(2*n-1)
   exact.append({'sweeps':n,'distribution':dist,'tv':tv(dist,q.ravel()),'closed_form_tv':closed})
  slow.append({'epsilon':e,'joint':q,'kernel':qk,'minimum_transition':float(qk.min()),'stationary_next':q.ravel()@qk,
   'second_nonzero_eigenvalue':(1-2*e)**2,'exact_from_00':exact,
   'sample_runs':[gibbs_sample(q,start,steps,seed+seed_offset+j*100,out,f'slow-{j}-start-{start}')for start,seed in [(0,71),(3,83)]]})
 result={'config':{'steps':steps,'joint':p,'slow_eps':list(slow_eps),'seed_offset':seed_offset},
  'groups':{'city':city_group,'gibbs':group_gibbs,'proof':group_proof,'scan':group_scan,'conditions':group_conditions,'slow_mixing':slow},
  'simulation_total_updates':3*steps+2*steps*(2+2*len(slow_eps)),
  'status':'computed','source_conventions':{'city_order':'A,B,C','binary_order':'00,01,10,11','city_sampling':'inverse-CDF, half-open intervals; searchsorted right','binary_sampling':'sample one iff u < P(one | current other coordinate)','sweep':'coordinate 1 then coordinate 2, using fresh coordinate 1','stationary_vector':'row vector pi; current rows, destination columns'}}
 result=native(result);(out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n','utf-8')
 return result

def make_figures(result,out):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 out=Path(out);out.mkdir(parents=True,exist_ok=True);g=result['groups'];files=[]
 plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white'})
 def finish(fig,name):
  fig.tight_layout();path=out/name;fig.savefig(path,dpi=150,bbox_inches='tight');plt.close(fig);files.append(path.name)
 city=g['city'];fig,axes=plt.subplots(1,2,figsize=(11,4))
 colors=['#0072B2','#D55E00','#009E73']
 for i,name in enumerate(city['states']):
  a=np.array(city['laws'][str(i)])
  axes[0].plot(range(len(a)),a[:,0],label=f'Start {name}',color=colors[i])
  tvs=np.array(city['tv_laws'][str(i)]);axes[1].semilogy(range(len(tvs)),np.where(tvs>1e-15,tvs,np.nan),label=f'Start {name}',color=colors[i])
 axes[0].axhline(city['stationary'][0],color='black',ls='--',label='Stationary P(A)')
 axes[0].set(xlabel='Transitions',ylabel='P(city A)',title='Exact law at a specified day')
 axes[1].set(xlabel='Transitions',ylabel='Total variation',title='Exact distribution convergence')
 for ax in axes:ax.legend(framealpha=1);ax.grid(alpha=.18)
 finish(fig,'01-city-laws.png')
 fig,axes=plt.subplots(2,3,figsize=(12,7));x=np.arange(3);target=np.array(city['stationary'])
 for i in range(3):
  for row,values,title in [(0,city['classroom_frequencies'][i],f'Lecture notes: start {city["states"][i]}, n=10,000'),(1,city['sample_runs'][i]['frequency'],f'Lab: start {city["states"][i]}, n={city["sample_runs"][i]["updates"]:,}, seed={city["sample_runs"][i]["seed"]}')]:
   ax=axes[row,i];ax.bar(x-.15,values,.3,label='Recorded frequency',color=colors[i]);ax.bar(x+.15,target,.3,label='Exact stationary',color='#777777');ax.set_xticks(x,city['states']);ax.set_ylim(0,max(.65,max(values)*1.12));ax.set_title(title,fontsize=10)
   if i==0:ax.set_ylabel('Frequency');ax.legend(framealpha=1,fontsize=8)
 finish(fig,'02-city-frequencies.png')
 gg=g['gibbs'];fig,axes=plt.subplots(1,3,figsize=(13,4))
 for ax,m,title,labels in [(axes[0],gg['joint'],'Target joint distribution',['0','1']),(axes[1],gg['sweep_kernel'],'One full sequential sweep',LABELS)]:
  a=np.array(m);ax.imshow(a,cmap='Blues',vmin=0,vmax=max(.5,a.max()))
  ax.set_xticks(range(len(a)),labels);ax.set_yticks(range(len(a)),labels);ax.set_title(title)
  for i in range(len(a)):
   for j in range(len(a)):ax.text(j,i,f'{a[i,j]:.3f}',ha='center',va='center',color='white'if a[i,j]>.35 else'black')
 axes[0].set(xlabel='z2',ylabel='z1');axes[1].set(xlabel='New state',ylabel='Old state')
 data=[gg['stationary'],g['scan']['pi_after_parallel'],g['scan']['pi_after_greedy']]
 for j,(a,label)in enumerate(zip(data,['Target = after sequential','All old values','Conditional mode'])):axes[2].bar(np.arange(4)+(j-1)*.25,a,.25,label=label)
 axes[2].set_xticks(range(4),LABELS);axes[2].set(ylabel='Probability',title='Start at target; apply one sweep')
 axes[2].legend(fontsize=8,framealpha=1)
 finish(fig,'03-gibbs-kernels.png')
 pr=g['proof'];fig,axes=plt.subplots(1,3,figsize=(11,4))
 for ax,val,names,title in [(axes[0],pr['contributions_in_state_order'],LABELS,'Four old states contribute'),(axes[1],pr['group_by_old_z2'],['old z2=0','old z2=1'],'Sum out old z1 first'),(axes[2],[pr['sum'],pr['target']],['Summed inflow','Target P(11)'],'Then sum out old z2')]:
  ax.bar(range(len(val)),val,color=colors[:len(val)]if len(val)<=3 else colors+[ '#CC79A7'])
  ax.set_xticks(range(len(val)),names,rotation=15);ax.set_title(title);ax.set_ylim(0,max(val)*1.3)
  for i,v in enumerate(val):ax.text(i,v,f'{v:.4g}',ha='center',va='bottom')
 axes[0].set_ylabel('Probability mass')
 finish(fig,'04-proof-regrouping.png')
 fig,axes=plt.subplots(1,3,figsize=(12,4.8))
 cond=g['conditions'];a=np.array(cond['periodic_laws']);b=np.array(cond['lazy_laws'])
 axes[0].plot(range(len(a)),a[:,0],'o-',label='Always switch');axes[0].plot(range(len(b)),b[:,0],'s-',label='Stay with probability 1/2')
 axes[0].axhline(.5,color='black',ls='--');axes[0].set(xlabel='Transitions',ylabel='P(state 0)',title='A unique stationary distribution\nwith a periodic path')
 axes[0].legend(fontsize=8,framealpha=1,loc='upper center',bbox_to_anchor=(.5,-.30))
 times=np.arange(1,10001)
 for item in g['slow_mixing']:
  e=item['epsilon'];vals=.5*np.power(1-2*e,2*times-1)
  axes[1].loglog(times,np.where(vals>1e-14,vals,np.nan),label=f'epsilon={e:g}')
  axes[2].bar(str(e),float(item['exact_from_00'][4]['tv']))
 axes[1].set(xlabel='Full sweeps',ylabel='Exact total variation',title='Positive transitions; different speeds');axes[1].legend(framealpha=1,fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.30))
 axes[2].set(xlabel='epsilon',ylabel='Exact total variation',title='After 100 full sweeps')
 finish(fig,'05-conditions-and-speed.png')
 fig,axes=plt.subplots(2,1,figsize=(12,6))
 item=g['slow_mixing'][-1]
 for ax,run in zip(axes,item['sample_runs']):
  a=np.load(Path(out).parent/run['path']);n=min(len(a['samples']),1000);ax.step(np.arange(1,n+1),a['samples'][:n],where='post',lw=.7)
  ax.set_yticks(range(4),LABELS);ax.set(xlabel='Full sweeps',ylabel='Saved state',title=f'epsilon={item["epsilon"]:g}; start={LABELS[run["initial"]]}; seed={run["seed"]}; first {n:,} sweeps')
 finish(fig,'06-saved-trajectories.png')
 return files

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--out',default='assets/labs/gibbstheory2015');ap.add_argument('--steps',type=int,default=10000);ap.add_argument('--seed-offset',type=int,default=0);args=ap.parse_args()
 r=evaluate(args.out,steps=args.steps,seed_offset=args.seed_offset);figures=make_figures(r,Path(args.out)/'figures')
 print(json.dumps({'groups':list(r['groups']),'coordinate_or_city_updates':r['simulation_total_updates'],'city_counts':[x['counts']for x in r['groups']['city']['sample_runs']],'gibbs_counts':[x['counts']for x in r['groups']['gibbs']['sample_runs']],'figures':figures}),flush=True)
