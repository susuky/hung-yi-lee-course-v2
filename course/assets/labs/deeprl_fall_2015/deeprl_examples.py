"""逐步可重算的2015秋Deep RL算例。所有輸入與來源列於data.json。"""
from pathlib import Path
import copy, itertools, json, math
import numpy as np

HERE=Path(__file__).resolve().parent

def clean(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    if isinstance(x,dict): return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [clean(v) for v in x]
    return x

def softmax(z):
    z=np.asarray(z,dtype=float); e=np.exp(z-z.max(axis=-1,keepdims=True))
    return e/e.sum(axis=-1,keepdims=True)

def entropy(p):
    p=np.asarray(p,dtype=float); q=p[p>0]
    return float(-np.sum(q*np.log(q)))

def arrdict(d): return {k:np.asarray(v,dtype=float) for k,v in d.items()}
def add_update(w,g,rate): return {k:w[k]-rate*g[k] for k in w}
def copy_weights(w): return {k:v.copy() for k,v in w.items()}

def q_from_v(m,v,gamma):
    return [[sum(p*(r+gamma*v[t]) for p,t,r in branches) for branches in state] for state in m['branches']]

def policy_value(m,probs,gamma):
    n=len(m['states']); P=np.zeros((n,n)); r=np.zeros(n)
    for s,state in enumerate(m['branches']):
        for a,branches in enumerate(state):
            for p,t,reward in branches:
                P[s,t]+=probs[s][a]*p
                r[s]+=probs[s][a]*p*reward
    v=np.linalg.solve(np.eye(n)-gamma*P,r)
    return dict(P=P,rewards=r,V=v,Q=q_from_v(m,v,gamma))

def solve_mdp(m,gamma):
    n=len(m['states']); uniform=[[1/len(a)]*len(a) if a else [] for a in m['actions']]
    policy_rows=[]
    for actions in itertools.product(*[range(len(a)) if a else [-1] for a in m['actions']]):
        probs=[[float(a==pick) for a in range(len(m['actions'][s]))] for s,pick in enumerate(actions)]
        r=policy_value(m,probs,gamma)
        policy_rows.append(dict(actions=actions,V=r['V'],Q=r['Q']))
    v=np.zeros(n); trace=[dict(iteration=0,V=v.copy(),Q=q_from_v(m,v,gamma),max_change=0.)]
    for step in range(1,10001):
        q=q_from_v(m,v,gamma); nv=np.array([max(row) if row else 0. for row in q])
        change=float(np.max(np.abs(nv-v)));v=nv
        trace.append(dict(iteration=step,V=v.copy(),Q=q_from_v(m,v,gamma),max_change=change))
        if change<1e-13: break
    q=q_from_v(m,v,gamma); greedy=[int(np.argmax(row)) if row else -1 for row in q]
    exact=policy_value(m,[[float(a==greedy[s]) for a in range(len(acts))] for s,acts in enumerate(m['actions'])],gamma)
    contributions=[]
    for s,state in enumerate(m['branches']):
        for a,branches in enumerate(state):
            for p,t,r in branches:
                contributions.append(dict(state=s,action=a,next_state=t,probability=p,reward=r,next_value=exact['V'][t],term=p*(r+gamma*exact['V'][t])))
    return dict(inputs=m,gamma=gamma,uniform=policy_value(m,uniform,gamma),all_deterministic_policies=policy_rows,value_iteration=trace,optimal=exact,greedy=greedy,branch_contributions=contributions)

def student_chain(d):
    P=np.array(d['P']);initial=np.array(d['initial_distribution']);dist=initial.copy();rows=[]
    for k in range(11):
        rows.append(dict(step=k,distribution=dist.copy(),sleep_probability=dist[-1]))
        dist=dist@P
    transient=P[:-1,:-1];fundamental=np.linalg.solve(np.eye(6)-transient,np.eye(6))
    return dict(inputs=d,distributions=rows,transient_fundamental_matrix=fundamental,expected_steps_to_sleep=fundamental@np.ones(6))

def student_mrp(d,gamma):
    P=np.array(d['P']);r=np.array(d['state_rewards'],float);n=len(r)
    v=np.zeros(n);v[:-1]=np.linalg.solve(np.eye(n-1)-gamma*P[:-1,:-1],r[:-1])
    v1=np.zeros(n);v1[:-1]=np.linalg.solve(np.eye(n-1)-P[:-1,:-1],r[:-1])
    x=np.zeros(n);trace=[x.copy()]
    for _ in range(15): x=r+gamma*P@x;trace.append(x.copy())
    return dict(gamma=gamma,P=P,rewards=r,V=v,V_gamma1=v1,iterates=trace,bellman_residual=v-r-gamma*P@v)

def mc_td(d,gamma,alpha):
    rewards=np.array(d['state_rewards']);mc=np.zeros(7);td=np.zeros(7);out=[]
    for number,path in enumerate(d['episodes']):
        rr=rewards[path[:-1]];returns=np.zeros(len(rr));g=0.
        for t in range(len(rr)-1,-1,-1):g=float(rr[t]+gamma*g);returns[t]=g
        mcrows=[];tdrows=[];seen=set()
        for t,s in enumerate(path[:-1]):
            if s not in seen:
                old=mc[s];mc[s]+=alpha*(returns[t]-old)
                mcrows.append(dict(time=t,state=s,return_value=returns[t],before=old,after=mc[s],V=mc.copy()))
                seen.add(s)
            sn=path[t+1];old=td[s];target=rr[t]+gamma*td[sn];td[s]+=alpha*(target-old)
            tdrows.append(dict(time=t,state=s,next_state=sn,reward=rr[t],target=target,before=old,after=td[s],V=td.copy()))
        out.append(dict(episode=number,path=path,rewards=rr,returns=returns,first_visit_mc=mcrows,td0=tdrows))
    return dict(gamma=gamma,alpha=alpha,episodes=out,final_mc=mc,final_td=td)

def prioritized(m,gamma):
    # Moore–Atkeson predecessor-pair priority p*Delta; gamma belongs to the Bellman backup.
    n=len(m['states']);pred=[[]for _ in range(n)]
    for s,state in enumerate(m['branches']):
        for a,branches in enumerate(state):
            for p,t,r in branches:
                if p>0:pred[t].append(dict(state=s,action=a,probability=p))
    v=np.zeros(n);priority=np.zeros(n);priority[3]=10.
    trace=[]
    for step in range(100):
        if priority.max()<=1e-12:break
        before=priority.copy();s=int(np.argmax(priority));priority[s]=0
        old=v[s];q=q_from_v(m,v,gamma)[s];v[s]=max(q) if q else 0.;delta=abs(v[s]-old)
        promotions=[]
        for item in pred[s]:
            source=item['state'];new=item['probability']*delta
            priority[source]=max(priority[source],new)
            promotions.append(dict(**item,delta=delta,candidate_priority=new))
        trace.append(dict(step=step,state=s,queue_before=before,old_value=old,action_values=q,new_value=v[s],delta=delta,promotions=promotions,queue_after=priority.copy(),V=v.copy()))
    return dict(inputs=m,gamma=gamma,initial_priority=[0,0,0,10,0],priority_rule="p(predecessor->updated_state | action)*abs(Delta V), no gamma",predecessors=pred,events=trace,final_V=v)

def sarsa_q(d,gamma):
    q=np.array(d['next_q']);sarsa=d['reward']+gamma*q[d['next_behavior_action']];ql=d['reward']+gamma*q.max()
    return dict(inputs=d,gamma=gamma,sarsa_target=sarsa,q_target=ql,sarsa_after=d['current_q']+d['alpha']*(sarsa-d['current_q']),q_after=d['current_q']+d['alpha']*(ql-d['current_q']))

def replay_target_huber(d):
    buf=[];events=[]
    for identifier in d['transition_ids']:
        buf.append(identifier);removed=buf.pop(0) if len(buf)>d['capacity'] else None
        events.append(dict(inserted=identifier,removed=removed,buffer=buf.copy()))
    sampled=[buf[i]for i in d['sample_indices']]
    errors=np.array(d['td_errors']);k=d['huber_kappa'];huber=np.where(abs(errors)<=k,.5*errors**2,k*(abs(errors)-.5*k))
    target=np.array(d['online_weights_by_update'][0]);copies=[]
    for i,w in enumerate(d['online_weights_by_update']):
        copied=i%d['hard_copy_period']==0
        if copied:target=np.array(w)
        copies.append(dict(update=i,online=w,target=target.copy(),copied=copied))
    return dict(inputs=d,buffer_events=events,sampled=sampled,errors_y_minus_q=errors,half_squared_loss=.5*errors**2,huber_loss=huber,gradient_wrt_q=-np.clip(errors,-k,k),clipped_rewards=np.sign(d['raw_rewards']),hard_target_events=copies)

def layer_counts(channels,hidden,actions=18):
    size=84;cin=4;rows=[];total=0
    for out,k,s in zip(channels,[8,4,3],[4,2,1]):
        size=(size-k)//s+1;count=k*k*cin*out+out
        rows.append(dict(type='conv',input_channels=cin,output_channels=out,kernel=k,stride=s,spatial=size,parameters=count));total+=count;cin=out
    count=size*size*cin*hidden+hidden;rows.append(dict(type='dense',input_units=size*size*cin,output_units=hidden,parameters=count));total+=count
    count=hidden*actions+actions;rows.append(dict(type='output',input_units=hidden,output_units=actions,parameters=count));total+=count
    return dict(layers=rows,total=total)

def dqn2013_counts(actions):
    conv1=8*8*4*16+16;conv2=4*4*16*32+32;dense=9*9*32*256+256;out=256*actions+actions
    return dict(input=[84,84,4],layers=[dict(type="conv",kernel=8,stride=4,channels=16,spatial=20,parameters=conv1),dict(type="conv",kernel=4,stride=2,channels=32,spatial=9,parameters=conv2),dict(type="dense",input_units=2592,output_units=256,parameters=dense),dict(type="output",input_units=256,output_units=actions,parameters=out)],total=conv1+conv2+dense+out)

def image_architecture():
    raw=np.zeros((5,4,4,3),dtype=int)
    for t in range(5):
        raw[t,3,:,:]=[80,80,80]
        raw[t,t%3,(t+1)%4,:]=[250,100,20]
        if t%2==0:raw[t,0,0,:]=[100,200,50]
    pair_max=np.maximum(raw[1:],raw[:-1]);Y=pair_max@np.array([.299,.587,.114])
    stack=Y.transpose(1,2,0)/255
    return dict(origin='教學4x4 RGB輸入；正式Nature流程另外列84x84x4。',raw_frames=raw,pairwise_rgb_max=pair_max,luma_coefficients=[.299,.587,.114],luma_frames=Y,stack_4_channels=stack,dqn2013_18=dqn2013_counts(18),dqn2013_4=dqn2013_counts(4),nature_18=layer_counts([32,64,64],512,18),nature_4=layer_counts([32,64,64],512,4),distill_net1=layer_counts([16,32,32],256,18),distill_net2=layer_counts([16,16,16],128,18),distill_net3=layer_counts([16,16,16],64,18))

def mlp_forward(X,w,hidden='relu',output='linear'):
    X=np.asarray(X,float);z=X@w['W1']+w['b1'];h=np.maximum(z,0) if hidden=='relu' else np.tanh(z)
    q=h@w['W2']+w['b2'];y=np.tanh(q) if output=='tanh' else q
    return dict(X=X,z=z,h=h,q=q,y=y)

def mlp_backward(cache,w,dy,hidden='relu',output='linear'):
    dq=dy*(1-cache['y']**2) if output=='tanh' else dy
    dh=dq@w['W2'].T
    dz=dh*(cache['z']>0) if hidden=='relu' else dh*(1-cache['h']**2)
    g=dict(W1=cache['X'].T@dz,b1=dz.sum(axis=0),W2=cache['h'].T@dq,b2=dq.sum(axis=0))
    return g,dict(dy=dy,dq=dq,dh=dh,dz=dz,dX=dz@w['W1'].T)

def tiny_dqn(d,gamma,lr):
    w=arrdict(d['weights']);target=arrdict(d['target']);X=np.array(d['X']);actions=np.array(d['actions']);n=len(X)
    next_c=mlp_forward(d['next_X'],target);bootstrap=next_c['y'].max(axis=1)
    y=np.array(d['rewards'])+gamma*(1-np.array(d['done'],int))*bootstrap
    c=mlp_forward(X,w);pred=c['y'][np.arange(n),actions];err=pred-y;dy=np.zeros_like(c['y']);dy[np.arange(n),actions]=err/n
    g,b=mlp_backward(c,w,dy);new=add_update(w,g,lr);after=mlp_forward(X,new);afterpred=after['y'][np.arange(n),actions]
    return dict(inputs=d,gamma=gamma,learning_rate=lr,parameter_order=list(w),parameter_count=sum(v.size for v in w.values()),target_forward=next_c,bootstrap=bootstrap,targets=y,forward=c,selected_q=pred,errors_q_minus_y=err,loss=float(np.mean(.5*err**2)),backward=b,gradients=g,updated_weights=new,after_forward=after,after_loss=float(np.mean(.5*(afterpred-y)**2)),target_frozen=target)

def target_variance(d):
    p=np.array(d['probabilities']);y=np.array(d['targets']);q=d['q'];mu=float(p@y);var=float(p@((y-mu)**2))
    return dict(inputs=d,mean=mu,variance=var,sample_mse=float(p@((y-q)**2)),mean_target_mse=(mu-q)**2,gradient_sample_mse=2*(q-mu),gradient_half_mse=q-mu)

def double_dqn(d,gamma):
    online=np.array(d['online_next_q']);target=np.array(d['target_next_q']);pick=int(online.argmax());m=d['actions']
    errors=np.array(list(itertools.product(d['error_values'],repeat=m)),float)
    single=[];double=[]
    for i,e in enumerate(errors):
        a=int(e.argmax());single.append(dict(index=i,error=e,selected_action=a,max_error=e[a]))
        for j,second in enumerate(errors):
            double.append(dict(selection_index=i,evaluation_index=j,selected_action=a,selected_evaluation=second[a]))
    e=np.array(d['theorem_errors']);C=float(np.mean(e**2))
    return dict(inputs=d,gamma=gamma,online_argmax=pick,dqn_target=d['reward']+gamma*target.max(),double_target=d['reward']+gamma*target[pick],single_enumeration=single,double_enumeration=double,expected_single_error=float(np.mean([r['max_error']for r in single])),expected_double_error=float(np.mean([r['selected_evaluation']for r in double])),uniform_error_expected_max=[dict(actions=k,expected=(k-1)/(k+1))for k in [1,2,3,5,10]],theorem=dict(errors=e,mean=float(e.mean()),mse=C,lower_bound=math.sqrt(C/(len(e)-1)),actual_max=float(e.max())))

def gorila(d):
    theta=d['theta_initial'];lr=d['learning_rate'];rows=[]
    for x in d['workers']:
        q=theta*x['x'];g=(q-x['y'])*x['x'];rows.append(dict(**x,read_theta=theta,q=q,gradient=g))
    sync=theta-lr*np.mean([r['gradient']for r in rows]);stale=theta;events=[]
    for row in rows:
        before=stale;stale-=lr*row['gradient'];fresh=(before*row['x']-row['y'])*row['x']
        events.append(dict(worker=row['id'],before=before,stale_gradient=row['gradient'],fresh_gradient_at_apply=fresh,after=stale))
    return dict(inputs=d,workers=rows,synchronous_average_update=sync,asynchronous_stale_events=events,total_local_replay_frames=d['bundles']*d['replay_frames_each'],global_sync_example=[dict(server_updates=n,copies_target=n%d['target_global_update_period']==0)for n in [59999,60000,60001,120000]])

def actor_critic(d,gamma,actor_lr,critic_lr,tau):
    actor=arrdict(d['actor']);critic=arrdict(d['critic'])
    ta=arrdict(d['target_actor']);tc=arrdict(d['target_critic'])
    S=np.array(d['states']);SN=np.array(d['next_states']);n=len(S)
    target_action=mlp_forward(SN,ta,'tanh','tanh')
    target_input=np.column_stack([SN,target_action['y'][:,0]])
    target_q=mlp_forward(target_input,tc)
    y=np.array(d['rewards'])+gamma*(1-np.array(d['done'],int))*target_q['y'][:,0]
    ci=np.column_stack([S,d['actions']]);cf=mlp_forward(ci,critic)
    err=cf['y'][:,0]-y;cg,cb=mlp_backward(cf,critic,err[:,None]/n)
    cn=add_update(critic,cg,critic_lr);cf_after=mlp_forward(ci,cn)
    af=mlp_forward(S,actor,'tanh','tanh');actor_ci=np.column_stack([S,af['y'][:,0]])
    ac=mlp_forward(actor_ci,cn);_,acback=mlp_backward(ac,cn,np.ones((n,1))/n)
    da=acback['dX'][:,-1:];ag,ab=mlp_backward(af,actor,da,'tanh','tanh')
    an=add_update(actor,ag,-actor_lr)
    an_f=mlp_forward(S,an,'tanh','tanh');an_q=mlp_forward(np.column_stack([S,an_f['y'][:,0]]),cn)
    tan={k:(1-tau)*ta[k]+tau*an[k]for k in ta}
    tcn={k:(1-tau)*tc[k]+tau*cn[k]for k in tc}
    return dict(inputs=d,gamma=gamma,actor_lr=actor_lr,critic_lr=critic_lr,target_tau=tau,actor_parameter_count=sum(x.size for x in actor.values()),critic_parameter_count=sum(x.size for x in critic.values()),target_actor_forward=target_action,target_critic_forward=target_q,targets=y,critic_forward=cf,critic_errors=err,critic_loss=float(np.mean(.5*err**2)),critic_backward=cb,critic_gradients=cg,critic_after=cn,critic_after_loss=float(np.mean(.5*(cf_after['y'][:,0]-y)**2)),actor_forward=af,critic_for_actor=ac,critic_input_backward=acback,actor_action_gradient=da,actor_backward=ab,actor_gradient_of_J=ag,actor_after=an,actor_J_before=float(ac['y'].mean()),actor_J_after=float(an_q['y'].mean()),soft_target_actor=tan,soft_target_critic=tcn)

def ou_process(d,theta,sigma):
    x=d['initial'];rows=[]
    for i,z in enumerate(d['normal_draws']):
        drift=theta*(d['mu']-x)*d['dt'];noise=sigma*math.sqrt(d['dt'])*z
        new=x+drift+noise;rows.append(dict(step=i,before=x,normal_draw=z,drift=drift,noise=noise,after=new));x=new
    return dict(inputs=d,theta=theta,sigma=sigma,steps=rows)

def dueling(d,lr):
    V=d['V'];A=np.array(d['A']);n=len(A);Q=V+A-A.mean();error=Q[d['action']]-d['target']
    jacobian=np.column_stack([np.ones(n),np.eye(n)-np.ones((n,n))/n])
    grad=error*jacobian[d['action']];nv=V-lr*grad[0];na=A-lr*grad[1:];nq=nv+na-na.mean()
    return dict(inputs=d,learning_rate=lr,raw_advantage_mean=float(A.mean()),centered_advantage=A-A.mean(),Q=Q,V_equals_uniform_Q_mean=float(Q.mean()),jacobian_Q_wrt_V_A=jacobian,half_squared_loss=.5*error**2,gradient_V_A=grad,advantage_gradient_sum=float(grad[1:].sum()),after_V=nv,after_A=na,after_Q=nq,after_loss=.5*(nq[d['action']]-d['target'])**2,Q_after_common_A_shift=V+(A+d['common_shift'])-(A+d['common_shift']).mean())

def distill(d,tau,lr):
    teacher=np.array(d['teacher_q']);student=np.array(d['student_logits']);p=softmax(student)
    target=softmax(teacher/tau);a=int(teacher.argmax());one=np.eye(len(p))[a]
    kl=float(np.sum(target*np.log(target/p)));nll=float(-np.log(p[a]));mse=float(np.sum((student-teacher)**2))
    gradients=dict(KL=p-target,NLL=p-one,MSE=2*(student-teacher));updates={}
    for key,g in gradients.items():
        new=student-lr*g;prob=softmax(new)
        updates[key]=dict(logits=new,probabilities=prob,KL=float(np.sum(target*np.log(target/prob))),NLL=float(-np.log(prob[a])),MSE=float(np.sum((new-teacher)**2)))
    return dict(inputs=d,tau=tau,learning_rate=lr,teacher_probabilities=target,student_probabilities=p,teacher_best_action=a,loss=dict(KL=kl,NLL=nll,MSE=mse),gradients=gradients,after=updates,teacher_temperature_comparison=[dict(tau=t,probabilities=softmax(teacher/t))for t in [1,.1,.01]],teacher_only_temperature=True)

def multitask(d):
    x=np.array(d['X']);W=np.array(d['W']);b=np.array(d['b']);z=x@W+b;h=np.tanh(z)
    heads=[arrdict(v)for v in d['heads']];fs=[h@q['W']+q['b']for q in heads];ps=[softmax(f)for f in fs]
    k=d['selected_game'];dy=ps[k]-np.array(d['target_distribution']);dh=dy@heads[k]['W'].T;dz=dh*(1-h*h)
    gw=np.outer(x,dz);gb=dz;gh=[]
    for i,q in enumerate(heads):
        gh.append(dict(W=np.outer(h,dy)if i==k else np.zeros_like(q['W']),b=dy if i==k else np.zeros_like(q['b'])))
    nw=W-d['learning_rate']*gw;nb=b-d['learning_rate']*gb
    nh=[add_update(q,g,d['learning_rate'])for q,g in zip(heads,gh)]
    hn=np.tanh(x@nw+nb);pn=[softmax(hn@q['W']+q['b'])for q in nh]
    target=np.array(d['target_distribution'])
    return dict(inputs=d,preactivation=z,shared_hidden=h,logits=fs,probabilities=ps,selected_loss=float(-target@np.log(ps[k])),output_gradient=dy,hidden_gradient=dh,preactivation_gradient=dz,shared_gradients=dict(W=gw,b=gb),head_gradients=gh,updated_shared=dict(W=nw,b=nb),updated_heads=nh,after_probabilities=pn,after_selected_loss=float(-target@np.log(pn[k])))

def pong(d):
    rows=[dict(rho=r,left_scores=[r,-1],right_scores=[-1,r],reward_sum=r-1)for r in d['rho_values']]
    p=d['evaluation_epsilon']/d['actions'];mean=1/p
    waits=[dict(decisions=n,probability_still_waiting=(1-p)**n)for n in [0,100,400,1000,15000]]
    return dict(inputs=d,rewards=rows,fire_probability_per_decision=p,expected_wait_decisions=mean,expected_wait_raw_frames=mean*d['raw_frames_per_decision'],expected_wait_seconds=mean*d['raw_frames_per_decision']/d['raw_fps'],waiting_tail=waits,decision_frames_per_second=d['raw_fps']/d['raw_frames_per_decision'])

def channel_info(omega,channel):
    omega=np.asarray(omega,float);channel=np.asarray(channel,float);joint=omega[:,None]*channel;py=joint.sum(axis=0)
    posterior=np.divide(joint,py[None,:],out=np.zeros_like(joint),where=py[None,:]>0)
    D=np.zeros(len(omega))
    for a in range(len(omega)):
        mask=channel[a]>0;D[a]=np.sum(channel[a,mask]*np.log(channel[a,mask]/py[mask]))
    return dict(omega=omega,channel=channel,joint=joint,endpoint_probabilities=py,posterior_action_given_endpoint=posterior.T,action_KL=D,mutual_information=float(omega@D),endpoint_entropy=entropy(py))

def empowerment_paths(d):
    channel=np.eye(3)[d['endpoint']];w=np.array(d['initial_weights']);before=channel_info(w,channel)
    raw=w/np.array(before['endpoint_probabilities'])[d['endpoint']];after=raw/raw.sum();aft=channel_info(after,channel)
    return dict(inputs=d,channel=channel,before=before,BA_unnormalized=raw,BA_normalizer=float(raw.sum()),after=aft,path_counts=np.bincount(d['endpoint'],minlength=3),capacity=math.log(3),uniform_path_information=before['mutual_information'],capacity_action_entropy=entropy(after))

def stochastic_empowerment(noise):
    channel=np.array([[1-noise,noise],[.5,.5],[noise,1-noise]]);w=np.ones(3)/3;rows=[]
    for t in range(61):
        info=channel_info(w,channel);rows.append(dict(iteration=t,omega=w.copy(),endpoint_probabilities=info['endpoint_probabilities'],action_KL=info['action_KL'],mutual_information=info['mutual_information']))
        nw=softmax(np.log(w)+info['action_KL']);w=nw
    opt=np.array([.5,0,.5]);optimal=channel_info(opt,channel)
    return dict(origin="自訂三action二outcome channel；中間action輸出均勻noise",noise=noise,channel=channel,BA_trace=rows,analytic_optimal=optimal,analytic_capacity=math.log(2)-entropy([noise,1-noise]))

def variational_bound(d):
    omega=np.array(d['omega']);channel=np.array(d['channel']);q=np.array(d['decoder_by_endpoint'])
    info=channel_info(omega,channel);joint=info['joint'];py=info['endpoint_probabilities'];posterior=info['posterior_action_given_endpoint']
    expected_logq=float(np.sum(joint*np.log(q.T)));lower=entropy(omega)+expected_logq;div=[]
    for s in range(len(py)):
        mask=posterior[s]>0;div.append(float(np.sum(posterior[s,mask]*np.log(posterior[s,mask]/q[s,mask]))))
    gap=float(py@div)
    rows=[dict(action=a,endpoint=s,omega=omega[a],transition=channel[a,s],joint=joint[a,s],q_decoder=q[s,a],logq=math.log(q[s,a]),weighted_logq=joint[a,s]*math.log(q[s,a]))for a in range(len(omega))for s in range(channel.shape[1])]
    return dict(inputs=d,channel_info=info,decoder=q,all_terms=rows,source_entropy=entropy(omega),expected_log_decoder=expected_logq,variational_lower_bound=lower,true_mutual_information=info['mutual_information'],posterior_KL_by_endpoint=div,expected_posterior_KL=gap,MI_minus_bound=info['mutual_information']-lower)

def source_results(d):
    losses=d['distillation']['loss_table1'];relative=[]
    for row in losses:
        relative.append(dict(game=row[0],teacher=row[1],MSE_percent=100*row[2]/row[1],NLL_percent=100*row[3]/row[1],KL_percent=100*row[4]/row[1]))
    ten=d['distillation']['ten_game_table2'];ratios=np.array([r[2]/r[1]for r in ten])
    params=d['distillation_architecture']['single_task_table_A1'];base=params[0]['parameters']
    return dict(inputs=d,table1_ratios_from_printed_scores=relative,ten_game_geometric_mean_from_printed_scores=100*float(np.exp(np.log(ratios).mean())),ten_game_reported_geometric_mean=d['distillation']['ten_game_table2_geometric_mean_percent'],compression=[dict(model=r['model'],parameters=r['parameters'],fraction_of_teacher=r['parameters']/base)for r in params],ten_game_training_experience_hours=34000,other_students_training_experience_hours=500)

def partial_observability(d):
    prior=np.array(d['prior']);em=np.array(d['emission']);histories=[]
    for obs in d['histories']:
        belief=prior.copy();rows=[]
        for t,o in enumerate(obs):
            weighted=belief*em[:,o];normalizer=weighted.sum();updated=weighted/normalizer
            rows.append(dict(time=t,observation=o,prior=belief.copy(),likelihood=em[:,o],unnormalized=weighted,normalizer=normalizer,posterior=updated,optimal_action=int(updated.argmax()),expected_reward=float(updated.max())))
            belief=updated
        current=prior*em[:,obs[-1]];current/=current.sum()
        histories.append(dict(observations=obs,steps=rows,final_belief=belief,current_observation_only_belief=current))
    return dict(inputs=d,transition="hidden state remains fixed during each three-signal episode",histories=histories)

def gridworld_original(d,gamma):
    walls=set(d['walls']);negative=set(d['negative_states']);goal=d['goal'];valid=[s for s in range(100)if s not in walls]
    R=np.array([1. if s==goal else -1. if s in negative else 0. for s in range(100)])
    actions={};nexts={}
    for s in valid:
        x,y=divmod(s,10);available=[]
        if x>0:available.append(0)
        if y>0:available.append(1)
        if y<9:available.append(2)
        if x<9:available.append(3)
        actions[s]=available
        for a in available:
            t=0 if s==goal else s+[-10,-1,1,10][a]
            nexts[s,a]=s if t in walls else t
    v=np.zeros(100);policy=np.zeros((100,4))
    for s in valid:policy[s,actions[s]]=1/len(actions[s])
    def snapshot(k):
        return dict(sweep=k,values=[float(v[s])if s in valid else None for s in range(100)],policy=policy.copy())
    snapshots=[snapshot(0)];deltas=[]
    for k in range(1,max(d['saved_sweeps'])+1):
        nv=np.zeros(100)
        for s in valid:
            nv[s]=sum(policy[s,a]*(R[s]+gamma*v[nexts[s,a]])for a in actions[s]if policy[s,a]!=0)
        deltas.append(dict(sweep=k,max_change=float(np.max(abs(nv-v)))));v=nv
        for s in valid:
            qs=[R[s]+gamma*v[nexts[s,a]]for a in actions[s]];best=max(qs);picks=[a for a,q in zip(actions[s],qs)if q==best]
            policy[s,:]=0;policy[s,picks]=1/len(picks)
        if k in d['saved_sweeps']:snapshots.append(snapshot(k))
    cells=[]
    for s in range(100):
        x,y=divmod(s,10)
        cells.append(dict(state=s,x=x,y=y,wall=s in walls,reward=R[s],value=float(v[s])if s in valid else None,actions=[dict(action=a,next_state=nexts[s,a],reward=R[s],policy_probability=policy[s,a],q=R[s]+gamma*v[nexts[s,a]])for a in actions.get(s,[])]))
    route=[];state=0
    for k in range(100):
        best=max(policy[state]);a=next(a for a in actions[state]if policy[state,a]==best);ns=nexts[state,a]
        route.append(dict(time=k,state=state,action=a,reward=R[state],next_state=ns))
        if state==goal:break
        state=ns
    residual=max(abs(v[s]-max(R[s]+gamma*v[nexts[s,a]]for a in actions[s]))for s in valid)
    return dict(inputs=d,gamma=gamma,cells=cells,snapshots=snapshots,max_changes=deltas,route=route,walkable_states=len(valid),start_value=v[0],goal_value=v[goal],route_reward_return=sum(gamma**r['time']*r['reward']for r in route),periodic_start_value=gamma**16/(1-gamma**17),periodic_goal_value=1/(1-gamma**17),bellman_residual=residual)

def build_results(data=None,config=None):
    d=copy.deepcopy(data) if data is not None else json.loads((HERE/'data.json').read_text(encoding='utf-8'))
    s=d['settings'].copy();s.update(config or {});g=s['discount']
    groups={
      '01_student_markov_chain':student_chain(d['student_chain']),
      '02_student_markov_rewards':student_mrp(d['student_chain'],g),
      '03_student_mdp':solve_mdp(d['student_mdp'],g),
      '04_wikipedia_mdp':solve_mdp(d['wiki_mdp'],g),
      '05_monte_carlo_td':mc_td(d['student_chain'],g,s['mc_td_lr']),
      '06_prioritized_sweeping':prioritized(d['student_mdp'],g),
      '07_sarsa_q_learning':sarsa_q(d['sarsa_q'],g),
      '08_replay_targets_huber':replay_target_huber(d['replay_target_huber']),
      '09_pixels_architecture':image_architecture(),
      '10_dqn_all_gradients':tiny_dqn(d['dqn'],g,s['dqn_lr']),
      '11_target_variance':target_variance(d['target_variance']),
      '12_double_dqn':double_dqn(d['double_dqn'],g),
      '13_gorila_asynchrony':gorila(d['gorila']),
      '14_actor_critic_all_gradients':actor_critic(d['actor_critic'],g,s['actor_lr'],s['critic_lr'],s['target_tau']),
      '15_ou_exploration':ou_process(d['ou'],s['ou_theta'],s['ou_sigma']),
      '16_dueling_aggregation':dueling(d['dueling'],s['dueling_lr']),
      '17_policy_distillation':distill(d['distillation'],s['distill_tau'],s['distill_lr']),
      '18_multitask_heads':multitask(d['multitask']),
      '19_pong_reward_design':pong(d['pong']),
      '20_empowerment_paths':empowerment_paths(d['empowerment_paths']),
      '21_stochastic_empowerment':stochastic_empowerment(s['channel_noise']),
      '22_variational_information_bound':variational_bound(d['variational_bound']),
      '23_original_results':source_results(d['source_results']),
      '24_partial_observability':partial_observability(d['partial_observability']),
      '25_original_gridworld':gridworld_original(d['gridworld'],g)
    }
    return clean(dict(settings=s,groups=groups))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',default=str(HERE/'results.json'));a=p.parse_args()
    result=build_results();out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(dict(output=str(out),groups=len(result['groups']),bytes=out.stat().st_size),ensure_ascii=False))
