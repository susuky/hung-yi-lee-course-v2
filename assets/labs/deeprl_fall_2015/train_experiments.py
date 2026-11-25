"""原課學生MDP與明列連續控制環境的可重跑實訓。"""
from pathlib import Path
import argparse, copy, csv, json, math, time
import numpy as np
from deeprl_examples import clean, mlp_forward, mlp_backward, policy_value, solve_mdp, arrdict, copy_weights

HERE=Path(__file__).resolve().parent

def dump(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(clean(obj),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def write_csv(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:return
    with path.open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def initialize(rng,nin,hidden,nout,last_scale=.05):
    return dict(W1=rng.normal(0,1/math.sqrt(nin),size=(nin,hidden)),b1=np.zeros(hidden),W2=rng.uniform(-last_scale,last_scale,size=(hidden,nout)),b2=np.zeros(nout))

def flatten(w):return np.concatenate([w[k].ravel()for k in ['W1','b1','W2','b2']])
def gradient_norm(g):return math.sqrt(sum(float(np.sum(x*x))for x in g.values()))
def clipped(g,limit):
    norm=gradient_norm(g);scale=min(1.,limit/max(norm,1e-300))
    return {k:x*scale for k,x in g.items()},norm,scale

class Adam:
    def __init__(self,w,rate):
        self.m={k:np.zeros_like(v)for k,v in w.items()};self.v=copy_weights(self.m);self.t=0;self.rate=rate
    def step(self,w,g):
        self.t+=1
        for k in w:
            self.m[k]=.9*self.m[k]+.1*g[k];self.v[k]=.999*self.v[k]+.001*g[k]**2
            mh=self.m[k]/(1-.9**self.t);vh=self.v[k]/(1-.999**self.t)
            w[k]-=self.rate*mh/(np.sqrt(vh)+1e-8)
    def state(self):return dict(t=self.t,rate=self.rate,beta1=.9,beta2=.999,epsilon=1e-8,m=copy_weights(self.m),v=copy_weights(self.v))

def student_metrics(m,weights,tabular,gamma,optimal,step):
    X=np.eye(5);Q=tabular.copy() if tabular is not None else mlp_forward(X,weights)['y']
    greedy=Q[:4].argmax(axis=1);probs=[[float(a==greedy[s])for a in range(2)]for s in range(4)]+[[]]
    exact=policy_value(m,probs,gamma);oracle=np.array(optimal['optimal']['Q'][:4])
    bell=[]
    for s in range(4):
        for a in range(2):
            target=sum(p*(r+gamma*(0 if t==4 else Q[t].max()))for p,t,r in m['branches'][s][a])
            bell.append(Q[s,a]-target)
    return dict(step=step,policy=greedy.tolist(),policy_start_value=float(exact['V'][1]),policy_values=exact['V'],optimal_start_value=float(optimal['optimal']['V'][1]),correct_actions=int(np.sum(greedy==np.array(optimal['greedy'][:4]))),Q=Q,q_rmse=float(np.sqrt(np.mean((Q[:4]-oracle)**2))),max_bellman_residual=float(max(abs(np.array(bell)))))

def train_student(output,steps=6000,seed=17,method='dqn',gamma=.9,learning_rate=.03,hidden=16,batch_size=32,replay_capacity=1000,target_period=100,epsilon_steps=2000):
    start=time.perf_counter();out=Path(output);out.mkdir(parents=True,exist_ok=True)
    data=json.loads((HERE/'data.json').read_text(encoding='utf-8'));m=data['student_mdp'];optimum=solve_mdp(m,gamma)
    rng_init=np.random.default_rng(seed);rng_actions=np.random.default_rng(seed+1000);rng_env=np.random.default_rng(seed+2000);rng_replay=np.random.default_rng(seed+3000)
    weights=initialize(rng_init,5,hidden,2);initial=copy_weights(weights);target=copy_weights(weights)
    tab=np.zeros((5,2)) if method=='tabular' else None
    X=np.eye(5);state=1;episode=0;episode_steps=0;updates=0;transitions=[];events=[];batchids=[];metrics=[];checkpoints=[]
    checkpoints.append(flatten(weights));metrics.append(student_metrics(m,weights,tab,gamma,optimum,0));first_updates=[]
    for step in range(steps):
        eps=max(.1,1-.9*step/epsilon_steps);ua,ub=rng_actions.random(2);env_u=rng_env.random()
        qs=tab[state]if tab is not None else mlp_forward(X[[state]],weights)['y'][0]
        action=int(ub*2)if ua<eps else int(qs.argmax())
        branches=m['branches'][state][action];cumulative=0.;chosen=branches[-1]
        for branch in branches:
            cumulative+=branch[0]
            if env_u<cumulative:chosen=branch;break
        _,ns,reward=chosen;done=ns==4;episode_steps+=1;truncated=(episode_steps>=100 and not done)
        transitions.append(dict(id=step,episode=episode,state=state,action=action,reward=reward,next_state=ns,terminal=done,time_limit_reset=truncated,epsilon=eps,exploration_uniform=ua,random_action_uniform=ub,transition_uniform=env_u))
        if tab is not None:
            before=float(tab[state,action]);y=reward+gamma*(0 if done else tab[ns].max());tab[state,action]+=.1*(y-before)
            events.append(dict(update=updates,environment_step=step,batch_size=1,loss=.5*(y-before)**2,mean_target=y,mean_q=before,raw_gradient_norm=abs(before-y),gradient_scale=1.,target_copied=False));batchids.append([step]);updates+=1
        elif method=='online' or step>=max(63,batch_size-1):
            ids=np.array([step])if method=='online'else rng_replay.choice(np.arange(max(0,step-replay_capacity+1),step+1),size=batch_size,replace=False)
            batch=[transitions[int(i)]for i in ids];ss=np.array([t['state']for t in batch]);aa=np.array([t['action']for t in batch]);rr=np.array([t['reward']for t in batch]);nn=np.array([t['next_state']for t in batch]);dd=np.array([t['terminal']for t in batch])
            beforew=copy_weights(weights);target_before=copy_weights(weights if method=='online'else target);tf=mlp_forward(X[nn],weights if method=='online'else target);nextq=tf['y']
            if method=='double':
                online_next=mlp_forward(X[nn],weights)['y'];select=online_next.argmax(axis=1);bootstrap=nextq[np.arange(len(batch)),select]
            else:select=nextq.argmax(axis=1);bootstrap=nextq.max(axis=1)
            y=rr+gamma*(1-dd.astype(int))*bootstrap;f=mlp_forward(X[ss],weights);pred=f['y'][np.arange(len(batch)),aa];error=pred-y
            dy=np.zeros_like(f['y']);dy[np.arange(len(batch)),aa]=np.clip(error,-1,1)/len(batch)
            grads,back=mlp_backward(f,weights,dy);cg,norm,scale=clipped(grads,5.)
            for key in weights:weights[key]-=learning_rate*cg[key]
            updates+=1;copied=method!='online'and updates%target_period==0
            if copied:target=copy_weights(weights)
            loss=float(np.mean(np.where(abs(error)<=1,.5*error**2,abs(error)-.5)))
            events.append(dict(update=updates-1,environment_step=step,batch_size=len(batch),loss=loss,mean_target=float(y.mean()),mean_q=float(pred.mean()),raw_gradient_norm=norm,gradient_scale=scale,target_copied=copied));batchids.append(ids.tolist())
            if len(first_updates)<10:
                first_updates.append(dict(update=updates-1,ids=ids,batch=batch,weights_before=beforew,target_weights=target_before,target_forward=tf,selected_next_actions=select,targets=y,forward=f,errors=error,backward=back,gradients=grads,clipped_gradients=cg,weights_after=copy_weights(weights),target_copied=copied))
        state=1 if done or truncated else ns
        if done or truncated:episode+=1;episode_steps=0
        if (step+1)%100==0 or step==steps-1:
            metrics.append(student_metrics(m,weights,tab,gamma,optimum,step+1));checkpoints.append(flatten(weights))
    maxbatch=max(map(len,batchids));saved_batch_ids=np.full((len(batchids),maxbatch),-1,np.int32)
    for i,row in enumerate(batchids):saved_batch_ids[i,:len(row)]=row
    np.savez_compressed(out/'arrays.npz',initial_parameters=flatten(initial),checkpoint_parameters=np.array(checkpoints),final_parameters=flatten(weights),target_parameters=flatten(target),batch_transition_ids=saved_batch_ids,tabular_Q=np.empty((0,))if tab is None else tab)
    dump(out/'first-updates.json',first_updates);write_csv(out/'transitions.csv',transitions);write_csv(out/'updates.csv',events)
    dump(out/'metrics.json',metrics);dump(out/'model.json',dict(method=method,weights=weights,target=target,tabular_Q=tab,config=dict(steps=steps,seed=seed,gamma=gamma,learning_rate=learning_rate,hidden=hidden,batch_size=batch_size,replay_capacity=replay_capacity,target_period=target_period,epsilon_steps=epsilon_steps)))
    summary=dict(method=method,seed=seed,environment_steps=steps,updates=updates,episodes_completed=episode,seconds=time.perf_counter()-start,initial_metrics=metrics[0],final_metrics=metrics[-1],output=str(out),files=['arrays.npz','first-updates.json','transitions.csv','updates.csv','metrics.json','model.json'])
    dump(out/'summary.json',summary)
    return clean(summary)

def lqr_reference(horizon=25,gamma=.9,A=.8,B=.4,R=.2):
    P=np.zeros(horizon+1);K=np.zeros(horizon)
    for t in range(horizon-1,-1,-1):
        den=R+gamma*B*B*P[t+1];K[t]=gamma*A*B*P[t+1]/den
        P[t]=1+gamma*A*A*P[t+1]-(gamma*A*B*P[t+1])**2/den
    return dict(P=P,K=K,A=A,B=B,R=R,gamma=gamma,horizon=horizon)

def continuous_evaluate(actor,horizon,gamma,initial_states=(-.8,-.4,.4,.8)):
    reference=lqr_reference(horizon,gamma);policies={};means={}
    for kind in ['zero','actor','lqr']:
        paths=[];returns=[]
        for x0 in initial_states:
            x=x0;rows=[];ret=0.
            for t in range(horizon):
                if kind=='zero':action=0.
                elif kind=='lqr':action=float(np.clip(-reference['K'][t]*x,-1,1))
                else:action=float(mlp_forward([[x,(horizon-t)/horizon]],actor,'tanh','tanh')['y'][0,0])
                reward=-x*x-.2*action*action;nx=.8*x+.4*action;contribution=gamma**t*reward;ret+=contribution
                rows.append(dict(time=t,x=x,remaining=horizon-t,action=action,reward=reward,discounted_contribution=contribution,next_x=nx));x=nx
            paths.append(dict(initial_state=x0,return_value=ret,steps=rows));returns.append(ret)
        policies[kind]=paths;means[kind]=float(np.mean(returns))
    return dict(reference=reference,policies=policies,mean_returns=means)

def train_continuous(output,episodes=400,seed=17,gamma=.9,horizon=25,hidden=16,batch_size=64,replay_capacity=5000,actor_lr=.001,critic_lr=.003,tau=.01,ou_theta=.15,ou_sigma=.2):
    start=time.perf_counter();out=Path(output);out.mkdir(parents=True,exist_ok=True)
    ri=np.random.default_rng(seed);re=np.random.default_rng(seed+1000);rn=np.random.default_rng(seed+2000);rb=np.random.default_rng(seed+3000)
    actor=initialize(ri,2,hidden,1,.003);critic=initialize(ri,3,hidden,1,.003);initial_actor=copy_weights(actor);initial_critic=copy_weights(critic);ta=copy_weights(actor);tc=copy_weights(critic)
    oa=Adam(actor,actor_lr);oc=Adam(critic,critic_lr)
    transitions=[];events=[];batchids=[];first=[];evaluations=[];actor_checkpoints=[];critic_checkpoints=[];episode_rows=[];step=0
    def save_eval():
        e=continuous_evaluate(actor,horizon,gamma);e['environment_steps']=step;evaluations.append(e)
        actor_checkpoints.append(flatten(actor));critic_checkpoints.append(flatten(critic))
    save_eval()
    for ep in range(episodes):
        x=float(re.uniform(-.8,.8));ou=0.;ret=0.;initial_x=x
        for t in range(horizon):
            s=np.array([x,(horizon-t)/horizon]);mu=float(mlp_forward(s[None,:],actor,'tanh','tanh')['y'][0,0])
            normal=float(rn.normal());ou+=ou_theta*(0-ou)+ou_sigma*normal;random_action=float(re.uniform(-1,1));warmup=step<128
            action=random_action if warmup else float(np.clip(mu+ou,-1,1))
            reward=-x*x-.2*action*action;nx=.8*x+.4*action;done=t==horizon-1;sn=np.array([nx,(horizon-t-1)/horizon])
            transitions.append(dict(id=step,episode=ep,time=t,x=x,remaining_fraction=s[1],actor_action=mu,ou_normal=normal,ou_state=ou,warmup=warmup,warmup_action=random_action,action=action,reward=reward,next_x=nx,next_remaining_fraction=sn[1],terminal=done))
            ret+=gamma**t*reward
            if step>=max(127,batch_size-1):
                ids=rb.choice(np.arange(max(0,step-replay_capacity+1),step+1),size=batch_size,replace=False)
                batch=[transitions[int(i)]for i in ids];S=np.array([[q['x'],q['remaining_fraction']]for q in batch]);SN=np.array([[q['next_x'],q['next_remaining_fraction']]for q in batch]);A=np.array([q['action']for q in batch]);R=np.array([q['reward']for q in batch]);D=np.array([q['terminal']for q in batch],int)
                olda=copy_weights(actor);oldc=copy_weights(critic);oldta=copy_weights(ta);oldtc=copy_weights(tc)
                taf=mlp_forward(SN,ta,'tanh','tanh');tcf=mlp_forward(np.column_stack([SN,taf['y'][:,0]]),tc);y=R+gamma*(1-D)*tcf['y'][:,0]
                cf=mlp_forward(np.column_stack([S,A]),critic);error=cf['y'][:,0]-y
                cg,cb=mlp_backward(cf,critic,error[:,None]/batch_size);cgc,cnorm,cscale=clipped(cg,10);oc.step(critic,cgc)
                af=mlp_forward(S,actor,'tanh','tanh');ac=mlp_forward(np.column_stack([S,af['y'][:,0]]),critic);_,abq=mlp_backward(ac,critic,np.ones((batch_size,1))/batch_size)
                ag,ab=mlp_backward(af,actor,abq['dX'][:,-1:],'tanh','tanh');agc,anorm,ascale=clipped({k:-v for k,v in ag.items()},10);oa.step(actor,agc)
                for key in ta:ta[key]=(1-tau)*ta[key]+tau*actor[key]
                for key in tc:tc[key]=(1-tau)*tc[key]+tau*critic[key]
                event=dict(update=len(events),environment_step=step,critic_loss=float(np.mean(.5*error**2)),actor_objective=float(ac['y'].mean()),critic_gradient_norm=cnorm,critic_gradient_scale=cscale,actor_gradient_norm=anorm,actor_gradient_scale=ascale,mean_target=float(y.mean()),mean_q=float(cf['y'].mean()))
                events.append(event);batchids.append(ids)
                if len(first)<5:
                    first.append(dict(event=event,ids=ids,batch=batch,actor_before=olda,critic_before=oldc,target_actor_before=oldta,target_critic_before=oldtc,target_actor_forward=taf,target_critic_forward=tcf,targets=y,critic_forward=cf,critic_backward=cb,critic_gradients=cg,critic_clipped_gradients=cgc,critic_after=copy_weights(critic),actor_forward=af,critic_for_actor=ac,critic_input_backward=abq,actor_backward=ab,actor_gradient_of_J=ag,actor_descent_gradient=agc,actor_after=copy_weights(actor),target_actor_after=copy_weights(ta),target_critic_after=copy_weights(tc),actor_adam=oa.state(),critic_adam=oc.state()))
            x=nx;step+=1
        episode_rows.append(dict(episode=ep,initial_x=initial_x,discounted_return=ret,environment_steps=step))
        if (ep+1)%10==0 or ep==episodes-1:save_eval()
    config=dict(episodes=episodes,seed=seed,gamma=gamma,horizon=horizon,hidden=hidden,batch_size=batch_size,replay_capacity=replay_capacity,actor_lr=actor_lr,critic_lr=critic_lr,tau=tau,ou_theta=ou_theta,ou_sigma=ou_sigma,initial_state_range=[-.8,.8],transition="x_next=.8*x+.4*action",reward="-x^2-.2*action^2",state_features=["x","remaining/horizon"])
    np.savez_compressed(out/'arrays.npz',initial_actor=flatten(initial_actor),initial_critic=flatten(initial_critic),checkpoint_actor=np.array(actor_checkpoints),checkpoint_critic=np.array(critic_checkpoints),batch_transition_ids=np.array(batchids,dtype=np.int32),final_actor=flatten(actor),final_critic=flatten(critic))
    dump(out/'first-updates.json',first);dump(out/'evaluations.json',evaluations);write_csv(out/'transitions.csv',transitions);write_csv(out/'updates.csv',events);write_csv(out/'episodes.csv',episode_rows)
    dump(out/'model.json',dict(actor=actor,critic=critic,target_actor=ta,target_critic=tc,actor_adam=oa.state(),critic_adam=oc.state(),config=config))
    summary=dict(method='ddpg',seed=seed,episodes=episodes,environment_steps=step,updates=len(events),seconds=time.perf_counter()-start,initial_mean_returns=evaluations[0]['mean_returns'],final_mean_returns=evaluations[-1]['mean_returns'],output=str(out),files=['arrays.npz','first-updates.json','evaluations.json','transitions.csv','updates.csv','episodes.csv','model.json'])
    dump(out/'summary.json',summary);return clean(summary)

def run_all(output,seeds=(17,29,41),student_steps=6000,continuous_episodes=400,only='all'):
    start=time.perf_counter();out=Path(output);out.mkdir(parents=True,exist_ok=True);runs=[]
    if only in ['all','student']:
        for seed in seeds:
            for method in ['tabular','online','dqn','double']:
                r=train_student(out/f'student-{method}-{seed}',steps=student_steps,seed=seed,method=method);runs.append(r)
                print(json.dumps(dict(task='student',seed=seed,method=method,seconds=r['seconds'],V_start=r['final_metrics']['policy_start_value'],correct_actions=r['final_metrics']['correct_actions'],q_rmse=r['final_metrics']['q_rmse']),ensure_ascii=False),flush=True)
    if only in ['all','continuous']:
        for seed in seeds:
            r=train_continuous(out/f'continuous-ddpg-{seed}',episodes=continuous_episodes,seed=seed);runs.append(r)
            print(json.dumps(dict(task='continuous',seed=seed,seconds=r['seconds'],returns=r['final_mean_returns']),ensure_ascii=False),flush=True)
    result=dict(config=dict(seeds=list(seeds),student_steps=student_steps,continuous_episodes=continuous_episodes,only=only),runs=runs,seconds=time.perf_counter()-start)
    dump(out/'results.json',result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default=str(HERE/'training'));p.add_argument('--seeds',type=int,nargs='+',default=[17,29,41]);p.add_argument('--student-steps',type=int,default=6000);p.add_argument('--continuous-episodes',type=int,default=400);p.add_argument('--only',choices=['all','student','continuous'],default='all');a=p.parse_args()
    result=run_all(a.output,a.seeds,a.student_steps,a.continuous_episodes,a.only)
    print(json.dumps(dict(status='complete',runs=len(result['runs']),seconds=result['seconds']),ensure_ascii=False),flush=True)
