"""Small, fully specified calculations accompanying the 2018 HW4 reports."""
from pathlib import Path
import json, math
import numpy as np

def plain(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {k:plain(v)for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [plain(v)for v in x]
    return x

def softmax(z):
    z=np.asarray(z,dtype=float);e=np.exp(z-z.max(axis=-1,keepdims=True));return e/e.sum(axis=-1,keepdims=True)

def returns(rewards,gamma,bootstrap=0.,reset_on_point=False):
    out=np.empty(len(rewards));run=float(bootstrap)
    for t in range(len(rewards)-1,-1,-1):
        if reset_on_point and rewards[t]!=0:run=0.
        run=float(rewards[t])+gamma*run;out[t]=run
    return out

def normalize(x):
    x=np.asarray(x,dtype=float);mean=x.mean();std=x.std(ddof=0)
    return {'mean':mean,'population_std':std,'weights':np.zeros_like(x)if std==0 else (x-mean)/std}

def conv_stack(size,channels,kernels,strides,paddings):
    rows=[]
    for cin,cout,k,s,p in zip(channels[:-1],channels[1:],kernels,strides,paddings):
        out=(size+2*p-k)//s+1
        rows.append({'input_side':size,'input_channels':cin,'output_channels':cout,'kernel':k,'stride':s,'padding':p,'output_side':out,'elements':out*out*cout,'weight_parameters':k*k*cin*cout,'bias_parameters':cout,'parameters':(k*k*cin+1)*cout})
        size=out
    return rows

def group_a(c):
    a=c['A'];g={}
    gray=np.full((8,8),a['background'],dtype=float);gray[1:7,0]=a['foreground'];gray[1:7,7]=a['foreground'];gray[4:6,1:3]=a['foreground']
    binary=(gray!=a['background']).astype(np.uint8)
    aliases=[]
    for pos in range(7):
        row=np.zeros(8,dtype=np.uint8);row[pos:pos+2]=1
        aliases.append({'ball_start':pos,'row':row,'sampled':{str(s):row[::s]for s in [2,3,4]},'visible':{str(s):bool(np.any(row[::s]))for s in [2,3,4]}})
    rgb=np.asarray([[255,0,0],[0,255,0],[0,0,255],[255,255,255]])
    g['A1-preprocess']={'toy_gray':gray,'binary':binary,'inverted':1-binary,'sampled_stride2':binary[::2,::2],'aliasing':aliases,'rgb':rgb,'gray_weights':[.2126,.7152,.0722],'gray_pixels':rgb@np.array([.2126,.7152,.0722]),'real_input_shape':[210,160,3],'real_crop_rows':[35,195],'real_crop_shape':[160,160],'real_stride2_shape':[80,80]}
    fc=a['fc'];fcrows=[{'in':x,'out':y,'weights':x*y,'bias':y,'parameters':x*y+y}for x,y in zip(fc[:-1],fc[1:])]
    cr=conv_stack(a['cnn_input'],a['cnn_channels'],[4]*3,[2]*3,[1]*3);flat=cr[-1]['elements'];bn=2*sum(a['cnn_channels'][1:]);head=flat*a['cnn_actions']+a['cnn_actions']
    g['A2-shapes']={'fc':fcrows,'fc_total':sum(r['parameters']for r in fcrows),'conv':cr,'flatten':flat,'batchnorm_affine_parameters':bn,'head_parameters':head,'cnn_total':sum(r['parameters']for r in cr)+bn+head}
    source=np.array([[-20.3661,-20.0014],[-19.8407,-19.6435],[-19.1895,-19.1914]])
    pairs=np.array(a['score_pairs']);scores=pairs[:,0]-pairs[:,1];window=a['score_window']
    rolling=[{'ending_episode':i+1,'first_episode':max(0,i-window+1)+1,'count':min(i+1,window),'mean':scores[max(0,i-window+1):i+1].mean()}for i in range(len(scores))]
    g['A3-score-comparison']={'original_episodes':[100,300,600],'original_nn_cnn':source,'cnn_minus_nn':source[:,1]-source[:,0],'custom_score_pairs':pairs,'custom_rewards':scores,'window':window,'rolling':rolling}
    lengths=np.array(a['toy_episode_lengths']);constant=np.array(a['toy_step_gradients']);theta=np.array(a['theta'],dtype=float)
    episodes=[(np.asarray(e['x'],float),np.asarray(e['y'],float))for e in a['linear_episodes']]
    allx=np.concatenate([x for x,y in episodes]);ally=np.concatenate([y for x,y in episodes]);fullgrad=allx.T@(allx@theta-ally)/len(ally)
    accum=np.zeros_like(theta);per=[];sequential=theta.copy()
    for i,(x,y)in enumerate(episodes):
        residual=x@theta-y;grad=x.T@residual;accum+=grad/len(ally)
        sg=x.T@(x@sequential-y)/len(y);before=sequential.copy();sequential-=a['lr']*sg
        per.append({'episode':i,'x':x,'y':y,'fixed_theta':theta,'prediction':x@theta,'residual':residual,'gradient_sum':grad,'global_mean_contribution':grad/len(ally),'sequential_theta_before':before,'sequential_gradient_mean':sg,'sequential_theta_after':sequential.copy()})
    memory=a['memory_episodes']*a['memory_steps']*80*80*4
    g['A4-memory-and-batch']={'memory_bytes':memory,'decimal_GB':memory/1e9,'GiB':memory/(1024**3),'episode_equal_mean':constant.mean(),'step_equal_mean':np.dot(lengths,constant)/lengths.sum(),'all_steps_sum':np.dot(lengths,constant),'gradient_rows':per,'full_batch_mean_gradient':fullgrad,'accumulated_global_mean_gradient':accum,'single_update_theta':theta-a['lr']*accum,'sequential_episode_update_theta':sequential,'timing_before':100.,'timing_after_half_update_time':80+10+10/2}
    logits=np.asarray(a['action_logits']);mask=np.asarray(a['action_mask'],bool);prob=np.zeros_like(logits);prob[mask]=softmax(logits[mask]);x,y=a['xy'];height,width=a['spatial_shape']
    g['A5-masked-actions']={'logits':logits,'valid_mask':mask,'unmasked_probabilities':softmax(logits),'masked_probabilities':prob,'action_xy':[x,y],'array_yx':[y,x],'valid_xy':0<=x<width and 0<=y<height,'swapped_xy_valid':0<=y<width and 0<=x<height,'joint_example':a['function_probability']*a['argument_probability']}
    return g

def group_b(c):
    b=c['B'];g={};gamma=b['gamma'];rs=np.array(b['rewards'],dtype=float);G=returns(rs,gamma);points=np.array(b['two_point_rewards'])
    g['B1-discount']={'rewards':rs,'gamma':gamma,'returns':G,'two_point_rewards':points,'whole_game_returns':returns(points,gamma),'reset_at_point_returns':returns(points,gamma,reset_on_point=True)}
    g['B2-normalized-returns']={'returns':G,**normalize(G),'equal_return_example':normalize(np.ones(6))}
    z=np.asarray(b['logits'],float);actions=np.asarray(b['actions']);adv=np.asarray(b['advantages'],float);p=softmax(z);one=np.eye(z.shape[1])[actions];grad=adv[:,None]*(p-one);new=z-b['lr']*grad
    traces=[];zb=np.asarray(b['bandit_logits'],float);rewards=np.asarray(b['bandit_rewards'],float)
    for step in range(b['bandit_updates']):
        probs=softmax(zb);J=probs@rewards;lossgrad=probs*(J-rewards);nextz=zb-b['bandit_lr']*lossgrad
        traces.append({'step':step,'logits_before':zb.copy(),'probabilities':probs,'expected_reward':J,'loss_gradient':lossgrad,'logits_after':nextz.copy()});zb=nextz
    g['B3-policy-gradient']={'logits':z,'actions':actions,'advantages':adv,'probabilities':p,'selected_probabilities':p[np.arange(len(actions)),actions],'loss_terms':-adv*np.log(p[np.arange(len(actions)),actions]),'gradient_logits':grad,'updated_logits':new,'updated_probabilities':softmax(new),'bandit_rewards':rewards,'bandit_trace':traces,'bandit_final_probabilities':softmax(zb),'bandit_final_expected_reward':softmax(zb)@rewards}
    probs=np.asarray(b['baseline_probabilities'],float);r=np.asarray(b['baseline_rewards'],float);score=np.eye(len(probs))-probs[None,:];J=probs@r;norm2=(score**2).sum(axis=1);optimal=np.dot(probs*norm2,r)/np.dot(probs,norm2);rows=[]
    for name,baseline in [('zero',0.),('value',J),('minimum_variance',optimal)]:
        estimates=(r-baseline)[:,None]*score;mean=probs@estimates;variance=probs@((estimates-mean)**2).sum(axis=1)
        rows.append({'name':name,'baseline':baseline,'per_action_gradient_estimate':estimates,'expected_gradient':mean,'total_coordinate_variance':variance,'baseline_score_expectation':probs@(baseline*score)})
    ab=np.asarray(b['action_dependent_baseline'],float)
    g['B4-baseline']={'probabilities':probs,'rewards':r,'score_gradient':score,'expected_reward':J,'rows':rows,'action_dependent_baseline':ab,'action_dependent_baseline_score_expectation':probs@(ab[:,None]*score)}
    online=np.asarray(b['next_online'],float);target=np.asarray(b['next_target'],float);r=b['dqn_reward'];gd=b['dqn_gamma'];prediction=b['prediction'];choice=int(online.argmax());yd=r+gd*target.max();ydd=r+gd*target[choice]
    q=np.zeros((2,2));qt=q.copy();transitions=[(0,0,0.,0,False),(0,1,0.,1,False),(1,0,1.,0,True),(1,1,-1.,0,True)];trace=[]
    for step in range(1,b['q_updates']+1):
        before=q.copy();frozen=qt.copy();gradient=np.zeros_like(q);rows=[]
        for s,a,reward,sp,done in transitions:
            y=reward if done else reward+gd*qt[sp].max();error=q[s,a]-y;gradient[s,a]+=error/len(transitions)
            rows.append({'s':s,'a':a,'r':reward,'next_s':sp,'terminal':done,'prediction':q[s,a],'target':y,'error':error})
        q-=b['q_lr']*gradient;copied=step%b['q_target_every']==0
        if copied:qt=q.copy()
        trace.append({'step':step,'online_before':before,'target_before':frozen,'transition_rows':rows,'gradient_mean':gradient,'online_after':q.copy(),'target_copied':copied,'target_after':qt.copy(),'half_mse_mean':np.mean([.5*r['error']**2 for r in rows])})
    g['B5-dqn-targets']={'next_online':online,'next_target':target,'online_selected_action':choice,'target_selected_action':int(target.argmax()),'dqn_target':yd,'double_dqn_target':ydd,'terminal_target':r,'prediction':prediction,'dqn_half_mse':.5*(prediction-yd)**2,'double_half_mse':.5*(prediction-ydd)**2,'dqn_prediction_gradient':prediction-yd,'double_prediction_gradient':prediction-ydd,'dqn_scalar_updated':prediction-b['lr']*(prediction-yd),'double_scalar_updated':prediction-b['lr']*(prediction-ydd),'tiny_q_model':'Q(s,a) = theta[s,a], a linear one-hot state-action model','tiny_q_trace':trace,'tiny_q_final':q,'tiny_q_greedy_actions':q.argmax(axis=1)}
    r=b['cutoff_reward'];v=b['cutoff_value'];gc=b['cutoff_gamma']
    g['B6-terminal-truncation']={'reward':r,'gamma':gc,'last_value':v,'terminal_target':r,'external_cutoff_target':r+gc*v,'two_step_rewards':[0,r],'terminal_returns':returns([0,r],gc),'external_cutoff_returns':returns([0,r],gc,v),'fixed_horizon_terminal_target':r}
    n=b['step_cost_length'];base=np.zeros(n);base[-1]=1.;cost=np.full(n,-b['step_cost']);cost[-1]+=1
    g['B7-reward-objective']={'no_step_cost_rewards':base,'undiscounted_returns':returns(base,1.),'normalized_undiscounted_returns':normalize(returns(base,1.)),'step_cost_rewards':cost,'step_cost_returns':returns(cost,1.),'hit_counts':b['hit_counts'],'hit_bonus':b['hit_bonus'],'scores_with_hit_bonus':[1+k*b['hit_bonus']for k in b['hit_counts']]}
    return g

def gae(rewards,values,gamma,lam,terminals):
    r=np.asarray(rewards,float);v=np.asarray(values,float);done=np.asarray(terminals,bool)
    delta=r+gamma*(~done)*v[1:]-v[:-1];adv=np.zeros(len(r));running=0.
    for t in range(len(r)-1,-1,-1):
        running=delta[t]+gamma*lam*(not done[t])*running;adv[t]=running
    ret=np.empty(len(r));running=float(v[-1])
    for t in range(len(r)-1,-1,-1):
        running=r[t]+gamma*(not done[t])*running;ret[t]=running
    return {'td_error':delta,'advantages':adv,'n_step_returns':ret,'lambda_returns':adv+v[:-1]}

def shared_actor_critic(cfg):
    x=np.asarray(cfg['x'],float);params={k:np.asarray(v,float)for k,v in cfg['parameters'].items()};W,b,Wa,ba,wv,bv=[params[k]for k in ['W','b','Wa','ba','wv','bv']]
    pre=x@W+b;h=np.tanh(pre);z=h@Wa+ba;p=softmax(z);v=h@wv+bv;actions=np.asarray(cfg['actions']);r=np.asarray(cfg['rewards']);done=np.asarray(cfg['terminals']);est=gae(r,np.r_[v,cfg['bootstrap_value']],cfg['gamma'],cfg['lambda'],done);adv=est['advantages'];ret=est['n_step_returns'];logp=np.log(p);entropy=-(p*logp).sum(axis=1);one=np.eye(p.shape[1])[actions]
    actor_grad=adv[:,None]*(p-one);entropy_grad=cfg['beta']*p*(logp-(p*logp).sum(axis=1,keepdims=True));gz=actor_grad+entropy_grad;gv=cfg['value_coefficient']*(v-ret)
    dh=gz@Wa.T+gv[:,None]*wv[None,:];gpre=dh*(1-h*h)
    grads={'W':x.T@gpre,'b':gpre.sum(axis=0),'Wa':h.T@gz,'ba':gz.sum(axis=0),'wv':h.T@gv,'bv':gv.sum()}
    updated={k:params[k]-cfg['lr']*grads[k]for k in params};hnew=np.tanh(x@updated['W']+updated['b']);pnew=softmax(hnew@updated['Wa']+updated['ba']);vnew=hnew@updated['wv']+updated['bv']
    policy_terms=-adv*logp[np.arange(len(actions)),actions];value_terms=.5*(ret-v)**2;loss=policy_terms.sum()+cfg['value_coefficient']*value_terms.sum()-cfg['beta']*entropy.sum()
    return {'input':cfg,'preactivation':pre,'hidden':h,'logits':z,'probabilities':p,'values':v,'estimators':est,'frozen_advantage_for_this_gradient':adv,'frozen_returns_for_this_gradient':ret,'policy_loss_terms':policy_terms,'half_square_value_loss_terms':value_terms,'entropy':entropy,'total_loss':loss,'actor_logit_gradient':actor_grad,'entropy_logit_gradient':entropy_grad,'combined_logit_gradient':gz,'weighted_value_gradient':gv,'hidden_gradient':dh,'preactivation_gradient':gpre,'parameter_gradients':grads,'parameters_after':updated,'probabilities_after':pnew,'values_after':vnew}

def group_c(c):
    a=c['C'];g={};nr=conv_stack(a['nature_input'],[4,32,64,64],[8,4,3],[4,2,1],[0,0,0]);flat=nr[-1]['elements'];hidden=flat*512+512;last=512*a['nature_actions']+a['nature_actions'];adv=np.asarray(a['dueling_advantages']);value=a['dueling_value'];q=value+adv-adv.mean()
    g['C1-network-shapes']={'nature_conv':nr,'flatten':flat,'fc_hidden_parameters':hidden,'fc_output_parameters':last,'total_parameters':sum(r['parameters']for r in nr)+hidden+last,'float32_parameter_bytes':4*(sum(r['parameters']for r in nr)+hidden+last),'dueling_value':value,'dueling_advantages':adv,'advantage_mean':adv.mean(),'dueling_q':q,'shifted_advantages':adv+a['dueling_shift'],'shifted_q':value+(adv+a['dueling_shift'])-(adv+a['dueling_shift']).mean(),'motion_same_last_frame':[[8,12,16,20],[32,28,24,20]]}
    memory=[]
    for capacity in a['capacities']:
        pixels=84*84;metadata=capacity*(1+4+1)
        memory.append({'capacity':capacity,'single_shared_uint8_frames':capacity*pixels,'one_uint8_stack':capacity*pixels*4,'two_uint8_stacks':capacity*pixels*8,'two_float32_stacks':capacity*pixels*8*4,'metadata_uint8_action_float32_reward_bool_done':metadata,'shared_uint8_plus_metadata':capacity*pixels+metadata})
    pixels=np.asarray(a['pixels'],dtype=np.uint8);scaled=pixels.astype(np.float32)/255;restored=np.rint(scaled*255).astype(np.uint8);signed=np.asarray([-1,0,1],np.int8)
    cap=a['ring_capacity'];slots=[None]*cap;write=0;ring=[]
    for item in a['ring_items']:
        slots[write]=item;write=(write+1)%cap
        ring.append({'inserted':item,'physical_slots':slots.copy(),'next_write_index':write,'chronological':a['ring_items'][:len(ring)+1][-cap:]})
    available={t:{'tick':t,'episode':int(t>=4),'frame':np.full((2,2),t,dtype=np.uint8)}for t in range(8-a['stack_capacity'],8)}
    stacks=[]
    for end in sorted(available):
        start=0 if end<4 else 4;indices=[max(start,t)for t in range(end-3,end+1)];present=all(t in available for t in indices)
        stacks.append({'end_tick':end,'episode':int(end>=4),'frame_indices':indices,'all_frames_present':present,'stack':np.stack([available[t]['frame']for t in indices])if present else None})
    g['C2-replay-memory']={'memory_table':memory,'pixels_uint8':pixels,'scaled_float32':scaled,'restored_uint8':restored,'minibatch_float32':restored.astype(np.float32)/255,'wrong_direct_integer_conversion':scaled.astype(np.uint8),'signed_reward':signed,'unsigned_reward':signed.astype(np.uint8),'ring_capacity':cap,'ring_trace':ring,'random_indices':a['ring_sample_indices'],'sampled_items':[slots[i]for i in a['ring_sample_indices']],'remaining_frame_records':list(available.values()),'four_frame_stacks':stacks}
    optimizer_rows=[]
    variants=[('deepmind_centered',.95,0.,.01,True,0.),('uncentered_same_config',.95,0.,.01,False,0.),('tf16_defaults',.9,0.,1e-10,False,1.),('tf16_velocity95',.9,.95,1e-10,False,1.)]
    for name,rho,mu,eps,centered,v0 in variants:
        theta=a['optimizer_theta'];m=0.;v=v0;velocity=0.;trace=[]
        for step,grad in enumerate(a['optimizer_gradients'],1):
            before=theta;m=rho*m+(1-rho)*grad;v=rho*v+(1-rho)*grad**2;denom=math.sqrt(v-(m*m if centered else 0)+eps);velocity=mu*velocity+a['optimizer_lr']*grad/denom;theta-=velocity
            trace.append({'step':step,'gradient':grad,'mean':m,'square_mean':v,'denominator':denom,'velocity':velocity,'theta_before':before,'theta_after':theta})
        optimizer_rows.append({'name':name,'rho':rho,'momentum':mu,'epsilon':eps,'centered':centered,'square_mean_initial':v0,'trace':trace})
    g['C3-rmsprop']={'learning_rate':a['optimizer_lr'],'fixed_gradient_sequence':a['optimizer_gradients'],'variants':optimizer_rows,'decay_weights':[{'rho':rho,'new_weight':1-rho,'old_after_10':rho**10}for rho in [.85,.9,.95]]}
    g['C4-discount-horizon']={'rows':[{'gamma':gamma,'powers':[gamma**k for k in range(a['horizon_steps']+1)],'weight_after_20':gamma**20,'geometric_weight_sum':1/(1-gamma)}for gamma in a['gammas']]}
    schedules=[]
    for every in a['target_intervals']:
        frozen=a['online_values'][0];rows=[]
        for step,value in enumerate(a['online_values']):
            copied=step%every==0
            if copied:frozen=value
            rows.append({'step':step,'online':value,'target':frozen,'copied':copied})
        schedules.append({'interval':every,'rows':rows})
    g['C5-target-epsilon']={'target_schedules':schedules,'epsilon_schedule':[{'exploration_step':step,'epsilon':max(a['epsilon_final'],a['epsilon_initial']-(a['epsilon_initial']-a['epsilon_final'])*step/a['epsilon_steps'])}for step in a['epsilon_points']],'environment_vs_update_counter':[{'environment_steps':step,'optimizer_updates':step//a['update_every']}for step in range(0,21)]}
    fixed=gae(a['rewards'],a['values'],a['gamma'],a['lambda'],a['terminals']);by_lambda=[{'lambda':lam,**gae(a['rewards'],a['values'],a['gamma'],lam,a['terminals'])}for lam in [0.,a['lambda'],1.]]
    g['C6-actor-critic']={'rewards':a['rewards'],'values':a['values'],'gamma':a['gamma'],'lambda':a['lambda'],'terminals':a['terminals'],**fixed,'by_lambda':by_lambda,'n_step_half_squared_value_loss':.5*np.sum((fixed['n_step_returns']-np.asarray(a['values'][:-1]))**2),'missing_square_cancellation_example':{'targets':[1,-1],'predictions':[0,0],'sum_residual':0,'half_sum_squared_residual':1},'entropy_examples':[{'probabilities':p,'entropy':-sum(x*math.log(x)for x in p)}for p in [[.5,.5],[.99,.01]]],'shared_network_one_update':shared_actor_critic(a['shared'])}
    theta0=a['worker_theta'];targets=a['worker_targets'];eta=a['worker_lr'];stale=theta0;fresh=theta0;stale_rows=[];fresh_rows=[]
    for i,target in enumerate(targets):
        grad=theta0-target;before=stale;stale-=eta*grad;stale_rows.append({'worker':i,'local_theta_used':theta0,'target':target,'gradient':grad,'global_before_apply':before,'global_after_apply':stale})
        grad=fresh-target;before=fresh;fresh-=eta*grad;fresh_rows.append({'worker':i,'local_theta_used':before,'target':target,'gradient':grad,'global_before_apply':before,'global_after_apply':fresh})
    mean_grad=np.mean([theta0-target for target in targets])
    g['C7-workers']={'loss_per_worker':'0.5 * (theta - target) ** 2','initial_theta':theta0,'learning_rate':eta,'stale_local_gradient_updates':stale_rows,'refreshed_gradient_updates':fresh_rows,'synchronous_mean_gradient':mean_grad,'synchronous_one_update_theta':theta0-eta*mean_grad,'normalization_note':'Synchronous result uses one mean-gradient update; sequential rows each use the full per-worker gradient.'}
    return g

def run(config):
    return plain({'schema':'hw4-2018-calculations','config':config,'groups':{**group_a(config),**group_b(config),**group_c(config)}})

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--config',default=str(Path(__file__).with_name('config-default.json')));p.add_argument('--output');args=p.parse_args();cfg=json.loads(Path(args.config).read_text(encoding='utf-8'));out=Path(args.output)if args.output else Path(args.config).with_name('results-'+cfg['name']+'.json');out.parent.mkdir(parents=True,exist_ok=True);result=run(cfg);out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps({'output':str(out),'groups':len(result['groups']),'name':cfg['name']}))
if __name__=='__main__':main()
