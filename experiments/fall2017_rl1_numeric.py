"""Small, explicit calculations for Fall 2017 Deep RL (1).

Run from the extracted lesson bundle: python experiments/fall2017_rl1_numeric.py
The student graphs and maze follow official slides 39--42 and 56--58.
All other tiny numbers are teaching examples, not reported paper results.
"""
from pathlib import Path
import json
from collections import deque
import numpy as np

ROOT = Path(__file__).resolve().parents[1] if Path(__file__).parent.name == "experiments" else Path(__file__).parent
OUT = ROOT / "experiments/output/fall2017-rl1"

def plain(x):
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.generic): return x.item()
    if isinstance(x, dict): return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [plain(v) for v in x]
    return x

def softmax(x, axis=-1):
    y = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return y / y.sum(axis=axis, keepdims=True)

def sigmoid(x): return 1 / (1 + np.exp(-np.asarray(x)))

def finite_gradient(f, x, eps=1e-6):
    x = np.array(x, dtype=np.float64)
    out = np.zeros_like(x)
    for ix in np.ndindex(x.shape):
        a, b = x.copy(), x.copy()
        a[ix] += eps; b[ix] -= eps
        out[ix] = (f(a) - f(b)) / (2 * eps)
    return out

def student_mrp():
    names = ["C1", "C2", "C3", "Pass", "Pub", "Facebook", "Sleep"]
    P = np.zeros((7, 7), dtype=np.float64)
    rows = [{5:.5,1:.5}, {2:.8,6:.2}, {3:.6,4:.4}, {6:1}, {0:.2,1:.4,2:.4}, {5:.9,0:.1}, {6:1}]
    for s, row in enumerate(rows):
        for sp, p in row.items(): P[s, sp] = p
    r = np.array([-2,-2,-2,10,1,-1,0.], dtype=np.float64)
    return names, P, r

def mrp_calculations():
    names, P, r = student_mrp()
    records = {}
    for gamma in [0., .5, .9, 1.]:
        # Sleep is a zero-return terminal state; solve the transient submatrix.
        v = np.r_[np.linalg.solve(np.eye(6)-gamma*P[:6,:6], r[:6]), 0.]
        vi = np.zeros(7); history=[vi.copy()]
        for _ in range(10000):
            new=r+gamma*P@vi; new[-1]=0
            history.append(new.copy())
            if np.max(np.abs(new-vi)) < 1e-12: break
            vi=new
        records[str(gamma)]={"value":v,"bellman_residual":np.max(np.abs(v-r-gamma*P@v)),"sweeps":len(history)-1,"iteration_last":new,"first_five_sweeps":history[:6]}
    paths=[[0,1,2,3,6],[0,5,5,0,1,6],[0,1,2,4,1,2,3,6],[0,5,5,0,1,2,4],[0,5,5,5,0,1,2,4,1,6]]
    path_records=[]
    for path in paths:
        rewards=r[path[:-1]]
        path_records.append({"states":[names[s] for s in path],"terminal":path[-1]==6,"transition_rewards":rewards,"discounted_observed_return_gamma09":np.dot(.9**np.arange(len(rewards)),rewards),"undiscounted_observed_return":rewards.sum()})
    return {"states":names,"P":P,"reward_on_leaving_state":r,"values":records,"slide_paths":path_records,"terminal_convention":"R_(t+1)=r(S_t); Sleep has no further reward. A displayed path ending at Pub is a prefix."}

def student_mdp():
    names=["Facebook","C1","C2","C3","Sleep"]
    actions=[["Facebook","Quit"],["Facebook","Study"],["Sleep","Study"],["Pub","Study"],["terminal","terminal"]]
    P=np.zeros((5,2,5),dtype=np.float64)
    P[0,0,0]=1;P[0,1,1]=1
    P[1,0,0]=1;P[1,1,2]=1
    P[2,0,4]=1;P[2,1,3]=1
    P[3,0,1:4]=[.2,.4,.4];P[3,1,4]=1
    P[4,:,4]=1
    R=np.array([[-1,0],[-1,-2],[0,-2],[1,10],[0,0.]],dtype=np.float64)
    return names,actions,P,R

def evaluate_policy(pi,gamma=.9):
    names,actions,P,R=student_mdp()
    pi=np.asarray(pi,dtype=np.float64)
    Ppi=np.einsum('sa,san->sn',pi,P)
    rpi=(pi*R).sum(axis=1)
    v=np.r_[np.linalg.solve(np.eye(4)-gamma*Ppi[:4,:4],rpi[:4]),0.]
    q=R+gamma*np.einsum('san,n->sa',P,v)
    d0=np.array([0,1,0,0,0.])
    rho=np.linalg.solve(np.eye(5)-gamma*Ppi.T,d0)
    grad=rho[:,None]*pi*(q-v[:,None]);grad[-1]=0
    return {"pi":pi,"Ppi":Ppi,"Rpi":rpi,"V":v,"Q":q,"J":v[1],"rho":rho,"normalized_d":(1-gamma)*rho,"gradient_logits":grad}

def value_iteration(P,R,gamma=.9,tol=1e-13):
    v=np.zeros(P.shape[0]);history=[v.copy()]
    for _ in range(100000):
        q=R+gamma*np.einsum('san,n->sa',P,v)
        new=q.max(axis=1);new[-1]=0
        history.append(new.copy())
        if np.max(np.abs(new-v))<tol: break
        v=new
    q=R+gamma*np.einsum('san,n->sa',P,new)
    return new,q,history

def mdp_calculations():
    names,actions,P,R=student_mdp()
    v,q,history=value_iteration(P,R)
    logits=np.array([[.2,-.2],[-.3,.3],[.1,-.1],[-.2,.2],[0,0.]])
    fixed=evaluate_policy(softmax(logits))
    fd=finite_gradient(lambda z:evaluate_policy(softmax(z))["J"],logits)
    # One Q-learning sample from C3/Pub with s'=C2.
    old_q=np.array([[0,.5],[.2,1.],[0,2.],[1.,4.],[0,0.]])
    expected=R[3,0]+.9*np.dot(P[3,0],old_q.max(axis=1))
    target=1+.9*old_q[2].max();alpha=.25
    return {"states":names,"actions":actions,"P":P,"R":R,"gamma":.9,"V_star":v,"Q_star":q,"greedy_policy":[actions[s][int(q[s].argmax())] for s in range(4)],"value_iteration_first_sweeps":history,"fixed_policy_logits":logits,"fixed_policy":fixed,"finite_difference_gradient":fd,"gradient_error":np.max(np.abs(fd-fixed['gradient_logits'])),"sample_q_learning":{"old_Q":old_q,"state":"C3","action":"Pub","observed_next":"C2","r":1,"expected_backup":expected,"sample_target":target,"alpha":alpha,"new_Q_C3_Pub":old_q[3,0]+alpha*(target-old_q[3,0])}}

def reward_and_belief():
    # Hidden ball direction is R or L. A noisy cue reports R with .8/.2 probability.
    prior=np.array([.5,.5]);likelihood=np.array([.8,.2]);first=prior*likelihood;first/=first.sum()
    transition=np.array([[.9,.1],[.1,.9]])
    predicted=first@transition;second=predicted*likelihood;second/=second.sum()
    return {"score_thu":[0,5,20],"rewards_thu":np.diff([0,5,20]),"score_mon":[0,5,10],"rewards_mon":np.diff([0,5,10]),"discount_choice":{"now_reward":3,"wait_rewards":[0,0,5],"threshold":np.sqrt(3/5),"gamma05_wait_return":.5**2*5,"gamma09_wait_return":.9**2*5},"belief":{"states":["right","left"],"prior":prior,"likelihood_report_right":likelihood,"posterior1":first,"transition":transition,"predicted2":predicted,"posterior2":second}}

def reinforce_enumeration():
    # Two decision times, three nonterminal states; four possible trajectories.
    gamma=.8;pi=np.full((3,2),.5)
    r0=np.array([0.,1.]);r1=np.array([[4.,-2.],[1.,2.]])
    child=(pi[1:]*r1).sum(axis=1)
    q0=r0+gamma*child;v0=np.dot(pi[0],q0)
    baseline=np.r_[v0,child];records=[]
    for a0 in range(2):
        for a1 in range(2):
            state1=1+a0;G1=r1[a0,a1];G0=r0[a0]+gamma*G1
            score0=np.zeros((3,2));score1=score0.copy()
            score0[0]=np.eye(2)[a0]-pi[0]
            score1[state1]=np.eye(2)[a1]-pi[state1]
            full=G0*(score0+score1)
            rtg=G0*score0+gamma*G1*score1
            centered=(G0-v0)*score0+gamma*(G1-child[a0])*score1
            records.append({"actions":[a0,a1],"states":[0,state1],"probability":.25,"rewards":[r0[a0],G1],"returns":[G0,G1],"full_return_estimator":full,"return_to_go_estimator":rtg,"baseline_estimator":centered})
    estimators={}
    for key in ['full_return_estimator','return_to_go_estimator','baseline_estimator']:
        samples=np.array([d[key] for d in records]);mean=samples.mean(axis=0)
        estimators[key]={"mean":mean,"total_variance":np.sum(np.mean((samples-mean)**2,axis=0))}
    def objective(z):
        p=softmax(z);return np.dot(p[0],r0+gamma*(p[1:]*r1).sum(axis=1))
    fd=finite_gradient(objective,np.zeros((3,2)))
    return {"gamma":gamma,"pi":pi,"baseline_V":baseline,"J":v0,"trajectories":records,"estimators":estimators,"finite_difference_gradient":fd,"gradient_error":np.max(np.abs(fd-estimators['baseline_estimator']['mean']))}

def deterministic_gradient():
    states=np.array([[1.,.5],[-.5,1.],[.2,-.3]])
    weights=np.array([.4,-.2,.1]);target=np.array([.8,-.4,.2]);probs=np.array([.2,.5,.3])
    X=np.c_[states,np.ones(3)];action=np.tanh(X@weights)
    value=-(action-target)**2
    dq_da=-2*(action-target);da_du=(1-action**2)[:,None]*X
    grad=np.sum(probs[:,None]*dq_da[:,None]*da_du,axis=0)
    fd=finite_gradient(lambda w:np.dot(probs,-(np.tanh(X@w)-target)**2),weights)
    return {"states":states,"weights":weights,"target":target,"state_probability":probs,"actions":action,"Q":value,"J":probs@value,"dQ_da":dq_da,"da_du":da_du,"gradient":grad,"finite_difference":fd,"gradient_error":np.max(abs(fd-grad)),"eta":.1,"updated_weights":weights+.1*grad}

def linear_q_network():
    # A shape-explicit minimal Q-network; the output is one value per action.
    x=np.array([.5,-1.,1.]);W=np.array([[.2,-.1,.3],[-.4,.5,.1],[.3,.2,-.2]])
    xp=np.array([1.,.25,1.]);action=1;reward=2.;gamma=.9
    q=W@x;nextq=W@xp;target=reward+gamma*nextq.max();error=q[action]-target
    grad=np.zeros_like(W);grad[action]=error*x
    eta=.1;updated=W-eta*grad
    return {"x":x,"W":W,"x_next":xp,"action_index":action,"reward":reward,"gamma":gamma,"Q":q,"Q_next":nextq,"target_detached":target,"loss_half_squared":.5*error**2,"gradient":grad,"eta":eta,"updated_W":updated,"updated_Q_current":updated@x,"scalar_interface_parameters":W.reshape(-1),"scalar_interface_feature_action1":np.kron(np.eye(3)[action],x),"scalar_interface_value":np.dot(W.reshape(-1),np.kron(np.eye(3)[action],x))}

MAZE_VALUES = [
 [None,-14,-13,-12,-11,-10,-9,None],
 [-16,-15,None,None,-12,None,-8,None],
 [None,-16,-17,None,None,-6,-7,None],
 [None,None,-18,-19,None,-5,None,None],
 [None,-24,None,-20,None,-4,-3,None],
 [None,-23,-22,-21,-22,None,-2,-1]]
DIRECTIONS=[(-1,0),(0,1),(1,0),(0,-1)]

def maze_environment():
    cells=[(r,c) for r,row in enumerate(MAZE_VALUES) for c,x in enumerate(row) if x is not None]
    goal=(5,8);cells.append(goal);index={cell:i for i,cell in enumerate(cells)}
    next_state=np.zeros((len(cells),4),dtype=int);reward=-np.ones_like(next_state,dtype=np.float64)
    for s,(r,c) in enumerate(cells):
        for a,(dr,dc) in enumerate(DIRECTIONS):
            next_state[s,a]=index.get((r+dr,c+dc),s)
    next_state[-1]=len(cells)-1;reward[-1]=0
    return cells,index,next_state,reward

def maze_calculations():
    cells,index,ns,r=maze_environment();terminal=len(cells)-1
    distance={terminal:0};queue=deque([terminal])
    while queue:
        sp=queue.popleft()
        for s in range(terminal):
            if s not in distance and sp in ns[s]: distance[s]=distance[sp]+1;queue.append(s)
    v=-np.array([distance[s] for s in range(len(cells))],dtype=np.float64)
    q=r+v[ns];policy=np.argmax(q,axis=1)
    source=np.array([MAZE_VALUES[rr][cc] for rr,cc in cells[:-1]],dtype=float)
    s=index[(1,0)];path=[s]
    for _ in range(100):
        if s==terminal:break
        s=ns[s,policy[s]];path.append(s)
    return {"cells":cells,"start":index[(1,0)],"terminal":terminal,"next_state":ns,"R":r,"action_names":["N","E","S","W"],"value":v,"Q":q,"policy":policy,"source_values":source,"source_max_error":np.max(abs(source-v[:-1])),"path_state_ids":path,"path_cells":[cells[s] for s in path],"path_length":len(path)-1,"terminal_note":"The external Goal is one move to the right of the slide's final -1 cell. Walls leave the agent in place and cost -1."}

def muse_calculations():
    context_words=np.array([[.1,.2],[.2,.1],[.1,.5]])
    h=context_words.sum(axis=0);Q=np.array([[1.,-.2],[-.5,.7],[.2,.3]])
    logits=Q@h;policy=softmax(logits);q=sigmoid(logits)
    eps=.05;explore=np.full(3,eps/3);explore[q.argmax()]+=1-eps
    u=np.array([.4,-.2]);v=np.array([[.3,.8],[-.5,.1],[.2,-.4]])
    scores=v@u;labels=np.array([1.,0.,0.]);probs=sigmoid(scores)
    objective=-np.logaddexp(0,-scores[0])-np.logaddexp(0,scores[1:]).sum()
    coeff=labels-probs;grad_u=coeff@v;grad_v=coeff[:,None]*u
    packed=np.r_[u,v.ravel()]
    def f(z):
        dots=z[2:].reshape(3,2)@z[:2]
        return -np.logaddexp(0,-dots[0])-np.logaddexp(0,dots[1:]).sum()
    fd=finite_gradient(f,packed);eta=.1;new_u=u+eta*grad_u;new_v=v+eta*grad_v
    reward=float(probs[0]);selected=1
    value_loss=-(reward*np.log(q[selected])+(1-reward)*np.log1p(-q[selected]))
    value_logit_grad=q[selected]-reward
    # Positive-only log-sigmoid reward for a separate one-step illustration.
    # The paper's full MUSE-Policy reward is the SGNS log objective; the
    # walkthrough computes its sampled gradient alongside this alternative.
    sampled_logit_gradient=np.log(reward)*(np.eye(3)[selected]-policy)
    neg_rewards=np.array([-1.,-3.]);two_p=np.array([.5,.5])
    single_gradients=neg_rewards[:,None]*(np.eye(2)-two_p)
    expected=two_p@single_gradients
    return {"context_word_vectors":context_words,"context_sum":h,"selector_Q":Q,"logits":logits,"policy_softmax_logits":policy,"value_sigmoid_logits":q,"softmax_of_sigmoid_for_comparison":softmax(q),"epsilon":eps,"epsilon_greedy_probabilities":explore,"sgns":{"U_target":u,"V_positive_then_negatives":v,"dot_products":scores,"sigmoids":probs,"log_objective":objective,"gradient_U":grad_u,"gradient_V":grad_v,"finite_difference":fd,"gradient_error":np.max(abs(fd-np.r_[grad_u,grad_v.ravel()])) ,"eta":eta,"updated_U":new_u,"updated_V":new_v,"updated_objective":f(np.r_[new_u,new_v.ravel()])},"selector_value_update":{"selected_index":selected,"reward_positive_collocation":reward,"binary_cross_entropy":value_loss,"loss_gradient_selected_logit":value_logit_grad,"loss_gradient_selected_Q_row":value_logit_grad*h,"note":"One-step expected collocation reward regression; no temporal bootstrap term."},"selector_policy_sample":{"selected_index":selected,"log_reward":np.log(reward),"ascent_gradient_logits":sampled_logit_gradient},"negative_reward_expectation":{"rewards":neg_rewards,"probabilities":two_p,"sampled_gradients":single_gradients,"expected_gradient":expected,"baseline":two_p@neg_rewards,"centered_sampled_gradients":(neg_rewards-two_p@neg_rewards)[:,None]*(np.eye(2)-two_p)}}

def make_figures(results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    OUT.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':12,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':140})
    fig,ax=plt.subplots(figsize=(9,4.8));names=results['student_mrp']['states'][:-1]
    for g,data in results['student_mrp']['values'].items():ax.plot(names,np.asarray(data['value'])[:-1],marker='o',label=f'gamma = {g}')
    ax.axhline(0,color='#888',lw=.8);ax.set_ylabel('Expected discounted return');ax.legend(ncol=2);fig.tight_layout();fig.savefig(OUT/'mrp-discount.png');plt.close(fig)
    m=results['maze'];fig,ax=plt.subplots(figsize=(8,5));ax.set_facecolor('#152b37')
    for i,(row,col) in enumerate(m['cells']):
        from matplotlib.patches import Rectangle
        ax.add_patch(Rectangle((col-.5,row-.5),1,1,facecolor='#e8f2ef' if i!=m['terminal'] else '#ffd46c',edgecolor='#8faaa9'))
        ax.text(col,row-.14,'Goal' if i==m['terminal'] else str(int(m['value'][i])),ha='center',va='center',fontsize=12)
        if i!=m['terminal']:
            dr,dc=DIRECTIONS[int(m['policy'][i])];ax.arrow(col,row+.15,.21*dc,.21*dr,head_width=.10,head_length=.08,color='#087d83',length_includes_head=True)
    ax.set_xlim(-.6,8.6);ax.set_ylim(5.6,-.6);ax.set_aspect('equal');ax.set_xticks(range(9));ax.set_yticks(range(6));ax.set_title('Original slide maze: value and shortest-path policy');fig.tight_layout();fig.savefig(OUT/'maze-values.png');plt.close(fig)
    e=results['reinforce'];fig,axes=plt.subplots(1,2,figsize=(10,4.3));keys=['full_return_estimator','return_to_go_estimator','baseline_estimator'];labels=['Full return','Return to go','State baseline'];
    axes[0].bar(labels,[e['estimators'][k]['total_variance'] for k in keys],color=['#7996b0','#34939a','#cf9c44']);axes[0].set_ylabel('Sum of coordinate variances');axes[0].tick_params(axis='x',rotation=18)
    axes[1].bar(range(6),np.ravel(e['estimators']['baseline_estimator']['mean']),color='#34939a');axes[1].axhline(0,color='#777',lw=.7);axes[1].set_xticks(range(6),['s0/a0','s0/a1','s1/a0','s1/a1','s2/a0','s2/a1'],rotation=30);axes[1].set_ylabel('Exact expected policy gradient');fig.tight_layout();fig.savefig(OUT/'policy-gradient-variance.png');plt.close(fig)
    u=results['muse'];fig,ax=plt.subplots(figsize=(8,4));x=np.arange(3);ax.bar(x-.25,u['policy_softmax_logits'],width=.25,label='Policy / Boltzmann');ax.bar(x,u['value_sigmoid_logits'],width=.25,label='Value estimates');ax.bar(x+.25,u['epsilon_greedy_probabilities'],width=.25,label='Epsilon-greedy action probability');ax.set_xticks(x,['sense 1','sense 2','sense 3']);ax.set_ylim(0,1.05);ax.legend();fig.tight_layout();fig.savefig(OUT/'muse-selector.png');plt.close(fig)

def main():
    results={'reward_belief':reward_and_belief(),'student_mrp':mrp_calculations(),'student_mdp':mdp_calculations(),'reinforce':reinforce_enumeration(),'deterministic_pg':deterministic_gradient(),'q_network':linear_q_network(),'maze':maze_calculations(),'muse':muse_calculations()}
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'numeric-results.json').write_text(json.dumps(plain(results),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    make_figures(results)
    print(json.dumps({'groups':len(results),'maze_source_error':results['maze']['source_max_error'],'mdp_gradient_error':results['student_mdp']['gradient_error'],'reinforce_gradient_error':results['reinforce']['gradient_error'],'muse_gradient_error':results['muse']['sgns']['gradient_error'],'output':str(OUT)},indent=2))

if __name__=='__main__':main()
