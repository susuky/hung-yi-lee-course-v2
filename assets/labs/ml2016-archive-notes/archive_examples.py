"""Worked examples for the 2016 archive source notes. Python standard library only."""
from fractions import Fraction as Q
from math import log, exp
import json
from pathlib import Path

def frac(q):
    return str(q)

def pegasos_steps(rounds=6):
    lam, w = Q(1,4), Q(0)
    data = [(Q(4),Q(1)),(Q(-2),Q(-1))]
    records=[]
    for t in range(1,rounds+1):
        margins=[y*w*x for x,y in data]
        active=[i for i,m in enumerate(margins) if m<1]
        eta=1/(lam*t)
        g=lam*w-sum((data[i][0]*data[i][1] for i in active),Q(0))/len(data)
        v=w-eta*g
        new=max(Q(-2),min(Q(2),v))
        objective=new*new/8+sum((max(Q(0),1-y*new*x) for x,y in data),Q(0))/2
        records.append({'t':t,'w_before':frac(w),'eta':frac(eta),'margins':[frac(m) for m in margins],
                        'active_indices':[i+1 for i in active],'batch_size':len(data),'gradient':frac(g),
                        'before_projection':frac(v),'w_after':frac(new),'objective':frac(objective)})
        w=new
    return records

def risk(q,t):
    return {'square':q*(1-t)**2+(1-q)*(1+t)**2,
            'logistic':q*log(1+exp(-t))+(1-q)*log(1+exp(t)),
            'hinge':q*max(0,1-t)+(1-q)*max(0,1+t)}

def examples():
    old=Q(9,10); new=Q(17,20)
    john_transition=Q(4,10)*Q(8,10)*Q(25,100)*Q(95,100)*Q(1,10)
    emission=Q(2,10)*Q(17,100)*Q(63,100)*Q(17,100)
    q=.7; best={'square':2*q-1,'logistic':log(q/(1-q)),'hinge':1.0}
    q4=.4; z=risk(q4,0); r4={n:risk(q4,t)[n] for n,t in
        {'square':2*q4-1,'logistic':log(q4/(1-q4)),'hinge':-1.0}.items()}
    return {
      'hmm':{'old_N_outgoing':[.05,.9,.1],'archive_N_outgoing':[.05,.85,.1],
          'old_sum':frac(Q(5,100)+old+Q(1,10)),'archive_sum':frac(Q(5,100)+new+Q(1,10)),
          'each_N_to_V_factor':frac(new/old),
          'john_transition':frac(john_transition),'john_emission':frac(emission),
          'john_joint':frac(john_transition*emission),'john_joint_decimal':float(john_transition*emission),
          'D_N_V_transition_old_product':frac(Q(1,2)*Q(19,20)*old*Q(1,2)),
          'D_N_V_transition_archive':frac(Q(1,2)*Q(19,20)*new*Q(1,2))},
      'pegasos':{'lambda':'1/4','radius':2,'data':[[4,1],[-2,-1]],'steps':pegasos_steps(),
          'no_bias_optimum':{'w':'1/2','objective':'1/32'},
          'free_bias_optimum':{'w':'1/3','b':'-1/3','objective':'1/72'},
          'penalized_bias_optimum':{'w':'2/5','b':'-1/5','objective':'1/40'},
          'C_equivalent':2},
      'conditional_risk':{'q':q,'optimal_scores':best,
          'minimum_risks':{n:risk(q,t)[n] for n,t in best.items()},
          'classification_error':.3,
          'q04_tie_positive':{'q':q4,'t':0,'error':.6,'bayes_error':.4,'classification_regret':.2,
              'surrogate_regrets':{n:z[n]-r4[n] for n in z}}}}

if __name__=='__main__':
    out=examples()
    Path(__file__).with_name('results.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(out,ensure_ascii=False,indent=2))
