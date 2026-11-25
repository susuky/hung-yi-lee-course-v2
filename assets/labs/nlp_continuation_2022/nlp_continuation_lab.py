"""Small, explicit models for the two 2022 NLP continuation lessons.

All arrays, reductions, random uniforms and update counts come from the JSON
configuration.  The examples use NumPy and run entirely on the local machine.
"""
from __future__ import annotations
import argparse
import itertools
import json
import math
from pathlib import Path
import numpy as np


def arr(x):
    return np.asarray(x, dtype=float)


def softmax(x):
    x = np.asarray(x)
    z = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def logsoftmax(x):
    x = np.asarray(x)
    z = x - np.max(x, axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def onehot(y, k):
    return np.eye(k)[y]


def kl(p, q):
    p, q = np.asarray(p), np.asarray(q)
    mask = p > 0
    return np.sum(p[mask] * (np.log(p[mask]) - np.log(q[mask])))


def plain(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    return x


def cosine_distance(a, h):
    a, h = arr(a), arr(h)
    an, hn = np.linalg.norm(a), np.linalg.norm(h)
    c = np.dot(a, h) / (an * hn)
    grad = -a / (an * hn) + c * h / (hn * hn)
    return 1 - c, grad


def generator_objective(c, g, W, b, defense=False):
    """One-position soft generator; mean of clean/generated CE in defense."""
    E, clean = arr(c['embeddings']), arr(c['clean_embedding'])
    U, tau = arr(c['uniforms']), c['temperature']
    l1, l2 = c['lambda1'], c['lambda2']
    noise = -np.log(-np.log(U))
    s = softmax((g + noise) / tau)
    h = s @ E
    p = softmax(h @ W + b)
    pc = softmax(clean @ W + b)
    yv = onehot(c['label'], len(p))
    sem, dsem = cosine_distance(clean, h)
    pi = softmax(g)
    rec = -np.log(pi[c['original_index']])
    drec = pi - onehot(c['original_index'], len(pi))
    if defense:
        pred_loss = -0.5 * (np.log(p[c['label']]) + np.log(pc[c['label']]))
        dz = 0.5 * (p - yv)
        dzc = 0.5 * (pc - yv)
    else:
        pred_loss = np.log(p[c['label']])
        dz = yv - p
        dzc = np.zeros_like(dz)
    loss = l1 * (l2 * rec + (1-l2) * sem) + (1-l1) * pred_loss
    dh = l1 * (1-l2) * dsem + (1-l1) * (W @ dz)
    ds = E @ dh
    dg = l1 * l2 * drec + s * (ds - s @ ds) / tau
    dW = (1-l1) * (np.outer(h, dz) + np.outer(clean, dzc))
    db = (1-l1) * (dz + dzc)
    decoded_index = int(np.argmax(g))
    decoded_embedding = E[decoded_index]
    decoded_probabilities = softmax(decoded_embedding @ W + b)
    return dict(loss=loss, reconstruction=rec, semantic_distance=sem,
                prediction_loss=pred_loss, gumbel=noise, soft_tokens=s,
                soft_embedding=h, probabilities=p, clean_probabilities=pc,
                generator_probabilities=pi, grad_g=dg, grad_W=dW, grad_b=db,
                decoded_index=decoded_index, decoded_embedding=decoded_embedding,
                decoded_probabilities=decoded_probabilities)


def case_a1(c):
    a, h = arr(c['original_embedding']), arr(c['generated_embedding'])
    sem, grad = cosine_distance(a, h)
    rec = -np.log(arr(c['reconstruction_probabilities'])).sum()
    adv = math.log(c['victim_gold_probability'])
    defense = -np.log(arr(c['defender_gold_probabilities'])).mean()
    l1, l2 = c['lambda1'], c['lambda2']
    return dict(reconstruction_sum=rec, cosine_similarity=1-sem,
                semantic_distance=sem, semantic_gradient=grad,
                attack_log_probability=adv, defense_mean_ce=defense,
                reconstruction_weight=l1*l2, semantic_weight=l1*(1-l2),
                classifier_weight=1-l1,
                attack_total=l1*(l2*rec+(1-l2)*sem)+(1-l1)*adv,
                defense_total=l1*(l2*rec+(1-l2)*sem)+(1-l1)*defense)


def case_a2(c):
    p, U = arr(c['probabilities']), arr(c['uniforms'])
    noise = -np.log(-np.log(U))
    scores = np.log(p) + noise
    idx = int(np.argmax(scores))
    rows = []
    for tau in c['temperatures']:
        s = softmax(scores/tau)
        rows.append(dict(temperature=tau, probabilities=s,
                         jacobian=(np.diag(s)-np.outer(s,s))/tau))
    return dict(log_probabilities=np.log(p), gumbel=noise, noisy_scores=scores,
                hard_index=idx, hard_onehot=onehot(idx,len(p)), relaxations=rows)


def chain_case(c, straight_through=False):
    l, U, E, W, b = (arr(c[k]) for k in ['logits','uniforms','embeddings','W','b'])
    tau = c['temperature']
    noise = -np.log(-np.log(U))
    s = softmax((l+noise)/tau)
    idx = int(np.argmax(s))
    used = onehot(idx,len(s)) if straight_through else s
    h = used @ E
    z = h @ W+b
    p = softmax(z)
    dz = p-onehot(c['label'],len(p))
    dh = W @ dz
    ds = E @ dh
    dl = s*(ds-s@ds)/tau
    return dict(mode='hard forward / soft backward' if straight_through else 'soft forward / soft backward',
                gumbel=noise, soft_tokens=s, forward_tokens=used, hard_index=idx,
                embedding=h, class_logits=z, probabilities=p, loss=-np.log(p[c['label']]),
                grad_class_logits=dz, grad_embedding=dh, grad_soft_tokens=ds,
                grad_generator_logits=dl, grad_embeddings=np.outer(used,dh),
                grad_W=np.outer(h,dz), grad_b=dz,
                updated_generator_logits=l-c['learning_rate']*dl,
                surrogate_jacobian=(np.diag(s)-np.outer(s,s))/tau)


def case_a5(c):
    logits, pred = arr(c['action_logits']), arr(c['gold_probabilities'])
    pi = softmax(logits)
    rows = []
    for i,j in itertools.product(range(5),repeat=2):
        score = np.concatenate([onehot(i,5)-pi[0],onehot(j,5)-pi[1]])
        rows.append(dict(actions=[i,j], probability=pi[0,i]*pi[1,j],
                         gold_probability=pred[i,j], score_gradient=score,
                         probability_reward=c['clean_gold_probability']-pred[i,j],
                         log_reward=math.log(c['clean_gold_probability'])-math.log(pred[i,j])))
    P = arr([r['probability'] for r in rows])
    S = arr([r['score_gradient'] for r in rows])
    norms = (S*S).sum(axis=1)
    out={}
    for name in ['probability_reward','log_reward']:
        R=arr([r[name] for r in rows]); mu=P@R
        grad=np.sum(P[:,None]*R[:,None]*S,axis=0)
        opt=np.sum(P*R*norms)/np.sum(P*norms)
        bs=[]
        for label, baseline in [('zero',0.),('mean_reward',mu),('variance_optimal',opt)]:
            vectors=(R-baseline)[:,None]*S
            expected=(P[:,None]*vectors).sum(axis=0)
            variance=np.sum(P*np.sum(vectors*vectors,axis=1))-expected@expected
            bs.append(dict(name=label,baseline=baseline,expected_gradient=expected,total_coordinate_variance=variance))
        out[name]=dict(expected_reward=mu,gradient=grad.reshape(2,5),baselines=bs,
                       updated_logits=logits+c['learning_rate']*grad.reshape(2,5))
    return dict(action_probabilities=pi,rows=rows,probability_sum=P.sum(),
                expected_score_gradient=(P[:,None]*S).sum(axis=0),objectives=out)


def case_a6(c):
    x,w=arr(c['embedding']),arr(c['w']); b=c['b']; eps=c['epsilon']
    def score(d):
        z=(x+d)@w+b; p=1/(1+np.exp(-z))
        return dict(delta=d,logit=z,gold_probability=p,loss=-np.log(p),gradient=(p-1)*w)
    cases={}
    for kind in ['l2','linf']:
        d=np.zeros_like(x); rows=[score(d.copy())]
        for _ in range(c['steps']):
            d=d+c['step_size']*rows[-1]['gradient']
            if kind=='l2':
                d=d*min(1.,eps/max(np.linalg.norm(d),1e-300))
            else:
                d=np.clip(d,-eps,eps)
            rows.append(score(d.copy()))
        exact=-eps*w/np.linalg.norm(w) if kind=='l2' else -eps*np.sign(w)
        cases[kind]=dict(iterations=rows,closed_form=score(exact),
                         final_l2=np.linalg.norm(d),final_linf=np.max(np.abs(d)))
    return cases


def case_a7(c):
    E,W,b,a=(arr(c[k]) for k in ['embeddings','W','b','weight_logits'])
    alpha=c['entropy_coefficient']; lr=c['learning_rate']
    def calc(a):
        s=softmax(a); h=s@E; p=softmax(h@W+b)
        ce=-np.log(p[c['label']]); entropy=-np.sum(s*np.log(s))
        dh=W@(p-onehot(c['label'],len(p)))
        ds=E@dh+alpha*(np.log(s)+1)
        da=s*(ds-s@ds)
        return dict(weights=s,embedding=h,probabilities=p,ce=ce,entropy=entropy,
                    objective=ce-alpha*entropy,grad_weights=ds,grad_weight_logits=da)
    first=calc(a); updated=a+lr*first['grad_weight_logits']
    return dict(before=first,updated_weight_logits=updated,after=calc(updated))


def case_a8(c):
    E,W,b,a=(arr(c[k]) for k in ['embeddings','W','b','weight_logits'])
    alpha,beta=c['entropy_coefficient'],c['kl_coefficient']; ci=c['clean_index']
    def calc(E,W,b,a):
        s=softmax(a); clean=E[ci]; h=s@E
        pc=softmax(clean@W+b); pa=softmax(h@W+b)
        kval=kl(pc,pa); entropy=-np.sum(s*np.log(s)); ce=-np.log(pc[c['label']])
        u=np.log(pc/pa)
        gc=pc-onehot(c['label'],len(pc))+beta*pc*(u-pc@u)
        ga=beta*(pa-pc)
        dh=W@ga; ds=E@dh+alpha*(np.log(s)+1)
        da=s*(ds-s@ds)
        dE=np.outer(s,dh); dE[ci]+=W@gc
        dW=np.outer(clean,gc)+np.outer(h,ga); db=gc+ga
        return dict(weights=s,clean_embedding=clean,adversarial_embedding=h,
                    clean_probabilities=pc,adversarial_probabilities=pa,clean_ce=ce,
                    kl_clean_to_adversarial=kval,entropy=entropy,
                    objective=ce+beta*kval-alpha*entropy,
                    grad_clean_logits=gc,grad_adversarial_logits=ga,
                    grad_weight_logits=da,grad_embeddings=dE,grad_W=dW,grad_b=db)
    before=calc(E,W,b,a); a2=a+c['inner_learning_rate']*before['grad_weight_logits']
    outer=calc(E,W,b,a2); lr=c['outer_learning_rate']
    E2=E-lr*outer['grad_embeddings']; W2=W-lr*outer['grad_W']; b2=b-lr*outer['grad_b']
    return dict(before_inner=before,updated_weight_logits=a2,outer_at_fixed_weights=outer,
                updated_embeddings=E2,updated_W=W2,updated_b=b2,after_outer=calc(E2,W2,b2,a2))


def case_a9(c):
    xa,xb,ya,yb,W,b=(arr(c[k]) for k in ['x_a','x_b','y_a','y_b','W','b'])
    lam=c['lambda']; h=lam*xa+(1-lam)*xb; q=lam*ya+(1-lam)*yb
    z=h@W+b; p=softmax(z); ce=-q@np.log(p); H=-np.sum(q[q>0]*np.log(q[q>0]))
    dz=p-q; dh=W@dz; dW=np.outer(h,dz)
    return dict(mixed_feature=h,mixed_target=q,class_logits=z,probabilities=p,
                cross_entropy=ce,target_entropy=H,kl_target_to_prediction=kl(q,p),
                grad_logits=dz,grad_mixed_feature=dh,grad_W=dW,grad_b=dz,
                grad_x_a=lam*dh,grad_x_b=(1-lam)*dh,
                grad_lambda_cross_entropy=-(ya-yb)@np.log(p)+dh@(xa-xb),
                updated_W=W-c['learning_rate']*dW,updated_b=b-c['learning_rate']*dz)


def case_a10(c):
    logits,x,W,target,candidates=(arr(c[k]) for k in ['detector_logits','context','regression_W','target','candidate_embeddings'])
    probs=softmax(logits); predicted=np.argmax(probs,axis=1)
    y=x@W; diff=y-target; mse=np.mean(diff*diff); dy=2*diff/len(diff)
    distances=np.sum((candidates-y)**2,axis=1); order=np.argsort(distances,kind='stable')
    return dict(detector_probabilities=probs,detector_classes=predicted,
                flagged_positions=np.flatnonzero(predicted==c['perturbed_class']),
                regression_prediction=y,mse_mean=mse,grad_prediction=dy,
                grad_regression_W=np.outer(x,dy),grad_context=W@dy,
                squared_distances=distances,nearest_order=order,
                nearest_word=c['candidate_words'][int(order[0])],
                updated_regression_W=W-c['learning_rate']*np.outer(x,dy))


def case_a11(c):
    rows=[]
    for word in c['words']:
        eligible=word['log_frequency']<c['delta']
        cand=max(word['candidates'],key=lambda k:k['log_frequency'])
        replace=eligible and cand['log_frequency']>word['log_frequency']
        rows.append(dict(original=word['word'],original_log_frequency=word['log_frequency'],
                         eligible=eligible,best_candidate=cand['word'],best_log_frequency=cand['log_frequency'],
                         replaced=replace,result=cand['word'] if replace else word['word']))
    p,q=arr(c['original_probabilities']),arr(c['transformed_probabilities'])
    y=int(np.argmax(p)); drop=p[y]-q[y]
    return dict(replacements=rows,original_predicted_class=y,
                original_class_probability=p[y],same_class_after_probability=q[y],
                probability_drop=drop,gamma=c['gamma'],flagged=bool(drop>c['gamma']),
                transformed_predicted_class=int(np.argmax(q)))


def case_a12(c):
    clean=arr(c['validation_clean_drops'])
    candidates=sorted(set(c['threshold_candidates']))
    calibration=[dict(threshold=t,false_positives=int(np.sum(clean>t)),
                      fpr=float(np.mean(clean>t))) for t in candidates]
    threshold=next(r['threshold'] for r in calibration if r['fpr']<=c['maximum_validation_fpr'])
    drops=arr(c['test_drops']); y=np.asarray(c['test_is_attack'],dtype=bool); pred=drops>threshold
    tp=int(np.sum(pred&y));fp=int(np.sum(pred&~y));fn=int(np.sum(~pred&y));tn=int(np.sum(~pred&~y))
    precision=tp/(tp+fp) if tp+fp else 0.; recall=tp/(tp+fn) if tp+fn else 0.
    truth=np.asarray(c['task_gold']);before=np.asarray(c['task_predictions_before']);after=np.asarray(c['task_predictions_after'])
    return dict(calibration=calibration,selected_gamma=threshold,flags=pred,
                confusion=dict(tp=tp,fp=fp,fn=fn,tn=tn),precision=precision,recall=recall,
                f1=2*tp/(2*tp+fp+fn),test_fpr=fp/(fp+tn),
                task_accuracy_before=np.mean(before==truth),task_accuracy_after=np.mean(after==truth),
                static_attack_accuracy=c['static_correct']/c['evaluation_count'],
                regenerated_attack_accuracy=c['regenerated_correct']/c['evaluation_count'])


def run_a(c):
    funcs=[case_a1,case_a2,lambda z:chain_case(z,False),lambda z:chain_case(z,True),
           case_a5,case_a6,case_a7,case_a8,case_a9,case_a10,case_a11,case_a12]
    return plain({f'A{i:02d}':f(c[f'A{i:02d}']) for i,f in enumerate(funcs,1)})


def train_a(c):
    g=arr(c['initial_generator_logits']); W=arr(c['initial_defender_W']); b=arr(c['initial_defender_b'])
    victimW=arr(c['victim_W']); victimb=arr(c['victim_b']); trace=[]
    def record(phase,round_index,step_index,result,before_g,before_W,before_b):
        trace.append(dict(phase=phase,round=round_index,within_round=step_index,
                          generator_logits_before=before_g,defender_W_before=before_W,defender_b_before=before_b,
                          evaluated=result,generator_logits_after=g.copy(),
                          defender_W_after=W.copy(),defender_b_after=b.copy(),
                          victim_after=generator_objective(c,g,victimW,victimb,False),
                          defender_after=generator_objective(c,g,W,b,True)))
    initial=dict(generator_logits=g.copy(),defender_W=W.copy(),defender_b=b.copy(),
                 victim=generator_objective(c,g,victimW,victimb,False),
                 defender=generator_objective(c,g,W,b,True))
    for rnd in range(1,c['rounds']+1):
        bg,bW,bb=g.copy(),W.copy(),b.copy()
        v=generator_objective(c,g,victimW,victimb,False)
        g=g-c['generator_learning_rate']*v['grad_g']
        record('attack',rnd,0,v,bg,bW,bb)
        for k in range(1,c['defense_steps_per_attack']+1):
            bg,bW,bb=g.copy(),W.copy(),b.copy()
            v=generator_objective(c,g,W,b,True)
            g=g-c['generator_learning_rate']*v['grad_g']
            W=W-c['defender_learning_rate']*v['grad_W']
            b=b-c['defender_learning_rate']*v['grad_b']
            record('defense',rnd,k,v,bg,bW,bb)
    return plain(dict(initial=initial,updates=len(trace),trace=trace,
                      final=dict(generator_logits=g,defender_W=W,defender_b=b,
                                 victim=generator_objective(c,g,victimW,victimb,False),
                                 defender=generator_objective(c,g,W,b,True))))


def case_b1(c):
    x,W,b,teacher=(arr(c[k]) for k in ['x','W','b','teacher_logits'])
    tau=c['temperature']; z=x@W+b; p=softmax(z/tau); q=softmax(teacher/tau)
    dz=tau*(p-q); hard=int(np.argmax(teacher)); p1=softmax(z)
    hardgrad=p1-onehot(hard,len(p1))
    return dict(student_logits=z,student_soft_probabilities=p,teacher_soft_probabilities=q,
                soft_cross_entropy=-q@np.log(p),soft_kl=kl(q,p),scaled_kl=tau*tau*kl(q,p),
                grad_logits_scaled_kl=dz,grad_W_scaled_kl=np.outer(x,dz),grad_b_scaled_kl=dz,
                grad_x_scaled_kl=W@dz,updated_W=W-c['learning_rate']*np.outer(x,dz),
                updated_b=b-c['learning_rate']*dz,hard_label=hard,
                hard_probabilities=p1,hard_cross_entropy=-np.log(p1[hard]),
                grad_logits_hard=hardgrad,grad_W_hard=np.outer(x,hardgrad))


def case_b2(c):
    rows=[]
    for row in c['bleu_rows']:
        rows.append(dict(**row,imitator_minus_official=row['imitator']-row['official']))
    chars=c['characters']; free=c['free_characters']; per=c['usd_per_million_characters']
    hours=c['sentences']*c['seconds_per_query']/3600
    return dict(bleu_comparisons=rows,paid_characters=max(chars-free,0),
                historical_google_usd=max(chars-free,0)*per/1e6,
                historical_subscription_usd=c['subscription_usd'],
                unused_subscription_characters=c['subscription_character_limit']-chars,
                assumed_machine_hours=hours,assumed_machine_usd=hours*c['usd_per_machine_hour'])


def case_b3(c):
    both=c['both_success']; surrogate_only=c['surrogate_only']; victim_only=c['victim_only']; neither=c['neither']
    n=both+surrogate_only+victim_only+neither; s=both+surrogate_only
    return dict(eligible_count=n,surrogate_success_count=s,victim_success_count=both+victim_only,
                surrogate_success_rate=s/n,conditional_transfer_rate=both/s,
                joint_success_rate=both/n,victim_error_rate_on_all=(both+victim_only)/n,
                suffix_drop_rate=c['suffix_dropped']/c['suffix_total'],
                modified_token_fraction=c['changed_tokens']/c['total_tokens_in_successful_inputs'])


def case_b4(c):
    z=arr(c['logits']); p=softmax(z); noise=arr(c['fixed_noise'])
    raw=p+noise; clipped=np.maximum(raw,0); normalized=clipped/clipped.sum()
    rows=[]
    for t in c['temperatures']:
        q=onehot(int(np.argmax(z)),len(z)) if t==0 else softmax(z/t)
        rows.append(dict(temperature=t,probabilities=q,predicted_class=int(np.argmax(q))))
    return dict(original_probabilities=p,temperature_outputs=rows,raw_noisy_values=raw,
                clipped_values=clipped,normalizer=clipped.sum(),released_probabilities=normalized,
                original_class=int(np.argmax(p)),released_class=int(np.argmax(normalized)))


def nasty_objective(z,reference,label,tau,omega):
    z,reference=np.asarray(z),np.asarray(reference)
    p1=softmax(z); p=softmax(z/tau); q=softmax(reference/tau)
    ratio=np.log(p/q); k=np.sum(p*ratio)
    ce=-np.log(p1[label]); dkl=p*(ratio-k)/tau
    grad=p1-onehot(label,len(p1))-omega*tau*tau*dkl
    return dict(probabilities=p1,temperature_probabilities=p,reference_probabilities=q,
                cross_entropy=ce,kl_nasty_to_reference=k,scaled_kl=tau*tau*k,
                objective=ce-omega*tau*tau*k,grad_kl_logits=dkl,grad_logits=grad,
                reverse_kl=kl(q,p))


def case_b5(c):
    z=arr(c['nasty_logits']); ref=arr(c['reference_logits'])
    before=nasty_objective(z,ref,c['label'],c['temperature'],c['omega'])
    updated=z-c['learning_rate']*before['grad_logits']
    return dict(before=before,updated_logits=updated,
                after=nasty_objective(updated,ref,c['label'],c['temperature'],c['omega']))


def kd_objective(z,teacher,label,tau,alpha):
    p1=softmax(z); p=softmax(np.asarray(z)/tau); q=softmax(np.asarray(teacher)/tau)
    ce=-np.log(p1[label]); k=kl(q,p)
    dz=(1-alpha)*(p1-onehot(label,len(p1)))+alpha*tau*(p-q)
    return dict(probabilities=p1,soft_probabilities=p,teacher_soft_probabilities=q,
                cross_entropy=ce,kl_teacher_to_student=k,
                objective=(1-alpha)*ce+alpha*tau*tau*k,grad_logits=dz)


def case_b6(c):
    z=arr(c['student_logits']); rows=[]
    for name,t in c['teachers'].items():
        v=kd_objective(z,arr(t),c['label'],c['temperature'],c['alpha'])
        new=z-c['learning_rate']*v['grad_logits']
        rows.append(dict(teacher=name,before=v,updated_logits=new,
                         after=kd_objective(new,arr(t),c['label'],c['temperature'],c['alpha'])))
    return dict(teacher_comparisons=rows)


def linear_ce(X,labels,W,b):
    X=np.asarray(X); labels=np.asarray(labels,dtype=int)
    z=X@W+b;p=softmax(z); n=len(X); Y=np.eye(p.shape[1])[labels]
    ce=-np.mean(np.log(p[np.arange(n),labels])); dz=(p-Y)/n
    return dict(logits=z,probabilities=p,mean_ce=ce,grad_logits=dz,
                grad_W=X.T@dz,grad_b=dz.sum(axis=0),
                accuracy=np.mean(np.argmax(p,axis=1)==labels))


def case_b7(c):
    X,P,W,b=(arr(c[k]) for k in ['clean_X','poisoned_X','W','b']);rho=c['poison_weight']
    clean=linear_ce(X,c['clean_labels'],W,b); poison=linear_ce(P,c['poisoned_labels'],W,b)
    dW=(1-rho)*clean['grad_W']+rho*poison['grad_W']
    db=(1-rho)*clean['grad_b']+rho*poison['grad_b']
    W2=W-c['learning_rate']*dW;b2=b-c['learning_rate']*db
    return dict(clean=clean,poisoned=poison,
                objective=(1-rho)*clean['mean_ce']+rho*poison['mean_ce'],
                grad_W=dW,grad_b=db,updated_W=W2,updated_b=b2,
                clean_after=linear_ce(X,c['clean_labels'],W2,b2),
                poisoned_after=linear_ce(P,c['poisoned_labels'],W2,b2))


def case_b8(c):
    X,w=arr(c['X']),arr(c['w']);labels=np.asarray(c['labels']);b=c['b']
    XT=X.copy();XT[:,c['trigger_feature']]=c['trigger_value']
    logits=X@w+b; triggered_logits=XT@w+b
    p=1/(1+np.exp(-logits));q=1/(1+np.exp(-triggered_logits))
    pred=(p>=.5).astype(int);predt=(q>=.5).astype(int);eligible=labels!=c['target_label']
    return dict(clean_logits=logits,triggered_logits=triggered_logits,
                clean_positive_probabilities=p,triggered_positive_probabilities=q,
                clean_predictions=pred,triggered_predictions=predt,
                clean_accuracy=np.mean(pred==labels),triggered_true_label_accuracy=np.mean(predt==labels),
                eligible_indices=np.flatnonzero(eligible),
                targeted_asr=np.mean(predt[eligible]==c['target_label']),
                all_input_target_rate=np.mean(predt==c['target_label']))


def case_b9(c):
    rows=[]
    for row in c['deletions']:
        diff=row['after']-row['before']; suspicion=-diff
        rows.append(dict(**row,lecture_difference=diff,paper_suspicion=suspicion,
                         remove=bool(diff<c['negative_threshold']),
                         equivalent_positive_threshold=-c['negative_threshold']))
    return dict(rows=rows)


def ppl_details(probabilities):
    p=arr(probabilities); logp=np.log(p); nll=-logp.mean()
    return dict(conditional_probabilities=p,log_probabilities=logp,
                predicted_positions=len(p),joint_probability=np.prod(p),mean_nll=nll,
                perplexity=np.exp(nll))


def case_b10(c):
    original=ppl_details(c['original_probabilities']);rows=[]
    for word,probs in zip(c['tokens'],c['after_deletion_probabilities']):
        r=ppl_details(probs);diff=r['perplexity']-original['perplexity']
        rows.append(dict(deleted_word=word,**r,perplexity_difference=diff,
                         remove=bool(diff<c['negative_threshold'])))
    return dict(original=original,independent_single_deletions=rows,
                retained_tokens=[r['deleted_word'] for r in rows if not r['remove']])


def case_b11(c):
    tables={}
    for name,rows in c['tables'].items():
        out=[]
        for row in rows:
            delta=row['before']-row['after'];relative=delta/row['before']*100
            out.append(dict(**row,signed_decrease_in_reported_units=delta,
                            signed_relative_decrease_percent=relative))
        tables[name]=out
    return tables


def case_b12(c):
    S,M=arr(c['original_scores']),arr(c['irrelevant_scores']);gold=np.asarray(c['gold_indices'])
    original_best=S.max(axis=1);interference=M>original_best[:,None]
    chosen=c['selected_magnet'];attacked=S.copy()
    for i,j in enumerate(c['replace_wrong_indices']):
        if j==gold[i]:
            raise ValueError('The replaced option must be an incorrect option.')
        attacked[i,j]=M[i,chosen]
    preds=np.argmax(S,axis=1);pa=np.argmax(attacked,axis=1)
    source=[]
    for row in c['source_race_rows']:
        source.append(dict(**row,accuracy1_drop_points=100*(row['original']-row['attack1']),
                           accuracy2_drop_points=100*(row['original']-row['attack2'])))
    augmented=[]
    for row in c['source_augmented_rows']:
        matching=next(v for v in c['source_race_rows'] if v['model']==row['model'])
        augmented.append(dict(**row,attack1_gain_points=100*(row['attack1']-matching['attack1']),
                              attack2_gain_points=100*(row['attack2']-matching['attack2'])))
    return dict(original_best_scores=original_best,interference_indicators=interference,
                interference_scores=interference.mean(axis=0),attacked_scores=attacked,
                original_predictions=preds,attacked_predictions=pa,
                original_accuracy=np.mean(preds==gold),attacked_accuracy=np.mean(pa==gold),
                source_race_comparisons=source,source_augmented_comparisons=augmented)


def run_b(c):
    funcs=[case_b1,case_b2,case_b3,case_b4,case_b5,case_b6,case_b7,case_b8,case_b9,case_b10,case_b11,case_b12]
    return plain({f'B{i:02d}':f(c[f'B{i:02d}']) for i,f in enumerate(funcs,1)})


def nasty_batch(z,reference,labels,tau,omega):
    n=len(z);Y=np.eye(z.shape[1])[np.asarray(labels,dtype=int)]
    p1=softmax(z);p=softmax(z/tau);q=softmax(reference/tau)
    logr=np.log(p/q);k=np.sum(p*logr,axis=1)
    ce=-np.sum(Y*np.log(p1),axis=1)
    dz=(p1-Y-omega*tau*p*(logr-k[:,None]))/n
    return dict(probabilities=p1,soft_probabilities=p,reference_soft_probabilities=q,
                per_example_ce=ce,per_example_kl=k,mean_ce=ce.mean(),mean_kl=k.mean(),
                objective=np.mean(ce-omega*tau*tau*k),grad_logits=dz,
                accuracy=np.mean(np.argmax(p1,axis=1)==labels))


def student_batch(X,teacher,labels,W,b,tau,hard):
    n=len(X); z=X@W+b; p1=softmax(z)
    if hard:
        target=np.argmax(teacher,axis=1);Y=np.eye(z.shape[1])[target]
        q=Y;p=p1;loss=-np.sum(Y*np.log(p))/n;dz=(p-Y)/n
    else:
        q=softmax(teacher/tau);p=softmax(z/tau)
        loss=tau*tau*np.sum(q*(np.log(q)-np.log(p)))/n
        dz=tau*(p-q)/n
    return dict(logits=z,probabilities=p1,soft_probabilities=p,teacher_targets=q,
                objective=loss,grad_logits=dz,grad_W=X.T@dz,grad_b=dz.sum(axis=0),
                accuracy=np.mean(np.argmax(p1,axis=1)==labels),
                teacher_argmax_agreement=np.mean(np.argmax(p1,axis=1)==np.argmax(teacher,axis=1)))


def train_b_distillation(c):
    X=arr(c['student_X']); labels=np.asarray(c['labels'],dtype=int)
    reference=arr(c['reference_logits']); z=arr(c['initial_nasty_logits']);teacher_trace=[]
    initial=nasty_batch(z,reference,labels,c['nasty_temperature'],c['omega'])
    for step in range(1,c['nasty_steps']+1):
        before=z.copy();v=nasty_batch(z,reference,labels,c['nasty_temperature'],c['omega'])
        z=z-c['nasty_learning_rate']*v['grad_logits']
        teacher_trace.append(dict(step=step,logits_before=before,evaluated=v,logits_after=z.copy(),
                                  after=nasty_batch(z,reference,labels,c['nasty_temperature'],c['omega'])))
    models={}
    for name,teacher,hard in [('soft_normal',reference,False),('soft_nasty',z,False),
                              ('hard_normal',reference,True),('hard_nasty',z,True)]:
        W=arr(c['initial_student_W']);b=arr(c['initial_student_b']);trace=[]
        first=student_batch(X,teacher,labels,W,b,c['student_temperature'],hard)
        for step in range(1,c['student_steps']+1):
            bW,bb=W.copy(),b.copy();v=student_batch(X,teacher,labels,W,b,c['student_temperature'],hard)
            W=W-c['student_learning_rate']*v['grad_W'];b=b-c['student_learning_rate']*v['grad_b']
            trace.append(dict(step=step,W_before=bW,b_before=bb,evaluated=v,W_after=W.copy(),b_after=b.copy(),
                              after=student_batch(X,teacher,labels,W,b,c['student_temperature'],hard)))
        models[name]=dict(initial=first,updates=len(trace),trace=trace,final_W=W,final_b=b,
                          final=student_batch(X,teacher,labels,W,b,c['student_temperature'],hard))
    return plain(dict(nasty_teacher=dict(initial=initial,updates=len(teacher_trace),trace=teacher_trace,
                                         final_logits=z,final=nasty_batch(z,reference,labels,c['nasty_temperature'],c['omega'])),
                      students=models))


def backdoor_diagnostics(c,W,b):
    X=arr(c['clean_X']);Y=np.asarray(c['clean_labels']);XT=X.copy()
    XT[:,c['trigger_feature']]=c['trigger_value'];pc=softmax(X@W+b);pt=softmax(XT@W+b)
    pdc=np.argmax(pc,axis=1);pdt=np.argmax(pt,axis=1);eligible=Y!=c['target_label']
    return dict(clean_probabilities=pc,triggered_probabilities=pt,clean_predictions=pdc,
                triggered_predictions=pdt,clean_accuracy=np.mean(pdc==Y),
                triggered_true_accuracy=np.mean(pdt==Y),targeted_asr=np.mean(pdt[eligible]==c['target_label']),
                eligible_indices=np.flatnonzero(eligible))


def train_b_backdoor(c):
    X,P=arr(c['clean_X']),arr(c['poisoned_X']);rho=c['poison_weight']
    def update_stage(W,b,steps,poisoned):
        trace=[]
        initial=backdoor_diagnostics(c,W,b)
        for step in range(1,steps+1):
            bW,bb=W.copy(),b.copy();clean=linear_ce(X,c['clean_labels'],W,b)
            poison=linear_ce(P,c['poisoned_labels'],W,b)
            if poisoned:
                loss=(1-rho)*clean['mean_ce']+rho*poison['mean_ce']
                dW=(1-rho)*clean['grad_W']+rho*poison['grad_W'];db=(1-rho)*clean['grad_b']+rho*poison['grad_b']
            else:
                loss=clean['mean_ce'];dW=clean['grad_W'];db=clean['grad_b']
            W=W-c['learning_rate']*dW;b=b-c['learning_rate']*db
            trace.append(dict(step=step,W_before=bW,b_before=bb,clean=clean,poisoned=poison,
                              objective=loss,grad_W=dW,grad_b=db,W_after=W.copy(),b_after=b.copy(),
                              after=backdoor_diagnostics(c,W,b)))
        return W,b,dict(initial=initial,updates=len(trace),trace=trace,final_W=W.copy(),final_b=b.copy(),
                        final=backdoor_diagnostics(c,W,b))
    _,_,baseline=update_stage(arr(c['initial_W']),arr(c['initial_b']),c['training_steps'],False)
    W,b,poisoned=update_stage(arr(c['initial_W']),arr(c['initial_b']),c['training_steps'],True)
    _,_,finetuned=update_stage(W,b,c['clean_finetune_steps'],False)
    return plain(dict(clean_baseline=baseline,poisoned_training=poisoned,clean_finetuning=finetuned))


def train_b(c):
    return dict(distillation=train_b_distillation(c['distillation']),backdoor=train_b_backdoor(c['backdoor']))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--mode',choices=['a-fixed','a-training','b-fixed','b-training'],default='a-fixed')
    args=parser.parse_args()
    c=json.loads(Path(args.config).read_text(encoding='utf-8'))
    if args.mode=='a-fixed':
        result=run_a(c['fixed'])
    elif args.mode=='b-fixed':
        result=run_b(c['fixed'])
    elif args.mode=='b-training':
        result=train_b(c['training'])
    else:
        result=train_a(c['training'])
    Path(args.output).write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(args.mode, 'saved',args.output)


if __name__=='__main__':
    main()
