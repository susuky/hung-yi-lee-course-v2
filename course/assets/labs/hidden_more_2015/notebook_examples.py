"""Recompute the teaching examples from a Notebook configuration.

The frozen numerical helper supplies the joint features, inference and convex QP.
This module returns data for the current run and writes no baseline source files.
"""
from pathlib import Path
import json
import numpy as np
from scipy.special import logsumexp
from hidden_more_examples import plain,joint,candidates,iou,state,bounds,solve_qp,train,first_argmax
DEFAULTS={
 "weights":[1.,.2,.1,1.2],"bad_weights":[-.3,.2,.1,1.2],"single_C":.4,
 "scalar_C":.4,"positive_start":.2,"negative_start":-.1,
 "four_C":.6,"initial_four":[.75,.5,-.5,-.25],
 "hcrf_scores":[[2.,-4.],[1.5,1.5]],"perceptron_weights":[1.,2.],
 "perceptron_eta":1.,"temperatures":[2.,1.,.5,.25,.1],"dc_quadratic":2.
}
def evaluate(config=None):
    cfg={**DEFAULTS,**(config or {})}
    groups={}
    
    def put(name, **values):groups[name]=plain(values)
    
    phi=np.array([[2.,1.],[1.8,1.1],[.3,1.6]])
    w=np.array(cfg['weights'],float)
    psi=candidates(phi)[None,...]
    boxes=np.array([[0,0,2,2],[0,0,1,2],[3,0,5,2]])
    delta=np.array([[1-iou(boxes[0],b) for b in boxes]])
    put('block_features',phi=phi,w=w,heads=w.reshape(2,2),psi=psi[0],dot_scores=psi[0]@w,
        dimension_before=2,dimension_after=4)
    put('box_loss',boxes=boxes,iou=[iou(boxes[0],b) for b in boxes],delta=delta[0],
        coordinate_convention='continuous half-open rectangle coordinates; area=(x2-x1)*(y2-y1)')
    s=state(w,psi,delta,cfg['single_C'])
    put('inference_and_loss_augmentation',**s,delta=delta[0],augmented=s['scores'][0]+delta[0,:,None],
        predicted_task_loss=delta[0,s['prediction_y'][0]],
        most_violated_task_loss=delta[0,s['loss_augmented_y'][0]])
    wbad=np.array(cfg['bad_weights'],float); sbad=state(wbad,psi,delta,cfg['single_C'])
    put('prediction_loss_upper_bound',**sbad,delta=delta[0],
        predicted_task_loss=delta[0,sbad['prediction_y'][0]],
        inequality_gap=sbad['hinge'][0]-delta[0,sbad['prediction_y'][0]])
    fixed_h=np.array([0]); ss=psi[0]@w
    known_diffs=np.array([psi[0,0,0]-psi[0,y,h] for y in [1,2] for h in [0,1]])
    known_delta=np.repeat(delta[0,1:],2); violations=known_delta-known_diffs@w
    put('known_type_margin_constraints',gold_h=0,gold_score=ss[0,0],
        wrong_pairs=[[y,h] for y in [1,2] for h in [0,1]],difference_features=known_diffs,
        score_differences=known_diffs@w,required_margins=known_delta,violations=violations,
        shared_slack=max(0,violations.max()),other_gold_score=ss[0,1])
    
    test_scores=np.array([[3.,-2.,2.],[3.,4.,2.]])
    put('correct_output_latent_type',rows=['low other-gold type','high other-gold type'],
        scores_columns=['gold h0','gold h1','wrong best'],scores=test_scores,
        winning_flat_index=test_scores.argmax(axis=1),output=['gold','gold'],task_loss=[0,0])
    
    grid=np.linspace(-2,2,161)
    aff=np.column_stack([-grid,.5*grid+1,2*grid-1])
    put('affine_upper_envelope',w=grid,lines=aff,envelope=aff.max(axis=1),
        slopes=[-1,.5,2],intercepts=[0,1,-1],active=aff.argmax(axis=1),
        breakpoints=[-2/3,4/3])
    
    scalar_psi=np.array([[[[1.],[-2.]],[[0.],[0.]]]])
    scalar_delta=np.array([[0.,1.]])
    C=float(cfg['scalar_C']); wg=np.linspace(-1.5,1.5,301)
    scalar_rows=[]
    for z in wg:
        st=state(np.array([z]),scalar_psi,scalar_delta,C)
        bo=bounds(np.array([z]),scalar_psi,scalar_delta,np.array([0]))
        scalar_rows.append([z,*st['scores'][0,0],st['gold_score'][0],
           1.,st['hinge'][0],st['regularizer'],st['objective'],
           bo['excluded'][0],bo['full'][0],
           .5*z*z+C*bo['excluded'][0],.5*z*z+C*bo['full'][0]])
    put('scalar_nonconvex_objective',C=C,phi=scalar_psi,delta=scalar_delta,
        columns=['w','gold_h0','gold_h1','G','M','L','regularizer','J','A_excluded','A_full','Q_excluded','Q_full'],
        rows=scalar_rows)
    
    bound_psi=np.array([[[[1.,0.],[0.,1.]],[[0.,0.],[0.,0.]]]])
    bound_delta=np.array([[0.,.5]]); anchor=np.array([2.,1.]); h_anchor=np.array([0])
    probes=[anchor,np.array([1.,2.]),np.array([-1.,2.]),np.array([.2,.1])]
    put('two_valid_auxiliary_bounds',psi=bound_psi,delta=bound_delta,anchor=anchor,selected_h=h_anchor,
        points=[dict(w=z,**bounds(z,bound_psi,bound_delta,h_anchor)) for z in probes])
    
    positive=train(scalar_psi,scalar_delta,C,np.array([cfg['positive_start']]))
    negative=train(scalar_psi,scalar_delta,C,np.array([cfg['negative_start']]))
    put('initialization_and_local_minima',C=C,positive=positive,negative=negative,
        exact_local_minima=[{'w':min(C,1.),'J':.5*min(C,1.)**2+C*max(0.,1-min(C,1.)),'branch':0},{'w':-min(2*C,.5),'J':.5*min(2*C,.5)**2+C*max(0.,1-2*min(2*C,.5)),'branch':1}],
        exact_starts=[{'w':cfg[k],'J':state(np.array([cfg[k]]),scalar_psi,scalar_delta,C)['objective']} for k in ['positive_start','negative_start']])
    
    phi4=np.array([[[1.,-.5],[.5,-1.],[-.5,.5]],
                   [[0.,-.5],[0.,0.],[0.,-.5]],
                   [[-1.,1.5],[0.,0.],[-.5,0.]],
                   [[1.,.5],[-1.,0.],[1.5,.5]]])
    psi4=np.array([candidates(p) for p in phi4])
    delta4=np.tile([0.,.5,1.],(4,1)); w04=np.array(cfg['initial_four'],float); C4=float(cfg['four_C'])
    excluded=train(psi4,delta4,C4,w04,False)
    full=train(psi4,delta4,C4,w04,True)
    data=dict(origin='Constructed teaching data, selected to expose multiple gold-completion changes. Original slides have no numeric feature values.',
              phi=phi4,psi=psi4,delta=delta4,w0=w04,C=C4,
              sample_names=['A','B','C','D'],candidate_names=['gold','near','far'],
              feature_collision='Sample B gold and far have identical features, so its latent hinge is at least 1 for every w.')
    
    put('four_sample_training_excluded',data=data,**excluded)
    put('four_sample_training_full',data=data,**full)
    put('total_descent_and_individual_losses',steps=[
        dict(iteration=t['iteration'],before_total=t['before']['objective'],
             surrogate_at_new=t['surrogate_after'],after_total=t['after']['objective'],
             before_hinge=t['before']['hinge'],after_hinge=t['after']['hinge'],
             hinge_change=t['after']['hinge']-t['before']['hinge'],
             before_regularizer=t['before']['regularizer'],after_regularizer=t['after']['regularizer'])
        for t in excluded['trace']])
    put('source_assignment_animation',origin='Observed assignments in lecture, not computed from the constructed feature table.',
        gold_h_one_based=[[1,2,1,2],[1,2,2,2],[1,1,2,2]],
        seconds=[1344,1476,1536],pages=[15,17,18])
    
    # Only one correct output; the two incorrect explanations change their rank after the update.
    freeze_psi=np.array([[[[0.,0.],[0.,0.]],[[1.,0.],[0.,1.]]]])
    freeze_delta=np.array([[0.,1.]])
    zold=np.array([.1,-.1]); zbad=np.array([-1.,0.]); zgood=np.array([-.5,-.5])
    frun=solve_qp(freeze_psi,freeze_delta,np.array([0]),1.)
    put('frozen_competitor_counterexample',psi=freeze_psi,delta=freeze_delta,C=1.,
        old=state(zold,freeze_psi,freeze_delta,1.),
        frozen_single_candidate=state(zbad,freeze_psi,freeze_delta,1.),
        full_qp=frun,full_state=state(zgood,freeze_psi,freeze_delta,1.),
        frozen_objective=.5*zbad@zbad+max(0,1+zbad[0]),
        kept_candidate=0,missing_candidate=1)
    put('working_set_rounds',initial=zold,rounds=[
        dict(working_set=[0],w=zbad,restricted_objective=.5,full_objective=1.5,
             wrong_augmented_scores=[0.,1.],new_candidate=1),
        dict(working_set=[0,1],w=zgood,restricted_objective=.75,full_objective=.75,
             wrong_augmented_scores=[.5,.5],new_candidate=None)],
        discard_old_alternation=[[-1.,0.],[0.,-1.],[-1.,0.]])
    
    score=np.array(cfg['hcrf_scores'],float)
    lse=logsumexp(score,axis=1); post=np.exp(lse-logsumexp(lse))
    joint_post=np.exp(score-logsumexp(score)); gold_post=np.exp(score[0]-logsumexp(score[0]))
    put('max_vs_sum_inference',scores=score,max_scores=score.max(axis=1),
        max_prediction=int(first_argmax(score.max(axis=1))),sum_exp=np.exp(score).sum(axis=1),
        log_sum_exp=lse,conditional_label_probability=post,sum_prediction=int(first_argmax(lse)))
    gold_vector=np.array([gold_post[0],gold_post[1],0.,0.])
    all_vector=joint_post.flatten(); grad=all_vector-gold_vector
    cov_all=np.diag(all_vector)-np.outer(all_vector,all_vector)
    cov_gold=np.diag(gold_vector)-np.outer(gold_vector,gold_vector)
    put('hidden_crf_gradient',feature_vectors=np.eye(4),w=score.flatten(),gold_label=0,
        joint_probability=joint_post,gold_conditional_h=gold_post,
        nll=logsumexp(score)-logsumexp(score[0]),model_expectation=all_vector,
        gold_expectation=gold_vector,gradient=grad,hessian=cov_all-cov_gold,
        hessian_eigenvalues=np.linalg.eigvalsh(cov_all-cov_gold))
    
    perpsi=np.array([[[1.,0.],[0.,1.]],[[3.,0.],[0.,0.]]])
    perw=np.array(cfg['perceptron_weights'],float); perscore=perpsi@perw
    goldh=int(first_argmax(perscore[0])); pred=int(first_argmax(perscore.reshape(-1)))
    pupdate=perpsi[0,goldh]-perpsi[pred//2,pred%2]; pnew=perw+cfg['perceptron_eta']*pupdate
    put('latent_perceptron_update',psi=perpsi,w=perw,scores=perscore,
        gold_completion=goldh,prediction=[pred//2,pred%2],update=pupdate,eta=cfg['perceptron_eta'],new_w=pnew,new_scores=perpsi@pnew)
    
    temperature=np.array(cfg['temperatures'],float); soft=np.array([np.exp(score[0]/t-logsumexp(score[0]/t)) for t in temperature])
    put('hard_completion_and_soft_posterior',gold_scores=score[0],hard_choice=int(first_argmax(score[0])),
        temperatures=temperature,posterior=soft)
    
    wfinal=excluded['final']['w']; swapped=np.r_[wfinal[2:],wfinal[:2]]
    put('head_permutation',w=wfinal,swapped_w=swapped,
        original=state(wfinal,psi4,delta4,C4),swapped=state(swapped,psi4,delta4,C4),
        interpretation='Exchanging the two head indices preserves every maximum score and the task objective.')
    
    sq=np.linspace(-2,2,81); a=float(cfg['dc_quadratic']); f=sq**4-a*sq**2; convex=sq**4; concave=-a*sq**2
    xs=np.array([1e-2,1e-4,1e-6,1e-8])
    put('dc_decomposition_conditions',x=sq,f=f,convex=convex,concave=concave,
        second_derivative_f=12*sq**2-2*a,c=2*a,second_derivative_convex=12*sq**2,
        second_derivative_concave=np.full(len(sq),-2*a),
        continuous_counterexample_x=xs,sqrt_abs_value=np.sqrt(xs),
        slope_from_zero=np.sqrt(xs)/xs)
    
    n=4; original_final=excluded['final']
    put('sum_mean_regularization',n=n,C_sum=C4,C_mean=n*C4,
        sum_objective=original_final['regularizer']+C4*sum(original_final['hinge']),
        mean_objective=original_final['regularizer']+(n*C4)*np.mean(original_final['hinge']),
        mistakenly_unchanged_C_mean=original_final['regularizer']+C4*np.mean(original_final['hinge']))
    
    # A valid averaged subgradient can make a DC critical point stay at a cusp.
    put('tie_subgradient_stationary_point',w=0.,gold_slopes=[1.,-2.],mixing_weights=[2/3,1/3],
        averaged_slope=0.,J_at_zero=C,J_at_negative_point=state(np.array([-.1]),scalar_psi,scalar_delta,C)['objective'],J_at_positive_point=state(np.array([.2]),scalar_psi,scalar_delta,C)['objective'],
        negative_point=-.1,positive_point=.2,
        averaged_surrogate_minimizer=0.,
        pure_branch_choices=[{'gold_h':z['branch'],'next_w':z['w'],'next_J':z['J']}for z in groups['initialization_and_local_minima']['exact_local_minima']])
    
    payload=dict(status='computed',origin='Lecture-aligned constructed numerical examples.',
                 tie_rule='State prediction and gold completion select the first score within 1e-10 of the maximum after active-face KKT refinement; training gold-completion gaps exceed 0.02.',
                 group_count=len(groups),groups=groups)
    payload['config']=plain(cfg)
    return plain(payload)
