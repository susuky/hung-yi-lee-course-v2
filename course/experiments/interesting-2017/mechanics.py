"""Short calculations that accompany the original 2017 Interesting Facts lecture."""
from pathlib import Path
import json
import numpy as np
from scipy.special import softmax, logsumexp
import torch

ROOT=Path(__file__).resolve().parent
def geometry():
    curves={}
    for rate in [.02,.01]:
        theta=np.array([1.,1.]);rows=[]
        for step in range(201):
            gradient=np.array([100*theta[0],theta[1]])
            rows.append({'step':step,'x':float(theta[0]),'y':float(theta[1]),
                         'loss':float(.5*(100*theta[0]**2+theta[1]**2)),
                         'gradient_norm':float(np.linalg.norm(gradient))})
            theta-=rate*gradient
        curves[str(rate)]=rows
    hessian=np.array([[2.,4.],[4.,2.]])
    eigenvalues,eigenvectors=np.linalg.eigh(hessian)
    return {'quadratic':'0.5*(100*x^2+y^2)','initial':[1,1],'curves':curves,
            'saddle':{'function':'x^2+y^2+4*x*y','hessian':hessian.tolist(),
            'eigenvalues':eigenvalues.tolist(),'eigenvectors_columns':eigenvectors.tolist(),
            'along_coordinate_x_at_y0':[float(t*t) for t in [-1,0,1]],
            'along_y_equals_minus_x':[float(-2*t*t) for t in [-1,0,1]]},
            'coin_heuristic':[{'dimensions':n,'all_positive_under_independent_fair_signs':float(2.**(-n))} for n in [1,2,10,100,1000]]}

def gradient_measurement():
    theta=0.
    per_example=np.array([theta-1,theta+1])
    logits=np.array([.1,.5,1.,2.,4.,8.])
    p=1/(1+np.exp(-logits))
    return {'two_example_objective':'mean(0.5*(theta-1)^2,0.5*(theta+1)^2)',
            'theta':theta,'individual_gradients':per_example.tolist(),
            'norm_of_mean_gradient':float(np.abs(per_example.mean())),
            'mean_of_gradient_norms':float(np.abs(per_example).mean()),
            'objective':.5,
            'fixed_prediction':{'label':0,'logits_are':'[s,0]','s':logits.tolist(),
             'class_error':np.zeros(len(logits)).tolist(),'cross_entropy':np.logaddexp(0,-logits).tolist(),
             'gradient_norm':(np.sqrt(2)*(1-p)).tolist()}}

def finite_interpolation():
    x=np.array([-1.,-.3,.4,1.]);y=np.array([0.,1.,0.,1.])
    thresholds=np.array([-1.5,-.6,.1,.7])
    design=np.maximum(x[:,None]-thresholds[None,:],0)
    weights=np.linalg.solve(design,y)
    grid=np.linspace(-1.5,1.5,301)
    prediction=np.maximum(grid[:,None]-thresholds[None,:],0)@weights
    return {'x':x.tolist(),'y':y.tolist(),'thresholds':thresholds.tolist(),'relu_matrix':design.tolist(),
            'output_weights':weights.tolist(),'fitted_values':(design@weights).tolist(),
            'grid':grid.tolist(),'predictions':prediction.tolist()}

def distillation():
    p=np.array([.7,.2,.1]);q=np.array([.4,.4,.2])
    ce=float(-p@np.log(q));entropy=float(-p@np.log(p));kl=float(p@np.log(p/q))
    v=np.array([2.,-1.,.5]);z=np.array([1.,.5,-.5]);count=len(v)
    limit=((z-z.mean())-(v-v.mean()))/count
    rows=[]
    for temperature in [1.,2.,3.,5.,10.,50.,200.]:
        pt=softmax(v/temperature);qt=softmax(z/temperature)
        raw_gradient=(qt-pt)/temperature;scaled_gradient=temperature*(qt-pt)
        tz=torch.tensor(z,dtype=torch.float64,requires_grad=True)
        tp=torch.tensor(pt,dtype=torch.float64)
        loss=-(tp*torch.log_softmax(tz/temperature,dim=0)).sum()*temperature**2
        actual=torch.autograd.grad(loss,tz)[0].detach().numpy()
        rows.append({'T':temperature,'teacher':pt.tolist(),'student':qt.tolist(),'raw_CE_gradient':raw_gradient.tolist(),
                     'T2_scaled_gradient':scaled_gradient.tolist(),'autograd_max_abs_difference':float(np.max(np.abs(actual-scaled_gradient))),
                     'distance_from_centered_logit_limit':float(np.linalg.norm(scaled_gradient-limit))})
    shifted=v+10
    return {'lecture_example':{'class_order':[1,7,9],'teacher':p.tolist(),'student':q.tolist(),
              'cross_entropy':ce,'teacher_entropy':entropy,'KL_teacher_student':kl,
              'student_logit_gradient':(q-p).tolist(),'cross_entropy_when_student_matches':entropy},
            'temperature':{'teacher_logits':v.tolist(),'student_logits':z.tolist(),'centered_logit_limit':limit.tolist(),'rows':rows},
            'common_logit_shift':{'teacher_logits':v.tolist(),'shifted_logits':shifted.tolist(),
              'max_softmax_difference':float(np.max(np.abs(softmax(v)-softmax(shifted)))),
              'half_sum_squared_difference':float(.5*np.sum((v-shifted)**2)),
              'centered_half_sum_squared_difference':float(.5*np.sum(((v-v.mean())-(shifted-shifted.mean()))**2))}}

def permutation_equivalence():
    rng=np.random.default_rng(20171122)
    x=rng.normal(size=(5,64));weights=rng.normal(size=(10,64));permutation=rng.permutation(64)
    original=x@weights.T
    transformed=x[:,permutation]@weights[:,permutation].T
    return {'samples':5,'features':64,'outputs':10,
            'max_output_difference_after_matching_weight_permutation':float(np.max(np.abs(original-transformed))),
            'expected_changed_label_rate':[{'replacement_rate':p,'class_count':10,'expected_actual_change':p*.9} for p in [0,.2,.4,.6,.8,1.]]}

def run_all():
    return {'geometry':geometry(),'gradient_measurement':gradient_measurement(),'finite_interpolation':finite_interpolation(),
            'distillation':distillation(),'permutation_equivalence':permutation_equivalence()}

if __name__=='__main__':
    result=run_all();out=ROOT/'results';out.mkdir(exist_ok=True)
    (out/'mechanics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'groups':list(result),'gradient_measurement':result['gradient_measurement'],
                     'soft_target_example':result['distillation']['lecture_example']},ensure_ascii=False))
