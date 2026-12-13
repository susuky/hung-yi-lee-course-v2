"""Twelve small, fully inspectable experiments accompanying three 2018 HW3 talks."""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
import numpy as np

DEFAULT = {
    'A1': {'channels': 1, 'height': 2, 'width': 2, 'scale': 3, 'offset': 1},
    'A2': {'domains': 12, 'original': [0.2, 0.5, 0.7, 0.9],
           'reconstructed': [0.25, 0.45, 0.65, 0.95], 'real_probability': 0.7,
           'target_probability': 0.8, 'lambda_class': 1, 'lambda_cycle': 10},
    'A3': {'source_counts': [36740, 14247], 'batch_size': 64,
           'conditional_source_probabilities': [0.5, 0.5]},
    'A4': {'perturbed_real': [-0.4, 0, 0.4], 'a': 2, 'b': 0.1, 'lambda_gp': 0.5},
    'B1': {'hair_count': 12, 'eye_count': 11, 'hair_index': 5, 'eye_index': 1,
           'noise_dim': 100, 'projection': [[1, 0.5, -0.5, 0.2], [0.1, -0.3, 0.4, 0.8]]},
    'B2': {'probabilities': [0.8, 0.3, 0.4], 'targets': [1, 0, 0],
           'baseline_weights': [1, 0.5, 0.5], 'new_weights': [1, 0.8, 0.2],
           'global_scale': 0.1, 'learning_rate': 0.2},
    'B3': {'content_features': [[1, 1, 3, 3], [4, 6, 4, 6]],
           'style_features': [[1, 3, 3, 5], [4, 4, 6, 6]]},
    'B4': {'stylized': [0.1, 0.3, 0.7, 0.9], 'edge_weights': [1, 0.05, 1],
           'lambda_fit': 1, 'lambda_sweep': [0.1, 1, 10]},
    'C1': {'inputs': [-2, -1, 0.5, 2], 'a': [0.5, 0.3], 'b': [0.2, -0.1]},
    'C2': {'pixels': [0, 63.75, 127.5, 191.25, 255],
           'base_noise': [[-1, 0, 1], [0.5, -0.5, 1.5], [-1.5, 0.25, 0.75], [0.2, -0.8, 1.2]],
           'sigmas': [0.95, 0.666, 0.432], 'reference_dimension': 100},
    'C3': {'real': [0.5, 0.5], 'current_fake': [0.9, 0.1], 'old_fake': [0.1, 0.9],
           'old_fraction': 0.5},
    'C4': {'luminance_weights': [0.299, 0.587, 0.114], 'levels': [0.25, 0.5, 0.75],
           'red_offset': 0.2, 'blue_offset': 0, 'learning_rate': 0.5, 'steps': 30},
}
CUSTOM = copy.deepcopy(DEFAULT)
CUSTOM.update({
    'A1': {'channels': 2, 'height': 2, 'width': 3, 'scale': 2, 'offset': 100},
    'A2': {'domains': 5, 'original': [0.1, 0.4, 0.6, 0.8],
           'reconstructed': [0.15, 0.5, 0.55, 0.75], 'real_probability': 0.6,
           'target_probability': 0.9, 'lambda_class': 2, 'lambda_cycle': 4},
    'A3': {'source_counts': [36740, 14247], 'batch_size': 32,
           'conditional_source_probabilities': [0.25, 0.75]},
    'A4': {'perturbed_real': [-0.5, 0.2, 0.7], 'a': 1.5, 'b': -0.2, 'lambda_gp': 0.7},
    'B1': {'hair_count': 12, 'eye_count': 11, 'hair_index': 8, 'eye_index': 10,
           'noise_dim': 100, 'projection': [[0.2, 0.7, 0.3, -0.1], [-0.4, 0.2, 0.5, 0.6]]},
    'B2': {'probabilities': [0.7, 0.6, 0.2], 'targets': [1, 0, 0],
           'baseline_weights': [1, 0.5, 0.5], 'new_weights': [0.8, 0.3, 0.9],
           'global_scale': 0.25, 'learning_rate': 0.1},
    'B3': {'content_features': [[0, 2, 2, 4], [1, 1, 3, 3]],
           'style_features': [[-1, -1, 3, 3], [1, 5, 1, 5]]},
    'B4': {'stylized': [0.2, 0.7, 0.4, 0.9], 'edge_weights': [0.8, 0.1, 0.6],
           'lambda_fit': 0.5, 'lambda_sweep': [0.05, 0.5, 5]},
    'C1': {'inputs': [-1.5, -0.5, 0.7, 1.5], 'a': [-0.2, 0.6], 'b': [-0.1, 0.05]},
    'C2': {'pixels': [0, 51, 102, 153, 204, 255],
           'base_noise': [[-0.7, 0.4, 1.3], [0.2, -1.1, 0.6], [-1.2, 0.3, 0.9], [0.5, -0.4, 1.1]],
           'sigmas': [1, 0.7, 0.3], 'reference_dimension': 100},
    'C3': {'real': [0.6, 0.4], 'current_fake': [0.8, 0.2], 'old_fake': [0.2, 0.8],
           'old_fraction': 0.25},
    'C4': {'luminance_weights': [0.299, 0.587, 0.114], 'levels': [0.3, 0.55, 0.7],
           'red_offset': 0.15, 'blue_offset': 0.08, 'learning_rate': 0.3, 'steps': 40},
})

def serial(x):
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.generic): return x.item()
    if isinstance(x, dict): return {k: serial(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)): return [serial(v) for v in x]
    return x

def a1(p):
    c,h,w,r = (p[k] for k in ['channels','height','width','scale'])
    x = np.arange(p['offset'],p['offset']+c*r*r*h*w).reshape(c*r*r,h,w)
    y = x.reshape(c,r,r,h,w).transpose(0,3,1,4,2).reshape(c,h*r,w*r)
    mapping=[]
    for co in range(c):
        for i in range(h*r):
            for j in range(w*r):
                ci=co*r*r+(i%r)*r+j%r
                mapping.append({'out_channel':co,'out_row':i,'out_col':j,
                                'in_channel':ci,'in_row':i//r,'in_col':j//r,'value':y[co,i,j]})
    return {'input':x,'output':y,'mapping':mapping,'element_count':x.size,
            'input_shape':x.shape,'output_shape':y.shape}

def a2(p):
    k=p['domains'];x=np.array(p['original']);rec=np.array(p['reconstructed'])
    errors=np.abs(rec-x);adv=-np.log(p['real_probability']);cls=-np.log(p['target_probability'])
    return {'unordered_pairs':[[i,j] for i in range(k) for j in range(i+1,k)],
            'directed_pairs':[[i,j] for i in range(k) for j in range(k) if i!=j],
            'unordered_count':k*(k-1)//2,'directed_count':k*(k-1),
            'absolute_errors':errors,'cycle_sum':errors.sum(),'cycle_mean':errors.mean(),
            'adversarial_loss':adv,'classification_loss':cls,
            'weighted_classification':p['lambda_class']*cls,
            'weighted_cycle':p['lambda_cycle']*errors.mean(),
            'teaching_generator_loss':adv+p['lambda_class']*cls+p['lambda_cycle']*errors.mean()}

def a3(p):
    n=np.array(p['source_counts']);q=n/n.sum();s=np.array(p['conditional_source_probabilities'])
    return {'total':n.sum(),'uniform_image_source_probabilities':q,
            'uniform_expected_batch_counts':p['batch_size']*q,
            'chosen_source_probabilities':s,'chosen_expected_batch_counts':p['batch_size']*s,
            'per_image_sampling_multiplier':s/q,
            'all_clear_probability_uniform':q[1]**p['batch_size'],
            'all_clear_probability_chosen':s[1]**p['batch_size']}

def a4(p):
    x=np.array(p['perturbed_real']);a=p['a'];b=p['b'];lam=p['lambda_gp']
    prob=1/(1+np.exp(-(a*x+b)));v=prob*(1-prob)
    norm=np.abs(a)*v;sgn=np.sign(a)
    dnorm_da=sgn*v+np.abs(a)*v*(1-2*prob)*x
    dnorm_db=np.abs(a)*v*(1-2*prob)
    penalties=(norm-1)**2
    return {'logits':a*x+b,'probabilities':prob,'input_gradients':a*v,'gradient_norms':norm,
            'point_penalties':penalties,'mean_penalty':penalties.mean(),
            'weighted_penalty':lam*penalties.mean(),'norm_derivative_a':dnorm_da,
            'norm_derivative_b':dnorm_db,'penalty_gradient_a':lam*np.mean(2*(norm-1)*dnorm_da),
            'penalty_gradient_b':lam*np.mean(2*(norm-1)*dnorm_db)}

def b1(p):
    h=p['hair_count'];e=p['eye_count'];hi=p['hair_index'];ei=p['eye_index']
    hc=np.eye(h,dtype=int)[hi];ec=np.eye(e,dtype=int)[ei];condition=np.r_[hc,ec]
    noise=np.linspace(-1,1,p['noise_dim']);joined=np.r_[noise,condition]
    eh=np.array([[i/10,(h-1-i)/10] for i in range(h)])
    ee=np.array([[(i+1)/10,-i/10] for i in range(e)])
    combined=np.r_[eh[hi],ee[ei]];proj=np.array(p['projection'])
    return {'hair_onehot':hc,'eye_onehot':ec,'condition':condition,'noise':noise,
            'concatenated_input':joined,'condition_dimension':h+e,'input_dimension':joined.size,
            'full_cartesian_pairs':h*e,'hair_embedding_table':eh,'eye_embedding_table':ee,
            'concatenated_embeddings':combined,'projection':proj,'projected_embedding':proj@combined}

def b2(p):
    prob=np.array(p['probabilities']);t=np.array(p['targets']);logits=np.log(prob/(1-prob))
    loss=-t*np.log(prob)-(1-t)*np.log(1-prob);rows={}
    for name,w in [('baseline',p['baseline_weights']),('reweighted',p['new_weights']),
                   ('globally_scaled',(np.array(p['baseline_weights'])*p['global_scale']).tolist())]:
        weights=np.array(w);grad=weights*(prob-t);updated=logits-p['learning_rate']*grad
        rows[name]={'weights':weights,'weighted_terms':weights*loss,'loss':weights@loss,
                    'logit_gradients':grad,'updated_logits':updated,
                    'updated_probabilities':1/(1+np.exp(-updated))}
    return {'pair_order':['real/right','real/wrong','fake/condition'],
            'logits':logits,'unweighted_bce':loss,'unweighted_logit_gradient':prob-t,'variants':rows}

def spectral_power(m,power):
    values,vectors=np.linalg.eigh(m)
    return (vectors*(values**power))@vectors.T,values

def b3(p):
    x=np.array(p['content_features'],float);s=np.array(p['style_features'],float)
    mx=x.mean(axis=1,keepdims=True);ms=s.mean(axis=1,keepdims=True)
    xc=x-mx;sc=s-ms;cx=xc@xc.T/(x.shape[1]-1);cs=sc@sc.T/(s.shape[1]-1)
    white,ex=spectral_power(cx,-0.5);color,es=spectral_power(cs,0.5)
    xw=white@xc;y=color@xw+ms;yc=y-y.mean(axis=1,keepdims=True)
    return {'content_mean':mx[:,0],'style_mean':ms[:,0],'centered_content':xc,'centered_style':sc,
            'content_covariance':cx,'style_covariance':cs,'content_eigenvalues':ex,'style_eigenvalues':es,
            'whitening_matrix':white,'coloring_matrix':color,'whitened_features':xw,
            'whitened_covariance':xw@xw.T/(x.shape[1]-1),'transformed_features':y,
            'transformed_mean':y.mean(axis=1),'transformed_covariance':yc@yc.T/(x.shape[1]-1)}

def b4(p):
    y=np.array(p['stylized']);n=len(y);w=np.zeros((n,n))
    for i,v in enumerate(p['edge_weights']):w[i,i+1]=w[i+1,i]=v
    degree=w.sum(axis=1);lap=np.diag(degree)-w
    def solve(lam):
        a=lap+lam*np.eye(n);rhs=lam*y;r=np.linalg.solve(a,rhs)
        return {'lambda_fit':lam,'system':a,'rhs':rhs,'solution':r,
                'edge_differences':np.diff(r),'smooth_energy':float(0.5*r@lap@r),
                'fit_energy':float(lam/2*np.sum((r-y)**2)),
                'stationary_gradient':lap@r+lam*(r-y)}
    return {'affinity':w,'degree':degree,'laplacian':lap,'main':solve(p['lambda_fit']),
            'sweep':[solve(v) for v in p['lambda_sweep']]}

def c1(p):
    results=[]
    for initial in p['inputs']:
        variants={}
        for mode in ['post','pre']:
            x=float(initial);steps=[]
            for a,b in zip(p['a'],p['b']):
                if mode=='post':
                    residual=a*x+b;before=x+residual;y=max(0,before);gate=float(before>0)
                    dx=gate*(1+a);da=gate*x;db=gate
                else:
                    residual=a*max(0,x)+b;before=x+residual;y=before
                    dx=1+a*float(x>0);da=max(0,x);db=1.
                steps.append({'input':x,'residual':residual,'before_output_activation':before,
                              'output':y,'local_dx':dx,'local_da':da,'local_db':db});x=y
            adj=1.;ga=[];gb=[]
            for row in reversed(steps):
                ga.append(adj*row['local_da']);gb.append(adj*row['local_db']);adj*=row['local_dx']
            variants[mode]={'steps':steps,'output':x,'gradient_input':adj,
                            'gradient_a':list(reversed(ga)),'gradient_b':list(reversed(gb))}
        results.append({'input':initial,'variants':variants})
    return {'definition':'post=ReLU(x+a*x+b); pre=x+a*ReLU(x)+b; BN set to identity in this teaching model',
            'rows':results}

def c2(p):
    pixels=np.array(p['pixels']);base=np.array(p['base_noise']);rows=[]
    for sigma in p['sigmas']:
        z=sigma*base
        rows.append({'sigma':sigma,'noise':z,'squared_norms':np.sum(z*z,axis=1),
                     'expected_squared_norm_d':base.shape[1]*sigma**2,
                     'expected_squared_norm_reference_dimension':p['reference_dimension']*sigma**2})
    return {'normalized_pixels':pixels/127.5-1,'restored_pixels':((pixels/127.5-1)+1)*127.5,
            'tanh_at_normalized':np.tanh(pixels/127.5-1),'noise_rows':rows}

def c3(p):
    real=np.array(p['real']);current=np.array(p['current_fake']);old=np.array(p['old_fake'])
    rho=p['old_fraction'];mixture=(1-rho)*current+rho*old;variants={}
    for name,q in [('current_only',current),('with_replay',mixture)]:
        d=real/(real+q)
        variants[name]={'training_fake_distribution':q,'optimal_D':d,
                        'real_loss_terms':-real*np.log(d),'fake_loss_terms':-q*np.log(1-d),
                        'discriminator_loss':-np.sum(real*np.log(d)+q*np.log(1-d)),
                        'current_generator_non_saturating_terms':-current*np.log(d),
                        'current_generator_loss':-current@np.log(d)}
    return {'replay_mixture':mixture,'variants':variants}

def c4(p):
    w=np.array(p['luminance_weights']);d=np.array([p['red_offset'],0.,p['blue_offset']])
    d[1]=-(w[0]*d[0]+w[2]*d[2])/w[1]
    levels=np.repeat(p['levels'],2);sign=np.tile([-1.,1.],len(p['levels']))
    target=levels[:,None]+sign[:,None]*d;gray=target@w;b=np.zeros(3);trace=[]
    for step in range(p['steps']+1):
        pred=levels[:,None]+sign[:,None]*b;error=pred-target;loss=np.mean(error**2)
        grad=2*np.mean(error*sign[:,None],axis=0)/3
        trace.append({'step':step,'parameters':b.copy(),'loss':loss,'gradient':grad.copy()})
        if step<p['steps']:b-=p['learning_rate']*grad
    return {'brightness_preserving_offset':d,'brightness_dot_offset':w@d,
            'levels':levels,'condition_signs':sign,'target_rgb':target,'computed_gray':gray,
            'unconditional_prediction':np.repeat(levels[:,None],3,axis=1),
            'unconditional_best_mse':np.mean(d*d),'training_trace':trace,
            'final_parameters':b,'final_prediction':pred,'final_mse':loss}

FUNCTIONS={'A1':a1,'A2':a2,'A3':a3,'A4':a4,'B1':b1,'B2':b2,'B3':b3,'B4':b4,
           'C1':c1,'C2':c2,'C3':c3,'C4':c4}

def run_all(parameters):
    return serial({key:{'input':parameters[key],'result':fn(parameters[key])} for key,fn in FUNCTIONS.items()})

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--custom',action='store_true')
    parser.add_argument('--input',type=Path);parser.add_argument('--output',type=Path)
    args=parser.parse_args();parameters=json.loads(args.input.read_text(encoding='utf-8')) if args.input else (CUSTOM if args.custom else DEFAULT)
    result=run_all(parameters);text=json.dumps(result,ensure_ascii=False,indent=2)
    if args.output:args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(text,encoding='utf-8')
    else:print(text)

if __name__=='__main__':main()
