"""Six transparent numerical examples for the 2020 ASR embedding paper."""
from copy import deepcopy
from fractions import Fraction
import itertools
import math
import numpy as np


def plain(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [plain(v) for v in x]
    return x


def softmax(z):
    z=np.asarray(z,dtype=float);a=np.exp(z-z.max());return a/a.sum()


def two_head_forward(parameters,cfg):
    h=np.array(cfg['h'],float);E=np.array(cfg['E'],float)
    W,b,B1,c1,B2,c2=(np.array(parameters[k],float) for k in ('W','b','B1','c1','B2','c2'))
    z=W@h+b;p=softmax(z);u=B1@h+c1;a=np.tanh(u);e=B2@a+c2
    en=float(np.linalg.norm(e));En=np.linalg.norm(E,axis=1)
    cosine=(E@e)/(En*en)
    J=E/(En[:,None]*en)-cosine[:,None]*e[None,:]/en**2
    tau=cfg['tau'];q=softmax(cosine/tau);lf=cfg['lambda_f'];mix=(1-lf)*p+lf*q
    y=cfg['target'];reg=1-cosine[y]
    ce=-math.log(float(p[y]));fce=-math.log(float(mix[y]))
    return {'logits':z,'p_phi':p,'u':u,'activation':a,'embedding':e,'embedding_norm':en,
            'fixed_embedding_norms':En,'cosine':cosine,'cosine_jacobian':J,
            'cosine_logits':cosine/tau,'p_theta':q,'p_fused':mix,
            'regularizer':reg,'ordinary_ce':ce,'fused_ce':fce,
            'regularized_loss':ce+cfg['lambda_reg']*reg,
            'fused_loss':fce+cfg['lambda_reg']*reg}


def head_update(cfg,fused):
    params=deepcopy(cfg['parameters']);before=two_head_forward(params,cfg)
    h=np.array(cfg['h'],float);y=cfg['target'];lf=cfg['lambda_f'];lr=cfg['lambda_reg']
    W,b,B1,c1,B2,c2=(np.array(params[k],float) for k in ('W','b','B1','c1','B2','c2'))
    p=before['p_phi'];q=before['p_theta'];one=np.eye(len(p))[y]
    if fused:
        r_phi=(1-lf)*p[y]/before['p_fused'][y]
        r_theta=lf*q[y]/before['p_fused'][y]
    else:r_phi,r_theta=1.,0.
    gz=r_phi*(p-one)
    g_cosine_ce=r_theta*(q-one)/cfg['tau']
    ge_ce=before['cosine_jacobian'].T@g_cosine_ce
    ge_reg=-lr*before['cosine_jacobian'][y]
    ge=ge_ce+ge_reg;ga=B2.T@ge;gu=ga*(1-before['activation']**2)
    gh_phi=W.T@gz;gh_embedding=B1.T@gu
    gradients={'W':np.outer(gz,h),'b':gz,'B1':np.outer(gu,h),'c1':gu,
               'B2':np.outer(ge,before['activation']),'c2':ge}
    updated={k:np.array(params[k])-cfg['learning_rate']*g for k,g in gradients.items()}
    after=two_head_forward(updated,cfg);losskey='fused_loss' if fused else 'regularized_loss'
    return plain({'mode':'fused' if fused else 'regularization','before':before,
                  'responsibility_phi':r_phi,'responsibility_theta':r_theta,
                  'grad_logits':gz,'grad_cosine_ce':g_cosine_ce,
                  'grad_embedding_ce':ge_ce,'grad_embedding_regularizer':ge_reg,
                  'grad_embedding_total':ge,'grad_activation':ga,'grad_u':gu,
                  'grad_h_probability':gh_phi,'grad_h_embedding':gh_embedding,
                  'grad_h_total':gh_phi+gh_embedding,'parameter_gradients':gradients,
                  'updated_parameters':updated,'after':after,
                  'loss_before':before[losskey],'loss_after':after[losskey],
                  'slide_loss_before':before[losskey]-lr,
                  'slide_loss_after':after[losskey]-lr,
                  'paper_minus_slide_constant':lr,
                  'parameter_coordinates':sum(np.array(v).size for v in params.values())})


def fusion_sweep(cfg):
    p=np.array(cfg['p_phi'],float);q=np.array(cfg['p_theta'],float);y=cfg['target']
    rows=[]
    for lf in cfg['lambda_values']:
        m=(1-lf)*p+lf*q
        geometric=softmax((1-lf)*np.log(p)+lf*np.log(q))
        rows.append({'lambda_f':lf,'probability_mixture':m,'log_probability_mixture':geometric,
                     'prediction':int(np.argmax(np.round(m,12))),
                     'log_mixture_prediction':int(np.argmax(np.round(geometric,12))),
                     'loss':-math.log(float(m[y])),
                     'derivative_lambda':-(q[y]-p[y])/m[y]})
    fp=[Fraction(str(x)) for x in cfg['p_phi']];fq=[Fraction(str(x)) for x in cfg['p_theta']]
    pair_crossings=[];points={Fraction(0),Fraction(1)}
    for i,j in itertools.combinations(range(len(p)),2):
        denominator=(fq[i]-fp[i])-(fq[j]-fp[j])
        if denominator:
            crossing=(fp[j]-fp[i])/denominator
            if 0<=crossing<=1:
                points.add(crossing)
                score=[(1-crossing)*a+crossing*b for a,b in zip(fp,fq)]
                tied=[k for k,x in enumerate(score) if x==max(score)]
                pair_crossings.append({'i':i,'j':j,'lambda_fraction':str(crossing),'lambda_f':float(crossing),
                                       'maximum_ties':tied,'selected':tied[0]})
    ordered=sorted(points);intervals=[]
    for left,right in zip(ordered[:-1],ordered[1:]):
        mid=(left+right)/2;score=[(1-mid)*a+mid*b for a,b in zip(fp,fq)]
        intervals.append({'left':float(left),'right':float(right),'midpoint':float(mid),
                          'prediction':max(range(len(p)),key=lambda k:score[k])})
    return plain({'sweep':rows,'pair_crossings':pair_crossings,'intervals':intervals})


def beam_search_example(cfg):
    lf=cfg['lambda_f'];mu=cfg['lm_weight'];vocab=cfg['vocabulary'];n=len(vocab)
    first={k:np.array(cfg['first'][k],float) for k in ('p_phi','p_theta','p_lm')}
    first['p_fused']=(1-lf)*first['p_phi']+lf*first['p_theta']
    first['log_step_score']=np.log(first['p_fused'])+mu*np.log(first['p_lm'])
    transitions=[];paths=[]
    for i in range(n):
        r={k:np.array(cfg['second'][i][k],float) for k in ('p_phi','p_theta','p_lm')}
        r['p_fused']=(1-lf)*r['p_phi']+lf*r['p_theta']
        r['log_step_score']=np.log(r['p_fused'])+mu*np.log(r['p_lm'])
        transitions.append(r)
        for j in range(n):
            score=float(first['log_step_score'][i]+r['log_step_score'][j])
            paths.append({'indices':[i,j],'tokens':[vocab[i],vocab[j]],
                          'asr_joint':float(first['p_fused'][i]*r['p_fused'][j]),
                          'lm_joint':float(first['p_lm'][i]*r['p_lm'][j]),
                          'first_log_score':float(first['log_step_score'][i]),
                          'second_log_score':float(r['log_step_score'][j]),
                          'log_score':score,'exp_score':math.exp(score)})
    rank=lambda x:(-round(x['log_score'],12),tuple(x['indices']))
    exhaustive=sorted(paths,key=rank);beams=[]
    prefixes=[{'indices':[i],'log_score':float(first['log_step_score'][i])} for i in range(n)]
    prefixes.sort(key=rank)
    for width in cfg['beam_widths']:
        first_kept=prefixes[:width];indices={x['indices'][0] for x in first_kept}
        expanded=sorted([x for x in paths if x['indices'][0] in indices],key=rank)
        kept=expanded[:width]
        beams.append({'width':width,'first_candidates':prefixes,'first_kept':first_kept,
                      'second_candidates':expanded,'second_kept':kept,
                      'winner':kept[0]['indices'],'equals_exhaustive':kept[0]['indices']==exhaustive[0]['indices']})
    return plain({'first':first,'second':transitions,'all_paths':paths,
                  'exhaustive_ranking':exhaustive,'beams':beams,'fixed_length':2})


def published_wer_comparisons(cfg):
    output={}
    for setting in ('high','low'):
        data=cfg[setting];a=data['rows'][data['baseline']];b=data['rows'][data['candidate']]
        output[setting]={'baseline':data['baseline'],'candidate':data['candidate'],
                         'comparisons':[{'column':name,'baseline_wer':x,'candidate_wer':y,
                                         'absolute_decrease_percentage_points':x-y,
                                         'relative_error_reduction_percent':100*(x-y)/x}
                                        for name,x,y in zip(data['columns'],a,b)]}
    return output


def parameter_count(cfg):
    h,q,d,v=(int(cfg[k]) for k in ('hidden_size','projection_hidden','embedding_size','vocabulary_size'))
    word_weights=v*h;word_bias=v
    first_weights=q*h;first_bias=q;second_weights=d*q;second_bias=d
    main=word_weights+word_bias;extra=first_weights+first_bias+second_weights+second_bias
    fixed=v*d;floatbytes=cfg['bytes_per_scalar']
    rows={'word_head_weights':word_weights,'word_head_bias':word_bias,
          'embedding_first_weights':first_weights,'embedding_first_bias':first_bias,
          'embedding_second_weights':second_weights,'embedding_second_bias':second_bias}
    return {'parts':rows,'ordinary_head_parameters':main,'extra_trainable_parameters':extra,
            'regularized_total_head_parameters':main+extra,'fused_total_head_parameters':main+extra,
            'additional_parameter_percent_of_word_head':100*extra/main,
            'fixed_table_scalars':fixed,'fixed_table_bytes':fixed*floatbytes,
            'fixed_table_MiB':fixed*floatbytes/2**20,
            'dense_macs_per_token':{'ordinary_head':v*h,'embedding_head':q*h+d*q,'cosine_dot_products':v*d,
                                    'regularization_model_decoding':v*h,'fused_model_decoding':v*h+q*h+d*q+v*d}}


def calculate(config):
    return {'E01':head_update(config['E01'],False),'E02':head_update(config['E02'],True),
            'E03':fusion_sweep(config['E03']),'E04':beam_search_example(config['E04']),
            'E05':published_wer_comparisons(config['E05']),'E06':parameter_count(config['E06'])}
