from pathlib import Path
import json
import numpy as np
import pandas as pd
from IPython.display import display, Markdown, Image

class Tables:
    """Display the current run and save the same rows as CSV."""
    def __init__(self, out):
        self.out=Path(out)/'tables'; self.out.mkdir(parents=True,exist_ok=True)
        self.files=[]
    def table(self,name,data,columns=None):
        frame=data.copy() if isinstance(data,pd.DataFrame) else pd.DataFrame(data,columns=columns)
        path=self.out/(name+'.csv');frame.to_csv(path,index=False,encoding='utf-8-sig')
        self.files.append(path.name)
        display(Markdown('**'+name+'**'));display(frame)
        return frame
    def vector(self,name,values):
        return self.table(name,{'coordinate':range(len(values)),'value':values})
    def array(self,name,values,columns=None):
        a=np.asarray(values)
        if a.ndim==1:return self.vector(name,values)
        return self.table(name,a,columns)
    def fields(self,name,obj):
        return self.table(name,[{'field':k,'value':v} for k,v in obj.items() if not isinstance(v,(dict,list))])
    def state(self,name,s,delta=None):
        self.vector(name+'-weights',s['w'])
        a=np.asarray(s['scores']);rows=[]
        for i,y,h in np.ndindex(a.shape):
            row={'sample':i,'y':y,'h':h,'score':a[i,y,h]}
            if delta is not None:
                d=np.asarray(delta);d=d[i,y] if d.ndim==2 else d[y]
                row.update(delta=d,augmented=a[i,y,h]+d)
            rows.append(row)
        self.table(name+'-scores',rows)
        self.table(name+'-inference',[{'sample':i,**{k:s[k][i] for k in ['gold_completion','gold_score','prediction_y','prediction_h','loss_augmented_y','loss_augmented_h','hinge']}}for i in range(a.shape[0])])
        self.fields(name+'-objective',s)
    def qp(self,name,q):
        self.vector(name+'-weights',q['w']);self.vector(name+'-slack',q['slack'])
        rows=[]
        for k,(owner,y,h) in enumerate(q['constraints']):
            row={'sample':owner,'y':y,'h':h}
            row.update({f'D{j}':v for j,v in enumerate(q['difference_features'][k])})
            row.update(margin=q['margins'][k],D_dot_w=float(np.dot(q['difference_features'][k],q['w'])),slack=q['slack'][owner],residual=q['residuals'][k],alpha=q['alpha'][k])
            rows.append(row)
        self.table(name+'-constraints',rows)
        self.fields(name+'-certificate',q)
    def training(self,name,g):
        if 'data' in g:
            d=g['data']; rows=[]
            for i,y,h in np.ndindex(np.asarray(d['psi']).shape[:3]):
                rows.append({'sample':d['sample_names'][i],'y':y,'h':h,'delta':d['delta'][i][y],**{f'psi{j}':v for j,v in enumerate(d['psi'][i][y][h])}})
            self.table(name+'-input',rows);display(Markdown(d['feature_collision']))
        for step in g['trace']:
            p=name+f"-round{step['iteration']+1}"
            self.vector(p+'-completion',step['completion'])
            self.state(p+'-before',step['before'])
            self.qp(p+'-qp',step['qp'])
            self.state(p+'-after',step['after'])
            self.table(p+'-bounds',step['bounds_after'])
            self.fields(p+'-descent',{'J_old':step['before']['objective'],'Q_old':step['surrogate_before'],'Q_new':step['surrogate_after'],'J_new':step['after']['objective']})
        display(Markdown('停止條件：'+g['stopped']))
    def group(self,payload,name):
        g=payload['groups'][name];t=self.table;v=self.vector;a=self.array;f=self.fields
        if name=='block_features':
            a(name+'-phi',g['phi'],['phi0','phi1']);v(name+'-w',g['w'])
            rows=[{'y':y,'h':h,**{f'psi{k}':z for k,z in enumerate(g['psi'][y][h])},'score':g['dot_scores'][y][h]}for y in range(3)for h in range(2)]
            t(name+'-joint',rows);f(name+'-dimensions',g)
        elif name=='box_loss':
            t(name,[{'y':i,**dict(zip(['x1','y1','x2','y2'],box)),'IoU':g['iou'][i],'delta':g['delta'][i]}for i,box in enumerate(g['boxes'])])
        elif name in ['inference_and_loss_augmentation','prediction_loss_upper_bound']:
            self.state(name,g,g['delta'])
        elif name=='known_type_margin_constraints':
            t(name,[{'y':pair[0],'h':pair[1],**{f'D{j}':z for j,z in enumerate(g['difference_features'][i])},'score_difference':g['score_differences'][i],'margin':g['required_margins'][i],'violation':g['violations'][i]}for i,pair in enumerate(g['wrong_pairs'])]);f(name+'-summary',g)
        elif name=='correct_output_latent_type':
            t(name,[{'case':g['rows'][i],**dict(zip(g['scores_columns'],s)),'winner_flat':g['winning_flat_index'][i],'output':g['output'][i],'task_loss':g['task_loss'][i]}for i,s in enumerate(g['scores'])])
        elif name=='affine_upper_envelope':
            t(name+'-branches',{'slope':g['slopes'],'intercept':g['intercepts']})
            t(name+'-grid',[{'w':x,**{f'line{j}':z for j,z in enumerate(g['lines'][i])},'max':g['envelope'][i],'active':g['active'][i]}for i,x in enumerate(g['w'])]);v(name+'-breakpoints',g['breakpoints'])
        elif name=='scalar_nonconvex_objective':
            t(name+'-grid',g['rows'],g['columns']);f(name+'-config',g)
        elif name=='two_valid_auxiliary_bounds':
            t(name+'-features',[{'y':y,'h':h,**{f'psi{j}':z for j,z in enumerate(g['psi'][0][y][h])}}for y in range(2)for h in range(2)])
            v(name+'-anchor',g['anchor']);v(name+'-completion',g['selected_h'])
            t(name+'-probes',[{**{f'w{j}':z for j,z in enumerate(p['w'])},**{k:z[0] for k,z in p.items()if k!='w'}}for p in g['points']])
        elif name=='initialization_and_local_minima':
            t(name+'-starts',g['exact_starts']);t(name+'-solutions',g['exact_local_minima'])
            for side in ['positive','negative']:self.training(name+'-'+side,g[side])
        elif name in ['four_sample_training_excluded','four_sample_training_full']:
            self.training(name,g)
        elif name=='total_descent_and_individual_losses':
            t(name+'-total',[{k:z for k,z in s.items()if not isinstance(z,list)}for s in g['steps']])
            t(name+'-per-sample',[{'round':s['iteration']+1,'sample':i,'before':s['before_hinge'][i],'after':s['after_hinge'][i],'change':s['hinge_change'][i]}for s in g['steps']for i in range(4)])
            tr=payload['groups']['four_sample_training_excluded']['trace']
            states=[tr[0]['before']]+[s['after']for s in tr]
            t(name+'-predictions',[{'stage':i,'sample':j,'predicted_y':s['prediction_y'][j],'correct':s['prediction_y'][j]==0}for i,s in enumerate(states)for j in range(4)])
        elif name=='source_assignment_animation':
            t(name,[{'seconds':sec,'slide':g['pages'][i],**{f'sample{j+1}_h':h for j,h in enumerate(g['gold_h_one_based'][i])}}for i,sec in enumerate(g['seconds'])])
            display(Markdown('這一表記錄原課動畫中的 1-based 隱藏編號。其他算例表格從 0 起算。'))
        elif name=='frozen_competitor_counterexample':
            t(name+'-features',[{'y':y,'h':h,**{f'psi{j}':z for j,z in enumerate(g['psi'][0][y][h])}}for y in range(2)for h in range(2)])
            for side in ['old','frozen_single_candidate','full_state']:self.state(name+'-'+side,g[side],g['delta'])
            self.qp(name+'-full-qp',g['full_qp']);f(name+'-summary',g)
        elif name=='working_set_rounds':
            v(name+'-initial',g['initial'])
            t(name+'-rounds',[{'round':i+1,'working_set':json.dumps(s['working_set']),**{f'w{j}':z for j,z in enumerate(s['w'])},'Q_restricted':s['restricted_objective'],'J_full':s['full_objective'],**{f'wrong_aug{j}':z for j,z in enumerate(s['wrong_augmented_scores'])},'new_candidate':s['new_candidate']}for i,s in enumerate(g['rounds'])])
            a(name+'-discard-old',g['discard_old_alternation'],['w0','w1'])
        elif name=='max_vs_sum_inference':
            a(name+'-scores',g['scores'],['h0','h1'])
            t(name+'-aggregates',{'y':[0,1],'max':g['max_scores'],'sum_exp':g['sum_exp'],'log_sum_exp':g['log_sum_exp'],'probability':g['conditional_label_probability']});f(name+'-prediction',g)
        elif name=='hidden_crf_gradient':
            a(name+'-features',g['feature_vectors'],['f00','f01','f10','f11']);v(name+'-weights',g['w'])
            a(name+'-joint-posterior',g['joint_probability'],['h0','h1']);v(name+'-gold-posterior',g['gold_conditional_h'])
            t(name+'-gradient',{'coordinate':['00','01','10','11'],'model_expectation':g['model_expectation'],'gold_expectation':g['gold_expectation'],'gradient':g['gradient']})
            a(name+'-Hessian',g['hessian'],['f00','f01','f10','f11']);v(name+'-eigenvalues',g['hessian_eigenvalues']);f(name+'-loss',g)
        elif name=='latent_perceptron_update':
            t(name+'-features',[{'y':y,'h':h,**{f'psi{j}':z for j,z in enumerate(g['psi'][y][h])}}for y in range(2)for h in range(2)])
            a(name+'-scores-before',g['scores'],['h0','h1']);a(name+'-scores-after',g['new_scores'],['h0','h1'])
            t(name+'-update',{'coordinate':[0,1],'w':g['w'],'direction':g['update'],'new_w':g['new_w']});v(name+'-predicted-pair',g['prediction']);f(name+'-choice',g)
        elif name=='hard_completion_and_soft_posterior':
            v(name+'-gold-scores',g['gold_scores']);t(name+'-posterior',{'temperature':g['temperatures'],'P_h0':np.asarray(g['posterior'])[:,0],'P_h1':np.asarray(g['posterior'])[:,1]});f(name+'-hard-choice',g)
        elif name=='head_permutation':
            t(name+'-weights',{'coordinate':range(4),'original':g['w'],'swapped':g['swapped_w']})
            for side in ['original','swapped']:self.state(name+'-'+side,g[side])
        elif name=='dc_decomposition_conditions':
            t(name+'-polynomial',{'x':g['x'],'f':g['f'],'convex':g['convex'],'concave':g['concave'],'f_second':g['second_derivative_f'],'convex_second':g['second_derivative_convex'],'concave_second':g['second_derivative_concave']})
            t(name+'-sqrt',{'x':g['continuous_counterexample_x'],'sqrt_abs':g['sqrt_abs_value'],'slope_from_zero':g['slope_from_zero']});f(name+'-curvature',g)
        elif name=='sum_mean_regularization':
            f(name,g)
        elif name=='tie_subgradient_stationary_point':
            t(name+'-slopes',{'gold_h':[0,1],'slope':g['gold_slopes'],'weight':g['mixing_weights']});f(name+'-stationary',g);t(name+'-branches',g['pure_branch_choices'])
        else:raise KeyError(name)
