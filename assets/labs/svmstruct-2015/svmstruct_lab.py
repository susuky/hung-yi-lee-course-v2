"""SVM^struct: six callback roles and an explicit working-set training loop.
Python 3 teaching implementation, using SciPy to solve each convex QP.
Run: python assets/labs/svmstruct-2015/svmstruct_lab.py
"""
from pathlib import Path
from dataclasses import dataclass
import argparse,json,math
import numpy as np
from scipy.optimize import minimize

HERE=Path(__file__).resolve().parent
@dataclass
class Model:
    num_features:int=0
    num_classes:int=0
    size_psi:int=0
    w:object=None
def read_examples(filename,sparm=None):
    examples=[]
    for line in Path(filename).read_text(encoding='utf-8').splitlines():
        tokens=line.partition('#')[0].split()
        if not tokens:continue
        y=int(tokens[0])
        x=[(0,1.0)]
        x.extend((int(k),float(v)) for k,v in (token.split(':',1) for token in tokens[1:]))
        examples.append((x,y))
    return examples
def init_model(sample,sm,sparm=None):
    sm.num_features=1+max(index for x,y in sample for index,value in x)
    sm.num_classes=max(y for x,y in sample)
    sm.size_psi=sm.num_features*sm.num_classes
    sm.w=np.zeros(sm.size_psi,dtype=float)
def psi(x,y,sm,sparm=None):
    """Same coordinate map as the course callback. Return pairs for the Python 3 lab."""
    offset=(int(y)-1)*sm.num_features
    return [(j+offset,float(v)) for j,v in x]
def dense_psi(x,y,sm):
    result=np.zeros(sm.size_psi)
    for j,v in psi(x,y,sm):result[j]+=v
    return result
def loss(y,ybar,sparm=None):
    if sparm is not None and 'costs' in sparm:
        return float(sparm['costs'][int(y)-1][int(ybar)-1])
    scale=1. if sparm is None else float(sparm.get('loss_scale',1.))
    return scale*float(y!=ybar)
def classification_score(x,y,sm,sparm=None):
    return float(sum(sm.w[j]*v for j,v in psi(x,y,sm,sparm)))
def classify_example(x,sm,sparm=None):
    return max((classification_score(x,c,sm),c) for c in range(1,sm.num_classes+1))[1]
def find_most_violated_constraint(x,y,sm,sparm=None):
    return max((classification_score(x,c,sm)+loss(y,c,sparm),c)
               for c in range(1,sm.num_classes+1))[1]
def score_table(x,y,sm,sparm=None):
    scores=[classification_score(x,c,sm) for c in range(1,sm.num_classes+1)]
    losses=[loss(y,c,sparm) for c in range(1,sm.num_classes+1)]
    return {'scores':scores,'losses':losses,'augmented_scores':[a+b for a,b in zip(scores,losses)],
            'prediction':classify_example(x,sm,sparm),'oracle':find_most_violated_constraint(x,y,sm,sparm),
            'hinge':max(a+b for a,b in zip(scores,losses))-scores[y-1]}
def restricted_slacks(sample,sm,working,sparm=None):
    result=[]
    for i,(x,y) in enumerate(sample):
        truth=classification_score(x,y,sm)
        result.append(max([0.]+[loss(y,c,sparm)+classification_score(x,c,sm)-truth for c in working[i]]))
    return np.asarray(result)
def all_hinges(sample,sm,sparm=None):
    return np.asarray([score_table(x,y,sm,sparm)['hinge'] for x,y in sample])
def qp_matrices(sample,sm,working,sparm=None):
    n=len(sample);d=sm.size_psi;A=[];rhs=[];labels=[]
    for i,(x,y) in enumerate(sample):
        for c in sorted(working[i]):
            row=np.zeros(d+n);row[:d]=dense_psi(x,y,sm)-dense_psi(x,c,sm);row[d+i]=1.
            A.append(row);rhs.append(loss(y,c,sparm));labels.append([i,int(c)])
    return np.asarray(A).reshape((-1,d+n)),np.asarray(rhs),labels
def solve_qp(sample,sm,working,C,sparm=None):
    n=len(sample);d=sm.size_psi
    A,rhs,labels=qp_matrices(sample,sm,working,sparm)
    if not len(A):
        sm.w=np.zeros(d);return {'weights':sm.w.tolist(),'slacks':[0.]*n,'objective':0.,'constraints':labels,
                                 'constraint_matrix':A.tolist(),'rhs':rhs.tolist(),'iterations':0,'success':True}
    start=np.r_[sm.w,restricted_slacks(sample,sm,working,sparm)]
    objective=lambda z:.5*float(z[:d]@z[:d])+(C/n)*float(z[d:].sum())
    derivative=lambda z:np.r_[z[:d],np.full(n,C/n)]
    res=minimize(objective,start,jac=derivative,method='SLSQP',
                 bounds=[(None,None)]*d+[(0,None)]*n,
                 constraints=[{'type':'ineq','fun':lambda z:A@z-rhs,'jac':lambda z:A}],
                 options={'ftol':1e-12,'maxiter':1000})
    if not res.success:raise RuntimeError(res.message)
    sm.w=res.x[:d].copy();slacks=restricted_slacks(sample,sm,working,sparm)
    return {'weights':sm.w.tolist(),'slacks':slacks.tolist(),'objective':.5*float(sm.w@sm.w)+(C/n)*float(slacks.sum()),
       'constraints':labels,'constraint_matrix':A.tolist(),'rhs':rhs.tolist(),
       'minimum_constraint_residual':float((A@res.x-rhs).min()),'iterations':int(res.nit),'success':bool(res.success)}
def train(sample,C=6.,epsilon=1e-8,new_constraints=6,loss_scale=1.):
    sm=Model();init_model(sample,sm);n=len(sample);working=[set() for _ in sample]
    sparm={'loss_scale':float(loss_scale)};trace=[];solves=[];pending=0;oracle_calls=0
    for sweep in range(1,100):
        additions=0
        for i,(x,y) in enumerate(sample):
            table=score_table(x,y,sm,sparm);oracle_calls+=1
            c=table['oracle'];old_slacks=restricted_slacks(sample,sm,working,sparm)
            violation=table['hinge']-old_slacks[i]
            added=violation>epsilon and c not in working[i]
            if added:working[i].add(c);pending+=1;additions+=1
            trace.append({'sweep':sweep,'example_index':i,'gold':y,**table,'working_slack_before':float(old_slacks[i]),
              'violation':float(violation),'added':bool(added),'weights_before':sm.w.tolist(),
              'working_sets_after_oracle':[sorted(a) for a in working]})
            if pending>=new_constraints or (i==n-1 and pending>0):
                result=solve_qp(sample,sm,working,C,sparm);pending=0
                result.update(sweep=sweep,after_example=i,working_sets=[sorted(a) for a in working])
                solves.append(result)
        slack=restricted_slacks(sample,sm,working,sparm);hinge=all_hinges(sample,sm,sparm)
        gap=float(np.max(hinge-slack))
        if gap<=epsilon:break
        if additions==0:raise RuntimeError('Oracle found a remaining violation without a new constraint.')
    else:raise RuntimeError('Teaching loop exceeded 99 sweeps.')
    final_scores=[score_table(x,y,sm,sparm) for x,y in sample]
    restricted=.5*float(sm.w@sm.w)+(C/n)*float(slack.sum())
    full=.5*float(sm.w@sm.w)+(C/n)*float(hinge.sum())
    return sm,{'parameters':{'C':C,'lambda_per_example':C/n,'epsilon':epsilon,'new_constraints':new_constraints,
       'loss_scale':loss_scale,'tie_break':'largest class ID, as Python max((score,class))'},
       'dimensions':{'examples':n,'M':sm.num_features,'K':sm.num_classes,'size_psi':sm.size_psi},
       'weights':sm.w.tolist(),'working_sets':[sorted(a) for a in working],'slacks':slack.tolist(),
       'full_hinges':hinge.tolist(),'restricted_objective':restricted,'full_objective':full,
       'objective_gap':full-restricted,'maximum_missing_constraint_violation':gap,
       'sweeps':sweep,'oracle_calls':oracle_calls,'qp_solves':len(solves),
       'constraints_in_working_sets':sum(map(len,working)),'training_scores':final_scores,
       'trace':trace,'qp_history':solves}
def save_model(path,model):
    Path(path).write_text(json.dumps({'num_features':model.num_features,'num_classes':model.num_classes,
       'size_psi':model.size_psi,'weights':model.w.tolist()},indent=2)+'\n',encoding='utf-8')
def load_model(path):
    d=json.loads(Path(path).read_text(encoding='utf-8'))
    return Model(d['num_features'],d['num_classes'],d['size_psi'],np.asarray(d['weights']))
def classify_file(data_file,model_file,result_file):
    rows=read_examples(data_file);sm=load_model(model_file);output=[]
    for x,y in rows:
        scores=[classification_score(x,c,sm) for c in range(1,sm.num_classes+1)]
        output.append({'gold':y,'prediction':classify_example(x,sm),'scores':scores})
    Path(result_file).write_text(''.join(str(r['prediction'])+' '+' '.join(f'{v:.12g}' for v in r['scores'])+'\n'
                                       for r in output),encoding='utf-8')
    return output
def write_data(out):
    out.mkdir(parents=True,exist_ok=True)
    training='# class; feature IDs 1 and 2; callback inserts bias at index 0.\n1 1:2\n1 1:1\n2 2:2\n2 2:1\n3 1:-1 2:-1\n3 1:-2 2:-1\n'
    testing='1 1:1.5 2:0.2\n2 1:0.1 2:1.7\n3 1:-1.5 2:-0.8\n1 1:0.7 2:-0.2\n2 1:-0.2 2:0.8\n3 1:-0.3 2:-0.5\n'
    (out/'train.txt').write_text(training,encoding='utf-8');(out/'test.txt').write_text(testing,encoding='utf-8')
    # Full-line comments and EOF without a final newline exercise the parser seen on PDF p8.
    (out/'parser-example.txt').write_text('# full-line comment\n2 3:6.55 7:-1.01 10:0.4 # inline comment\n\n1 1:2',encoding='utf-8')
def export_for_official(sample,path):
    # C SVM^multiclass reserves feature number 0; shift every Python coordinate, including bias, by one.
    lines=[str(y)+' '+' '.join(f'{j+1}:{v:.12g}' for j,v in x) for x,y in sample]
    Path(path).write_text('\n'.join(lines)+'\n',encoding='ascii')
def build_results(out,C=6.,epsilon=1e-8,new_constraints=6):
    out=Path(out);write_data(out)
    sample=read_examples(out/'train.txt');test=read_examples(out/'test.txt')
    parser=read_examples(out/'parser-example.txt')
    sparse_model=Model(11,3,33,np.zeros(33))
    for j,v in [(11,.1),(14,.2),(18,-.3),(21,.5)]:sparse_model.w[j]=v
    x=parser[0][0]
    fixed=Model(3,3,9,np.asarray([.2,.4,-.2,.1,.5,-.4,.2,.2,.2]))
    fx=[(0,1.),(1,2.),(2,-1.)]
    cost=np.ones((3,3))-np.eye(3);cost[1]=[3,0,.1]
    sm,training=train(sample,C,epsilon,new_constraints)
    save_model(out/'model.json',sm);pred=classify_file(out/'test.txt',out/'model.json',out/'predictions.txt')
    full_model=Model();init_model(sample,full_model)
    all_sets=[set(range(1,full_model.num_classes+1))-{y} for x,y in sample]
    full=solve_qp(sample,full_model,all_sets,C)
    paths={str(k):train(sample,C,epsilon,k)[1] for k in sorted(set([1,len(sample),new_constraints]))}
    sweep={str(c):train(sample,c,epsilon,len(sample))[1] for c in [.03,.3,3.,30.]}
    loose=train(sample,C,1.1,len(sample))[1]
    export_for_official(sample,out/'official-train.txt');export_for_official(test,out/'official-test.txt')
    fixed_table=score_table(fx,2,fixed)
    result={'description':'Authored six-example multiclass training; all examples are teaching data.',
      'normalization':'0.5 * ||w||^2 + (C/N) * sum(slack_i); margin rescaling with 0/1 loss',
      'parser':{'returned_examples':parser,'base_dimension':11,'inserted_bias':[0,1.]},
      'sparse_blocks':{'K':3,'M':11,'class':2,'offset':11,'x':x,'psi_pairs':psi(x,2,sparse_model),
        'psi_dense':dense_psi(x,2,sparse_model).tolist(),'weights':sparse_model.w.tolist(),
        'dot_product_terms':[sparse_model.w[j]*v for j,v in psi(x,2,sparse_model)],
        'score':classification_score(x,2,sparse_model)},
      'oracle':{'x':fx,'weights':fixed.w.tolist(),'true_class':2,**fixed_table,
        'truth_minus_oracle_features':(dense_psi(fx,2,fixed)-dense_psi(fx,fixed_table['oracle'],fixed)).tolist(),
        'score_margin':fixed_table['scores'][1]-fixed_table['scores'][fixed_table['oracle']-1],
        'half_squared_weight_norm':.5*float(fixed.w@fixed.w),
        'custom_cost_matrix':cost.tolist(),'custom_cost_result':score_table(fx,2,fixed,{'costs':cost}),
        'zero_weight_tie_prediction':3,'zero_weight_true2_oracle':3},
      'training':training,'full_constraint_solution':full,'batching':paths,'C_sweep':sweep,
      'loose_stopping':loose,'test_predictions':pred,
      'test_accuracy':sum(p['prediction']==p['gold'] for p in pred)/len(pred),
      'official_conversion':{'python_feature_index_j_to_C_feature_number':'j + 1','loss_scale':100.,
          'C_for_matching_loss1_run':C*100,'epsilon_for_matching_loss1_run':epsilon*100,
          'weight_and_score_scale':100.}}
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return result
def make_figures(results,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    # 1. Sparse class blocks with explicit Python indices.
    r=results['sparse_blocks'];grid=np.asarray(r['psi_dense']).reshape(r['K'],r['M'])
    fig,ax=plt.subplots(figsize=(11,3.5));im=ax.imshow(grid,cmap='coolwarm',vmin=-7,vmax=7,aspect='auto')
    ax.set(xticks=range(r['M']),yticks=range(r['K']),yticklabels=[f'class {i+1}' for i in range(r['K'])],
           xlabel='Coordinate within one class block',title=f'psi(x, {r["class"]}): {r["K"]} blocks x {r["M"]} coordinates')
    for i,row in enumerate(grid):
        for j,v in enumerate(row):
            if v:ax.text(j,i,f'{v:g}\nindex {i*r["M"]+j}',ha='center',va='center',color='black',fontsize=9)
    fig.colorbar(im,ax=ax,label='Feature value');fig.tight_layout();fig.savefig(out/'01-sparse-blocks.png',dpi=160);plt.close(fig)
    # 2. Training oracle versus ordinary prediction.
    r=results['oracle'];x=np.arange(1,4);fig,ax=plt.subplots(figsize=(9,4))
    ax.bar(x-.18,r['scores'],.36,label='Model score');ax.bar(x+.18,r['augmented_scores'],.36,label='Score + task loss')
    ax.set(xticks=x,xlabel='Candidate class',ylabel='Score',title=f'Gold class 2: predict {r["prediction"]}, training oracle {r["oracle"]}')
    for i,v in enumerate(r['scores']):ax.text(x[i]-.18,v+.035,f'{v:g}',ha='center')
    for i,v in enumerate(r['augmented_scores']):ax.text(x[i]+.18,v+.035,f'{v:g}',ha='center')
    ax.set_ylim(0,max(r['augmented_scores'])+.7);ax.legend();fig.tight_layout();fig.savefig(out/'02-oracle.png',dpi=160);plt.close(fig)
    # 3. Actual QP solves, restricted objective lower bound, and full hinge objective.
    fig,axs=plt.subplots(1,2,figsize=(11,4.3))
    for key,r in results['batching'].items():
        qs=r['qp_history'];xx=list(range(1,len(qs)+1))
        axs[0].plot(xx,[q['objective'] for q in qs],'o-',label=f'k={key} ({len(qs)} QPs)')
        axs[1].step(xx,[len(q['constraints']) for q in qs],where='mid',marker='o',label=f'k={key}')
    axs[0].axhline(results['full_constraint_solution']['objective'],color='black',linestyle=':',label='All-constraint optimum')
    axs[0].set(xlabel='QP solve',ylabel='Restricted objective',title='Working sets add useful alternatives')
    axs[1].set(xlabel='QP solve',ylabel='Constraints retained',title='Different k changes the path')
    for ax in axs:ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'03-working-sets.png',dpi=160);plt.close(fig)
    # 4. C changes the optimum; epsilon changes the stopping tolerance.
    fig,axs=plt.subplots(1,2,figsize=(11,4.3));cs=list(map(float,results['C_sweep']))
    norms=[np.linalg.norm(results['C_sweep'][str(c)]['weights']) for c in cs]
    slacks=[sum(results['C_sweep'][str(c)]['full_hinges']) for c in cs]
    axs[0].plot(cs,norms,'o-',label='Weight norm');axs[0].plot(cs,slacks,'s-',label='Total hinge')
    axs[0].set(xscale='log',xlabel='C',title='Regularization trade-off');axs[0].legend();axs[0].grid(alpha=.2)
    vals=[results['loose_stopping']['full_objective'],results['training']['full_objective']]
    axs[1].bar(['epsilon=1.1',f'epsilon={results["training"]["parameters"]["epsilon"]:g}'],vals,color=['#f59e0b','#2563eb'])
    for i,v in enumerate(vals):axs[1].text(i,v+.08,f'{v:.6f}',ha='center')
    axs[1].set(ylabel='Full objective',title='A loose tolerance can stop at w=0',ylim=(0,max(vals)*1.25))
    fig.tight_layout();fig.savefig(out/'04-hyperparameters.png',dpi=160);plt.close(fig)
    # 5. Actual learned multiclass regions and separate train/test points.
    sm=Model(results['training']['dimensions']['M'],results['training']['dimensions']['K'],
       results['training']['dimensions']['size_psi'],np.asarray(results['training']['weights']))
    train_rows=read_examples(Path(out).parent/'train.txt');test_rows=read_examples(Path(out).parent/'test.txt')
    points=np.asarray([[dict(x).get(1,0),dict(x).get(2,0)] for x,y in train_rows+test_rows])
    lo=points.min(axis=0)-.6;hi=points.max(axis=0)+.6
    gx,gy=np.meshgrid(np.linspace(lo[0],hi[0],220),np.linspace(lo[1],hi[1],220))
    gridx=np.stack([np.ones(gx.size),gx.ravel(),gy.ravel()],1)
    scores=gridx@sm.w.reshape(3,3).T
    labels=3-np.argmax(scores[:,::-1],axis=1)
    fig,ax=plt.subplots(figsize=(7.8,5.3));ax.contourf(gx,gy,labels.reshape(gx.shape),levels=[.5,1.5,2.5,3.5],
       cmap=ListedColormap(['#dbeafe','#dcfce7','#fee2e2']),alpha=.9)
    colors=['#2563eb','#16a34a','#dc2626']
    for rows,marker,name in [(train_rows,'o','train'),(test_rows,'x','test')]:
        for c in [1,2,3]:
            xy=np.asarray([[dict(x).get(1,0),dict(x).get(2,0)] for x,y in rows if y==c])
            ax.scatter(xy[:,0],xy[:,1],c=colors[c-1],marker=marker,s=80,label=f'{name}, class {c}',linewidths=2)
    ax.set(xlabel='Feature 1',ylabel='Feature 2',title=f'Learned regions: C={results["training"]["parameters"]["C"]:g}')
    ax.legend(ncol=2,loc='upper right',fontsize=9);fig.tight_layout();fig.savefig(out/'05-learned-regions.png',dpi=160);plt.close(fig)
    return [str(p) for p in sorted(out.glob('*.png'))]
def main():
    a=argparse.ArgumentParser();a.add_argument('--out',default=str(HERE));a.add_argument('--C',type=float,default=6.)
    a.add_argument('--epsilon',type=float,default=1e-8);a.add_argument('--new-constraints',type=int,default=6)
    args=a.parse_args();out=Path(args.out);r=build_results(out,args.C,args.epsilon,args.new_constraints)
    figs=make_figures(r,out/'figures')
    print(json.dumps({'C':args.C,'QP_solves':r['training']['qp_solves'],'weights':r['training']['weights'],
      'objective':r['training']['full_objective'],'test_accuracy':r['test_accuracy'],'figures':figs},indent=2))
if __name__=='__main__':main()
