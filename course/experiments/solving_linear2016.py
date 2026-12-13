"""Exact row-operation experiments for the 2016 Solving Linear Equations lesson."""
from fractions import Fraction as F
from pathlib import Path
from itertools import combinations
from datetime import datetime, timezone
import argparse,json,platform
import numpy as np

def qmatrix(values):
    return [[v if isinstance(v,F) else F(str(v)) for v in row] for row in values]
def identity(n):
    return [[F(int(i==j)) for j in range(n)] for i in range(n)]
def mm(a,b):
    return [[sum(x*y for x,y in zip(row,col)) for col in zip(*b)] for row in a]
def encode(a):
    return [[str(v) for v in row] for row in a]
def floats(a):
    return np.array([[float(v) for v in row] for row in a],dtype=np.float64)
def apply_op(a,op):
    b=[row[:] for row in a];kind=op['kind'];i=op['row']
    if kind=='swap':
        j=op['other'];b[i],b[j]=b[j],b[i]
    elif kind=='scale':
        c=F(op['factor']);b[i]=[c*x for x in b[i]]
    elif kind=='add':
        j=op['other'];c=F(op['factor']);b[i]=[x+c*y for x,y in zip(b[i],b[j])]
    else:raise ValueError(kind)
    return b
def inverse_op(op):
    p=op.copy()
    if p['kind']=='scale':p['factor']=str(1/F(p['factor']))
    elif p['kind']=='add':p['factor']=str(-F(p['factor']))
    return p
def leading(a):
    return [next((j for j,v in enumerate(row) if v),None) for row in a]
def classify_form(a):
    leads=leading(a);non=[x for x in leads if x is not None]
    zeros_bottom=leads==non+[None]*(len(leads)-len(non))
    increasing=all(x<y for x,y in zip(non,non[1:]))
    ref=zeros_bottom and increasing
    standard=all(a[i][c]==1 and all(a[k][c]==0 for k in range(len(a)) if k!=i) for i,c in enumerate(leads) if c is not None)
    return {'ref':ref,'rref':ref and standard,'leading_columns_1based':[None if x is None else x+1 for x in leads],'zero_rows_bottom':zeros_bottom,'leading_columns_increasing':increasing,'leading_columns_standard':standard}
def trace_manual(values,ops):
    original=qmatrix(values);a=[r[:] for r in original];e=identity(len(a))
    snapshots=[{'step':0,'op':None,'matrix':encode(a),'row_combinations':encode(e),'form':classify_form(a)}]
    for step,op in enumerate(ops,1):
        before=[r[:] for r in a]
        a=apply_op(a,op);e=apply_op(e,op)
        snapshots.append({'step':step,'op':op,'matrix':encode(a),'row_combinations':encode(e),'form':classify_form(a),'undo_returns_previous':apply_op(a,inverse_op(op))==before,'combination_matches':mm(e,original)==a})
    return {'input':encode(original),'operations':ops,'snapshots':snapshots,'final':encode(a),'operation_count':len(ops)}
def eliminate(values,pivot_policy='first'):
    a=qmatrix(values);m=len(a);n=len(a[0]);r=0;ops=[];pivots=[]
    def step(op):
        nonlocal a
        a=apply_op(a,op);ops.append(op)
    for c in range(n):
        candidates=[i for i in range(r,m) if a[i][c]]
        if not candidates:continue
        i=candidates[0] if pivot_policy=='first' else candidates[-1] if pivot_policy=='last' else max(candidates,key=lambda i:abs(a[i][c]))
        if i!=r:step({'kind':'swap','row':r,'other':i,'phase':'forward'})
        if a[r][c]!=1:step({'kind':'scale','row':r,'factor':str(1/a[r][c]),'phase':'forward'})
        for j in range(r+1,m):
            if a[j][c]:step({'kind':'add','row':j,'other':r,'factor':str(-a[j][c]),'phase':'forward'})
        pivots.append((r,c));r+=1
        if r==m:break
    forward_steps=len(ops);ref=encode(a)
    for r,c in reversed(pivots):
        for j in range(r):
            if a[j][c]:step({'kind':'add','row':j,'other':r,'factor':str(-a[j][c]),'phase':'backward'})
    d=trace_manual(values,ops)
    d.update(pivot_policy=pivot_policy,pivots_1based=[[r+1,c+1] for r,c in pivots],forward_steps=forward_steps,ref=ref)
    return d
def solution(trace,n):
    r=qmatrix(trace['final']);bad=[i for i,row in enumerate(r) if not any(row[:n]) and row[n]]
    piv=[(i,next(j for j,v in enumerate(row[:n]) if v)) for i,row in enumerate(r) if any(row[:n])]
    free=[j for j in range(n) if j not in [c for _,c in piv]]
    if bad:return {'kind':'none','contradictory_rows_1based':[i+1 for i in bad],'free_columns_of_A_1based':[j+1 for j in free]}
    xp=[F(0)]*n;z=[[F(0)]*len(free) for _ in range(n)]
    for i,c in piv:
        xp[c]=r[i][n]
        for k,f in enumerate(free):z[c][k]=-r[i][f]
    for k,f in enumerate(free):z[f][k]=F(1)
    return {'kind':'unique' if not free else 'infinite','free_columns_1based':[j+1 for j in free],'particular':[str(x) for x in xp],'null_basis':encode(z)}
def solve_float(eps,dtype,pivot):
    a0=np.array([[eps,1.],[1.,1.]],dtype=np.float64);b0=np.array([1.+eps,2.],dtype=np.float64)
    a=a0.astype(dtype);b=b0.astype(dtype);steps=[]
    if pivot and abs(a[1,0])>abs(a[0,0]):a=a[[1,0]].copy();b=b[[1,0]].copy()
    factor=dtype(a[1,0]/a[0,0]);a[1]=a[1]-factor*a[0];b[1]=b[1]-factor*b[0]
    x=np.empty(2,dtype=dtype);x[1]=b[1]/a[1,1];x[0]=(b[0]-a[0,1]*x[1])/a[0,0]
    xf=x.astype(np.float64);res=a0@xf-b0
    return {'epsilon':eps,'dtype':np.dtype(dtype).name,'partial_pivot':pivot,'factor':float(factor),'triangular_a':a.tolist(),'triangular_b':b.tolist(),'x':xf.tolist(),'max_solution_error':float(np.max(np.abs(xf-1))),'max_original_residual':float(np.max(np.abs(res))),'condition_2':float(np.linalg.cond(a0))}
def run(out,seed=11,fresh=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);arrays={}
    small=[[1,-3,0],[3,1,10]]
    unique=[[1,-2,-1,3],[3,-6,-5,3],[2,-1,1,0]]
    main=[[1,2,-1,2,1,2],[-1,-2,1,2,3,6],[2,4,-3,2,0,3],[-3,-6,2,0,3,9]]
    infinite=[[1,-3,0,2,0,7],[0,0,1,6,0,9],[0,0,0,0,1,2],[0,0,0,0,0,0]]
    r=[[1,0,-3,0],[0,1,2,0],[0,0,0,1],[0,0,0,0]]
    dep=[[1,1,1,1,0],[2,0,4,2,0],[1,1,1,3,0]]
    nine=[[3,2,1,39],[2,3,1,34],[1,2,3,26]]
    s=[[1,0,0,1],[0,1,0,2],[0,0,1,3]]
    stacked=r+[[2*x for x in row] for row in r]
    block=[row+[2*x for x in row] for row in r]+[row+[-x for x in row] for row in r]
    hidden=[row+[3*x for x in row] for row in s]+[row+[2*x for x in row] for row in s]
    matrices={'small':small,'unique':unique,'main':main,'infinite':infinite,'inconsistent':r,'dependent':dep,'nine_chapters':nine,'stacked':stacked,'block':block,'ppt34':hidden,
      'ref_sample':[[1,7,2,-3,9,4],[0,0,1,4,6,8],[0,0,0,2,3,5],[0,0,0,0,0,0],[0,0,0,0,0,0]],
      'not_ref':[[1,0,0,6,3,0],[0,0,1,5,7,0],[0,1,0,2,4,0],[0,0,0,0,0,1]],
      'zero':[[0,0,0],[0,0,0]],
      'ref_variant1':[[1,-2,-1,3],[0,3,3,-6],[0,0,1,3]],
      'ref_variant2':[[1,-2,-1,3],[0,3,3,-6],[0,0,3,9]],
      'ref_variant3':[[1,-2,-1,3],[0,3,0,-15],[0,0,3,9]]}
    traces={}
    for name,mat in matrices.items():
        tr=eliminate(mat);tr['source_form']=classify_form(qmatrix(mat));traces[name]=tr
        arrays[name+'_input']=np.array(mat,dtype=np.float64);arrays[name+'_rref']=floats(qmatrix(tr['final']))
        arrays[name+'_trace']=np.array([floats(qmatrix(x['matrix'])) for x in tr['snapshots']])
        arrays[name+'_row_combinations']=np.array([floats(qmatrix(x['row_combinations'])) for x in tr['snapshots']])
    manual_ops=[
      {'kind':'add','row':1,'other':0,'factor':'1','phase':'forward'},
      {'kind':'add','row':2,'other':0,'factor':'-2','phase':'forward'},
      {'kind':'add','row':3,'other':0,'factor':'3','phase':'forward'},
      {'kind':'swap','row':1,'other':2,'phase':'forward'},
      {'kind':'add','row':3,'other':1,'factor':'-1','phase':'forward'},
      {'kind':'add','row':3,'other':2,'factor':'-2','phase':'forward'},
      {'kind':'scale','row':2,'factor':'1/4','phase':'backward'},
      {'kind':'add','row':0,'other':2,'factor':'-2','phase':'backward'},
      {'kind':'add','row':1,'other':2,'factor':'2','phase':'backward'},
      {'kind':'scale','row':1,'factor':'-1','phase':'backward'},
      {'kind':'add','row':0,'other':1,'factor':'1','phase':'backward'}]
    manual=trace_manual(main,manual_ops);manual['forward_steps']=6
    arrays['manual_trace']=np.array([floats(qmatrix(x['matrix'])) for x in manual['snapshots']])
    arrays['manual_row_combinations']=np.array([floats(qmatrix(x['row_combinations'])) for x in manual['snapshots']])
    alternatives={}
    for name in ['main','unique','nine_chapters']:
        alternatives[name]={p:eliminate(matrices[name],p) for p in ['first','last','largest']}
        for p,tr in alternatives[name].items():
            arrays[name+'_'+p+'_trace']=np.array([floats(qmatrix(x['matrix'])) for x in tr['snapshots']])
    sols={n:solution(traces[n],len(matrices[n][0])-1) for n in ['small','unique','main','infinite','inconsistent','dependent','nine_chapters']}
    grid=np.array([(s,t) for s in range(-6,7) for t in range(-6,7)],dtype=np.int64)
    xp=np.array([-5,0,-3,2,0]);N=np.array([[-2,1],[1,0],[0,0],[0,-1],[0,1]])
    xs=xp+grid@N.T;new_coords=np.stack([xs[:,0],xs[:,4]],axis=1)
    xp2=np.array([0,-2.5,-3,2,0]);N2=np.array([[1,0],[-.5,.5],[0,0],[0,-1],[0,1]])
    xs2=xp2+new_coords@N2.T
    arrays.update(parameter_grid=grid,parameter_x=xs,alternative_coordinates=new_coords,alternative_x=xs2,parameter_residual=xs@np.array(main)[:,:5].T-np.array(main)[:,5])
    pairs=[]
    for i,j in combinations(range(5),2):
        determinant=int(N[i,0]*N[j,1]-N[i,1]*N[j,0])
        pairs.append({'coordinates_1based':[i+1,j+1],'map':N[[i,j]].tolist(),'determinant':determinant,'valid_free_coordinate_pair':bool(determinant)})
    t=np.linspace(-3,3,61);correct=np.stack([-2*t,t,t,0*t],axis=1)
    wrong_middle=np.stack([-2*t,t,np.ones_like(t),0*t],axis=1)
    wrong_decomposition=np.stack([2*t,-t,np.ones_like(t),0*t],axis=1)
    Adep=np.array(dep)[:,:4]
    arrays.update(homogeneous_t=t,homogeneous_correct=correct,homogeneous_correct_residual=correct@Adep.T,homogeneous_pdf_middle=wrong_middle,homogeneous_pdf_middle_residual=wrong_middle@Adep.T,homogeneous_pdf_decomposition=wrong_decomposition,homogeneous_pdf_decomposition_residual=wrong_decomposition@Adep.T)
    diag=np.zeros((8,8),dtype=int);diag[:4,:4]=r;diag[4:,4:]=r
    moved=diag[[0,1,2,4,5,6,3,7]]
    arrays.update(block_diagonal_intermediate=diag,block_zero_rows_moved=moved)
    bad_original=qmatrix([[3,1,10],[1,-3,0]])
    deleted=apply_op(bad_original,{'kind':'scale','row':1,'factor':'0'})
    # The chosen point (0,10) satisfies only the retained first equation.
    wrong_point=np.array([0,10]);arrays['zero_scaling_point']=wrong_point
    arrays['zero_scaling_original_residual']=np.array([[3,1],[1,-3]])@wrong_point-np.array([10,0])
    arrays['zero_scaling_deleted_residual']=floats(deleted)[:,:2]@wrong_point-floats(deleted)[:,2]
    # Change only coefficient rows, leaving b fixed, and solve the altered problem.
    changed=qmatrix([[3,1,10],[1,-3,0]]);changed[0][:2]=[x-3*y for x,y in zip(changed[0][:2],changed[1][:2])]
    # Here the original second RHS is zero, so use a nonzero-RHS example.
    a_only=[[1,1,3],[1,-1,1]];a_only_bad=[[1,1,3],[0,-2,1]];a_only_good=[[1,1,3],[0,-2,-2]]
    aonly={k:eliminate(v) for k,v in [('original',a_only),('bad',a_only_bad),('good',a_only_good)]}
    for k,tr in aonly.items():arrays['a_only_'+k+'_rref']=floats(qmatrix(tr['final']))
    fp=[solve_float(10.**(-k),dtype,p) for k in range(2,15) for dtype in [np.float32,np.float64] for p in [False,True]]
    arrays['floating_results']=np.array([[x['epsilon'],32 if x['dtype']=='float32' else 64,int(x['partial_pivot']),*x['x'],x['max_solution_error'],x['max_original_residual'],x['condition_2']] for x in fp])
    fresh_records=[]
    if fresh:
        rng=np.random.default_rng(seed)
        for idx in range(12):
            n=3+idx%3;m=n+1;rank=n-1
            base=[[F(0) for _ in range(n+1)] for _ in range(m)]
            freecol=n-1;true=[]
            for i in range(rank):
                base[i][i]=F(1);base[i][freecol]=F(int(rng.integers(-4,5)));base[i][n]=F(int(rng.integers(-6,7)))
            if idx%3==2:
                base[rank][n]=F(1)
                for i in range(rank):base[i][n]=F(0)
            current=[row[:] for row in base];scramble=[]
            for j in range(18):
                i,k=rng.choice(m,2,replace=False).tolist()
                if j%5==0:op={'kind':'swap','row':i,'other':k}
                elif j%5==1:op={'kind':'scale','row':i,'factor':str(int(rng.choice([-3,-2,-1,1,2,3])))}
                else:op={'kind':'add','row':i,'other':k,'factor':str(int(rng.choice([-2,-1,1,2])))}
                current=apply_op(current,op);scramble.append(op)
            tr=eliminate(current);sol=solution(tr,n)
            rec={'index':idx,'known_rref':encode(base),'scramble_operations':scramble,'input':encode(current),'trace':tr,'solution':sol}
            fresh_records.append(rec);arrays[f'fresh_{idx:02}_input']=floats(current);arrays[f'fresh_{idx:02}_rref']=floats(qmatrix(tr['final']))
    result={'created_at':datetime.now(timezone.utc).isoformat(),'seed':seed,'python':platform.python_version(),'numpy':np.__version__,'arithmetic':'Exact Fraction for all row operations; float32/float64 used only in the rounding experiment.','source_matrices':matrices,'traces':traces,'manual_main_trace':manual,'alternative_pivot_traces':alternatives,'solutions':sols,'coordinate_pairs':pairs,'homogeneous_pdf_correction':{'correct':'t*(-2,1,1,0)','middle_printed':'(-2t,t,1,0)','decomposition_printed':'(0,0,1,0)-t*(-2,1,0,0)','current_ppt32':'t*(-2,1,1,0)'},'block_intermediate_form':classify_form(qmatrix(diag.tolist())),'block_finished_form':classify_form(qmatrix(moved.tolist())),'coefficient_only':aonly,'floating':fp,'fresh_cases':fresh_records,'summary':{'source_matrix_count':len(matrices),'source_trace_operations':sum(x['operation_count'] for x in traces.values()),'manual_main_operations':len(manual_ops),'parameter_pairs':len(grid),'coordinate_choices':len(pairs),'valid_coordinate_choices':sum(x['valid_free_coordinate_pair'] for x in pairs),'floating_cases':len(fp),'fresh_cases':len(fresh_records),'arrays':len(arrays),'array_values':sum(x.size for x in arrays.values())}}
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8');np.savez_compressed(out/'arrays.npz',**arrays)
    print(json.dumps(result['summary'],ensure_ascii=False),flush=True);return result,arrays
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='experiments/output/solving-linear-equations-2016');p.add_argument('--seed',type=int,default=11);p.add_argument('--fresh',action='store_true');a=p.parse_args();run(a.out,a.seed,a.fresh)
