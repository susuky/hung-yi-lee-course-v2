"""RREF, column correspondence, rank factorization, and solution geometry.

Every elimination uses fractions.Fraction. The NPZ contains float64 views for
plotting; results.json preserves exact rational entries and operation steps.
Run: python experiments/rref_structure2016.py --seed 31 --out ...
"""
from pathlib import Path
from fractions import Fraction as F
from itertools import combinations, product
import argparse,json
import numpy as np

def qmat(a):
    a=np.asarray(a,dtype=object)
    return np.asarray([F(str(x)) if not isinstance(x,F) else x for x in a.flat],dtype=object).reshape(a.shape)
def eye(n): return qmat(np.eye(n,dtype=int))
def zeros(m,n): return qmat(np.zeros((m,n),dtype=int))
def floats(a): return np.asarray(a,dtype=float)
def exact(a): return [[str(x) for x in row] for row in np.asarray(a,dtype=object)]
def rref(a,record=False):
    a=qmat(a);m,n=a.shape;e=eye(m);piv=[];steps=[];i=0
    def note(kind,**kw):
        if record:steps.append(dict(kind=kind,**kw,matrix=exact(a),left_transform=exact(e)))
    for j in range(n):
        k=next((k for k in range(i,m) if a[k,j]),None)
        if k is None:continue
        if k!=i:
            a[[i,k]]=a[[k,i]];e[[i,k]]=e[[k,i]]
            note('swap',rows=[i,k])
        scale=1/a[i,j]
        if scale!=1:
            a[i]*=scale;e[i]*=scale
            note('scale',row=i,factor=str(scale))
        for k in range(m):
            if k==i or not a[k,j]:continue
            factor=-a[k,j];a[k]+=factor*a[i];e[k]+=factor*e[i]
            note('add',target=k,source=i,factor=str(factor))
        piv.append(j);i+=1
        if i==m:break
    return a,e,piv,steps
def nullspace(a):
    r,_,p,_=rref(a);n=r.shape[1];free=[j for j in range(n) if j not in p]
    z=zeros(n,len(free))
    for k,j in enumerate(free):
        z[j,k]=F(1)
        for i,pj in enumerate(p):z[pj,k]=-r[i,j]
    return z
def analyze(a):
    a=qmat(a);r,e,p,steps=rref(a,True);rank=len(p);m,n=a.shape
    c=a[:,p];h=r[:rank]
    return dict(A=a,R=r,E=e,C=c,H=h,N=nullspace(a),L=nullspace(a.T),
                row_basis=h,rank=rank,nullity=n-rank,pivots=p,steps=steps,
                reconstruction=c@h,zero_rows=m-rank)
def solve(a,b):
    a=qmat(a);b=qmat(np.asarray(b,dtype=object).reshape(-1,1))
    u=np.concatenate([a,b],axis=1);r,e,p,steps=rref(u,True)
    rank_a=len(rref(a)[2]);consistent=len(p)==rank_a
    x=zeros(a.shape[1],1)
    if consistent:
        for i,j in enumerate(p):x[j,0]=r[i,-1]
    return dict(augmented=u,R_augmented=r,E_augmented=e,pivots=p,rankA=rank_a,
                rankAug=len(p),consistent=consistent,particular=x,
                null_basis=nullspace(a),steps=steps)

SOURCE_MAIN=[[1,2,-1,2,1,2],[-1,-2,1,2,3,6],[2,4,-3,2,0,3],[-3,-6,2,0,3,9]]
SOURCE_INTUITION=[[6,9,15],[8,0,8],[9,2,11]]
SOURCE_WIDE=[[1,1,1,1],[2,0,4,2],[1,1,1,3]]
SOURCE_SPAN=[[1,1,1,1],[0,1,1,-2],[0,0,1,1]]
SHAPES={
 'square':[[2,1],[1,1]],
 'tall_full_column':[[1,0],[0,1],[1,1]],
 'wide_full_row':[[1,0,2],[0,1,-1]],
 'wide_leading_zero':[[0,1,0,2],[0,0,1,-1]],
 'tall_rank_one':[[1,2],[2,4],[3,6]],
 'wide_rank_one':[[1,2,3],[2,4,6]],
 'zero':[[0,0,0],[0,0,0]],
}
def run(seed=31,out='experiments/output/rref-structure-2016'):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(seed);arrays={};meta={'seed':seed,'arithmetic':'fractions.Fraction exact; NPZ float64 display copies','matrices':{},'systems':[]}
    def save(prefix,a):
        arrays[prefix]=floats(a)
    def save_analysis(name,a):
        z=analyze(a);d={}
        for k,v in z.items():
            if isinstance(v,np.ndarray):save(name+'_'+k,v);d[k]=exact(v)
            else:d[k]=v
        meta['matrices'][name]=d
        return z
    main=save_analysis('main',SOURCE_MAIN)
    a=main['A'];r=main['R'];e=main['E'];n=main['N']
    intuition=qmat(SOURCE_INTUITION)
    ts={'identity':eye(3),'swap13':qmat([[0,0,1],[0,1,0],[1,0,0]]),
        'scale1':qmat([[2,0,0],[0,1,0],[0,0,1]]),
        'subtract1from3':qmat([[1,0,0],[0,1,0],[-1,0,1]])}
    for name,t in ts.items():
        z=save_analysis('intuition_'+name,t@intuition)
        save('intuition_'+name+'_T',t)
        save('intuition_'+name+'_relation',z['A']@qmat([[-1],[-1],[1]]))
    save_analysis('source_wide',SOURCE_WIDE)
    save_analysis('source_span',SOURCE_SPAN)
    plane=save_analysis('relation_plane',[[1,2],[2,4]])
    for name,aa in SHAPES.items():save_analysis(name,aa)

    # All 64 subsets of the six original columns, including the empty subset.
    subsets=[]
    for k in range(7):
        for js in combinations(range(6),k):
            aa=a[:,list(js)];rank=len(rref(aa)[2])
            subsets.append({'columns':[j+1 for j in js],'rank':rank,'independent':rank==k})
    meta['column_subsets']=subsets
    meta['three_column_bases']=[x['columns'] for x in subsets if len(x['columns'])==3 and x['rank']==3]
    save('prefix_ranks',[len(rref(a[:,:j])[2]) for j in range(7)])
    co=qmat(list(product(range(-2,3),repeat=3))).T
    save('null_parameters',co);save('null_samples',n@co)
    save('null_outputs_A',a@n@co);save('null_outputs_R',r@n@co)
    # Coefficients of zero row relations transform by E.T.
    save('left_null_pullback',e.T@nullspace(r.T))
    save('row_relations_original_test',qmat([[-2,1]])@plane['A'])
    save('row_relations_same_coefficients_after',qmat([[-2,1]])@plane['R'])
    save('row_relation_pullback',plane['E'].T@nullspace(plane['R'].T))
    t=np.linspace(-2,2,81);save('line_parameters',t)
    save('column_line_A',floats(plane['A'][:,0,None])*t)
    save('column_line_R',floats(plane['R'][:,0,None])*t)
    save('row_line_shared',floats(plane['R'][0,:,None])*t)

    # Same coefficient matrix, four RHS choices: require transformed RHS.
    coeff=a[:,:5];rhs=a[:,5:6];wrong=qmat([[-5],[3],[2],[0]])
    coeff_an=save_analysis('five_variable_coeff',coeff)
    save('original_rhs',rhs);save('transformed_rhs',coeff_an['E']@rhs)
    # Self-constructed sign-error example; the actual PDF/PPT/video all show -3.
    save('slide7_wrong_rhs',wrong)
    for label,b in [('source',rhs),('zero',zeros(4,1)),('first_column',a[:,:1]),('inconsistent',rhs+qmat([[0],[0],[0],[1]]))]:
        z=solve(coeff,b);dd={'name':label}
        for k,v in z.items():
            if isinstance(v,np.ndarray):save('source_system_'+label+'_'+k,v);dd[k]=exact(v)
            else:dd[k]=v
        dd['b']=exact(b);meta['systems'].append(dd)
    # The printed +3 gives a solution for a different transformed problem.
    sw=solve(coeff_an['R'],wrong);save('wrong_rhs_particular',sw['particular'])
    save('wrong_rhs_original_residual',coeff@sw['particular']-rhs)
    # PDF page 26 changes a15 from 1 to 5 while keeping the older RHS result.
    printed=a.copy();printed[0,4]=F(5)
    pc=save_analysis('slide26_printed_coeff',printed[:,:5])
    ps=solve(printed[:,:5],rhs)
    save('slide26_printed_augmented',printed)
    save('slide26_printed_R_augmented',ps['R_augmented'])
    save('slide26_printed_particular',ps['particular'])
    old_with_free_x5=qmat([[-4],[0],[-3],[1],[1]])
    save('slide26_old_family_x5_one',old_with_free_x5)
    save('slide26_original_residual',coeff@old_with_free_x5-rhs)
    save('slide26_printed_residual',printed[:,:5]@old_with_free_x5-rhs)
    meta['slide26_versions']={
        'a15_one':{'rank':3,'nullity':2},
        'a15_five':{'rank':pc['rank'],'nullity':pc['nullity'],
                   'R_augmented':exact(ps['R_augmented']),
                   'solution':'x1=-5-2s, x2=s, x3=-3, x4=2, x5=0'},
        'source':'PDF p5 and video 2400/2475s matrix a15=1; PDF/PPT p26 a15=5'}
    for name,uu in {
        'consistent':[[1,0,3,1],[0,1,2,-2],[0,0,0,0],[0,0,0,0]],
        'inconsistent':[[1,0,3,0],[0,1,2,0],[0,0,0,1],[0,0,0,0]]
    }.items():
        save('slide29_'+name+'_augmented',uu)
    unchanged=solve(coeff_an['R'],rhs)
    meta['same_untransformed_rhs']={'consistent':unchanged['consistent'],'rankAug':unchanged['rankAug'],'rankA':unchanged['rankA']}
    save('same_untransformed_rhs_R_aug',unchanged['R_augmented'])

    # Integer target grids show coverage and uniqueness for each shape.
    grids={}
    for name,aa in SHAPES.items():
        aa=qmat(aa);m,nn=aa.shape
        bs=qmat(list(product(range(-2,3),repeat=m))).T
        flags=[];part=[]
        for j in range(bs.shape[1]):
            z=solve(aa,bs[:,j]);flags.append(int(z['consistent']))
            part.append(floats(z['particular'][:,0]) if z['consistent'] else np.full(nn,np.nan))
        save(name+'_targets',bs);save(name+'_consistent',flags);save(name+'_particulars',np.asarray(part).T)
        rank=len(rref(aa)[2])
        grids[name]={'shape':[m,nn],'rank':rank,'nullity':nn-rank,'zero_rows':m-rank,'targets':bs.shape[1],
                     'consistent':sum(flags),'solution_when_consistent':'unique' if rank==nn else 'infinite'}
    meta['target_grids']=grids
    # Full-row-rank wide example: right inverse and all solutions.
    w=qmat(SHAPES['wide_full_row']);wz=analyze(w)
    right_inv=np.column_stack([solve(w,eye(2)[:,j])['particular'][:,0] for j in range(2)])
    save('wide_right_inverse',right_inv);save('wide_right_inverse_product',w@right_inv)
    wb=qmat([[2],[-1]]);wp=right_inv@wb;wg=qmat(np.arange(-3,4).reshape(1,-1))
    save('wide_rhs',wb);save('wide_family',wp+wz['N']@wg)
    # Full-column-rank tall example: compatible RHS plane and unique coefficient.
    tall=qmat(SHAPES['tall_full_column'])
    left_inv=qmat([[1,0,0],[0,1,0]])
    save('tall_left_inverse',left_inv);save('tall_left_inverse_product',left_inv@tall)
    save('tall_projection_from_left_inverse',tall@left_inv)

    # Data recovery from three independent time patterns and 32 channels.
    tt=np.arange(24)
    c=qmat(np.column_stack([np.ones(24,dtype=int),tt-11,((tt//4)%2)*2-1]))
    h=qmat(np.concatenate([np.eye(3,dtype=int),rng.integers(-3,4,size=(3,29))],axis=1))
    big=save_analysis('sensor',c@h)
    save('sensor_constructed_C',c);save('sensor_constructed_H',h)
    meta['storage']={'main_original':24,'main_C_plus_H':30,'sensor_original':24*32,
                     'sensor_C_plus_H':24*3+3*32,'sensor_stored_fraction':(24*3+3*32)/(24*32),
                     'unit':'scalar entries; column index metadata listed separately'}
    # Recover missing channels, then corrupt one entry and observe exact rank.
    corrupted=big['A'].copy();corrupted[9,17]+=1
    bad=save_analysis('sensor_one_entry_changed',corrupted)
    prediction=big['C']@big['H'];save('sensor_one_entry_residual',corrupted-prediction)
    meta['changed_entry']={'row_zero_based':9,'column_zero_based':17,'amount':1,'original_rank':big['rank'],'changed_rank':bad['rank']}

    # Twelve fresh matrices generated by invertible row operations from fixed RREFs.
    fresh=[]
    for k in range(12):
        m=int(rng.integers(2,5));nn=int(rng.integers(2,6));rank=int(rng.integers(1,min(m,nn)+1))
        piv=sorted(rng.choice(nn,size=rank,replace=False).tolist());rr=zeros(m,nn)
        for i,j in enumerate(piv):
            rr[i,j]=F(1)
            for col in range(j+1,nn):
                if col not in piv:rr[i,col]=F(int(rng.integers(-3,4)))
        tmat=eye(m);ops=[]
        for step in range(6):
            dst,src=rng.choice(m,2,replace=False);factor=int(rng.choice([-2,-1,1,2]))
            tmat[dst]+=factor*tmat[src]
            ops.append({'target':int(dst),'source':int(src),'factor':factor})
        aa=tmat@rr;z=save_analysis('fresh'+str(k+1),aa)
        b=aa@qmat(rng.integers(-3,4,size=(nn,1)));ss=solve(aa,b)
        save('fresh'+str(k+1)+'_b',b);save('fresh'+str(k+1)+'_particular',ss['particular'])
        params=qmat(rng.integers(-3,4,size=(nn-rank,25)))
        family=ss['particular']+z['N']@params
        save('fresh'+str(k+1)+'_parameters',params);save('fresh'+str(k+1)+'_family',family)
        save('fresh'+str(k+1)+'_outputs',aa@family)
        fresh.append({'name':'fresh'+str(k+1),'shape':[m,nn],'rank':rank,'pivots':[j+1 for j in piv],
                      'row_operations':ops,'b':exact(b),'particular':exact(ss['particular'])})
    meta['fresh_cases']=fresh
    meta['counts']={'matrices':len(meta['matrices']),'column_subsets':len(subsets),'null_samples':co.shape[1],
                    'integer_targets':sum(x['targets'] for x in grids.values()),'fresh_systems':len(fresh),
                    'fresh_family_samples':12*25,'npz_arrays':len(arrays),
                    'npz_values':sum(x.size for x in arrays.values())}
    np.savez_compressed(out/'arrays.npz',**arrays)
    (out/'results.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'out':str(out),'seed':seed,'counts':meta['counts'],'storage':meta['storage'],'bases':meta['three_column_bases']},ensure_ascii=False))
    return meta,arrays
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=31);p.add_argument('--out',default='experiments/output/rref-structure-2016');args=p.parse_args();run(args.seed,args.out)
