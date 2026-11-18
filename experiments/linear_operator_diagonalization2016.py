"""Coordinate changes, operator powers, and a small PageRank supplement.

Rational work uses Fraction. Float64 is used only for sampled geometry and
the explicitly recorded iterative PageRank curves. No training is performed.
"""
from __future__ import annotations
from fractions import Fraction as F
from pathlib import Path
from itertools import permutations
from datetime import datetime, timezone
import argparse, json, platform
import numpy as np

def mat(x):
    a=np.asarray(x,dtype=object)
    return np.array([v if isinstance(v,F) else F(str(v)) for v in a.flat],
                    dtype=object).reshape(a.shape)

def eye(n): return mat(np.eye(n,dtype=int))
def zeros(m,n): return mat(np.zeros((m,n),dtype=int))

def poly_add(a,b):
    c=[F(0)]*max(len(a),len(b))
    for i,v in enumerate(a): c[i]+=v
    for i,v in enumerate(b): c[i]+=v
    return c

def poly_mul(a,b):
    c=[F(0)]*(len(a)+len(b)-1)
    for i,v in enumerate(a):
        for j,w in enumerate(b): c[i+j]+=v*w
    return c

def polynomial(a,return_terms=False):
    a=mat(a); n=len(a); result=[F(0)]*(n+1); terms=[]
    for p in permutations(range(n)):
        sign=(-1)**sum(p[i]>p[j] for i in range(n) for j in range(i+1,n))
        c=[F(sign)]
        for i,j in enumerate(p): c=poly_mul(c,[a[i,j],F(-int(i==j))])
        c += [F(0)]*(n+1-len(c));result=poly_add(result,c)
        terms.append({'permutation':[j+1 for j in p],'sign':sign,
                      'coefficients':[str(x) for x in c]})
    return (result,terms) if return_terms else result

def evaluate(c,t):
    y=F(0)
    for v in reversed(c): y=y*t+v
    return y

def multiplicity(c,lam):
    c=list(c); m=0;lam=F(lam)
    while len(c)>1 and evaluate(c,lam)==0:
        q=[F(0)]*(len(c)-1);q[-1]=c[-1]
        for k in range(len(q)-2,-1,-1):q[k]=c[k+1]+lam*q[k+1]
        c=q;m+=1
    return m

def rref(a):
    a=mat(a).copy();m,n=a.shape;acc=eye(m);steps=[];piv=[];r=0
    def apply(e,label):
        nonlocal a,acc
        a=e@a;acc=e@acc
        steps.append({'label':label,'elementary':e.copy(),'state':a.copy(),
                      'accumulated':acc.copy()})
    for c in range(n):
        candidates=[i for i in range(r,m) if a[i,c]!=0]
        if not candidates:continue
        k=candidates[0]
        if k!=r:
            e=eye(m);e[[r,k]]=e[[k,r]]
            apply(e,{'operation':'swap','rows':[r,k]})
        if a[r,c]!=1:
            scale=1/a[r,c];e=eye(m);e[r,r]=scale
            apply(e,{'operation':'scale','row':r,'factor':str(scale)})
        for i in range(m):
            if i!=r and a[i,c]!=0:
                scale=-a[i,c];e=eye(m);e[i,r]=scale
                apply(e,{'operation':'add','target':i,'source':r,'factor':str(scale)})
        piv.append(c);r+=1
        if r==m:break
    return a,piv,steps

def null_basis(a):
    a=mat(a);rr,p,steps=rref(a);n=a.shape[1]
    free=[j for j in range(n) if j not in p];z=zeros(n,len(free))
    for k,j in enumerate(free):
        z[j,k]=F(1)
        for i,c in enumerate(p):z[c,k]=-rr[i,j]
    return z,rr,p,steps

def inverse(a):
    a=mat(a);n=len(a);rr,p,_=rref(np.hstack([a,eye(n)]))
    if p[:n]!=list(range(n)) or not np.array_equal(rr[:,:n],eye(n)):
        raise ValueError('matrix is singular')
    return rr[:,n:]

def rank(a):return len(rref(a)[1])
def determinant(a):return polynomial(a)[0]

def power(a,k):
    a=mat(a);k=int(k)
    if k<0:a=inverse(a);k=-k
    out=eye(len(a))
    while k:
        if k&1:out=out@a
        a=a@a;k//=2
    return out

class Recorder:
    def __init__(self):self.arrays={};self.exact={};self.row_count=0
    def exact_array(self,key,a):
        a=mat(a);self.arrays[key]=np.asarray(a,dtype=np.float64)
        self.exact[key]={'shape':list(a.shape),'values':[str(v) for v in a.flat]}
        return key
    def floating(self,key,a):
        self.arrays[key]=np.asarray(a);return key
    def audit(self,prefix,steps):
        result=[]
        for k,s in enumerate(steps):
            stem=f'{prefix}_step{k:02d}'
            result.append({'label':s['label'],**{
                field:self.exact_array(stem+'_'+field,s[field])
                for field in ['elementary','state','accumulated']}})
        self.row_count+=len(steps);return result
    def case(self,name,a,roots,source):
        a=mat(a);n=len(a);c,terms=polynomial(a,True)
        info={'id':name,'source':source,'matrix':self.exact_array(name+'_matrix',a),
              'q_coefficients':self.exact_array(name+'_q',c),
              'q_convention':'ascending coefficients of det(A-tI)',
              'trace':str(sum(a[i,i] for i in range(n))),'determinant':str(c[0]),
              'polynomial_terms':terms,'eigenspaces':[]}
        bs=[]
        for k,lam in enumerate(roots):
            lam=F(lam);shift=a-lam*eye(n);z,rr,p,steps=null_basis(shift)
            stem=f'{name}_eig{k}'
            info['eigenspaces'].append({'lambda':str(lam),
               'algebraic_multiplicity':multiplicity(c,lam),
               'geometric_multiplicity':z.shape[1],
               'pivots_zero_based':p,'shift':self.exact_array(stem+'_shift',shift),
               'rref':self.exact_array(stem+'_rref',rr),
               'basis':self.exact_array(stem+'_basis',z),
               'residual':self.exact_array(stem+'_residual',shift@z),
               'row_operations':self.audit(stem,steps)})
            bs.append(z)
        merged=np.hstack(bs)
        info['combined_eigenvectors']=self.exact_array(name+'_eigenvectors',merged)
        info['combined_rank']=rank(merged)
        info['diagonalizable']=merged.shape==(n,n) and rank(merged)==n
        if info['diagonalizable']:
            mi=inverse(merged)
            info['basis_inverse']=self.exact_array(name+'_eigenbasis_inverse',mi)
            info['diagonal']=self.exact_array(name+'_eigenbasis_diagonal',mi@a@merged)
        return info

def random_basis(n,rng):
    p=eye(n);ops=[]
    for _ in range(n+3):
        i,j=map(int,rng.choice(n,2,replace=False));s=int(rng.choice([-2,-1,1,2]))
        e=eye(n);e[i,j]=F(s);p=e@p
        ops.append({'target':i,'source':j,'factor':s})
    return p,ops

def stationary(g):
    g=mat(g);n=len(g)
    aug=np.hstack([np.vstack([g-eye(n),mat([[1]*n])]),
                   mat([0]*n+[1]).reshape(n+1,1)])
    rr,p,steps=rref(aug)
    if p!=list(range(n)):raise ValueError('stationary probability vector is not unique')
    q=rr[:n,-1].reshape(n,1)
    assert np.array_equal(g@q,q) and sum(q[:,0])==1
    return q,aug,rr,steps

def pagerank_case(rec,name,h,alpha,steps=60,initial=None,personalization=None,audit=False):
    h=mat(h);n=len(h);alpha=F(str(alpha))
    v=mat([F(1,n)]*n).reshape(n,1) if personalization is None else mat(personalization).reshape(n,1)
    if any(x<0 for x in v[:,0]) or sum(v[:,0])!=1:raise ValueError('personalization must be a probability vector')
    sums=np.sum(h,axis=0)
    if any(x not in (0,1) for x in sums) or any(x<0 for x in h.flat):
        raise ValueError('columns must be probability columns or zero columns')
    d=mat([int(x==0) for x in sums]).reshape(n,1)
    s=h+v@d.T;g=alpha*s+(1-alpha)*(v@mat([[1]*n]))
    q,aug,rr,ops=stationary(g)
    x0=mat([F(1,n)]*n).reshape(n,1) if initial is None else mat(initial).reshape(n,1)
    if any(x<0 for x in x0[:,0]) or sum(x0[:,0])!=1:raise ValueError('initial vector must be a probability vector')
    info={'id':name,'alpha_follow_links':str(alpha),'teleport_probability':str(1-alpha),
          'steps':steps,'stationary_row_operations':rec.audit(name+'_stationary',ops) if audit else []}
    for suffix,a in [('H',h),('dangling',d),('v',v),('S',s),('G',g),
                     ('stationary',q),('initial',x0),('stationary_augmented',aug),('stationary_rref',rr)]:
        info[suffix]=rec.exact_array(name+'_'+suffix,a)
    hf=np.asarray(h,float);gf=np.asarray(g,float);vf=np.asarray(v,float)
    df=np.asarray(d,float);qf=np.asarray(q,float)
    dense=np.asarray(x0,float);implicit=dense.copy();hd=[dense[:,0].copy()];hi=[implicit[:,0].copy()]
    for _ in range(steps):
        dense=gf@dense
        # Keep total mass explicitly: this is algebraically the same G@x,
        # including roundoff drift away from sum(x)=1.
        implicit=float(alpha)*(hf@implicit)+(float(alpha)*float((df.T@implicit)[0,0])
                  +(1-float(alpha))*float(implicit.sum()))*vf
        hd.append(dense[:,0].copy());hi.append(implicit[:,0].copy())
    hd=np.array(hd);hi=np.array(hi)
    errors=np.sum(np.abs(hd-qf[:,0]),axis=1)
    residuals=np.array([np.sum(np.abs(gf@x-x)) for x in hd])
    rec.floating(name+'_dense_history',hd);rec.floating(name+'_implicit_history',hi)
    rec.floating(name+'_l1_error',errors);rec.floating(name+'_l1_residual',residuals)
    rec.floating(name+'_mass',hd.sum(axis=1))
    if alpha<1:rec.floating(name+'_residual_bound',residuals/(1-float(alpha)))
    exact_hist=[x0[:,0].copy()];xe=x0.copy()
    for _ in range(4):xe=g@xe;exact_hist.append(xe[:,0].copy())
    rec.exact_array(name+'_first_four_exact',np.array(exact_hist,dtype=object))
    info['final_l1_error']=float(errors[-1])
    info['max_dense_implicit_difference']=float(np.max(np.abs(hd-hi)))
    info['max_mass_error']=float(np.max(np.abs(hd.sum(axis=1)-1)))
    info['stationary_values']=[str(x) for x in q[:,0]]
    return info

def run(out,seed=49):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);rec=Recorder()
    a=mat([[8,9,0],[-6,-7,0],[3,3,-1]])
    b=mat([[-1,1,2],[1,-1,0],[0,0,0]])
    p=mat([[-1,0,3],[1,0,-2],[0,1,1]]);pi=inverse(p)
    d=mat(np.diag([-1,-1,2]));v=mat([[1],[2],[4]])
    cases=[rec.case('source_A',a,[-1,2],'lecture PDF4/8'),
           rec.case('source_B',b,[-2,0],'lecture PDF5')]
    for key,val in {'P':p,'P_inverse':pi,'D':d,'AP':a@p,'PD':p@d,
                    'PDP_inverse':p@d@pi,'v':v,'coordinates':pi@v,
                    'scaled_coordinates':d@pi@v,'image':a@v,
                    'coordinate_image':p@d@pi@v}.items():
        rec.exact_array('source_'+key,val)
    aug=np.hstack([p,eye(3)]);rr,_,ops=rref(aug)
    inverse_audit={'augmented':rec.exact_array('P_inverse_augmented',aug),
                   'rref':rec.exact_array('P_inverse_rref',rr),
                   'row_operations':rec.audit('P_inverse',ops)}
    assert np.array_equal(a@p,p@d)
    variants=[]
    for k,order in enumerate(permutations(range(3))):
        pp=p[:,order];dd=d[np.ix_(order,order)];ppi=inverse(pp)
        stem=f'permutation{k}'
        for key,val in [('P',pp),('D',dd),('coordinates',ppi@v),('output',pp@dd@ppi@v)]:
            rec.exact_array(stem+'_'+key,val)
        variants.append({'id':stem,'order_one_based':[x+1 for x in order]})
    transforms={'scaled':mat(np.diag([2,-3,F(1,2)])),
                'within_repeated_space':mat([[1,1,0],[1,2,0],[0,0,1]]),
                'across_eigenspaces':mat([[1,0,1],[0,1,0],[0,0,1]])}
    changes=[]
    for name,s in transforms.items():
        q=p@s;qi=inverse(q);j=qi@a@q
        for key,val in [('S',s),('basis',q),('inverse',qi),('representation',j),
                        ('coordinates',qi@v),('output',q@j@qi@v)]:
            rec.exact_array(name+'_'+key,val)
        changes.append({'id':name,'is_diagonal':all(j[i,k]==0 for i in range(3) for k in range(3) if i!=k)})
    wrong_d=mat(np.diag([2,-1,-1]))
    rec.exact_array('wrong_D',wrong_d);rec.exact_array('wrong_operator',p@wrong_d@pi)
    rec.exact_array('wrong_output',p@wrong_d@pi@v)
    minus=(2*eye(3)-a)/3;plus=(a+eye(3))/3
    for key,val in [('E_minus',minus),('E_two',plus),('minus_component',minus@v),
                    ('two_component',plus@v),('projector_sum',minus+plus),
                    ('projector_cross',minus@plus),('minus_square',minus@minus),
                    ('two_square',plus@plus),('minus_transpose_difference',minus-minus.T)]:
        rec.exact_array(key,val)
    ks=list(range(-3,13));powers=[];images=[];closed=[]
    for k in ks:
        direct=power(a,k);form=F(-1)**k*minus+F(2)**k*plus
        assert np.array_equal(direct,form)
        powers.append(direct);closed.append(form);images.append((direct@v)[:,0])
    rec.exact_array('A_power_indices',ks);rec.exact_array('A_powers',powers)
    rec.exact_array('A_closed_powers',closed);rec.exact_array('A_power_images',images)
    kplot=np.arange(21);vf=np.asarray(v,float)
    rec.floating('A_normalized_power_indices',kplot)
    rec.floating('A_normalized_images',np.stack([np.asarray(power(a,int(k))@v,float)[:,0]/2.**k for k in kplot]))
    rec.floating('A_minus_only_images',np.stack([np.asarray(power(a,int(k))@(minus@v),float)[:,0] for k in kplot]))
    u=mat([[-1],[1],[0]]);z=mat([[1],[1],[0]]);w=mat([[1],[0],[1]])
    q=np.hstack([u,z,w]);qi=inverse(q);j=qi@b@q
    for key,val in [('Q',q),('Q_inverse',qi),('J',j),('u',u),('z',z),('w',w),
                    ('Bu',b@u),('Bz',b@z),('Bw',b@w),('B2w',b@b@w),
                    ('coordinates',qi@v),('coupled_coordinates',j@qi@v),
                    ('output',q@j@qi@v),('direct_output',b@v)]:
        rec.exact_array('defective_'+key,val)
    bks=list(range(9));bp=np.stack([power(b,k) for k in bks])
    rec.exact_array('B_power_indices',bks);rec.exact_array('B_powers',bp)
    rec.exact_array('B_power_ranks',[rank(t) for t in bp])
    rec.exact_array('B_power_images',[(t@v)[:,0] for t in bp])
    projector=(b@b)/4;nilpotent=b+2*projector
    rec.exact_array('B_projector',projector);rec.exact_array('B_nilpotent',nilpotent)
    rec.exact_array('B_nilpotent_square',nilpotent@nilpotent)
    for k in range(2,9):assert np.array_equal(power(b,k),F(-2)**k*projector)
    # Projection and reflection as direct operator examples.
    reflection=2*plus-eye(3)
    rec.exact_array('reflection',reflection);rec.exact_array('reflection_square',reflection@reflection)
    rec.exact_array('reflection_in_eigenbasis',pi@reflection@p)
    rng=np.random.default_rng(seed);fresh=[]
    definitions=[([-2,1],[]),([2,2],[]),([2,2],[(0,1)]),
      ([-1,-1,2],[]),([-1,-1,2],[(0,1)]),([0,0,2],[]),
      ([0,0,2],[(0,1)]),([-2,1,3],[]),([1,1,1],[]),
      ([1,1,1],[(0,1),(1,2)]),([-1,2,2],[(1,2)]),([0,1,1],[])]
    for k,(diagonal,links) in enumerate(definitions,1):
        n=len(diagonal);jj=mat(np.diag(diagonal))
        for i,h in links:jj[i,h]=F(1)
        pp,build=random_basis(n,rng);ppi=inverse(pp);aa=pp@jj@ppi
        xx=mat(rng.integers(-3,4,size=(n,1)))
        item=rec.case(f'fresh{k:02d}',aa,sorted(set(diagonal)),'authored exact similarity example')
        stem=item['id']
        for key,val in [('construction_basis',pp),('construction_inverse',ppi),('canonical',jj),
                        ('input',xx),('coordinates',ppi@xx),('image',aa@xx),
                        ('coordinate_route',pp@jj@ppi@xx)]:
            rec.exact_array(stem+'_'+key,val)
        rec.exact_array(stem+'_powers',[power(aa,h) for h in range(7)])
        rec.exact_array(stem+'_coordinate_powers',[pp@power(jj,h)@ppi for h in range(7)])
        item['construction_row_operations']=build;item['canonical_links']=[list(x) for x in links]
        fresh.append(item)
    # Bryan-Leise 2006, Figure1/Eq2; columns are source pages.
    h=mat([[0,0,1,F(1,2)],[F(1,3),0,0,0],
           [F(1,3),F(1,2),0,F(1,2)],[F(1,3),F(1,2),0,0]])
    pr=[]
    pr.append(pagerank_case(rec,'web4_raw',h,1,audit=True))
    for alpha in [F(1,2),F(17,20),F(19,20)]:
        name={F(1,2):'web4_a50',F(17,20):'web4_a85',F(19,20):'web4_a95'}[alpha]
        pr.append(pagerank_case(rec,name,h,alpha,audit=(alpha==F(17,20))))
    # Exercise4 removes page3's outgoing link; the repair below follows the survey.
    hd=h.copy();hd[:,2]=F(0)
    pr.append(pagerank_case(rec,'web4_dangling',hd,F(17,20),audit=True))
    x=np.ones(4)/4;mass=[x.sum()];rawhist=[x.copy()]
    for _ in range(12):x=np.asarray(hd,float)@x;mass.append(x.sum());rawhist.append(x.copy())
    rec.floating('dangling_unrepaired_mass',mass);rec.floating('dangling_unrepaired_history',rawhist)
    # A periodic, irreducible two-page walk.
    swap=mat([[0,1],[1,0]])
    pr.append(pagerank_case(rec,'two_pages_periodic',swap,1,steps=20,initial=[1,0]))
    pr.append(pagerank_case(rec,'two_pages_teleport',swap,F(17,20),steps=60,initial=[1,0]))
    # Bryan-Leise Exercise16: positive, defective, and convergent.
    h16=mat([[0,F(1,2),F(1,2)],[0,0,F(1,2)],[1,F(1,2),0]])
    pr.append(pagerank_case(rec,'exercise16',h16,F(17,20),initial=[1,0,0],audit=True))
    g16=F(17,20)*h16+F(3,20)*mat(np.ones((3,3),dtype=int))/3
    cases.append(rec.case('exercise16_spectrum',g16,[F(-17,40),1],'Bryan-Leise PDF13 Exercise16, m=.15'))
    # Exact column-stochastic norm contraction samples on the zero-sum subspace.
    deltas=mat([[1,-1,0,0],[1,0,-1,0],[1,0,0,-1],
                [1,-2,3,-2],[3,-1,-1,-1]]).T
    g85=F(17,20)*h+F(3,20)*mat(np.ones((4,4),dtype=int))/4
    rec.exact_array('zero_sum_inputs',deltas);rec.exact_array('zero_sum_images',g85@deltas)
    rec.exact_array('zero_sum_l1_ratios',[sum(abs(x) for x in (g85@deltas)[:,k])/
                    sum(abs(x) for x in deltas[:,k]) for k in range(deltas.shape[1])])
    # Relabeling pages is a similarity transformation.
    perm=[2,0,3,1];r=eye(4)[perm,:]
    rec.exact_array('web_permutation',r);rec.exact_array('web_relabelled_G',r@g85@r.T)
    q85=stationary(g85)[0]
    rec.exact_array('web_relabelled_stationary',r@q85)
    schema={k:{'shape':list(v.shape),'dtype':str(v.dtype),'values':int(v.size),
               'exact':k in rec.exact} for k,v in rec.arrays.items()}
    result={'lesson_id':'linear-operator-diagonalization-2016','seed':seed,
       'created_at':datetime.now(timezone.utc).isoformat(),'runtime':{'python':platform.python_version(),'numpy':np.__version__},
       'cases':cases,'P_inverse_audit':inverse_audit,'permutations':variants,
       'basis_changes':changes,'fresh_cases':fresh,'pagerank':pr,
       'exact_arrays':rec.exact,'array_schema':schema,
       'counts':{'arrays':len(schema),'saved_values':sum(x['values'] for x in schema.values()),
                 'exact_arrays':len(rec.exact),'row_operations':rec.row_count,
                 'fresh_cases':len(fresh),'pagerank_cases':len(pr),'training_updates':0}}
    np.savez_compressed(out/'arrays.npz',**rec.arrays)
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    protocol={'seed':seed,'rational_arithmetic':'fractions.Fraction; all exact arrays retained as strings in results.json',
       'polynomial':'q_A(t)=det(A-tI), coefficients in ascending powers',
       'row_operations':'zero-based row labels; each elementary matrix, state, accumulated left product is stored',
       'source_A':'lecture PDF4/8; source_B: lecture PDF5',
       'fresh':'12 exact similarity examples; construction bases generated from integer elementary matrices',
       'powers':'A k=-3..12; B k=0..8; fresh k=0..6; direct powers and coordinate route',
       'pagerank':'column-stochastic convention; alpha follows links, 1-alpha teleports; missing columns filled with v',
       'pagerank_curves':'float64; fixed 60 steps (periodic demonstration 20); all states, errors, residuals and mass stored',
       'pagerank_implicit':'alpha Hx + [alpha d^T x + (1-alpha) 1^T x]v; total mass retained explicitly',
       'pagerank_exact':'matrices, stationary augmented/RREF, four initial exact iterations, source Exercise16 eigenspaces',
       'training_updates':0}
    (out/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result['counts'],ensure_ascii=False))
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',default='experiments/output/linear-operator-diagonalization-2016/main')
    parser.add_argument('--seed',type=int,default=49)
    args=parser.parse_args();run(args.out,args.seed)
