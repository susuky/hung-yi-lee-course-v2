"""Exact characteristic-polynomial examples and a recorded float64 comparison.

All rational matrix algebra below uses fractions.Fraction. Coefficients are
stored in ascending powers, for q_A(t)=det(A-tI). No training is performed.
"""
from __future__ import annotations
from fractions import Fraction as F
from pathlib import Path
from itertools import permutations, product
from collections import Counter
from datetime import datetime, timezone
import argparse, json, math, platform
import numpy as np

def mat(x):
    a=np.asarray(x,dtype=object)
    return np.array([F(str(v)) if not isinstance(v,F) else v for v in a.flat],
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

def polynomial(a, return_terms=False):
    a=mat(a); n=a.shape[0]; result=[F(0)]*(n+1); terms=[]
    for p in permutations(range(n)):
        inversions=sum(p[i]>p[j] for i in range(n) for j in range(i+1,n))
        c=[F((-1)**inversions)]
        for i,j in enumerate(p):
            c=poly_mul(c,[a[i,j],F(-int(i==j))])
        c=c+[F(0)]*(n+1-len(c))
        result=poly_add(result,c)
        terms.append({'permutation':[j+1 for j in p],
                      'sign':(-1)**inversions,'coefficients':[str(x) for x in c]})
    return (result,terms) if return_terms else result

def evaluate(c,t):
    z=F(0)
    for v in reversed(c): z=z*t+v
    return z

def multiplicity(c,lam):
    c=list(c); m=0; lam=F(lam)
    while len(c)>1 and evaluate(c,lam)==0:
        q=[F(0)]*(len(c)-1); q[-1]=c[-1]
        for k in range(len(q)-2,-1,-1): q[k]=c[k+1]+lam*q[k+1]
        c=q; m+=1
    return m

def rref(a):
    a=mat(a).copy(); m,n=a.shape; acc=eye(m); steps=[]; piv=[]; r=0
    def apply(e,label):
        nonlocal a,acc
        a=e@a; acc=e@acc
        steps.append({'label':label,'elementary':e.copy(),'state':a.copy(),
                      'accumulated':acc.copy()})
    for c in range(n):
        candidates=[i for i in range(r,m) if a[i,c]!=0]
        if not candidates: continue
        k=candidates[0]
        if k!=r:
            e=eye(m); e[[r,k]]=e[[k,r]]
            apply(e,{'operation':'swap','rows':[r,k]})
        if a[r,c]!=1:
            scale=1/a[r,c]; e=eye(m); e[r,r]=scale
            apply(e,{'operation':'scale','row':r,'factor':str(scale)})
        for i in range(m):
            if i!=r and a[i,c]!=0:
                scale=-a[i,c]; e=eye(m);e[i,r]=scale
                apply(e,{'operation':'add','target':i,'source':r,'factor':str(scale)})
        piv.append(c);r+=1
        if r==m: break
    return a,piv,steps

def null_basis(a):
    a=mat(a);r,p,steps=rref(a);n=a.shape[1]
    free=[j for j in range(n) if j not in p]; z=zeros(n,len(free))
    for k,j in enumerate(free):
        z[j,k]=F(1)
        for i,c in enumerate(p):z[c,k]=-r[i,j]
    return z,r,p,steps

def inverse(a):
    a=mat(a); n=a.shape[0];r,p,_=rref(np.hstack([a,eye(n)]))
    if p[:n]!=list(range(n)) or not np.array_equal(r[:,:n],eye(n)):
        raise ValueError('matrix is singular')
    return r[:,n:]

def rank(a):return len(rref(a)[1])
def determinant(a):return polynomial(a)[0]

class Recorder:
    def __init__(self):self.arrays={};self.exact={};self.row_count=0
    def exact_array(self,key,a):
        a=mat(a);self.arrays[key]=np.array(a,dtype=np.float64)
        self.exact[key]={'shape':list(a.shape),'values':[str(v) for v in a.flat]}
        return key
    def floating(self,key,a):
        a=np.asarray(a);self.arrays[key]=a
        return key
    def audit(self,prefix,steps):
        result=[]
        for k,s in enumerate(steps):
            stem=f'{prefix}_step{k:02d}'
            result.append({'label':s['label'],
                **{field:self.exact_array(stem+'_'+field,s[field])
                   for field in ['elementary','state','accumulated']}})
        self.row_count+=len(steps);return result
    def case(self,name,a,roots,source='supplement'):
        a=mat(a);n=len(a);c,terms=polynomial(a,True)
        info={'id':name,'source':source,'matrix':self.exact_array(name+'_A',a),
          'size':n,'q_coefficients':self.exact_array(name+'_q',c),
          'monic_coefficients':self.exact_array(name+'_p',[(-1)**n*x for x in c]),
          'trace':str(sum(a[i,i] for i in range(n))), 'determinant':str(c[0]),
          'polynomial_terms':terms,'eigenspaces':[]}
        bs=[]
        for k,lam in enumerate(roots):
            lam=F(lam);shift=a-lam*eye(n);z,rr,p,steps=null_basis(shift)
            stem=f'{name}_eig{k}'
            info['eigenspaces'].append({'lambda':str(lam),
              'algebraic_multiplicity':multiplicity(c,lam),
              'geometric_multiplicity':z.shape[1],'pivots_zero_based':p,
              'shift':self.exact_array(stem+'_shift',shift),
              'rref':self.exact_array(stem+'_rref',rr),
              'basis':self.exact_array(stem+'_basis',z),
              'basis_residual':self.exact_array(stem+'_residual',shift@z),
              'row_operations':self.audit(stem,steps)})
            bs.append(z)
        if bs:
            e=np.hstack(bs)
            info['combined_eigenbasis']=self.exact_array(name+'_eigenbasis',e)
            info['combined_rank']=rank(e)
            if e.shape==(n,n) and rank(e)==n:
                ei=inverse(e)
                info['basis_inverse']=self.exact_array(name+'_basis_inverse',ei)
                info['diagonal_representation']=self.exact_array(name+'_diagonal',ei@a@e)
        return info

def random_unimodular(n,rng):
    p=eye(n);operations=[]
    for _ in range(2*n+2):
        i,j=rng.choice(n,2,replace=False);i=int(i);j=int(j)
        k=int(rng.choice([-2,-1,1,2]));e=eye(n);e[i,j]=F(k);p=e@p
        operations.append({'target':i,'source':j,'factor':k})
    return p,operations

def fresh_constructions():
    defs=[
      ([-2,1],[]),( [2,2],[(0,1)]),( [2,2],[]),
      ([-1,3,3],[]),([-1,-1,-1],[(0,1),(1,2)]),
      ([-1,3,3],[(1,2)]),([0,0,2],[]),([0,0,2],[(0,1)]),
      ([-2,-2,1,1],[]),([1,1,1,1],[(0,1),(2,3)]),
      ([1,1,1,1],[(0,1),(1,2),(2,3)]),
      ([-1,-1,2,2],[(0,1)])]
    result=[]
    for diagonal,links in defs:
        a=mat(np.diag(diagonal))
        for i,j in links:a[i,j]=F(1)
        result.append((a,sorted(set(diagonal))))
    return result

def run(out,seed=11):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);rec=Recorder()
    matrices={
      'D':([[-4,-3],[3,6]],[-3,5],'PDF5/6'),
      'H':([[-1,0,0],[2,-1,-1],[0,0,-1]],[-1],'PDF7'),
      'J':([[0,-1],[1,0]],[],'PDF8, complex extension'),
      'A':([[-1,0,0],[0,1,2],[0,2,1]],[-1,3],'PDF14'),
      'B':([[3,0,0],[0,1,2],[0,2,1]],[-1,3],'PDF15'),
      'C':([[-1,0,0],[0,3,1],[0,0,3]],[-1,3],'PDF16'),
      'reflection':([[1,0],[0,-1]],[-1,1],'Original oral RREF example'),
      'identity':([[1,0],[0,1]],[1],'RREF of reflection'),
      'zero':([[0,0],[0,0]],[0],'Supplement zero eigenvalue'),
      'dense':([[1,2,3],[4,5,6],[7,8,10]],[],'Supplement permutation terms')}
    cases=[rec.case(k,*v) for k,v in matrices.items()]
    d=mat(matrices['D'][0]);h=mat(matrices['H'][0]);b=mat(matrices['B'][0]);c=mat(matrices['C'][0])
    # Original D eigenvectors, with the signs used in the spoken derivation.
    vd=mat([[-3,1],[1,-3]])
    rec.exact_array('D_original_eigenvectors',vd)
    rec.exact_array('D_original_images',d@vd)
    rec.exact_array('D_original_eigenbasis_inverse',inverse(vd))
    rec.exact_array('D_original_diagonal',inverse(vd)@d@vd)
    rec.exact_array('H_plus_I',h+eye(3))
    rec.exact_array('H_plus_I_squared',(h+eye(3))@(h+eye(3)))
    # Same map in a shear basis; each eigenvector transforms by P inverse.
    p=mat([[1,1],[0,1]]);pi=inverse(p);changed=pi@d@p
    rec.exact_array('similarity_P',p);rec.exact_array('similarity_P_inverse',pi)
    rec.exact_array('similarity_changed_D',changed)
    rec.exact_array('similarity_changed_vectors',pi@vd)
    rec.exact_array('similarity_changed_images',changed@pi@vd)
    cases.append(rec.case('D_in_shear_basis',changed,[-3,5]))
    # Explicit basis extension behind geometric multiplicity <= algebraic multiplicity.
    pb=mat([[1,0,0],[0,1,1],[0,1,0]])
    rec.exact_array('block_basis_B',pb)
    rec.exact_array('block_basis_B_inverse',inverse(pb))
    rec.exact_array('block_representation_B',inverse(pb)@b@pb)
    pc=mat([[0,1,0],[1,0,0],[0,0,1]])
    rec.exact_array('block_basis_C',pc)
    rec.exact_array('block_representation_C',inverse(pc)@c@pc)
    # Complex eigenvectors are saved as separate real/imaginary arrays.
    j=mat(matrices['J'][0]); vr=mat([[1,1],[0,0]]);vi=mat([[0,0],[-1,1]])
    rec.exact_array('J_vectors_real',vr);rec.exact_array('J_vectors_imag',vi)
    rec.exact_array('J_values_real',[0,0]);rec.exact_array('J_values_imag',[1,-1])
    rec.exact_array('J_residual_real',j@vr+vi@mat([[1,0],[0,-1]]))
    rec.exact_array('J_residual_imag',j@vi-vr@mat([[1,0],[0,-1]]))
    # Degree proof: all six permutation products of a dense 3-by-3 matrix.
    dense=cases[9];coeff=[t['coefficients'] for t in dense['polynomial_terms']]
    rec.exact_array('dense_permutation_coefficients',coeff)
    # Exact powers contrast the source B and C with the same polynomial.
    power_b=eye(3);power_c=eye(3);v=mat([[0],[0],[1]])
    powers_b=[];powers_c=[];scaled_b=[];scaled_c=[]
    for k in range(9):
        powers_b.append(power_b.copy());powers_c.append(power_c.copy())
        scaled_b.append((power_b@v/F(3)**k).ravel())
        scaled_c.append((power_c@v/F(3)**k).ravel())
        power_b=power_b@b;power_c=power_c@c
    rec.exact_array('powers_B',powers_b);rec.exact_array('powers_C',powers_c)
    rec.exact_array('scaled_power_B_e3',scaled_b);rec.exact_array('scaled_power_C_e3',scaled_c)
    # All 81 two-by-two integer matrices with entries -1, 0, 1.
    enum_a=[];enum_q=[];enum_info=[];enum_dis=[];counts=Counter()
    for entries in product([-1,0,1],repeat=4):
        aa=mat(np.array(entries).reshape(2,2));qq=polynomial(aa)
        trace=aa[0,0]+aa[1,1];disc=trace**2-4*qq[0]
        if disc>0:kind='two_distinct_real';realn=2;cn=2;geo=2
        elif disc<0:kind='complex_conjugate_pair';realn=0;cn=2;geo=2
        else:
            kind='repeated_real';realn=1;cn=1;lam=trace/2
            geo=2-rank(aa-lam*eye(2))
        counts[kind]+=1
        enum_a.append(aa);enum_q.append(qq);enum_dis.append(disc)
        enum_info.append([trace,qq[0],realn,cn,geo])
    rec.exact_array('enumeration_matrices',enum_a)
    rec.exact_array('enumeration_q',enum_q)
    rec.exact_array('enumeration_discriminant',enum_dis)
    rec.exact_array('enumeration_info',enum_info)
    # Exact dyadic epsilon family Q=[[3,1],[epsilon,3]].
    family=[]
    for k,eps in enumerate([F(-1),F(-1,4),F(0),F(1,4),F(1)]):
        aa=mat([[3,1],[eps,3]]);r=math.isqrt(abs(eps.numerator));s=math.isqrt(eps.denominator)
        delta=F(r,s)
        re=mat([3-delta,3+delta] if eps>=0 else [3,3])
        im=mat([0,0] if eps>=0 else [-delta,delta])
        vreal=mat([[1,1],[re[0]-3,re[1]-3]])
        vimag=mat([[0,0],[im[0],im[1]]])
        dr=mat(np.diag(re));di=mat(np.diag(im))
        prefix=f'family{k}'
        for key,value in [('A',aa),('q',polynomial(aa)),('roots_real',re),('roots_imag',im),
                          ('vectors_real',vreal),('vectors_imag',vimag),
                          ('residual_real',aa@vreal-vreal@dr+vimag@di),
                          ('residual_imag',aa@vimag-vimag@dr-vreal@di)]:
            rec.exact_array(prefix+'_'+key,value)
        family.append({'epsilon':str(eps),'prefix':prefix,
                       'distinct_complex_eigenvalues':1 if eps==0 else 2,
                       'eigenbasis_dimension_over_C':1 if eps==0 else 2})
    # Twelve new cases: known blocks hidden by an integer change of coordinates.
    rng=np.random.default_rng(seed);fresh=[]
    for idx,(jj,roots) in enumerate(fresh_constructions(),1):
        pp,ops=random_unimodular(len(jj),rng);pin=inverse(pp);aa=pp@jj@pin
        name=f'fresh{idx:02d}';item=rec.case(name,aa,roots,'new exact example')
        item['construction']=rec.exact_array(name+'_construction',jj)
        item['P']=rec.exact_array(name+'_P',pp);item['P_inverse']=rec.exact_array(name+'_P_inverse',pin)
        item['P_operations']=ops
        fresh.append(item)
    # Plot samples have explicit finite grids; exact results above remain rational.
    theta=np.linspace(0,2*np.pi,181);circle=np.vstack([np.cos(theta),np.sin(theta)])
    rec.floating('circle_angles',theta);rec.floating('unit_circle',circle)
    for t in [-4,-3,0,5,6]:rec.floating('shift_circle_'+str(t).replace('-','minus'),np.array(d-F(t)*eye(2),float)@circle)
    grid=np.linspace(-5,7,241);rec.floating('polynomial_grid',grid)
    for name in ['D','H','A','B','C','J']:
        cc=polynomial(matrices[name][0])
        rec.floating(name+'_curve',np.polynomial.polynomial.polyval(grid,np.array(cc,float)))
    # Float64 comparison. Each exact coefficient and exact root is retained.
    near=[];near_matrix=[];direct=[];direct_vec=[];from_poly=[];residuals=[]
    q_values=[2,8,16,20,24,25,26,32,40,48,50,51,52,53,54,60]
    for q in q_values:
        eps=F(1,2**(2*q));delta=F(1,2**q)
        aa=np.array([[3.,1.],[float(eps),3.]])
        w,vv=np.linalg.eig(aa);order=np.lexsort((np.imag(w),np.real(w)))
        w=np.asarray(w[order],complex);vv=np.asarray(vv[:,order],complex)
        coefficients=np.array([1.,-6.,float(F(9)-eps)])
        rr=np.asarray(np.roots(coefficients),complex)
        rr=rr[np.lexsort((rr.imag,rr.real))]
        exact_roots=[F(3)-delta,F(3)+delta]
        err=lambda vals:max(math.hypot(float(F.from_float(float(z.real))-ref),float(z.imag))
                             for z,ref in zip(vals,exact_roots))
        near.append({'q':q,'epsilon_exact':str(eps),'separation_exact':str(2*delta),
           'monic_coefficients_exact':['1','-6',str(F(9)-eps)],
           'coefficient_constant_float':float(coefficients[-1]),
           'coefficient_error_exact':str(F.from_float(float(coefficients[-1]))-(F(9)-eps)),
           'constant_rounded_to_9':bool(coefficients[-1]==9),
           'direct_max_root_error':err(w),'coefficient_roots_max_error':err(rr),
           'direct_eigenvector_rank':int(np.linalg.matrix_rank(vv)),
           'direct_residual_fro':float(np.linalg.norm(aa@vv-vv*w))})
        near_matrix.append(aa);direct.append(w);direct_vec.append(vv);from_poly.append(rr)
        residuals.append(aa@vv-vv*w)
    rec.floating('near_matrices',near_matrix)
    rec.floating('near_direct_eigenvalues',direct);rec.floating('near_direct_eigenvectors',direct_vec)
    rec.floating('near_coefficient_roots',from_poly);rec.floating('near_direct_residuals',residuals)
    rec.floating('near_q',q_values)
    protocol={'polynomial_convention':'q_A(t)=det(A-tI); coefficients in ascending powers',
       'monic_relation':'p_A(t)=(-1)^n q_A(t)=det(tI-A)',
       'exact_arithmetic':'Fraction, permutation determinant, explicit elementary row operations',
       'float_comparison':'float64 numpy.linalg.eig on original Q; numpy.roots on descending monic coefficients',
       'root_error':'complex distance to exact rational roots, using Fraction.from_float before subtraction',
       'seed':seed,'new_cases':12,'training_updates':0,'numpy':np.__version__,'python':platform.python_version()}
    results={'protocol':protocol,'cases':cases,'fresh_cases':fresh,'family':family,
       'enumeration_counts':dict(counts),'enumeration_info_columns':['trace','det','distinct_real','distinct_complex','total_geometric_over_C'],
       'near_repeated_root':near,'exact_arrays':rec.exact,'row_operations':rec.row_count,
       'array_schema':{k:{'shape':list(v.shape),'dtype':str(v.dtype),'size':int(v.size),
                         'exact':k in rec.exact} for k,v in rec.arrays.items()},
       'created_at':datetime.now(timezone.utc).isoformat()}
    np.savez_compressed(out/'arrays.npz',**rec.arrays)
    (out/'results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (out/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    summary={'arrays':len(rec.arrays),'stored_values':sum(v.size for v in rec.arrays.values()),
       'exact_arrays':len(rec.exact),'row_operations':rec.row_count,
       'source_and_supplement_cases':len(cases),'fresh_cases':len(fresh),
       'enumeration_counts':dict(counts),'near_cases':len(near),'out':out.as_posix()}
    print(json.dumps(summary,ensure_ascii=False))
    return results,rec.arrays

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',default='experiments/output/characteristic-polynomial-2016/main')
    parser.add_argument('--seed',type=int,default=11)
    args=parser.parse_args()
    run(args.out,args.seed)
