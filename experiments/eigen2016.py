"""Exact eigenvector/eigenspace experiments for Lee's 2016 lecture.
All exact inputs, row operations and states are preserved as Fraction strings.
The NumPy archive holds plotting copies plus explicitly identified float studies.
"""
from fractions import Fraction as F
from itertools import permutations, product
from pathlib import Path
import argparse, json, math
import numpy as np

def mat(a):
    return [[x if isinstance(x,F) else F(str(x)) for x in row] for row in a]
def eye(n):
    return [[F(int(i==j)) for j in range(n)] for i in range(n)]
def zeros(m,n):
    return [[F(0) for _ in range(n)] for _ in range(m)]
def tr(a):
    return [list(x) for x in zip(*a)]
def mm(a,b):
    assert len(a[0])==len(b)
    return [[sum((a[i][k]*b[k][j] for k in range(len(b))),F(0)) for j in range(len(b[0]))] for i in range(len(a))]
def add(a,b):
    return [[x+y for x,y in zip(ar,br)] for ar,br in zip(a,b)]
def mul(c,a):
    return [[F(c)*x for x in row] for row in a]
def shift(a,l):
    return [[a[i][j]-F(l)*int(i==j) for j in range(len(a))] for i in range(len(a))]
def columns(a,indices):
    return [[row[j] for j in indices] for row in a]
def cat(*items):
    return [sum((a[i] for a in items),[]) for i in range(len(items[0]))]
def strings(x):
    return [strings(y) for y in x] if isinstance(x,(list,tuple)) else str(x)
def asfloat(x):
    return np.asarray(x,dtype=float)
def rref(a,record=False):
    a=[r[:] for r in a]; m=len(a); n=len(a[0]); e=eye(m)
    states=[[r[:] for r in a]] if record else []
    es=[[r[:] for r in e]] if record else []
    ops=[]; piv=[]; r=0
    def take(kind,i,j=None,c=None):
        if kind=='swap':
            a[i],a[j]=a[j],a[i]; e[i],e[j]=e[j],e[i]
        elif kind=='scale':
            a[i]=[c*x for x in a[i]];e[i]=[c*x for x in e[i]]
        else:
            a[i]=[x+c*y for x,y in zip(a[i],a[j])]
            e[i]=[x+c*y for x,y in zip(e[i],e[j])]
        op={'kind':kind,'target':i}
        if j is not None:op['source']=j
        if c is not None:op['factor']=str(c)
        ops.append(op)
        if record:states.append([v[:] for v in a]);es.append([v[:] for v in e])
    for col in range(n):
        k=next((i for i in range(r,m) if a[i][col]),None)
        if k is None:continue
        if k!=r:take('swap',r,k)
        if a[r][col]!=1:take('scale',r,c=1/a[r][col])
        for i in range(m):
            if i!=r and a[i][col]:take('add',i,r,-a[i][col])
        piv.append(col);r+=1
        if r==m:break
    return a,piv,ops,states,es,e
def inverse(a):
    n=len(a); r,p,*_=rref(cat(a,eye(n)))
    if p[:n]!=list(range(n)):raise ValueError('singular matrix')
    return [row[n:] for row in r]
def determinant(a):
    n=len(a)
    if n==0:return F(1)
    if n==1:return a[0][0]
    return sum(((-1)**j*a[0][j]*determinant([row[:j]+row[j+1:] for row in a[1:]]) for j in range(n)),F(0))
def null_basis(r,piv):
    n=len(r[0]);free=[j for j in range(n) if j not in piv];b=zeros(n,len(free))
    for k,f in enumerate(free):
        b[f][k]=F(1)
        for i,p in enumerate(piv):b[p][k]=-r[i][f]
    return b,free
def rank(a):
    return len(rref(a)[1]) if a and a[0] else 0
def poly_mul(a,b):
    c=[F(0)]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b):c[i+j]+=x*y
    return c
def charpoly(a):
    """Coefficients of det(tI-A), descending, from permutation expansion."""
    n=len(a);p=[F(0)]*(n+1)
    for perm in permutations(range(n)):
        sign=(-1)**sum(perm[i]>perm[j] for i in range(n) for j in range(i+1,n))
        term=[F(sign)]
        for i,j in enumerate(perm):term=poly_mul(term,[-a[i][j],F(int(i==j))])
        for i,x in enumerate(term):p[i]+=x
    return list(reversed(p))
def lambda_key(l):
    l=F(l);return ('m' if l<0 else 'p')+str(abs(l.numerator))+('d'+str(l.denominator) if l.denominator!=1 else '')
def eigen_pair(a,v):
    av=mm(a,v);idx=next((i for i,row in enumerate(v) if row[0]),None)
    if idx is None:return False,None,av
    l=av[idx][0]/v[idx][0]
    return av==mul(l,v),l,av

def run(out,seed=46):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    arrays={}; exact={}; data={'seed':seed,'eliminations':{},'spaces':{},'original_cases':{},'fresh_cases':[]}
    def put(k,a,exact_value=True):
        arrays[k]=asfloat(a)
        if exact_value:exact[k]=strings(a)
        return k
    def eliminate(k,a):
        r,p,ops,states,es,e=rref(a,True)
        keys={'initial':put(k+'_initial',a),'rref':put(k+'_rref',r),'E':put(k+'_E',e),
              'states':put(k+'_states',states),'Es':put(k+'_Es',es)}
        data['eliminations'][k]={'pivots':p,'operations':ops,'keys':keys,'state_count':len(states)}
        return r,p
    def space(k,a,l):
        s=shift(a,l);r,p=eliminate(k,s);b,free=null_basis(r,p)
        put(k+'_basis',b);put(k+'_basis_output',mm(a,b));put(k+'_basis_residual',mm(s,b))
        rec={'lambda':str(l),'dimension':len(free),'pivots':p,'free_columns':free,'basis_key':k+'_basis','elimination':k}
        data['spaces'][k]=rec
        return b,rec
    specs={
      'intro':(mat([[5,2,1],[-2,1,-1],[2,2,4]]),[3,4],[3,4,0]),
      'minus':(mat([[-1,0,0],[0,1,2],[0,2,1]]),[-1,3],[-1,3,0]),
      'plus':(mat([[3,0,0],[0,1,2],[0,2,1]]),[-1,3],[3,-1,0]),
      'two':(mat([[0,-2],[-3,1]]),[-2,3],[3,-2,1]),
      'shear':(mat([[1,2],[0,1]]),[1],[1,0]),
      'reflection':(mat([['3/5','4/5'],['4/5','-3/5']]),[-1,1],[1,-1,0]),
      'expansion':(mat([[2,0],[0,2]]),[2],[2]),
      'compression':(mat([['1/2',0],[0,'1/2']]),[F(1,2)],[F(1,2)]),
      'zero':(mat([[0,0],[0,2]]),[0,2],[0,2]),
      'rotation90':(mat([[0,-1],[1,0]]),[],[0,1,-1]),
      'rotation180':(mat([[-1,0],[0,-1]]),[-1],[-1]),
      'identity':(eye(2),[1],[1]),
    }
    for name,(a,known,candidates) in specs.items():
        put(name+'_A',a);put(name+'_charpoly',[charpoly(a)])
        keys=[];bases=[]
        for l in candidates:
            k=name+'_lambda_'+lambda_key(l);b,rec=space(k,a,F(l));keys.append(k)
            if F(l) in [F(x) for x in known]:bases.append(b)
        joint=cat(*bases) if bases else zeros(len(a),0)
        put(name+'_eigenbasis_union',joint)
        data['original_cases'][name]={'matrix_key':name+'_A','known_real_eigenvalues':[str(x) for x in known],
           'candidate_space_keys':keys,'dimension':len(a),'eigenbasis_rank':rank(joint),'charpoly_key':name+'_charpoly',
           'source':'official lecture example' if name in ['intro','minus','plus','two','shear','reflection','expansion','compression'] else 'authored explicit example'}
    intro=specs['intro'][0]; two=specs['two'][0]; minus=specs['minus'][0]; plus=specs['plus'][0]
    v=mat([[1],[-1],[1]]);put('intro_v',v);put('intro_Av',mm(intro,v));put('intro_residual',add(mm(intro,v),mul(-4,v)))
    scalars=[F(-2),F(-1),F(0),F(1,2),F(1),F(2)]
    put('scalar_values',[scalars]);put('scalar_input',mat([[1],[2]]))
    put('scalar_outputs',[[s*x for s in scalars] for x in [F(1),F(2)]])
    # Full eigenplanes include zero. Their punctured versions are eigenvector sets.
    coeff=tr(mat(list(product(range(-2,3),repeat=2))))
    for name,a,basis,l in [
      ('minus_plane',minus,mat([[1,0],[0,1],[0,-1]]),F(-1)),
      ('plus_plane',plus,mat([[1,0],[0,1],[0,1]]),F(3))]:
        vec=mm(basis,coeff);put(name+'_coefficients',coeff);put(name+'_basis',basis)
        put(name+'_vectors',vec);put(name+'_outputs',mm(a,vec));put(name+'_residuals',mm(shift(a,l),vec))
        put(name+'_nonzero',[[int(any(vec[i][j] for i in range(3))) for j in range(25)]])
    closure=mat([[1,0,1,0,0],[0,1,1,0,0],[0,-1,-1,0,0]])
    put('closure_vectors',closure);put('closure_outputs',mm(minus,closure))
    data['closure_columns']=['v','u','v+u','v+(-v)','0*v']
    mixed=mat([[-2,1,-1],[3,1,4]])
    put('different_lambda_vectors',mixed);put('different_lambda_outputs',mm(two,mixed))
    put('different_lambda_cross',[[mixed[0][j]*mm(two,mixed)[1][j]-mixed[1][j]*mm(two,mixed)[0][j] for j in range(3)]])
    # 80 nonzero integer inputs per two-dimensional map; no orientation threshold.
    grid=tr(mat([(x,y) for x in range(-4,5) for y in range(-4,5) if x or y]));put('grid_vectors',grid)
    data['grid_tests']={}
    for name in ['two','shear','reflection','expansion','zero','rotation90','rotation180']:
        a=specs[name][0];outs=mm(a,grid);flags=[];ls=[]
        for j in range(80):
            ok,l,_=eigen_pair(a,columns(grid,[j]));flags.append(int(ok));ls.append(l if ok else F(0))
        put('grid_'+name+'_outputs',outs);put('grid_'+name+'_is_eigen',[flags]);put('grid_'+name+'_lambda',[ls])
        data['grid_tests'][name]={'inputs':80,'eigenvector_inputs':sum(flags),'lambda_values_valid_where_flag_is_one':True}
    # Diagonal coordinates and powers of the actual two-dimensional lecture map.
    p=mat([[-2,1],[3,1]]);pi=inverse(p);d=mm(mm(pi,two),p);x=mat([[1],[2]]);c=mm(pi,x)
    for k,a in [('two_P',p),('two_P_inverse',pi),('two_D',d),('two_Gram',mm(tr(p),p)),('two_power_input',x),('two_power_coordinates',c)]:put(k,a)
    states=[];coordstates=[];powers=[];ak=eye(2)
    for k in range(11):
        powers.append(ak);states.append(mm(ak,x));coordstates.append(mm(pi,mm(ak,x)));ak=mm(two,ak)
    put('two_powers',powers);put('two_power_vectors',states);put('two_power_coordinate_vectors',coordstates)
    shear=specs['shear'][0];sx=mat([[0],[1]]);ss=[];sp=[];sk=eye(2)
    for k in range(11):sp.append(sk);ss.append(mm(sk,sx));sk=mm(shear,sk)
    put('shear_powers',sp);put('shear_power_vectors',ss)
    # An alternative basis of the same repeated-eigenvalue plane.
    base=mat([[1,0],[0,1],[0,1]]);change=mat([[1,1],[1,-1]])
    put('same_space_basis1',base);put('same_space_basis2',mm(base,change));put('same_space_change',change)
    put('same_space_image2',mm(plus,mm(base,change)))
    # Complex 90-degree example stored by real and imaginary components.
    put('rotation90_complex_vector_real',mat([[1],[0]]));put('rotation90_complex_vector_imag',mat([[0],[-1]]))
    put('rotation90_complex_output_real',mat([[0],[1]]));put('rotation90_complex_output_imag',mat([[1],[0]]))
    # Floating curves are only the sampled drawings; exact examples above decide membership.
    angles=np.linspace(0,2*np.pi,361);circle=np.vstack((np.cos(angles),np.sin(angles)))
    put('direction_angles',angles,False);put('direction_inputs',circle,False)
    for name in ['two','shear','reflection','rotation90']:
        av=asfloat(specs[name][0])@circle;l=np.sum(circle*av,axis=0)
        res=av-circle*l
        put('direction_'+name+'_outputs',av,False);put('direction_'+name+'_best_lambda',l,False)
        put('direction_'+name+'_residual_norm',np.sqrt(np.sum(res*res,axis=0)),False)
    # Candidate 3+2^-q: exact nonzero determinant, represented float value, SVD and residual.
    qs=[4,16,32,48,50,52,54];near=[];ls=[];dets=[];res=[]
    a=asfloat(two);ev=np.asarray([-2.,3.]);norm_a=np.max(np.sum(np.abs(a),axis=1))
    for q in qs:
        delta=F(1,2**q);l=F(3)+delta;lf=float(l);s=a-lf*np.eye(2)
        sv=np.linalg.svd(s,compute_uv=False);rf=a@ev-lf*ev
        rel=float(np.max(np.abs(rf))/((norm_a+abs(lf))*np.max(np.abs(ev))))
        near.append([q,float(delta),lf,float(lf-3),float(np.linalg.det(s)),sv[0],sv[-1],int(np.linalg.matrix_rank(s)),float(np.max(np.abs(rf))),rel])
        ls.append(l);dets.append(determinant(shift(two,l)));res.append(delta/(F(7)+delta))
    put('near_lambda_exact',[ls]);put('near_lambda_exact_determinants',[dets]);put('near_lambda_exact_relative_residual',[res]);put('near_lambda_float',near,False)
    data['near_lambda_columns']=['q','delta_float','represented_lambda','represented_delta','float_det','largest_singular','smallest_singular','numpy_default_rank','absolute_inf_residual','relative_inf_residual']
    # Scaling a non-eigenvector changes absolute residual but not normalized residual.
    rv=mat([[-2],[F(31,10)]]);l=F(3);sc=[F(1,1000000),F(1),F(1000000)];rows=[]
    norm_exact=max(sum(abs(x) for x in row) for row in two)
    for s in sc:
        vv=mul(s,rv);rr=mm(shift(two,l),vv);absolute=max(abs(row[0]) for row in rr)
        rel=absolute/((norm_exact+abs(l))*max(abs(row[0]) for row in vv))
        rows.append([s,absolute,rel])
    put('residual_scaling',rows)
    # Twelve reproducible cases: known templates conjugated by integer invertible P.
    rng=np.random.default_rng(seed)
    for index in range(12):
        n=2+index%3;k='fresh%02d'%index
        while True:
            p=mat(rng.integers(-3,4,size=(n,n)).tolist())
            if determinant(p):break
        invr,piv=eliminate(k+'_inverse',cat(p,eye(n)));pi=[row[n:] for row in invr]
        typ=index%4
        if typ==0:diagonal=[F(x) for x in [2,-1,3,0][:n]];t=zeros(n,n)
        elif typ==1:diagonal=[F(3) if j<2 else F(-1) for j in range(n)];t=zeros(n,n)
        elif typ==2:diagonal=[F(1) if j<2 else F(0) for j in range(n)];t=zeros(n,n)
        else:diagonal=[F(2)]*n;t=zeros(n,n)
        for j in range(n):t[j][j]=diagonal[j]
        if typ==2:t[0][1]=F(1)
        if typ==3:
            for j in range(n-1):t[j][j+1]=F(1)
        a=mm(mm(p,t),pi);put(k+'_P',p);put(k+'_P_inverse',pi);put(k+'_template',t);put(k+'_A',a);put(k+'_charpoly',[charpoly(a)])
        roots=sorted(set(diagonal));spaces=[];bs=[]
        for l in roots+[F(99)]:
            sk=k+'_lambda_'+lambda_key(l);basis,rec=space(sk,a,l);spaces.append(sk)
            if l!=99:bs.append(basis)
        joint=cat(*bs);put(k+'_eigenbasis_union',joint)
        c=mat(rng.integers(-2,3,size=(n,1)).tolist());v=mm(p,c)
        put(k+'_coordinates',c);put(k+'_vector',v);put(k+'_Av',mm(a,v));put(k+'_template_output',mm(t,c))
        data['fresh_cases'].append({'index':index,'dimension':n,'template_type':['distinct_diagonal','repeated_diagonal','one_coupled_pair','coupled_chain'][typ],
          'known_eigenvalues':[str(x) for x in roots],'space_keys':spaces,'eigenbasis_rank':rank(joint),'matrix_key':k+'_A','change_basis_key':k+'_P'})
    data['protocol']={'arithmetic':'Fraction for exact data; explicit NumPy float64 for direction curves and represented-input study','vector_convention':'Column vectors; matrices of sampled vectors store one vector per column',
       'elimination':'Zero-based target/source row indices; states[0]=initial; each states[j]=Es[j]@initial; E is final left multiplier',
       'basis':'Basis vectors are columns. Dimension-zero basis has shape n x 0. An eigenvector must be nonzero.',
       'charpoly':'Descending coefficients of det(tI-A), exact permutation expansion',
       'sampling':'80 nonzero integer vectors per 2D map, 361 inclusive angular samples for drawings, powers0..10',
       'fresh':'12 fixed-seed invertible integer P matrices, exact conjugated templates; candidate99 is an explicitly rejected value',
       'training_updates':0,'numpy_version':np.__version__}
    data['exact_arrays']=exact
    data['counts']={'arrays':len(arrays),'array_values':sum(a.size for a in arrays.values()),'exact_arrays':len(exact),'float_arrays':len(arrays)-len(exact),
       'eliminations':len(data['eliminations']),'row_operations':sum(len(x['operations']) for x in data['eliminations'].values()),
       'fresh_cases':12,'training_updates':0}
    np.savez_compressed(out/'arrays.npz',**arrays)
    (out/'results.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return data
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',default='experiments/output/eigenvalues-eigenvectors-2016/main');ap.add_argument('--seed',type=int,default=46)
    args=ap.parse_args();r=run(args.out,args.seed);print(json.dumps({'out':args.out,'seed':args.seed,**r['counts'],'grid_tests':r['grid_tests']},ensure_ascii=False))
