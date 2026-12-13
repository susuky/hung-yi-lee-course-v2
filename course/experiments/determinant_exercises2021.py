"""Exact, editable determinant experiments for the 2021 Chapter 3 exercises."""
from pathlib import Path
from itertools import permutations
import argparse
import json
import numpy as np
import sympy as sp

LESSON = "determinant-exercises-2021"

def q(x):
    return sp.Rational(str(x))

def M(x):
    if isinstance(x, sp.MatrixBase):
        return sp.Matrix(x)
    return sp.Matrix([[q(v) for v in row] for row in x])

def square(x):
    a = M(x)
    if a.rows == 0 or a.rows != a.cols:
        raise ValueError("A must be a nonempty square matrix.")
    return a

def kernel(a):
    basis = a.nullspace()
    return sp.Matrix.hstack(*basis) if basis else sp.zeros(a.cols, 0)

def packet(kind, matrices, info):
    return {"kind": kind, "matrices": {k: M(v) for k, v in matrices.items()}, "info": info}

def area_case(a):
    a = square(a)
    if a.rows != 2:
        raise ValueError("The area drawing uses a 2 by 2 matrix.")
    vertices = sp.Matrix([[0, 0], [a[0,0], a[1,0]],
                          [a[0,0]+a[0,1], a[1,0]+a[1,1]],
                          [a[0,1], a[1,1]], [0, 0]])
    return packet("area", {"A": a, "vertices": vertices},
                  {"det": a.det(), "area": abs(a.det()), "rank": a.rank(),
                   "orientation": int(sp.sign(a.det()))})

def row_operations_case(a, operations):
    a = square(a); b = a.copy(); e = sp.eye(a.rows)
    mats = {"A": a, "state_00": a}; ds = [a.det()]; factors = [sp.Integer(1)]
    normalized = []
    for index, op in enumerate(operations, 1):
        kind = op["kind"]; i = int(op["row"])
        if not 0 <= i < a.rows:
            raise ValueError("The row index is outside the matrix.")
        factor = sp.Integer(1)
        if kind in ("swap", "add"):
            j = int(op["other"])
            if not 0 <= j < a.rows or i == j:
                raise ValueError("Choose two different existing rows.")
        if kind == "swap":
            b.row_swap(i,j); e.row_swap(i,j); factor = -sp.Integer(1)
            detail = {"kind":kind,"row":i,"other":j}
        elif kind == "scale":
            c = q(op["factor"])
            b.row_op(i,lambda v,k:c*v);e.row_op(i,lambda v,k:c*v);factor=c
            detail = {"kind":kind,"row":i,"factor":str(c)}
        elif kind == "add":
            c = q(op["factor"])
            b.row_op(i,lambda v,k:v+c*b[j,k]);e.row_op(i,lambda v,k:v+c*e[j,k])
            detail = {"kind":kind,"row":i,"other":j,"factor":str(c)}
        else:
            raise ValueError("Use swap, scale, or add.")
        normalized.append(detail); factors.append(factors[-1]*factor)
        mats[f"state_{index:02d}"] = b.copy(); ds.append(b.det())
    mats.update(final=b, E=e, determinants=sp.Matrix(ds), cumulative_factors=sp.Matrix(factors))
    return packet("row_operations",mats,{"operations":normalized,"det_A":a.det(),
        "det_final":b.det(),"multiplier":factors[-1],"steps":len(operations)})

def multilinear_case(a, row_index, u, v, alpha=1, beta=1):
    a=square(a);i=int(row_index)
    if not 0 <= i < a.rows or len(u)!=a.cols or len(v)!=a.cols:
        raise ValueError("Use a valid row index and two rows of the correct length.")
    u=sp.Matrix([[q(x) for x in u]]);v=sp.Matrix([[q(x) for x in v]])
    alpha,beta=q(alpha),q(beta)
    au=a.copy();av=a.copy();mix=a.copy()
    au[i,:]=u;av[i,:]=v;mix[i,:]=alpha*u+beta*v
    return packet("multilinear",{"template":a,"A_u":au,"A_v":av,"combined":mix,
        "det_terms":sp.Matrix([alpha*au.det(),beta*av.det(),mix.det()])},
        {"row_index":i,"alpha":alpha,"beta":beta,"det_u":au.det(),"det_v":av.det(),"det_combined":mix.det()})

def scaling_case(a, scale, row_index=0):
    a=square(a);s=q(scale);i=int(row_index)
    if not 0 <= i < a.rows:raise ValueError("Invalid row index.")
    one=a.copy();one.row_op(i,lambda v,j:s*v)
    return packet("scaling",{"A":a,"one_row":one,"all_rows":s*a,
        "determinants":sp.Matrix([a.det(),one.det(),(s*a).det()])},
        {"n":a.rows,"scale":s,"row_index":i,"det_A":a.det(),"det_one":one.det(),
         "det_all":(s*a).det(),"all_factor":s**a.rows})

def triangular_case(a):
    a=square(a)
    if any(a[i,j]!=0 for i in range(a.rows) for j in range(i)):
        raise ValueError("Use an upper triangular matrix.")
    diagonals=[a[i,i] for i in range(a.rows)]
    minors={f"tail_{k:02d}":a[k:,k:] for k in range(a.rows)}
    return packet("triangular",{"A":a,"diagonal":sp.Matrix(diagonals),**minors},
        {"n":a.rows,"det":a.det(),"diagonal_product":sp.prod(diagonals),
         "zero_diagonal":any(x==0 for x in diagonals)})

def elimination_case(a):
    a=square(a);u=a.copy();e=sp.eye(a.rows);mats={"A":a,"state_00":a}
    ops=[];det_values=[a.det()];swaps=0
    for col in range(a.cols):
        pivot=next((i for i in range(col,a.rows) if u[i,col]!=0),None)
        if pivot is None:continue
        if pivot!=col:
            u.row_swap(col,pivot);e.row_swap(col,pivot);swaps+=1
            ops.append({"kind":"swap","row":col,"other":pivot})
            mats[f"state_{len(ops):02d}"]=u.copy();det_values.append(u.det())
        for i in range(col+1,a.rows):
            if u[i,col]!=0:
                c=-u[i,col]/u[col,col]
                u.row_op(i,lambda v,j:v+c*u[col,j]);e.row_op(i,lambda v,j:v+c*e[col,j])
                ops.append({"kind":"add","row":i,"other":col,"factor":str(c)})
                mats[f"state_{len(ops):02d}"]=u.copy();det_values.append(u.det())
    mats.update(U=u,E=e,determinants=sp.Matrix(det_values))
    return packet("elimination",mats,{"operations":ops,"swaps":swaps,"steps":len(ops),
        "det_A":a.det(),"det_U":u.det(),"diagonal_product":sp.prod(u[i,i] for i in range(u.rows))})

def cofactor_case(a, row_index=0):
    a=square(a);r=int(row_index)
    if not 0<=r<a.rows:raise ValueError("Invalid row index.")
    mats={"A":a};terms=[];cofactors=[]
    for j in range(a.cols):
        minor=a.minor_submatrix(r,j);c=(-1)**(r+j)*minor.det()
        mats[f"minor_{j:02d}"]=minor;cofactors.append(c);terms.append(a[r,j]*c)
    mats.update(cofactors=sp.Matrix([cofactors]),terms=sp.Matrix([terms]))
    return packet("cofactor",mats,{"row_index":r,"det":a.det(),"sum":sum(terms)})

def product_case(a,b):
    a,b=square(a),square(b)
    if a.shape!=b.shape:raise ValueError("A and B must have the same square shape.")
    ab=a*b
    return packet("product",{"A":a,"B":b,"AB":ab,"kernel_A":kernel(a),"kernel_AB":kernel(ab)},
        {"det_A":a.det(),"det_B":b.det(),"det_AB":ab.det(),"rank_A":a.rank(),
         "rank_B":b.rank(),"rank_AB":ab.rank(),"n":a.rows})

def addition_case(a,b):
    a,b=square(a),square(b)
    if a.shape!=(2,2) or b.shape!=(2,2):raise ValueError("This expansion uses two 2 by 2 matrices.")
    cross1=sp.Matrix.vstack(a[0,:],b[1,:]);cross2=sp.Matrix.vstack(b[0,:],a[1,:])
    terms=sp.Matrix([a.det(),cross1.det(),cross2.det(),b.det()])
    return packet("addition",{"A":a,"B":b,"sum":a+b,"cross_AB":cross1,"cross_BA":cross2,"terms":terms},
        {"det_A":a.det(),"det_B":b.det(),"det_sum":(a+b).det(),
         "sum_of_dets":a.det()+b.det(),"cross_sum":cross1.det()+cross2.det(),
         "additive_for_this_pair":(a+b).det()==a.det()+b.det()})

def inverse_power_case(a, exponent=3):
    a=square(a);k=int(exponent)
    if a.det()==0:raise ValueError("Choose an invertible A to inspect its inverse.")
    return packet("inverse_power",{"A":a,"inverse":a.inv(),"power":a**k},
        {"exponent":k,"det_A":a.det(),"det_inverse":a.inv().det(),"det_power":(a**k).det()})

def transpose_case(a):
    a=square(a)
    terms=[];signs=[];orders=[]
    if a.rows<=5:
        for perm in permutations(range(a.rows)):
            inversions=sum(perm[i]>perm[j] for i in range(a.rows) for j in range(i+1,a.rows))
            sign=(-1)**inversions
            terms.append(sign*sp.prod(a[i,perm[i]] for i in range(a.rows)))
            signs.append(sign);orders.append(perm)
    return packet("transpose",{"A":a,"transpose":a.T,"terms":sp.Matrix(terms),
        "signs":sp.Matrix(signs),"permutations":sp.Matrix(orders) if orders else sp.zeros(0,a.rows)},
        {"det_A":a.det(),"det_transpose":a.T.det(),"n":a.rows,"permutation_terms_included":a.rows<=5})

def block_swap_case(m=3,n=2):
    m,n=int(m),int(n)
    if m<1 or n<1 or m+n>12:raise ValueError("Use positive m,n with m+n at most 12 for the drawing.")
    p=sp.zeros(m+n)
    for i in range(m):p[i,n+i]=1
    for j in range(n):p[m+j,j]=1
    state=p.copy();mats={"P":p,"state_00":p};ops=[];orders=[list(range(m+n))]
    for j in range(n):
        for row in range(m+j,j,-1):
            state.row_swap(row,row-1);ops.append([row-1,row])
            order=orders[-1].copy();order[row],order[row-1]=order[row-1],order[row];orders.append(order)
            mats[f"state_{len(ops):02d}"]=state.copy()
    mats.update(final=state,orders=sp.Matrix(orders),
        signs=sp.Matrix([(-1)**k*p.det() for k in range(m*n+1)]))
    return packet("block_swap",mats,{"m":m,"n":n,"det":p.det(),"adjacent_swaps":ops,
        "swap_count":len(ops),"formula":(-1)**(m*n)})

def permutation_case(order):
    order=[int(x) for x in order];n=len(order)
    if n<1 or sorted(order)!=list(range(n)):raise ValueError("order must contain 0,...,n-1 once each.")
    p=sp.zeros(n)
    for i,j in enumerate(order):p[i,j]=1
    pairs=[(i,j) for i in range(n) for j in range(i+1,n) if order[i]>order[j]]
    return packet("permutation",{"P":p,"order":sp.Matrix(order),
        "inversion_pairs":sp.Matrix(pairs) if pairs else sp.zeros(0,2)},
        {"det":p.det(),"inversions":len(pairs),"n":n})

def similarity_case(a,b):
    a,b=square(a),square(b)
    if a.shape!=b.shape or b.det()==0:raise ValueError("B must be invertible and have A's shape.")
    c=b.inv()*a*b
    return packet("similarity",{"A":a,"B":b,"B_inverse":b.inv(),"similar":c},
        {"det_A":a.det(),"det_B":b.det(),"det_inverse_B":b.inv().det(),"det_similar":c.det()})

def diagonalization_case(p,diagonal):
    p=square(p);d=sp.diag(*[q(x) for x in diagonal])
    if d.shape!=p.shape or p.det()==0:raise ValueError("Use invertible P and one diagonal value per row.")
    a=p*d*p.inv()
    return packet("diagonalization",{"P":p,"D":d,"P_inverse":p.inv(),"A":a},
        {"det_P":p.det(),"det_D":d.det(),"det_A":a.det(),"diagonal_product":sp.prod(d[i,i] for i in range(d.rows))})

def nilpotent_case(weights):
    w=[q(x) for x in weights];n=len(w)+1
    if n>8:raise ValueError("Use at most seven links for the power diagram.")
    a=sp.zeros(n)
    for i,x in enumerate(w):a[i,i+1]=x
    powers={f"power_{k:02d}":a**k for k in range(n+1)}
    ranks=[powers[f"power_{k:02d}"].rank() for k in range(n+1)]
    zero_index=next(k for k in range(1,n+1) if powers[f"power_{k:02d}"]==sp.zeros(n))
    return packet("nilpotent",{"A":a,**powers,"ranks":sp.Matrix(ranks)},
        {"n":n,"weights":[str(x) for x in w],"det":a.det(),"nilpotency_index":zero_index})

def powers_case(a,steps=4):
    a=square(a);steps=int(steps)
    if not 1<=steps<=8:raise ValueError("Use between one and eight powers.")
    powers={f"power_{k:02d}":a**k for k in range(steps+1)}
    return packet("powers",{"A":a,**powers,"ranks":sp.Matrix([x.rank() for x in powers.values()]),
        "determinants":sp.Matrix([x.det() for x in powers.values()])},
        {"steps":steps,"det_A":a.det(),"zero_power_within_range":any(x==sp.zeros(a.rows) for x in list(powers.values())[1:])})

def orthogonal_case(t="1/2",reflection=False):
    t=q(t);c=(1-t*t)/(1+t*t);s=2*t/(1+t*t)
    rotation=sp.Matrix([[c,-s],[s,c]]);reflection=bool(reflection)
    qmat=rotation*sp.diag(1,-1) if reflection else rotation
    area=area_case(qmat)
    return packet("orthogonal",{"Q":qmat,"Q_transpose":qmat.T,"gram":qmat.T*qmat,
        "vertices":area["matrices"]["vertices"]},{"t":t,"reflection":reflection,
        "det":qmat.det(),"orthogonal":qmat.T*qmat==sp.eye(2)})

def shear_case(amount=2):
    s=q(amount);a=sp.Matrix([[1,s],[0,1]])
    return packet("shear",{"A":a,"gram":a.T*a,"vertices":area_case(a)["matrices"]["vertices"]},
        {"amount":s,"det":a.det(),"orthogonal":a.T*a==sp.eye(2),
         "column_squared_lengths":[1,1+s*s],"column_dot":s})

def skew_case(a=1,b=2,c=3):
    a,b,c=q(a),q(b),q(c);s=sp.Matrix([[0,a,b],[-a,0,c],[-b,-c,0]])
    candidate=sp.Matrix([c,-b,a])
    return packet("skew",{"A":s,"transpose":s.T,"negative":-s,"kernel":kernel(s),
        "explicit_null":candidate,"null_product":s*candidate},
        {"a":a,"b":b,"c":c,"n":3,"det":s.det(),"rank":s.rank(),"skew_symmetric":s.T==-s})

def skew_blocks_case(values):
    values=[q(x) for x in values]
    if not 1<=len(values)<=4:raise ValueError("Use one to four 2 by 2 blocks.")
    a=sp.diag(*[sp.Matrix([[0,v],[-v,0]]) for v in values])
    return packet("skew_blocks",{"A":a,"transpose":a.T,"negative":-a,"kernel":kernel(a),
        "block_determinants":sp.Matrix([v*v for v in values])},
        {"values":[str(v) for v in values],"n":a.rows,"det":a.det(),"rank":a.rank(),
         "invertible":a.det()!=0,"product":sp.prod(v*v for v in values)})

def parameter_case(c=-3):
    c=q(c);a=sp.Matrix([[1,-1,2],[-1,0,c],[2,1,7]])
    return packet("parameter",{"A":a,"kernel":kernel(a),"adjugate":a.adjugate()},
        {"c":c,"det":a.det(),"formula":-3*c-9,"rank":a.rank(),"invertible":a.det()!=0,
         "symbolic_determinant":"-3*c - 9","singular_parameter":"-3"})

def generalized_block_case(c,d):
    c,d=square(c),square(d);m,n=c.rows,d.rows
    a=sp.zeros(m+n);a[:m,n:]=c;a[m:,:n]=d
    p=block_swap_case(m,n)["matrices"]["P"]
    factor=sp.diag(d,c)
    return packet("generalized_block",{"C":c,"D":d,"A":a,"P":p,"right_factor":factor},
        {"m":m,"n":n,"det_C":c.det(),"det_D":d.det(),"det":a.det(),
         "formula":(-1)**(m*n)*c.det()*d.det()})

def verify(p):
    m,i=p["matrices"],p["info"];kind=p["kind"]
    if kind=="row_operations":
        assert m["E"]*m["A"]==m["final"]
        assert list(m["determinants"])==[i["det_A"]*f for f in m["cumulative_factors"]]
    elif kind=="multilinear":assert i["det_combined"]==i["alpha"]*i["det_u"]+i["beta"]*i["det_v"]
    elif kind=="scaling":
        assert i["det_one"]==i["scale"]*i["det_A"]
        assert i["det_all"]==i["scale"]**i["n"]*i["det_A"]
    elif kind=="triangular":assert i["det"]==i["diagonal_product"]
    elif kind=="elimination":
        assert m["E"]*m["A"]==m["U"]
        assert i["det_A"]==(-1)**i["swaps"]*i["diagonal_product"]
        assert all(m["U"][r,c]==0 for r in range(m["U"].rows) for c in range(r))
    elif kind=="cofactor":assert i["det"]==i["sum"]
    elif kind=="product":assert i["det_AB"]==i["det_A"]*i["det_B"]
    elif kind=="addition":assert i["det_sum"]==sum(m["terms"])
    elif kind=="inverse_power":
        assert m["A"]*m["inverse"]==sp.eye(m["A"].rows)
        assert i["det_inverse"]*i["det_A"]==1 and i["det_power"]==i["det_A"]**i["exponent"]
    elif kind=="transpose":assert i["det_A"]==i["det_transpose"]
    elif kind=="block_swap":
        assert m["final"]==sp.eye(i["m"]+i["n"])
        assert i["swap_count"]==i["m"]*i["n"] and i["det"]==i["formula"]
    elif kind=="permutation":assert i["det"]==(-1)**i["inversions"]
    elif kind=="similarity":assert i["det_A"]==i["det_similar"]
    elif kind=="diagonalization":assert i["det_A"]==i["det_D"]==i["diagonal_product"]
    elif kind=="nilpotent":assert m[f"power_{i['nilpotency_index']:02d}"]==sp.zeros(i["n"])
    elif kind=="powers":
        for k in range(i["steps"]+1):assert m[f"power_{k:02d}"].det()==i["det_A"]**k
    elif kind=="orthogonal":assert m["gram"]==sp.eye(2) and i["det"] in (1,-1)
    elif kind=="shear":assert i["det"]==1 and i["orthogonal"]==(i["amount"]==0)
    elif kind=="skew":assert m["transpose"]==m["negative"] and i["det"]==0 and m["null_product"]==sp.zeros(3,1)
    elif kind=="skew_blocks":assert m["transpose"]==m["negative"] and i["det"]==i["product"]
    elif kind=="parameter":assert i["det"]==i["formula"] and m["A"]*m["adjugate"]==i["det"]*sp.eye(3)
    elif kind=="generalized_block":assert m["P"]*m["right_factor"]==m["A"] and i["det"]==i["formula"]
    return True

def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    if isinstance(x,(bool,int,float,str)) or x is None:return x
    if isinstance(x,sp.Basic):return str(x)
    return x

def save_cases(cases,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    arrays={};records={};values=0
    for name,p in cases.items():
        matrices={}
        for key,a in p["matrices"].items():
            arrkey=f"{name}__{key}"
            arrays[arrkey]=np.array(a.tolist(),float).reshape(a.rows,a.cols)
            matrices[key]={"shape":[a.rows,a.cols],
                "values":[[str(a[r,c]) for c in range(a.cols)] for r in range(a.rows)],"array":arrkey}
            values+=a.rows*a.cols
        records[name]={"kind":p["kind"],"info":clean(p["info"]),"matrices":matrices}
    counts={"cases":len(cases),"arrays":len(arrays),"exact_values":values}
    np.savez_compressed(out/"arrays.npz",**arrays)
    (out/"results.json").write_text(json.dumps({"lesson":LESSON,"counts":counts,"cases":records},ensure_ascii=False,indent=2),encoding="utf-8")
    return counts

def main_cases(seed=76):
    cases={
      "area_positive":area_case([[2,1],[1,3]]),
      "area_negative":area_case([[1,2],[3,1]]),
      "area_zero":area_case([[1,2],[2,4]]),
      "row_operations":row_operations_case([[1,2,0],[0,1,1],[2,0,1]],[{"kind":"swap","row":0,"other":1},{"kind":"scale","row":2,"factor":-2},{"kind":"add","row":1,"other":0,"factor":3}]),
      "row_zero_scale":row_operations_case([[1,2],[3,4]],[{"kind":"scale","row":0,"factor":0}]),
      "multilinear":multilinear_case([[0,0],[2,-1]],0,[1,3],[-2,1],2,-1),
      "scaling":scaling_case([[1,2],[3,5]],-1,0),
      "scaling_three":scaling_case([[1,2,0],[0,1,1],[2,0,1]],-1,1),
      "triangular":triangular_case([[2,7,-1],[0,-3,4],[0,0,5]]),
      "triangular_zero":triangular_case([[2,7,-1],[0,0,4],[0,0,5]]),
      "elimination":elimination_case([[0,2,1],[1,-1,2],[2,1,0]]),
      "elimination_singular":elimination_case([[1,2,3],[2,4,6],[0,1,1]]),
      "cofactor":cofactor_case([[2,0,1],[3,-1,4],[1,2,0]],0),
      "product":product_case([[2,1],[1,3]],[[1,2],[0,-1]]),
      "product_singular":product_case([[1,2],[2,4]],[[0,1],[2,3]]),
      "addition":addition_case([[1,0],[0,1]],[[1,0],[0,1]]),
      "addition_equal":addition_case([[1,0],[0,0]],[[0,1],[0,0]]),
      "inverse_power":inverse_power_case([[1,2],[0,3]],3),
      "transpose":transpose_case([[1,2,0],[3,-1,4],[2,0,1]]),
      "block_3_2":block_swap_case(3,2),
      "block_3_3":block_swap_case(3,3),
      "permutation":permutation_case([2,0,3,1]),
      "similarity":similarity_case([[2,1],[0,3]],[[1,1],[1,2]]),
      "diagonalization":diagonalization_case([[1,1],[1,-1]],[2,5]),
      "nilpotent":nilpotent_case([1,2,3]),
      "nilpotent_broken":nilpotent_case([1,0,3]),
      "singular_not_nilpotent":powers_case([[1,0],[0,0]],4),
      "rotation":orthogonal_case("1/2",False),
      "reflection":orthogonal_case("1/2",True),
      "shear":shear_case(2),
      "skew_odd":skew_case(1,2,3),
      "skew_zero":skew_case(0,0,0),
      "skew_even_invertible":skew_blocks_case([2,3]),
      "skew_even_singular":skew_blocks_case([2,0]),
      "parameter_root":parameter_case(-3),
      "parameter_regular":parameter_case(-2),
      "generalized_block":generalized_block_case([[2,1],[0,3]],[[4]])
    }
    rng=np.random.default_rng(seed)
    for j in range(3):
        a=rng.integers(-3,4,(3,3)).tolist()
        cases[f"fresh_elimination_{j+1}"]=elimination_case(a)
    return cases

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",default="output/"+LESSON+"/main")
    parser.add_argument("--seed",type=int,default=76)
    args=parser.parse_args()
    cases=main_cases(args.seed)
    for p in cases.values():verify(p)
    counts=save_cases(cases,args.out)
    print(json.dumps({"status":"passed","seed":args.seed,"out":args.out,**counts},ensure_ascii=False))

if __name__=="__main__":
    main()
