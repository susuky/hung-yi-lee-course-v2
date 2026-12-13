"""Exact experiments for Linear Algebra 2021 Exercise 2.4."""
from pathlib import Path
import argparse,json
import numpy as np
import sympy as sp

LESSON="matrix-rank-transpose-exercises-2021"

def M(x,rows=None,cols=None):
    if isinstance(x,sp.MatrixBase):
        return sp.Matrix(x)
    if rows is not None and cols is not None:
        return sp.Matrix(rows,cols,[sp.Rational(str(v)) for v in x])
    return sp.Matrix([[sp.Rational(str(v)) for v in row] for row in x])

def cols_basis(a):
    a=M(a);v=a.columnspace()
    return sp.Matrix.hstack(*v) if v else sp.zeros(a.rows,0)

def null_basis(a):
    a=M(a);v=a.nullspace()
    return sp.Matrix.hstack(*v) if v else sp.zeros(a.cols,0)

def row_reduce(a):
    """Gauss-Jordan reduction with the actual accumulated left multiplier."""
    a=M(a);r=a.copy();e=sp.eye(a.rows)
    states=[r.copy()];transforms=[e.copy()];operations=[];pivots=[];row=0
    for col in range(a.cols):
        k=next((i for i in range(row,a.rows) if r[i,col]!=0),None)
        if k is None:continue
        if k!=row:
            r.row_swap(row,k);e.row_swap(row,k)
            operations.append({"kind":"swap","row":row,"other":k})
            states.append(r.copy());transforms.append(e.copy())
        if r[row,col]!=1:
            scale=1/r[row,col]
            r.row_op(row,lambda v,j:scale*v);e.row_op(row,lambda v,j:scale*v)
            operations.append({"kind":"scale","row":row,"factor":str(scale)})
            states.append(r.copy());transforms.append(e.copy())
        for i in range(a.rows):
            if i!=row and r[i,col]!=0:
                scale=-r[i,col]
                r.row_op(i,lambda v,j:v+scale*r[row,j])
                e.row_op(i,lambda v,j:v+scale*e[row,j])
                operations.append({"kind":"add","row":i,"other":row,"factor":str(scale)})
                states.append(r.copy());transforms.append(e.copy())
        pivots.append(col);row+=1
        if row==a.rows:break
    return r,e,pivots,states,transforms,operations

def packet(kind,matrices,info):
    return {"kind":kind,"matrices":{k:M(v) for k,v in matrices.items()},"info":info}

def add_trace(mats,states,transforms):
    for i,(r,e) in enumerate(zip(states,transforms)):
        mats[f"state_{i:02d}"]=r;mats[f"left_{i:02d}"]=e

def left_case(a,p):
    a,p=M(a),M(p)
    if p.shape!=(a.rows,a.rows):raise ValueError("P must be square with one row per row of A.")
    out=p*a;r,e,_,states,transforms,ops=row_reduce(a)
    mats={"A":a,"P":p,"PA":out,"A_rref":r,"E":e,
          "kernel_A":null_basis(a),"kernel_PA":null_basis(out),
          "column_A":cols_basis(a),"column_PA":cols_basis(out)}
    if p.det()!=0:mats.update(P_inverse=p.inv(),recovered=p.inv()*out)
    return packet("left",mats,{"rank_A":a.rank(),"rank_P":p.rank(),"rank_product":out.rank(),
        "invertible":p.det()!=0,"det_P":str(p.det()),"rank_preserved":a.rank()==out.rank(),
        "kernel_equal":a.rank()==out.rank()})

def right_case(a,q):
    a,q=M(a),M(q)
    if q.shape!=(a.cols,a.cols):raise ValueError("Q must be square with one column per column of A.")
    out=a*q;mats={"A":a,"Q":q,"AQ":out,"column_A":cols_basis(a),"column_AQ":cols_basis(out),
        "kernel_A":null_basis(a),"kernel_AQ":null_basis(out)}
    if q.det()!=0:mats.update(Q_inverse=q.inv(),recovered=out*q.inv())
    return packet("right",mats,{"rank_A":a.rank(),"rank_Q":q.rank(),"rank_product":out.rank(),
        "invertible":q.det()!=0,"det_Q":str(q.det()),"column_spaces_equal":a.rank()==out.rank()})

def product_case(a,b):
    a,b=M(a),M(b)
    if a.cols!=b.rows:raise ValueError("The inner dimensions of A and B must agree.")
    out=a*b;r,e,pivots,states,transforms,ops=row_reduce(a)
    rb=r*b
    mats={"A":a,"B":b,"AB":out,"R":r,"E":e,"P":e.inv(),"RB":rb,
        "kernel_A":null_basis(a),"kernel_B":null_basis(b),"kernel_AB":null_basis(out),
        "column_B":cols_basis(b),"column_AB":cols_basis(out)}
    # The overlap between im(B) and ker(A) accounts for the lost dimensions.
    c=cols_basis(b);restricted=a*c;n=null_basis(restricted)
    mats.update(image_B_basis=c,lost_coefficients=n,lost_directions=c*n)
    return packet("product",mats,{"rank_A":a.rank(),"rank_B":b.rank(),"rank_AB":out.rank(),
        "rank_RB":rb.rank(),"upper_bound":min(a.rank(),b.rank()),
        "nonzero_rows_RB":sum(any(v!=0 for v in rb.row(i)) for i in range(rb.rows)),
        "lost_dimension":n.cols,"zero_rows_R":a.rows-a.rank(),
        "shape_A":list(a.shape),"shape_B":list(b.shape)})

def transpose_case(a):
    a=M(a);r,e,pivots,states,transforms,ops=row_reduce(a)
    rt,et,pivots_t,st,tt,ot=row_reduce(r.T)
    mats={"A":a,"A_T":a.T,"R":r,"E":e,"P":e.inv(),"R_T":r.T,"R_T_rref":rt,
        "transpose_left":et,"right_factor":e.inv().T,"A_kernel":null_basis(a),
        "A_T_kernel":null_basis(a.T)}
    add_trace(mats,states,transforms)
    return packet("transpose",mats,{"rank":a.rank(),"rank_transpose":a.T.rank(),
        "rows":a.rows,"columns":a.cols,"nullity_A":a.cols-a.rank(),
        "nullity_A_T":a.rows-a.rank(),"pivots":pivots,"transpose_pivots":pivots_t,
        "operations":ops,"trace_count":len(states)})

def prefix_case(a,k):
    a=M(a);r,e,pivots,states,transforms,ops=row_reduce(a)
    if not isinstance(k,int) or not 0<=k<=a.cols:raise ValueError("K must be an integer between 0 and the column count.")
    prefix=r[:,:k];suffix=r[:,k:]
    pr=prefix.rref()[0];sr=suffix.rref()[0]
    return packet("prefix",{"A":a,"R":r,"E":e,"prefix":prefix,"suffix":suffix,
        "prefix_rref":pr,"suffix_rref":sr},{"split":k,"rank_R":r.rank(),
        "rank_prefix":prefix.rank(),"rank_suffix":suffix.rank(),"prefix_is_rref":prefix==pr,
        "suffix_is_rref":suffix==sr,"prefix_pivots":[j for j in pivots if j<k]})

def right_solve_case(a,b):
    a,b=M(a),M(b)
    if b.rows!=b.cols or a.cols!=b.rows:raise ValueError("B must be square and its size must equal A's column count.")
    if b.det()==0:raise ValueError("B must be invertible.")
    aug=b.T.row_join(a.T);r,e,pivots,states,transforms,ops=row_reduce(aug)
    n=b.rows;right=r[:,n:];x=right.T
    mats={"A":a,"B":b,"B_inverse":b.inv(),"B_T":b.T,"A_T":a.T,
          "augmented":aug,"reduced":r,"E":e,"right_block":right,"X":x,"XB":x*b}
    if a.rows==b.rows:mats.update(B_inverse_A=b.inv()*a,difference=x-b.inv()*a)
    add_trace(mats,states,transforms)
    return packet("right_solve",mats,{"shape_A":list(a.shape),"shape_B":list(b.shape),
        "rank_A":a.rank(),"rank_X":x.rank(),"operations":ops,"trace_count":len(states),
        "equation_satisfied":x*b==a})

def transform_case(a,scale=2):
    a=M(a);scale=sp.Rational(str(scale))
    r,e,pivots,states,transforms,ops=row_reduce(a);rank=a.rank()
    mats={"A":a,"R":r,"E":e,"EA":e*a,"left_null_basis":null_basis(a.T)}
    info={"rank":rank,"rows":a.rows,"full_row_rank":rank==a.rows,
        "pivots":pivots,"scale":str(scale),"family_dimension":a.rows*(a.rows-rank)}
    if rank==a.rows:
        c=a[:,pivots];mats.update(pivot_columns=c,C_inverse=c.inv(),unique_P=c.inv())
        info.update(unique=True,invertible_P=True)
    else:
        d=sp.eye(a.rows);d[a.rows-1,a.rows-1]=scale
        p2=d*e
        mats.update(D=d,DR=d*r,P2=p2,P2A=p2*a)
        info.update(unique=False,P2_distinct=p2!=e,P2_invertible=p2.det()!=0,
                    det_E=str(e.det()),det_P2=str(p2.det()))
    add_trace(mats,states,transforms);info.update(operations=ops,trace_count=len(states))
    return packet("transform",mats,info)

def family_case(a,h):
    a,h=M(a),M(h)
    r,e,pivots,states,transforms,ops=row_reduce(a)
    n=null_basis(a.T)
    if h.shape!=(a.rows,n.cols):raise ValueError("H must have m rows and m-r columns.")
    delta=h*n.T;p=e+delta
    return packet("family",{"A":a,"R":r,"E":e,"N":n,"H":h,"delta":delta,"P":p,"PA":p*a},
        {"rank":a.rank(),"family_dimension":a.rows*n.cols,"distinct":p!=e,
         "invertible":p.det()!=0,"det_P":str(p.det())})

def similarity_case(a,p):
    a,p=M(a),M(p)
    if a.rows!=a.cols or p.shape!=a.shape:raise ValueError("A and P must be square of the same size.")
    if p.det()==0:raise ValueError("P must be invertible.")
    b=p.inv()*a*p;q=p.inv().T
    return packet("similarity",{"A":a,"P":p,"P_inverse":p.inv(),"B":b,"A_T":a.T,
        "B_T":b.T,"Q":q,"Q_inverse":q.inv(),"transposed_similarity":q.inv()*a.T*q,
        "A_kernel":null_basis(a),"B_kernel":null_basis(b)},
        {"rank_A":a.rank(),"rank_B":b.rank(),"det_A":str(a.det()),"det_B":str(b.det()),
         "trace_A":str(sp.trace(a)),"trace_B":str(sp.trace(b))})

def symmetric_case(a,b):
    a,b=M(a),M(b)
    if a.shape!=b.shape or a.rows!=a.cols or a!=a.T or b!=b.T:
        raise ValueError("A and B must be symmetric square matrices of the same size.")
    ab=a*b;ba=b*a
    return packet("symmetric",{"A":a,"B":b,"AB":ab,"BA":ba,"AB_T":ab.T,"commutator":ab-ba},
        {"commute":ab==ba,"product_symmetric":ab==ab.T,"rank_AB":ab.rank()})

def scaling_case(a,left_factors,right_factors):
    a=M(a)
    if len(left_factors)!=a.rows or len(right_factors)!=a.cols:raise ValueError("Use one factor per row or column.")
    l=sp.diag(*[sp.Rational(str(v)) for v in left_factors])
    r=sp.diag(*[sp.Rational(str(v)) for v in right_factors])
    return packet("scaling",{"A":a,"L":l,"R":r,"LA":l*a,"AR":a*r,"LAR":l*a*r},
        {"rank_A":a.rank(),"rank_LA":(l*a).rank(),"rank_AR":(a*r).rank(),
        "rank_LAR":(l*a*r).rank(),"left_factors":[str(v) for v in l.diagonal()],
        "right_factors":[str(v) for v in r.diagonal()]})

def basis_case(a):
    a=M(a);r,e,pivots,states,transforms,ops=row_reduce(a)
    return packet("basis",{"A":a,"R":r,"E":e,"column_basis":cols_basis(a),
        "kernel":null_basis(a),"row_basis":r[:a.rank(),:]},
        {"rows":a.rows,"columns":a.cols,"rank":a.rank(),"independent_columns":a.rank()==a.cols,
        "spans_ambient":a.rank()==a.rows,"square":a.rows==a.cols,"pivots":pivots})

def factor_case(a):
    a=M(a);r,e,pivots,states,transforms,ops=row_reduce(a);rank=a.rank()
    c=a[:,pivots] if pivots else sp.zeros(a.rows,0)
    f=r[:rank,:]
    return packet("factorization",{"A":a,"R":r,"E":e,"C":c,"F":f,"CF":c*f,
        "C_T":c.T,"F_T":f.T,"A_T":a.T},{"rank":rank,"pivots":pivots,
        "rows":a.rows,"columns":a.cols,"factor_entries":c.rows*c.cols+f.rows*f.cols})

def two_sided_case(a,p,q):
    a,p,q=M(a),M(p),M(q)
    if p.shape!=(a.rows,a.rows) or q.shape!=(a.cols,a.cols):raise ValueError("P and Q must match A's outer dimensions.")
    out=p*a*q;mats={"A":a,"P":p,"Q":q,"PAQ":out}
    if p.det()!=0 and q.det()!=0:mats["recovered"]=p.inv()*out*q.inv()
    return packet("two_sided",mats,{"rank_A":a.rank(),"rank_output":out.rank(),
        "left_invertible":p.det()!=0,"right_invertible":q.det()!=0,
        "rank_preserved":out.rank()==a.rank()})

def rectangular_inverse_case(a,b):
    a,b=M(a),M(b)
    if a.cols!=b.rows or b.cols!=a.rows:raise ValueError("A and B must have complementary shapes.")
    ab=a*b;ba=b*a
    return packet("rectangular_inverse",{"A":a,"B":b,"AB":ab,"BA":ba},
        {"rank_A":a.rank(),"rank_B":b.rank(),"AB_identity":ab==sp.eye(a.rows),
        "BA_identity":ba==sp.eye(b.rows),"rank_AB":ab.rank(),"rank_BA":ba.rank()})

def transpose_product_case(a,b):
    a,b=M(a),M(b)
    if a.cols!=b.rows:raise ValueError("The inner dimensions must agree.")
    ab=a*b;mats={"A":a,"B":b,"AB":ab,"AB_T":ab.T,"B_T_A_T":b.T*a.T}
    if a.rows==b.cols:mats["A_T_B_T"]=a.T*b.T
    return packet("transpose_product",mats,{"reversed_order_matches":ab.T==b.T*a.T,
        "same_order_defined":a.rows==b.cols,"shape_AB":list(ab.shape)})

def verify(p):
    m,i=p["matrices"],p["info"];kind=p["kind"]
    if kind=="left":
        assert m["PA"]==m["P"]*m["A"] and i["rank_product"]<=i["rank_A"]
        if i["invertible"]:assert m["recovered"]==m["A"] and i["rank_preserved"]
    elif kind=="right":
        assert m["AQ"]==m["A"]*m["Q"] and i["rank_product"]<=i["rank_A"]
        if i["invertible"]:assert m["recovered"]==m["A"] and i["column_spaces_equal"]
    elif kind=="product":
        assert m["AB"]==m["A"]*m["B"] and m["E"]*m["A"]==m["R"]
        assert m["P"]*m["RB"]==m["AB"]
        assert i["rank_AB"]<=i["upper_bound"]
        assert i["rank_B"]-i["lost_dimension"]==i["rank_AB"]
        assert m["A"]*m["lost_directions"]==sp.zeros(m["A"].rows,m["lost_directions"].cols)
    elif kind=="transpose":
        assert i["rank"]==i["rank_transpose"]
        assert m["R_T"]*m["right_factor"]==m["A_T"]
        canonical=sp.zeros(m["R_T"].rows,m["R_T"].cols)
        for k in range(i["rank"]):canonical[k,k]=1
        assert m["R_T_rref"]==canonical
    elif kind=="prefix":
        assert i["prefix_is_rref"] and i["rank_prefix"]<=i["rank_R"]
    elif kind=="right_solve":
        assert m["XB"]==m["A"] and m["X"]==m["A"]*m["B_inverse"]
        assert m["E"]*m["augmented"]==m["reduced"]
    elif kind=="transform":
        assert m["EA"]==m["R"]
        if i["unique"]:assert m["unique_P"]==m["E"] and m["C_inverse"]*m["A"]==m["R"]
        else:assert m["DR"]==m["R"] and m["P2A"]==m["R"]
    elif kind=="family":assert m["PA"]==m["R"] and m["N"].T*m["A"]==sp.zeros(m["N"].cols,m["A"].cols)
    elif kind=="similarity":
        assert m["B"]==m["P_inverse"]*m["A"]*m["P"]
        assert m["B_T"]==m["transposed_similarity"] and i["rank_A"]==i["rank_B"]
    elif kind=="symmetric":assert i["commute"]==i["product_symmetric"] and m["AB_T"]==m["BA"]
    elif kind=="scaling":assert m["LAR"]==m["L"]*m["A"]*m["R"]
    elif kind=="factorization":assert m["CF"]==m["A"] and m["F_T"]*m["C_T"]==m["A_T"]
    elif kind=="two_sided":
        if "recovered" in m:assert m["recovered"]==m["A"] and i["rank_preserved"]
    elif kind=="transpose_product":assert i["reversed_order_matches"]
    if "trace_count" in i:
        source=m["augmented"] if kind=="right_solve" else m["A"]
        for k in range(i["trace_count"]):
            assert m[f"left_{k:02d}"]*source==m[f"state_{k:02d}"]
    return True

def _clean(x):
    if isinstance(x,dict):return {str(k):_clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [_clean(v) for v in x]
    if isinstance(x,(sp.Integer,np.integer)):return int(x)
    if isinstance(x,(sp.logic.boolalg.BooleanTrue,sp.logic.boolalg.BooleanFalse)):return bool(x)
    if isinstance(x,sp.Basic):return str(x)
    return x

def save_cases(cases,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    records={};arrays={};values=0
    for name,p in cases.items():
        matrices={}
        for key,a in p["matrices"].items():
            arrkey=f"{name}__{key}"
            arrays[arrkey]=np.array(a.tolist(),dtype=float).reshape(a.rows,a.cols)
            matrices[key]={"shape":[a.rows,a.cols],"values":[[str(a[r,c]) for c in range(a.cols)] for r in range(a.rows)],"array":arrkey}
            values+=a.rows*a.cols
        records[name]={"kind":p["kind"],"info":_clean(p["info"]),"matrices":matrices}
    counts={"cases":len(cases),"arrays":len(arrays),"exact_values":values}
    np.savez_compressed(out/"arrays.npz",**arrays)
    (out/"results.json").write_text(json.dumps({"lesson":LESSON,"counts":counts,"cases":records},ensure_ascii=False,indent=2),encoding="utf-8")
    return counts

def main_cases(seed=74):
    a=M([[1,2,0,3],[0,0,1,-1],[2,4,1,5]])
    p=M([[1,0,0],[2,1,0],[0,-1,1]])
    q=M([[1,1,0,0],[0,1,0,0],[0,0,1,2],[0,0,0,1]])
    rank1=M([[1,2],[0,0]])
    cases={
      "left_invertible":left_case(a,p),
      "left_singular_preserves":left_case(rank1,[[2,0],[0,0]]),
      "left_singular_loses":left_case(rank1,[[0,0],[0,1]]),
      "right_invertible":right_case(a,q),
      "right_singular_preserves":right_case(rank1,[[1,0],[0,0]]),
      "right_singular_loses":right_case(rank1,[[-2,0],[1,0]]),
      "zero_rows":product_case([[1,0,1],[0,1,1],[0,0,0]],[[1,2],[2,4],[0,0]]),
      "product_zero":product_case([[1,0],[0,0]],[[0,0],[1,0]]),
      "product_aligned":product_case([[1,0],[0,0]],[[2,0],[1,0]]),
      "product_rectangular":product_case(a,[[1,0],[0,1],[1,1],[2,-1]]),
      "transpose_rectangular":transpose_case(a),
      "transpose_zero":transpose_case(sp.zeros(2,4)),
      "prefix":prefix_case([[1,2,0],[0,0,1]],1),
      "prefix_empty":prefix_case(a,0),
      "prefix_all":prefix_case(a,4),
      "right_solve_square":right_solve_case([[1,2],[3,1]],[[1,1],[0,1]]),
      "right_solve_rectangular":right_solve_case([[1,2,0],[0,-1,3]],[[1,1,0],[0,1,1],[0,0,1]]),
      "unique_full_row":transform_case([[0,2,4,1],[0,1,2,1]],2),
      "nonunique":transform_case([[1,2,3],[2,4,6],[0,1,1]],2),
      "nonunique_zero_scale":transform_case([[1,2,3],[2,4,6],[0,1,1]],0),
      "zero_matrix_transform":transform_case(sp.zeros(2,3),-2),
      "similarity":similarity_case([[2,1],[0,1]],[[1,2],[0,1]]),
      "similarity_rank_one":similarity_case([[1,0,0],[0,0,0],[0,0,0]],[[1,1,0],[0,1,1],[1,0,1]]),
      "symmetric_commuting":symmetric_case([[1,0],[0,2]],[[3,0],[0,-1]]),
      "symmetric_noncommuting":symmetric_case([[1,0],[0,2]],[[0,1],[1,0]]),
      "row_column_scaling":scaling_case([[1,2,3],[4,5,6]],[1,2],[1,1,2]),
      "zero_scaling":scaling_case([[1,2,3],[4,5,6]],[1,0],[0,1,1]),
      "square_basis":basis_case([[1,0,1],[0,1,1],[1,1,0]]),
      "dependent_square":basis_case([[1,2,3],[0,1,1],[1,3,4]]),
      "independent_not_spanning":basis_case([[1,0],[0,1],[0,0]]),
      "spanning_not_independent":basis_case([[1,0,1],[0,1,1]]),
      "rank_factorization":factor_case(a),
      "rank_zero_factorization":factor_case(sp.zeros(3,2)),
      "rectangular_inverse":rectangular_inverse_case([[1,0,0],[0,1,0]],[[1,0],[0,1],[0,0]]),
      "transpose_product":transpose_product_case([[1,2],[0,1]],[[2,0],[1,3]]),
      "two_sided":two_sided_case(a,p,q),
      "all_transform_family":family_case([[1,2],[2,4]],[[1],[0]])
    }
    rng=np.random.default_rng(seed)
    for j in range(3):
        x=rng.integers(-3,4,size=(3,4)).tolist();y=rng.integers(-2,3,size=(4,2)).tolist()
        cases[f"fresh_product_{j+1}"]=product_case(x,y)
    return cases

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",default="output/"+LESSON+"/main")
    parser.add_argument("--seed",type=int,default=74)
    args=parser.parse_args()
    cases=main_cases(args.seed)
    for p in cases.values():verify(p)
    counts=save_cases(cases,args.out)
    print(json.dumps({"status":"passed","seed":args.seed,"out":args.out,**counts},ensure_ascii=False))

if __name__=="__main__":main()
