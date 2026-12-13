"""Exact calculations for the 2022 midterm review; all arrays are saved for reading."""
from pathlib import Path
from itertools import permutations
import argparse, json
import sympy as sp
M=sp.Matrix
BASE="20261117-eightyninth-la-midterm-review2022"

def basis(vectors, rows):
    return M.hstack(*vectors) if vectors else sp.zeros(rows,0)

def packet(name, matrices, info, items, renderer="grid"):
    exact={};shapes={};arrays={}
    for key,value in matrices.items():
        value=value if isinstance(value,sp.MatrixBase) else M([[value]])
        exact[key]=[[str(sp.simplify(value[i,j])) for j in range(value.cols)] for i in range(value.rows)]
        arrays[key]=[[float(value[i,j]) for j in range(value.cols)] for i in range(value.rows)]
        shapes[key]=[value.rows,value.cols]
    return {"name":name,"exact":exact,"arrays":arrays,"shapes":shapes,
            "info":info,"plot_items":items,"renderer":renderer}

def prescribed(k=2, first=(2,3,0), second=(1,2,1)):
    U=M([[1,k],[0,1]]);W=M.hstack(M(first),M(second));A=W*U.inv()
    N=basis(A.T.nullspace(),A.rows)
    return packet("prescribed",{"U":U,"W":W,"U_inverse":U.inv(),"A":A,"AU":A*U,
        "left_null":N,"left_null_zero":N.T*A},
        {"rank":A.rank(),"k":k},[("U","兩個已知輸入"),("W","對應的輸出"),
        ("A","標準矩陣"),("AU","代回兩個輸入"),("left_null","像平面的法向量"),("left_null_zero","法向量乘每一欄")])

def intersection(N1=((1,1,-1),),N2=((0,1,1),)):
    N1=M(N1);N2=M(N2);C=N1.col_join(N2);B=basis(C.nullspace(),C.cols)
    V=basis(N1.nullspace(),C.cols);W=basis(N2.nullspace(),C.cols)
    return packet("intersection",{"N1":N1,"N2":N2,"constraints":C,"V":V,"W":W,
        "basis":B,"both_zero":C*B},
        {"dim_V":V.cols,"dim_W":W.cols,"dim_intersection":B.cols},
        [("N1","V 的齊次限制"),("N2","W 的齊次限制"),("constraints","交集同時滿足兩組限制"),
         ("V","V 的基底"),("W","W 的基底"),("basis","交集的基底")])

def translate(direction=(1,0),shift=(0,1),parameters=(-2,-1,0,1,2)):
    d=M(direction);v=M(shift);t=M([list(parameters)])
    points=d*t;shifted=points+v*sp.ones(1,len(parameters))
    belongs=d.row_join(v).rank()==d.rank()
    return packet("translate",{"direction":d,"shift":v,"parameters":t,"points":points,
        "shifted_points":shifted,"normal":basis(d.T.nullspace(),2)},
        {"shift_in_W":belongs,"is_subspace":belongs},
        [("direction","W 的方向"),("shift","平移向量"),("points","W 上的點"),("shifted_points","平移後的點")],"translate")

def sets(normal=(1,1),point=(1,1),level=1):
    n=M([list(normal)]);x=M(point);c=sp.Rational(level)
    return packet("sets",{"normal":n,"point":x,"negative":-x,"value":n*x,
        "negative_value":-n*x,"affine_normal":M([[1,1,1]]),"affine_level":c,
        "affine_zero_residual":-c},
        {"point_in_halfspace":bool((n*x)[0]>=0),"negative_in_halfspace":bool((-n*x)[0]>=0),
         "affine_contains_zero":bool(c==0)},
        [("normal","半平面的係數"),("point","選定向量"),("value","代入不等式左邊"),
         ("negative","乘以 −1"),("negative_value","再代入"),("affine_zero_residual","零向量代入平面方程")],"halfspace")

def span(G=((1,2,3),(4,5,6),(7,8,9),(10,11,12)),coefficients=(2,-1,3)):
    G=M(G);c=M(coefficients);R,piv=G.rref();B=G[:,list(piv)]
    q=B.gauss_jordan_solve(G*c)[0]
    return packet("span",{"G":G,"RREF":R,"basis":B,"relations":basis(G.nullspace(),G.cols),
        "coefficients":c,"target":G*c,"basis_coordinates":q,"rebuilt":B*q},
        {"rank":G.rank(),"pivots":[i+1 for i in piv]},
        [("G","三個生成向量"),("RREF","主元位置"),("relations","欄之間的關係"),
         ("basis","主元欄形成的基底"),("basis_coordinates","目標在新基底的係數"),("target","組出的向量")])

def plane(normal=(1,-1,2),candidate=((1,-1),(1,1),(0,1)),target=(2,4,1)):
    N=M([list(normal)]);C=M(candidate);x=M(target);B=basis(N.nullspace(),N.cols)
    member=N*C==sp.zeros(N.rows,C.cols)
    matrices={"normal":N,"candidate":C,"membership":N*C,"gram":C.T*C,"target":x,
        "target_residual":N*x,"parameter_basis":B}
    in_span=C.row_join(x).rank()==C.rank()
    if in_span:
        c=C.gauss_jordan_solve(x)[0];matrices.update(coordinates=c,rebuilt=C*c)
    return packet("plane",matrices,
        {"dimension":B.cols,"candidate_rank":C.rank(),"all_vectors_in_plane":member,
         "is_basis":bool(member and C.rank()==B.cols),"target_in_span":in_span},
        [("normal","平面的方程係數"),("candidate","待檢查的兩支向量"),("membership","逐欄代回"),
         ("gram","基底的內積"),("target","給定向量"),("coordinates","在這組基底中的座標")])

def replace_basis(U=((1,0,1),(1,1,0),(0,1,1)),replacement=(1,1,1),old_coordinates=(2,-1,3)):
    U=M(U);a=M(replacement);c=M(old_coordinates);S=sp.eye(U.cols);S[:,0]=a;B=U*S;x=U*c
    matrices={"U":U,"replacement":a,"change":S,"B":B,"old_coordinates":c,"target":x,
        "relation":basis(B.nullspace(),B.cols),"det_change":S.det()}
    new_rank=B.rank();in_span=B.row_join(x).rank()==new_rank
    if new_rank==U.cols:
        d=S.inv()*c;matrices.update(new_coordinates=d,rebuilt=B*d,inverse_change=S.inv())
    return packet("replace_basis",matrices,
        {"old_rank":U.rank(),"new_rank":new_rank,"is_basis":new_rank==U.cols,"target_in_span":in_span},
        [("U","原基底"),("change","替換的係數矩陣"),("B","新向量組"),
         ("old_coordinates","原座標"),("new_coordinates","新座標"),("target","同一個向量")])

def nested_null(A=((1,2,-1,2,1),(-1,-2,1,2,3),(2,4,-3,2,0),(-3,-6,2,0,3))):
    A=M(A);R,piv=A.rref();B=basis(A.nullspace(),A.cols);K=basis(B.T.nullspace(),A.cols)
    rows=M.hstack(*[v.T for v in A.rowspace()]) if A.rank() else sp.zeros(A.cols,0)
    C=rows.gauss_jordan_solve(K)[0] if rows.cols else sp.zeros(0,K.cols)
    return packet("nested_null",{"A":A,"RREF":R,"B":B,"AB":A*B,"BT":B.T,"kernel_BT":K,
        "BT_kernel":B.T*K,"row_basis":rows,"coordinates_in_row_basis":C,"reconstructed_kernel":rows*C},
        {"rank_A":A.rank(),"nullity_A":B.cols,"rank_B":B.rank(),"nullity_BT":K.cols,
         "rank_join_row_and_kernel":rows.row_join(K).rank()},
        [("A","原題矩陣 A"),("RREF","A 的 RREF"),("B","Null A 的基底排成 B"),
         ("BT","Bᵀ"),("kernel_BT","Null Bᵀ 的一組基底"),("BT_kernel","逐欄代入得到零")])

def left_product(A=((1,0),(1,0)),P=((1,-1),(0,0)),witness=(1,0)):
    A=M(A);P=M(P);PA=P*A;x=M(witness);NA=basis(A.nullspace(),A.cols);NP=basis(PA.nullspace(),A.cols)
    return packet("left_product",{"A":A,"P":P,"PA":PA,"null_A":NA,"null_PA":NP,
        "PA_on_null_A":PA*NA,"witness":x,"Ax":A*x,"PAx":PA*x},
        {"rank_A":A.rank(),"rank_PA":PA.rank(),"nullity_A":NA.cols,"nullity_PA":NP.cols,
         "kernel_unchanged":NA.cols==NP.cols},
        [("A","原矩陣"),("P","左乘矩陣"),("PA","左乘的結果"),
         ("null_A","原來的核"),("null_PA","新的核"),("Ax","選定 x 的原輸出")])

def right_product(A=((1,0),(1,0)),Q=((1,1),(1,1))):
    A=M(A);Q=M(Q);AQ=A*Q;NA=basis(A.nullspace(),A.cols);NQ=basis(AQ.nullspace(),Q.cols)
    return packet("right_product",{"A":A,"Q":Q,"AQ":AQ,"null_A":NA,"null_AQ":NQ,
        "AQ_on_null_A":AQ*NA,"A_on_null_AQ":A*NQ,"Q_on_new_kernel":Q*NQ},
        {"old_in_new":AQ*NA==sp.zeros(A.rows,NA.cols),
         "new_in_old":A*NQ==sp.zeros(A.rows,NQ.cols),
         "rank_A":A.rank(),"rank_AQ":AQ.rank()},
        [("A","原矩陣 A"),("Q","先作用的 Q"),("AQ","合成 A Q"),
         ("null_A","原核的方向"),("null_AQ","新核的方向"),("AQ_on_null_A","原核代入新系統")],"right_kernel")

def determinant_2020(a=4,b=5,c=6,d=9):
    A=M([[0,0,0,a,b],[0,1,2,a,c],[1,2,3,a,b],[0,2,3,a,b],[2,4,6,2*a,d]])
    states=[A.copy()];ops=[];T=A.copy()
    T[4,:]=T[4,:]-2*T[2,:];states.append(T.copy());ops.append("R5 ← R5 − 2R3")
    T.row_swap(0,2);states.append(T.copy());ops.append("R1 ↔ R3")
    T[3,:]=T[3,:]-2*T[1,:];states.append(T.copy());ops.append("R4 ← R4 − 2R2")
    T.row_swap(2,3);states.append(T.copy());ops.append("R3 ↔ R4")
    matrices={f"state{i}":v for i,v in enumerate(states)}
    matrices.update(determinants=M([[v.det()] for v in states]),
        diagonal=M([T[i,i] for i in range(5)]),formula=-a*(d-2*b),
        source_typo_entry=T[2,4],det_A=A.det())
    return packet("determinant_2020",matrices,{"operations":ops,"swaps":2},
        [(f"state{i}",("原矩陣" if i==0 else ops[i-1])) for i in range(5)]+[("determinants","每一步的行列式")])

def determinant_ones(n=5,first=1,diagonal=2):
    A=sp.ones(n,n)
    for i in range(n):A[i,i]=first if i==0 else diagonal
    T=A.copy();states=[A.copy()]
    for i in range(1,n):T[i,:]=T[i,:]-T[0,:];states.append(T.copy())
    d=sp.Rational(diagonal);a=sp.Rational(first)
    formula=(d-1)**(n-2)*(a*(d+n-2)-(n-1)) if n>=2 else a
    return packet("determinant_ones",{"A":A,"after_subtraction":T,
        "diagonal":M([T[i,i] for i in range(n)]),"det_A":A.det(),"general_formula":formula},
        {"n":n,"first":str(a),"diagonal":str(d),"upper_triangular":bool(T.is_upper),
         "triangular_family":bool(a==1)},
        [("A","原矩陣"),("after_subtraction","其餘各列減第一列"),("det_A","行列式"),("general_formula","公式的代入值")])

def signed_permutations(A=((1,2,3),(0,4,5),(1,0,6))):
    A=M(A);n=A.rows;terms=[];invterms=[];signs=[];perms=[];invperms=[]
    for q in permutations(range(n)):
        inv=tuple(q.index(i) for i in range(n))
        inversions=sum(q[i]>q[j] for i in range(n) for j in range(i+1,n))
        sign=(-1)**inversions
        perms.append([i+1 for i in q]);invperms.append([i+1 for i in inv]);signs.append(sign)
        terms.append(sign*sp.prod(A[i,q[i]] for i in range(n)))
        invterms.append(sign*sp.prod(A.T[j,inv[j]] for j in range(n)))
    return packet("signed_permutations",{"A":A,"AT":A.T,"permutations":M(perms),
        "inverse_permutations":M(invperms),"signs":M(signs),"terms_A":M(terms),"terms_AT":M(invterms),
        "differences":M(terms)-M(invterms),"determinants":M([[A.det(),A.T.det(),sum(terms),sum(invterms)]])},
        {"n":n,"permutation_terms":len(terms)},
        [("A","原矩陣"),("AT","轉置"),("terms_A","原矩陣的帶符號各項"),
         ("terms_AT","逆排列對應的各項"),("differences","逐項相減"),("determinants","det A、det Aᵀ、兩個總和")])

def multilinearity(A=((1,2),(3,4)),B=((2,0),(1,3))):
    A=M(A);B=M(B);row0=M.vstack(A[0,:],B[1,:]);row1=M.vstack(B[0,:],A[1,:])
    return packet("multilinearity",{"A":A,"B":B,"sum":A+B,"mixed_AB":row0,"mixed_BA":row1,
        "four_terms":M([[A.det(),row0.det(),row1.det(),B.det()]]),
        "det_sum":(A+B).det(),"sum_det":A.det()+B.det(),
        "cross_terms":row0.det()+row1.det()},
        {"difference":str((A+B).det()-A.det()-B.det())},
        [("A","A"),("B","B"),("sum","A+B"),("four_terms","逐列展開的四項"),
         ("det_sum","det(A+B)"),("cross_terms","兩個交叉項的總和")])

FUNCTIONS={f.__name__:f for f in [prescribed,intersection,translate,sets,span,plane,
 replace_basis,nested_null,left_product,right_product,determinant_2020,determinant_ones,
 signed_permutations,multilinearity]}

def main_cases():
    return {
      "prescribed-video":prescribed(),"prescribed-print":prescribed(1),
      "intersection":intersection(),"translate-off":translate(),"translate-on":translate(shift=(2,0)),
      "sets":sets(),"span":span(),"plane":plane(),"replace":replace_basis(),
      "replace-singular":replace_basis(replacement=(0,1,1)),"nested":nested_null(),
      "left-lost":left_product(),"left-kept":left_product(P=((1,0),(0,0))),
      "right":right_product(),"det-2020":determinant_2020(),"det-ones":determinant_ones(),
      "permutations":signed_permutations(),"multilinearity":multilinearity()}

def save_cases(cases,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    totals={"cases":len(cases),"arrays":sum(len(p["exact"]) for p in cases.values()),
      "values":sum(r*c for p in cases.values() for r,c in p["shapes"].values())}
    (out/"calculations.json").write_text(json.dumps(cases,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (out/"counts.json").write_text(json.dumps(totals,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return totals

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--out",default="experiments/output/la-midterm-review2022/main")
    args=ap.parse_args();cases=main_cases();print(json.dumps(save_cases(cases,args.out),ensure_ascii=False))
