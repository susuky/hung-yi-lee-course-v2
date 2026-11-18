"""Editable exact-integer experiments accompanying Lee's 2022 AlphaTensor lecture.

Official factor data: Fawzi et al., Nature 610, 47-53 (2022),
https://github.com/google-deepmind/alphatensor (factor data CC-BY-4.0).
This module presents lecture calculations and executes the published factors.
"""
from pathlib import Path
import argparse
import json
import math
import numpy as np

LESSON = "alphatensor-matrix-multiplication-2022"
FACTOR_DATA = globals().get("FACTOR_DATA")

def clean(x):
    if isinstance(x, dict): return {str(k): clean(v) for k,v in x.items()}
    if isinstance(x, (list,tuple)): return [clean(v) for v in x]
    if isinstance(x, np.ndarray): return clean(x.tolist())
    if isinstance(x, np.generic): return x.item()
    return x

def integers(x, ndim=2):
    a=np.asarray(x)
    if a.ndim!=ndim or not a.size:
        raise ValueError(f"Use a nonempty {ndim}-dimensional array.")
    b=np.asarray(x,dtype=np.int64)
    if not np.array_equal(a,b):
        raise ValueError("Use integer entries for these exact-arithmetic experiments.")
    return b

def pair(A,B):
    a,b=integers(A),integers(B)
    if a.shape[1]!=b.shape[0]: raise ValueError("A's columns must match B's rows.")
    return a,b

def packet(kind, arrays, facts, settings):
    return {"kind":kind,"arrays":{k:np.asarray(v) for k,v in arrays.items()},
            "facts":clean(facts),"settings":clean(settings)}

def factors(name):
    global FACTOR_DATA
    if FACTOR_DATA is None:
        FACTOR_DATA=json.loads((Path(__file__).parent/"data/alphatensor2022_factors.json").read_text(encoding="utf-8"))
    item=FACTOR_DATA["algorithms"][name]
    return tuple(np.asarray(item[k],dtype=np.int64) for k in ["U","V","W"]),tuple(item["dimensions"]),item["field"]

def multiplication_tensor(m,n,p, transposed=False):
    t=np.zeros((m*n,n*p,m*p),dtype=np.int64)
    for i in range(m):
        for j in range(n):
            for k in range(p):
                t[i*n+j,j*p+k,k*m+i if transposed else i*p+k]=1
    return t

def lecture_factors():
    u=np.array([[1,0,1,0,1,0,1],[0,0,1,1,0,0,0],
                [0,0,0,0,0,1,-1],[1,1,0,-1,0,1,0]],dtype=np.int64)
    v=np.array([[1,-1,0,0,0,1,1],[0,0,0,0,1,0,1],
                [0,1,0,1,0,0,0],[1,0,1,1,-1,0,0]],dtype=np.int64)
    w=np.array([[1,1,-1,1,0,0,0],[0,0,1,0,1,0,0],
                [0,1,0,0,0,1,0],[1,0,0,0,1,-1,-1]],dtype=np.int64)
    return u,v,w

def standard_factors(m=2,n=2,p=2):
    u=np.zeros((m*n,m*n*p),dtype=np.int64)
    v=np.zeros((n*p,m*n*p),dtype=np.int64)
    w=np.zeros((m*p,m*n*p),dtype=np.int64)
    r=0
    for i in range(m):
        for k in range(p):
            for j in range(n):
                u[i*n+j,r]=1;v[j*p+k,r]=1;w[i*p+k,r]=1;r+=1
    return u,v,w

def direct_factors(name):
    if name=="lecture":return lecture_factors(),(2,2,2),"real"
    if name=="standard":return standard_factors(),(2,2,2),"real"
    (u,v,w),(m,n,p),field=factors(name)
    wd=w.reshape(p,m,w.shape[1]).transpose(1,0,2).reshape(m*p,w.shape[1])
    return (u,v,wd),(m,n,p),field

def naive_case(A,B):
    a,b=pair(A,B);m,n=a.shape;p=b.shape[1]
    terms=np.einsum("ij,jk->ikj",a,b)
    c=terms.sum(axis=2)
    return packet("naive",{"A":a,"B":b,"terms":terms.reshape(m*p,n),"C":c},
        {"dimensions":[m,n,p],"multiplications":m*n*p,"additions":m*p*(n-1)},locals_settings(A=A,B=B))

def locals_settings(**kw):return clean(kw)

def strassen_case(A,B):
    a,b=pair(A,B)
    if a.shape!=(2,2) or b.shape!=(2,2):raise ValueError("Use two 2 by 2 matrices.")
    u,v,w=lecture_factors();left=u.T@a.ravel();right=v.T@b.ravel();h=left*right
    contributions=w*h
    c=contributions.sum(axis=1).reshape(2,2)
    return packet("strassen",{"A":a,"B":b,"U":u,"V":v,"W":w,"left":left,
        "right":right,"h":h,"contributions":contributions,"C":c,"direct":a@b},
        {"multiplications":7,"input_additions":10,"output_additions":8,
         "equals_direct":bool(np.array_equal(c,a@b))},locals_settings(A=A,B=B))

def output_coefficients_case(output=0):
    output=int(output)
    if not 0<=output<4:raise ValueError("OUTPUT is 0,1,2,or 3 for c11,c12,c21,c22.")
    u,v,w=lecture_factors()
    terms=np.stack([w[output,r]*np.outer(u[:,r],v[:,r]) for r in range(7)])
    goal=multiplication_tensor(2,2,2)[:,:,output]
    total=terms.sum(axis=0)
    return packet("output_coefficients",{"U":u,"V":v,"W_row":w[output],
        "terms":terms,"target":goal,"sum":total,"difference":total-goal},
        {"output":output,"row":output//2,"column":output%2,
         "equals_target":bool(np.array_equal(total,goal))},locals_settings(output=output))

def action_case(term=0):
    term=int(term);u,v,w=lecture_factors()
    if not 0<=term<7:raise ValueError("TERM is from 0 to 6.")
    t=np.einsum("i,j,k->ijk",u[:,term],v[:,term],w[:,term])
    return packet("action",{"u":u[:,term],"v":v[:,term],"w":w[:,term],
        "outer_uv":np.outer(u[:,term],v[:,term]),"tensor":t},
        {"term":term,"term_name":f"h{term+1}","nonzero_coefficients":int(np.count_nonzero(t))},
        locals_settings(term=term))

def residual_case(algorithm="lecture",steps=None):
    (u,v,w),(m,n,p),field=direct_factors(algorithm);rank=u.shape[1]
    steps=rank if steps is None else int(steps)
    if not 0<=steps<=rank:raise ValueError("STEPS must lie between 0 and the available number of terms.")
    goal=multiplication_tensor(m,n,p);res=goal.copy()
    supports=[int(np.count_nonzero(res))];l1=[int(np.abs(res).sum())]
    selected={0,1,2,steps};snapshots={"residual_000":res.copy()}
    for r in range(steps):
        res=res-np.einsum("i,j,k->ijk",u[:,r],v[:,r],w[:,r])
        if field=="GF2":res%=2
        supports.append(int(np.count_nonzero(res)));l1.append(int(np.abs(res).sum()))
        if r+1 in selected:snapshots[f"residual_{r+1:03d}"]=res.copy()
    return packet("residual",{"target":goal,"residual":res,"support":supports,
        "l1":l1,"steps":np.arange(steps+1),"return":-np.arange(steps+1),**snapshots},
        {"algorithm":algorithm,"dimensions":[m,n,p],"field":field,"available_terms":rank,
         "steps":steps,"finished":bool(np.count_nonzero(res)==0),"total_reward":-steps},
        locals_settings(algorithm=algorithm,steps=steps))

def misroute_case(A,B,repair=True):
    a,b=pair(A,B)
    if a.shape!=(2,2) or b.shape!=(2,2):raise ValueError("Use two 2 by 2 matrices.")
    u,v,w=standard_factors()
    wrong_u=np.array([1,0,0,0],dtype=np.int64)
    wrong_v=np.array([0,1,0,0],dtype=np.int64)
    wrong_w=np.array([0,0,1,0],dtype=np.int64)
    actions=[(u[:,0],v[:,0],w[:,0]),(wrong_u,wrong_v,wrong_w)]
    if repair:
        actions.append((wrong_u,wrong_v,-wrong_w))
        actions.extend((u[:,r],v[:,r],w[:,r]) for r in range(1,8))
    residual=multiplication_tensor(2,2,2);c=np.zeros(4,dtype=np.int64)
    supports=[int(np.count_nonzero(residual))];outputs=[c.reshape(2,2).copy()];hs=[]
    snapshots={"residual_00":residual.copy()}
    for r,(ur,vr,wr) in enumerate(actions,1):
        h=int(ur@a.ravel())*int(vr@b.ravel());hs.append(h);c=c+wr*h
        residual=residual-np.einsum("i,j,k->ijk",ur,vr,wr)
        supports.append(int(np.count_nonzero(residual)));outputs.append(c.reshape(2,2).copy())
        if r in (1,2,3,len(actions)):snapshots[f"residual_{r:02d}"]=residual.copy()
    return packet("misroute",{"A":a,"B":b,"C":c.reshape(2,2),"direct":a@b,
        "outputs":outputs,"h":hs,"support":supports,"residual":residual,**snapshots},
        {"repair":bool(repair),"steps":len(actions),"finished":bool(np.count_nonzero(residual)==0),
         "numeric_output_equal":bool(np.array_equal(c.reshape(2,2),a@b)),
         "second_term_destination":"c21","second_term_inputs":"a11*b12"},
        locals_settings(A=A,B=B,repair=bool(repair)))

def sign_error_case(A,B,term=6):
    p=strassen_case(A,B);a,b=p["arrays"]["A"],p["arrays"]["B"]
    u,v,w=lecture_factors();term=int(term)
    if not 0<=term<7:raise ValueError("TERM is from 0 to 6.")
    changed=w.copy();changed[:,term]*=-1;h=p["arrays"]["h"]
    bad=(changed@h).reshape(2,2);target=multiplication_tensor(2,2,2)
    obtained=np.einsum("ir,jr,kr->ijk",u,v,changed);difference=obtained-target
    witness=np.argwhere(difference!=0)[0]
    ia,ib,_=map(int,witness);ea=np.zeros(4,dtype=np.int64);eb=ea.copy();ea[ia]=1;eb[ib]=1
    wh=(u.T@ea)*(v.T@eb);wc=(changed@wh).reshape(2,2)
    return packet("sign_error",{"A":a,"B":b,"W":w,"changed_W":changed,"h":h,
        "direct":a@b,"candidate":bad,"numeric_difference":bad-a@b,"coefficient_difference":difference,
        "witness_A":ea.reshape(2,2),"witness_B":eb.reshape(2,2),
        "witness_candidate":wc,"witness_direct":ea.reshape(2,2)@eb.reshape(2,2)},
        {"term":term,"input_h":int(h[term]),"numeric_output_equal":bool(np.array_equal(bad,a@b)),
         "incorrect_tensor_entries":int(np.count_nonzero(difference)),
         "witness_indices":[int(x) for x in witness]},
        locals_settings(A=A,B=B,term=term))

def official_case(algorithm,A,B,modular=None):
    (u,v,w),(m,n,p),field=factors(algorithm);a,b=pair(A,B)
    if a.shape!=(m,n) or b.shape!=(n,p):raise ValueError("Use the matrix dimensions named by the selected factorization.")
    modular=(field=="GF2") if modular is None else bool(modular)
    left=u.T@a.ravel();right=v.T@b.ravel()
    if modular:left%=2;right%=2
    h=left*right
    if modular:h%=2
    flat=w@h
    if modular:flat%=2
    c=flat.reshape(p,m).T;direct=a@b
    if modular:direct%=2
    return packet("official",{"A":a,"B":b,"U":u,"V":v,"W_transposed":w,
        "left":left,"right":right,"h":h,"flat_transposed":flat,
        "C":c,"direct":direct,"difference":c-direct},
        {"algorithm":algorithm,"source_field":field,"modular":modular,"dimensions":[m,n,p],
         "multiplications":u.shape[1],"naive_multiplications":m*n*p,
         "equals_direct":bool(np.array_equal(c,direct))},locals_settings(algorithm=algorithm,A=A,B=B,modular=modular))

def tensor_identity_case(algorithm="real_4x5x5"):
    (u,v,w),(m,n,p),field=factors(algorithm)
    target=multiplication_tensor(m,n,p,True);obtained=np.einsum("ir,jr,kr->ijk",u,v,w,dtype=np.int64)
    ordinary_difference=obtained-target
    compared=obtained%2 if field=="GF2" else obtained
    difference=compared-target
    return packet("tensor_identity",{"target":target,"ordinary_reconstruction":obtained,
        "field_reconstruction":compared,"difference":difference,"ordinary_difference":ordinary_difference},
        {"algorithm":algorithm,"dimensions":[m,n,p],"field":field,"multiplications":u.shape[1],
         "entries":target.size,"target_nonzero":int(np.count_nonzero(target)),
         "field_nonzero_difference":int(np.count_nonzero(difference)),
         "ordinary_nonzero_difference":int(np.count_nonzero(ordinary_difference))},
        locals_settings(algorithm=algorithm))

def output_order_case(algorithm="real_4x5x5",seed=88):
    (u,v,w),(m,n,p),field=factors(algorithm);rng=np.random.default_rng(int(seed))
    a=rng.integers(-2,3,size=(m,n));b=rng.integers(-2,3,size=(n,p))
    if field=="GF2":a%=2;b%=2
    h=(u.T@a.ravel())*(v.T@b.ravel());flat=w@h
    if field=="GF2":flat%=2
    transposed=flat.reshape(p,m);correct=transposed.T;wrong=flat.reshape(m,p)
    direct=a@b
    if field=="GF2":direct%=2
    return packet("output_order",{"A":a,"B":b,"flat":flat,"transposed":transposed,
        "correct":correct,"wrong_reshape":wrong,"direct":direct},
        {"algorithm":algorithm,"dimensions":[m,n,p],"field":field,
         "wrong_reshape_equal_for_this_input":bool(np.array_equal(wrong,direct))},
        locals_settings(algorithm=algorithm,seed=int(seed)))

def contribution_case(algorithm="real_4x5x5",term=0,seed=88):
    (u,v,w),(m,n,p),field=factors(algorithm);term=int(term)
    if not 0<=term<u.shape[1]:raise ValueError("TERM must select an existing factor column.")
    rng=np.random.default_rng(int(seed));a=rng.integers(-2,3,size=(m,n));b=rng.integers(-2,3,size=(n,p))
    if field=="GF2":a%=2;b%=2
    left=int(u[:,term]@a.ravel());right=int(v[:,term]@b.ravel())
    if field=="GF2":left%=2;right%=2
    h=left*right
    if field=="GF2":h%=2
    part=(w[:,term]*h).reshape(p,m).T;direct=a@b
    if field=="GF2":part%=2;direct%=2
    remainder=direct-part
    if field=="GF2":remainder%=2
    return packet("contribution",{"A":a,"B":b,"u_matrix":u[:,term].reshape(m,n),
        "v_matrix":v[:,term].reshape(n,p),"w_matrix":w[:,term].reshape(p,m).T,
        "contribution":part,"remainder":remainder,"direct":direct,
        "scalars":[left,right,h]},
        {"algorithm":algorithm,"term":term,"field":field,"left":left,"right":right,"h":h,
         "destinations":int(np.count_nonzero(w[:,term]))},locals_settings(algorithm=algorithm,term=term,seed=int(seed)))

def gf2_case(A,B):
    a,b=pair(A,B);a%=2;b%=2
    ordinary=a@b;binary=ordinary%2
    table=np.array([[x,y,x+y,(x+y)%2,x*y] for x in [0,1] for y in [0,1]],dtype=np.int64)
    return packet("gf2",{"A":a,"B":b,"ordinary":ordinary,"mod2":binary,"operation_table":table},
        {"dimensions":[a.shape[0],a.shape[1],b.shape[1]]},locals_settings(A=A,B=B))

def gf2_witness_case(a_index=0,b_index=0):
    (u,v,w),(m,n,p),field=factors("f2_4x4")
    ai,bi=int(a_index),int(b_index)
    if not 0<=ai<16 or not 0<=bi<16:raise ValueError("Indices are 0 through 15 in row-major order.")
    a=np.zeros(16,dtype=np.int64);b=a.copy();a[ai]=1;b[bi]=1
    h=(u.T@a)*(v.T@b);ordinary=(w@h).reshape(p,m).T;direct=a.reshape(m,n)@b.reshape(n,p)
    return packet("gf2_witness",{"A":a.reshape(m,n),"B":b.reshape(n,p),
        "ordinary_factor_output":ordinary,"ordinary_product":direct,"mod2_factor_output":ordinary%2,
        "mod2_product":direct%2,"ordinary_difference":ordinary-direct},
        {"a_index":ai,"b_index":bi,"ordinary_equal_for_this_pair":bool(np.array_equal(ordinary,direct)),
         "mod2_equal":bool(np.array_equal(ordinary%2,direct%2))},locals_settings(a_index=ai,b_index=bi))

def _recursive(a,b,leaf_size):
    n=a.shape[0]
    if n==leaf_size:return a@b,n**3,n*n*(n-1)
    s=n//2;a11,a12,a21,a22=a[:s,:s],a[:s,s:],a[s:,:s],a[s:,s:]
    b11,b12,b21,b22=b[:s,:s],b[:s,s:],b[s:,:s],b[s:,s:]
    pairs=[(a11+a22,b11+b22),(a22,b21-b11),(a11+a12,b22),
           (a12-a22,b21+b22),(a11,b12-b22),(a21+a22,b11),
           (a11-a21,b11+b12)]
    records=[_recursive(x,y,leaf_size) for x,y in pairs]
    h=[r[0] for r in records]
    result=np.block([[h[0]+h[1]-h[2]+h[3],h[4]+h[2]],
                     [h[5]+h[1],h[4]+h[0]-h[5]-h[6]]])
    return result,sum(r[1] for r in records),18*s*s+sum(r[2] for r in records)

def recursion_case(A,B,leaf_size=1):
    a,b=pair(A,B);n=a.shape[0];leaf=int(leaf_size)
    if a.shape!=(n,n) or b.shape!=(n,n) or n&(n-1):
        raise ValueError("Use two square matrices with a power-of-two side length.")
    if leaf<1 or leaf>n or leaf&(leaf-1):raise ValueError("LEAF_SIZE must be a power of two dividing the side length.")
    c,mult,adds=_recursive(a,b,leaf);levels=int(math.log2(n//leaf))
    tree=np.array([[d,7**d,n//2**d] for d in range(levels+1)],dtype=np.int64)
    return packet("recursion",{"A":a,"B":b,"C":c,"direct":a@b,"tree":tree},
        {"side":n,"leaf_size":leaf,"levels":levels,"multiplications":mult,"additions":adds,
         "naive_multiplications":n**3,"naive_additions":n*n*(n-1),"equals_direct":bool(np.array_equal(c,a@b))},
        locals_settings(A=A,B=B,leaf_size=leaf))

def padded_case(A,B,leaf_size=1):
    a,b=pair(A,B);m,n=a.shape;p=b.shape[1]
    side=1<<(max(m,n,p)-1).bit_length();leaf=int(leaf_size)
    if leaf<1 or leaf>side or leaf&(leaf-1):raise ValueError("LEAF_SIZE must be a power of two up to the padded side.")
    ap=np.zeros((side,side),dtype=np.int64);bp=ap.copy();ap[:m,:n]=a;bp[:n,:p]=b
    padded,mult,adds=_recursive(ap,bp,leaf);c=padded[:m,:p]
    return packet("padded",{"A":a,"B":b,"padded_A":ap,"padded_B":bp,"padded_C":padded,
        "C":c,"direct":a@b},
        {"dimensions":[m,n,p],"padded_side":side,"leaf_size":leaf,
         "multiplications":mult,"additions":adds,"naive_multiplications":m*n*p,
         "equals_direct":bool(np.array_equal(c,a@b))},locals_settings(A=A,B=B,leaf_size=leaf))

def block_case(algorithm="real_4x5x5",block_size=2,seed=88):
    (u,v,w),(m,n,p),field=direct_factors(algorithm);s=int(block_size)
    if not 1<=s<=4:raise ValueError("Use BLOCK_SIZE between 1 and 4 for the displayed block experiment.")
    rng=np.random.default_rng(int(seed));a=rng.integers(-2,3,size=(m*s,n*s));b=rng.integers(-2,3,size=(n*s,p*s))
    if field=="GF2":a%=2;b%=2
    ablocks=a.reshape(m,s,n,s).transpose(0,2,1,3).reshape(m*n,s*s)
    bblocks=b.reshape(n,s,p,s).transpose(0,2,1,3).reshape(n*p,s*s)
    left=(u.T@ablocks).reshape(-1,s,s);right=(v.T@bblocks).reshape(-1,s,s)
    if field=="GF2":left%=2;right%=2
    h=left@right
    if field=="GF2":h%=2
    out=(w@h.reshape(-1,s*s)).reshape(m,p,s,s)
    if field=="GF2":out%=2
    c=out.transpose(0,2,1,3).reshape(m*s,p*s);direct=a@b
    if field=="GF2":direct%=2
    return packet("block",{"A":a,"B":b,"C":c,"direct":direct,"first_left":left[0],
        "first_right":right[0],"first_h":h[0],"block_products":h},
        {"algorithm":algorithm,"field":field,"block_size":s,"block_multiplications":u.shape[1],
         "scalar_multiplications":int(u.shape[1]*s**3),"naive_scalar_multiplications":int(m*n*p*s**3),
         "equals_direct":bool(np.array_equal(c,direct))},locals_settings(algorithm=algorithm,block_size=s,seed=int(seed)))

def cost_case(levels=4,multiplication_cost=10.0,addition_cost=1.0):
    levels=int(levels);cm=float(multiplication_cost);ca=float(addition_cost)
    if not 0<=levels<=10 or cm<0 or ca<0:raise ValueError("Use 0 to 10 levels and nonnegative operation costs.")
    rows=[]
    for d in range(levels+1):
        n=2**d;nm=n**3;na=n*n*(n-1);sm=7**d;sa=6*(7**d-4**d)
        rows.append([d,n,nm,na,sm,sa])
    counts=np.asarray(rows,dtype=np.int64)
    costs=np.column_stack([counts[:,2]*cm+counts[:,3]*ca,counts[:,4]*cm+counts[:,5]*ca])
    return packet("cost",{"counts":counts,"costs":costs},
        {"levels":levels,"multiplication_cost":cm,"addition_cost":ca,
         "cost_interpretation":"user-chosen abstract cost per arithmetic operation",
         "one_level_strassen_cheaper":7*cm+18*ca<8*cm+4*ca},
        locals_settings(levels=levels,multiplication_cost=cm,addition_cost=ca))

def growth_case(levels=4):
    levels=int(levels)
    if not 0<=levels<=8:raise ValueError("Use 0 through 8 levels.")
    powers=np.arange(levels+1,dtype=np.int64);side=4**powers
    table=np.column_stack([powers,side,64**powers,49**powers,47**powers])
    return packet("growth",{"table":table},
        {"levels":levels,"strassen_exponent":math.log(7,2),"gf2_exponent":math.log(47,4),
         "fields":["ordinary or GF2","ordinary or GF2","GF2"]},locals_settings(levels=levels))

def batch_case(W,X,bias):
    w,x=pair(W,X);b=integers(bias,1)
    if len(b)!=w.shape[0]:raise ValueError("One bias value is needed per output row.")
    wx=w@x;y=wx+b[:,None]
    separate=np.column_stack([w@x[:,j]+b for j in range(x.shape[1])])
    return packet("batch",{"W":w,"X":x,"bias":b,"WX":wx,"Y":y,"separate":separate},
        {"input_features":w.shape[1],"outputs":w.shape[0],"batch_size":x.shape[1],
         "multiplications":w.shape[0]*w.shape[1]*x.shape[1],"same_columns":bool(np.array_equal(y,separate))},
        locals_settings(W=W,X=X,bias=bias))

def bilinear_case(A1,A2,B1,B2):
    a1,b1=pair(A1,B1);a2,b2=pair(A2,B2)
    if a1.shape!=a2.shape or b1.shape!=b2.shape:raise ValueError("Use matching shapes within each input pair.")
    parts=np.stack([a1@b1,a1@b2,a2@b1,a2@b2])
    together=(a1+a2)@(b1+b2);diagonal=parts[0]+parts[3]
    return packet("bilinear",{"A1":a1,"A2":a2,"B1":b1,"B2":b2,"four_terms":parts,
        "together":together,"separate_pair_sum":diagonal,"cross_terms":parts[1]+parts[2],
        "fixed_B_left":(a1+a2)@b1,"fixed_B_right":a1@b1+a2@b1},
        {"joint_additivity_for_this_pair":bool(np.array_equal(together,diagonal))},
        locals_settings(A1=A1,A2=A2,B1=B1,B2=B2))

def action_count_case(m=2,n=2,p=2,alphabet_size=3):
    m,n,p,s=map(int,(m,n,p,alphabet_size))
    if min(m,n,p)<1 or max(m,n,p)>5 or s not in (2,3):
        raise ValueError("Use dimensions from 1 to 5 and an alphabet of 2 or 3 values including zero.")
    lengths=[m*n,n*p,m*p];choices=[s**k-1 for k in lengths];total=math.prod(choices)
    return packet("action_count",{"lengths":lengths,"nonzero_vector_choices":choices},
        {"dimensions":[m,n,p],"alphabet_size":s,"raw_nonzero_triples":str(total),
         "log10_raw_nonzero_triples":math.log10(total),
         "count_meaning":"ordered triples of nonzero coefficient vectors; repeated tensor actions are counted"},
        locals_settings(m=m,n=n,p=p,alphabet_size=s))

def reward_case(steps=(76,80,100),times=(1.4,1.0,1.2),weight=10.0):
    steps=integers(steps,1);times=np.asarray(times,dtype=float);weight=float(weight)
    if times.shape!=steps.shape or np.any(times<0) or np.any(steps<0) or weight<0:
        raise ValueError("Use matching nonnegative step counts, example times, and a nonnegative weight.")
    reward=-steps-weight*times
    return packet("reward",{"steps":steps,"example_times":times,"reward":reward},
        {"weight":weight,"best_indices":np.flatnonzero(reward==reward.max()).tolist(),
         "time_source":"editable example values, not a hardware benchmark"},
        locals_settings(steps=steps,times=times,weight=weight))

RUNNERS={"naive":naive_case,"strassen":strassen_case,"output_coefficients":output_coefficients_case,
 "action":action_case,"residual":residual_case,"misroute":misroute_case,"sign_error":sign_error_case,
 "official":official_case,"tensor_identity":tensor_identity_case,"output_order":output_order_case,
 "contribution":contribution_case,"gf2":gf2_case,"gf2_witness":gf2_witness_case,
 "recursion":recursion_case,"padded":padded_case,"block":block_case,"cost":cost_case,"growth":growth_case,
 "batch":batch_case,"bilinear":bilinear_case,"action_count":action_count_case,"reward":reward_case}

def run(kind,**settings):return RUNNERS[kind](**settings)

def save(cases,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);arrays={};records={};values=0
    for name,p in cases.items():
        saved={}
        for key,a in p["arrays"].items():
            a=np.asarray(a);array_key=f"{name}__{key}"
            arrays[array_key]=a;values+=a.size
            saved[key]={"shape":list(a.shape),"dtype":str(a.dtype),"data":clean(a),
                        "array":array_key}
        records[name]={"kind":p["kind"],"settings":clean(p["settings"]),"facts":clean(p["facts"]),"arrays":saved}
    counts={"cases":len(cases),"arrays":len(arrays),"values":values}
    np.savez_compressed(out/"arrays.npz",**arrays)
    (out/"results.json").write_text(json.dumps({"lesson":LESSON,"cases":records,"counts":counts},ensure_ascii=False,indent=2),encoding="utf-8")
    (out/"counts.json").write_text(json.dumps(counts,ensure_ascii=False,indent=2),encoding="utf-8")
    return counts

def main_cases(seed=88):
    rng=np.random.default_rng(int(seed));a=[[1,2],[3,4]];b=[[5,6],[7,8]]
    a4=rng.integers(-2,3,(4,4)).tolist();b4=rng.integers(-2,3,(4,4)).tolist()
    a45=rng.integers(-2,3,(4,5)).tolist();b55=rng.integers(-2,3,(5,5)).tolist()
    bitsA=[[1,1,0,1],[0,1,1,0],[1,0,1,1],[0,0,1,1]]
    bitsB=[[1,0,1,1],[1,1,0,0],[0,1,1,0],[1,0,0,1]]
    c={
      "naive":naive_case(a,b),"strassen":strassen_case(a,b),
      **{f"coefficient_c{k}":output_coefficients_case(k) for k in range(4)},
      "one_action":action_case(0),"sharing_action":action_case(5),
      "standard_path":residual_case("standard",8),"strassen_path":residual_case("lecture",7),
      "strassen_first":residual_case("lecture",1),"wrong_route":misroute_case(a,b,False),
      "repaired_route":misroute_case(a,b,True),"wrong_sign":sign_error_case(a,b,6),
      "wrong_sign_zero_input":sign_error_case([[0,0],[0,0]],b,6),
      "recursive4":recursion_case(a4,b4,1),"recursive4_cutoff2":recursion_case(a4,b4,2),
      "padded3":padded_case([[1,2,3],[0,-1,2],[2,1,0]],[[2,0,1],[1,-1,0],[0,2,1]],1),
      "cost":cost_case(6,10,1),"cost_expensive_multiply":cost_case(6,20,1),
      "growth":growth_case(4),
      "bilinear":bilinear_case([[1,0],[0,1]],[[0,1],[1,0]],[[1,2],[0,1]],[[2,0],[1,1]]),
      "batch":batch_case([[1,2,-1],[0,1,3]],[[1,0,2],[2,1,-1],[0,3,1]],[1,-2]),
      "official76":official_case("real_4x5x5",a45,b55),
      "official76_identity":tensor_identity_case("real_4x5x5"),
      "official76_term":contribution_case("real_4x5x5",0,seed),
      "output_order":output_order_case("real_4x5x5",seed),
      "official76_blocks":block_case("real_4x5x5",2,seed),
      "binary_basics":gf2_case([[1,1],[1,0]],[[1,1],[1,0]]),
      "official47":official_case("f2_4x4",bitsA,bitsB,True),
      "official47_identity":tensor_identity_case("f2_4x4"),
      "official47_witness":gf2_witness_case(0,0),
      "official47_blocks":block_case("f2_4x4",2,seed),
      "action_choices_small":action_count_case(2,2,2,3),
      "action_choices_large":action_count_case(4,5,5,3),
      "reward_steps":reward_case([76,80,100],[1.4,1.0,1.2],0),
      "reward_runtime":reward_case([76,80,100],[1.4,1.0,1.2],20),
    }
    return c

def author_checks(cases):
    checks=[]
    for name,p in cases.items():
        a,f=p["arrays"],p["facts"];kind=p["kind"]
        if kind in ("naive","strassen","recursion","padded","block"):
            aa,bb=a["A"],a["B"];direct=aa@bb
            if kind=="block" and f["field"]=="GF2":direct%=2
            assert np.array_equal(a["C"],direct),name;checks.append(name)
        elif kind=="output_coefficients":
            assert np.count_nonzero(a["difference"])==0,name;checks.append(name)
        elif kind=="tensor_identity":
            assert f["field_nonzero_difference"]==0,name;checks.append(name)
        elif kind=="official":
            if f["source_field"]=="real" or f["modular"]:assert f["equals_direct"],name
            checks.append(name)
        elif kind=="residual" and f["steps"]==f["available_terms"]:
            assert f["finished"],name;checks.append(name)
        elif kind=="misroute" and f["repair"]:
            assert f["finished"] and f["numeric_output_equal"],name;checks.append(name)
        elif kind=="batch":
            assert f["same_columns"],name;checks.append(name)
        elif kind=="bilinear":
            assert np.array_equal(a["together"],a["four_terms"].sum(axis=0)),name;checks.append(name)
        elif kind=="gf2_witness":
            assert f["mod2_equal"],name;checks.append(name)
        elif kind=="sign_error":
            assert f["incorrect_tensor_entries"]>0,name
            assert not np.array_equal(a["witness_candidate"],a["witness_direct"]),name;checks.append(name)
    return checks

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--seed",type=int,default=88)
    ap.add_argument("--out",default="experiments/output/"+LESSON+"/main")
    args=ap.parse_args();cases=main_cases(args.seed);checks=author_checks(cases);counts=save(cases,args.out)
    print(json.dumps({"status":"passed","seed":args.seed,"out":args.out,"counts":counts,
       "case_checks":checks},ensure_ascii=False))
