"""原課三個線性映射例子：Fraction 精確計算、逐步列運算與換座標。
python experiments/linear_function_coordinate2016.py --seed 44 --out experiments/output/linear-function-coordinate-2016/main
"""
from __future__ import annotations
import argparse, json, itertools
from pathlib import Path
from fractions import Fraction as Q
from datetime import datetime, timezone
import numpy as np

def F(x):
    a=np.asarray(x,dtype=object)
    return np.array([v if isinstance(v,Q) else Q(str(v)) for v in a.flat],dtype=object).reshape(a.shape)
def I(n): return F(np.eye(n,dtype=int))
def Z(m,n): return F(np.zeros((m,n),dtype=int))
def col(x): return F(x).reshape(-1,1)
def strings(a): return np.asarray(a,dtype=object).astype(str).tolist()
def det(a):
    a=F(a); n=a.shape[0]
    if a.shape!=(n,n): raise ValueError("det requires a square matrix")
    if n==0:return Q(1)
    if n==1:return a[0,0]
    return sum(((-1)**j*a[0,j]*det(np.delete(np.delete(a,0,axis=0),j,axis=1)) for j in range(n)),Q(0))
def equal(a,b):return np.array_equal(F(a),F(b))
def power(a,k):
    r=I(len(a))
    for _ in range(k): r=r@a
    return r
def trace(a):return sum((a[i,i] for i in range(len(a))),Q(0))
def norm2(a):return sum((v*v for v in a.flat),Q(0))

class Experiment:
    def __init__(self,seed):
        self.seed=seed;self.arrays={};self.exact={};self.float_keys=[];self.eliminations={};self.checks=[]
    def save(self,key,value,exact=True):
        a=np.asarray(value,dtype=object if exact else float)
        if exact:
            a=F(a);self.exact[key]=strings(a)
        else:self.float_keys.append(key)
        self.arrays[key]=np.asarray(a,dtype=np.float64)
        return a
    def check(self,name,lhs,rhs):
        ok=equal(lhs,rhs)
        self.checks.append({"name":name,"passed":bool(ok)})
        if not ok:raise ArithmeticError(name)
    def rref(self,key,value):
        a=F(value).copy();m,n=a.shape;e=I(m);states=[a.copy()];transforms=[e.copy()];ops=[];pivots=[];r=0
        def apply(op):
            nonlocal a,e
            if op["kind"]=="swap":
                i,j=op["rows"];a[[i,j]]=a[[j,i]];e[[i,j]]=e[[j,i]]
            elif op["kind"]=="scale":
                i=op["row"];s=Q(op["factor"]);a[i]*=s;e[i]*=s
            else:
                i,j=op["target"],op["source"];s=Q(op["factor"]);a[i]+=s*a[j];e[i]+=s*e[j]
            ops.append(op);states.append(a.copy());transforms.append(e.copy())
        for c in range(n):
            p=next((i for i in range(r,m) if a[i,c]),None)
            if p is None:continue
            if p!=r:apply({"kind":"swap","rows":[r,p]})
            if a[r,c]!=1:apply({"kind":"scale","row":r,"factor":str(1/a[r,c])})
            for i in range(m):
                if i!=r and a[i,c]:
                    apply({"kind":"add","target":i,"source":r,"factor":str(-a[i,c])})
            pivots.append(c);r+=1
            if r==m:break
        self.save(key+"__states",np.stack(states));self.save(key+"__left_transforms",np.stack(transforms))
        self.eliminations[key]={"shape":[m,n],"pivot_columns_zero_based":pivots,"operations":ops,
            "states_key":key+"__states","left_transforms_key":key+"__left_transforms"}
        self.check(key+" E times initial",e@F(value),a)
        return a,pivots
    def inverse(self,key,a):
        n=len(a);r,p=self.rref(key,np.concatenate([a,I(n)],axis=1))
        if not equal(r[:,:n],I(n)):raise ValueError("singular basis")
        v=r[:,n:];self.save(key+"__inverse",v);self.check(key+" inverse",a@v,I(n));return v

def run(seed,outdir):
    x=Experiment(seed);rng=np.random.default_rng(seed)
    B=F([[2,-1],[1,2]]);J=F([[1,0],[0,-1]])
    Bi=x.inverse("reflection_B_elimination",B);A=B@J@Bi
    S=F([[2,0],[0,Q(1,2)]]);C=B@S;Ci=x.inverse("reflection_C_elimination",C)
    H=F([[1,1],[0,1]]);D=B@H;Di=x.inverse("reflection_D_elimination",D)
    MD=Di@A@D;GD=D.T@D;v=col([1,3]);y=A@v
    wrong=Bi@J@B
    for k,a in {"B":B,"B_inverse":Bi,"J":J,"A":A,"scale":S,"C":C,"C_inverse":Ci,
                "H":H,"D":D,"D_inverse":Di,"M_D":MD,"G_D":GD,"v":v,"y":y,
                "v_B":Bi@v,"y_B":Bi@y,"v_C":Ci@v,"y_C":Ci@y,"v_D":Di@v,"y_D":Di@y,
                "foot":(v+y)/2,"normal_part":(v-y)/2,"wrong_matrix":wrong,
                "wrong_y":wrong@v,"wrong_axis_image":wrong@B[:,0:1]}.items():x.save("reflection_"+k,a)
    x.save("reflection_metrics",F([[norm2(v),norm2(y),norm2(Di@v),norm2(Di@y),det(A),trace(A)]]))
    x.check("reflection from scaled basis",C@J@Ci,A)
    x.check("reflection involution",A@A,I(2));x.check("reflection isometry",A.T@A,I(2))
    x.check("oblique metric",MD.T@GD@MD,GD);x.check("oblique image",D@MD@Di@v,y)
    grid=F(list(itertools.product(range(-4,5),repeat=2)))
    for k,a in {"grid":grid,"grid_B":(Bi@grid.T).T,"grid_reflected":(A@grid.T).T,
                "grid_reflected_via_B":(B@J@Bi@grid.T).T,"grid_feet":(grid+(A@grid.T).T)/2}.items():x.save("reflection_"+k,a)
    x.check("all 81 reflection routes",x.exact["reflection_grid_reflected"],x.exact["reflection_grid_reflected_via_B"])

    directions=F([[1,0],[0,1],[1,1],[1,-1],[2,1],[1,2],[3,-1],[-2,-1]])
    mats=[];bases=[];records=[]
    for u in directions:
        p,q=u;basis=F([[p,-q],[q,p]])
        a=F([[p*p-q*q,2*p*q],[2*p*q,q*q-p*p]])/(p*p+q*q)
        direct=2*col(u)@col(u).T/(p*p+q*q)-I(2)
        x.check("direction "+str(list(u)),a,direct)
        x.check("direction fixed "+str(list(u)),a@col(u),col(u))
        mats.append(a);bases.append(basis)
        records.append([det(a),trace(a),norm2(a@v),norm2(v)])
    x.save("direction_vectors",directions);x.save("direction_bases",np.stack(bases))
    x.save("direction_reflections",np.stack(mats));x.save("direction_metrics",records)
    theta=np.linspace(0,2*np.pi,361)
    circle=np.column_stack([np.cos(theta),np.sin(theta)])
    x.save("circle_theta",theta,False);x.save("circle_input",circle,False)
    x.save("circle_reflection",circle@np.asarray(A,float).T,False)
    x.save("circle_B_coordinates",circle@np.asarray(Bi,float).T,False)
    x.save("circle_D_coordinates",circle@np.asarray(Di,float).T,False)

    # 課堂 Example 2：同一映射換成較密的矩陣。
    A2=F([[3,0,1],[1,1,0],[-1,-1,3]])
    B2=F([[1,1,2],[1,2,1],[1,3,1]])
    B2i=x.inverse("example2_B_elimination",B2);AB=A2@B2;M2=B2i@AB
    c=col([1,-1,2]);vv=B2@c;yy=A2@vv
    for k,a in {"A":A2,"B":B2,"B_inverse":B2i,"AB":AB,"M":M2,"input_coordinates":c,
                "input":vv,"output":yy,"output_coordinates":M2@c,
                "standard_column_images":A2,"basis_column_images":AB}.items():x.save("example2_"+k,a)
    x.save("example2_invariants",[[trace(A2),trace(M2),det(A2),det(M2),sum(a!=0 for a in A2.flat),sum(a!=0 for a in M2.flat)]])
    # det(lambda I-A)=lambda^3-tr(A)lambda^2+1/2((tr A)^2-tr(A^2))lambda-det(A).
    char=[Q(1),-trace(A2),(trace(A2)**2-trace(A2@A2))/2,-det(A2)]
    x.save("example2_characteristic_coefficients",char)
    ps=[];ms=[];ys=[]
    for k in range(7):
        ak=power(A2,k);mk=power(M2,k)
        x.check("example2 power "+str(k),ak,B2@mk@B2i)
        ps.append(ak);ms.append(mk);ys.append(ak@vv)
    x.save("example2_A_powers",np.stack(ps));x.save("example2_M_powers",np.stack(ms));x.save("example2_output_powers",np.stack(ys))
    x.check("example2 commuting square",B2@M2@c,yy)
    x.rref("example2_column_solve",np.concatenate([B2,AB],axis=1))

    # 課堂 Example 3：三組獨立輸入與輸出決定唯一線性映射。
    B3=F([[1,1,0],[1,0,1],[0,1,1]])
    C3=F([[1,3,2],[2,-1,0],[1,1,1]])
    B3i=x.inverse("example3_B_elimination",B3);A3=C3@B3i;M3=B3i@C3
    for k,a in {"B":B3,"C":C3,"B_inverse":B3i,"A":A3,"M":M3,
                "input_coordinates":c,"input":B3@c,"output":C3@c,"output_coordinates":M3@c}.items():x.save("example3_"+k,a)
    x.check("example3 all pairs",A3@B3,C3)
    x.check("example3 route",B3@M3@B3i,A3)
    recovered,p=x.rref("example3_recover_transpose",np.concatenate([B3.T,C3.T],axis=1))
    x.check("example3 recovered from three equations",recovered[:,3:].T,A3)
    # 只給前兩組：A+w n^T，n 與 b1、b2 垂直。
    n=col([-1,1,1]);ws=F(list(itertools.product([-1,0,1],repeat=3)))
    families=np.stack([A3+col(w)@n.T for w in ws])
    x.save("partial_normal",n);x.save("partial_w",ws);x.save("partial_maps",families)
    x.save("partial_third_outputs",np.stack([a@B3[:,2:3] for a in families]))
    x.save("partial_first_two_outputs",np.stack([a@B3[:,:2] for a in families]))
    x.save("partial_normal_dots",n.T@B3)
    x.save("partial_alternative_map",A3+col([0,0,1])@n.T)
    x.check("27 maps preserve two observations",np.stack([a@B3[:,:2] for a in families]),np.stack([C3[:,:2]]*len(families)))
    depB=np.column_stack([B3[:,0],B3[:,1],B3[:,0]+B3[:,1]])
    depC=np.column_stack([C3[:,0],C3[:,1],C3[:,0]+C3[:,1]])
    badC=depC.copy();badC[:,2]+=col([0,0,1])[:,0]
    x.save("dependent_inputs",depB);x.save("dependent_outputs",depC);x.save("dependent_bad_outputs",badC)
    x.save("dependent_relation",col([-1,-1,1]));x.save("dependent_bad_residual",badC@col([-1,-1,1]))
    for key,out in [("consistent",depC),("inconsistent",badC)]:
        x.rref("dependent_"+key,np.concatenate([depB.T,out.T],axis=1))
    coeff=col([1,-2,1]);b4=B3@coeff;c4=C3@coeff
    x.save("extra_coefficients",coeff);x.save("extra_input",b4);x.save("extra_expected_output",c4)
    x.save("extra_wrong_output",c4+col([1,0,0]))
    x.save("extra_consistent_residual",A3@b4-c4)
    x.save("extra_inconsistent_residual",A3@b4-(c4+col([1,0,0])))

    # 兩個空間用不同基底：R^2 -> R^3。
    AR=F([[1,2],[-1,1],[2,0]]);BR=F([[1,1],[0,1]])
    CR=F([[1,0,1],[0,1,1],[0,0,1]])
    BRi=x.inverse("rectangular_B_elimination",BR);CRi=x.inverse("rectangular_C_elimination",CR)
    MR=CRi@AR@BR;cr=col([2,-1])
    for k,a in {"A":AR,"B":BR,"C":CR,"B_inverse":BRi,"C_inverse":CRi,"M":MR,"input_coordinates":cr,
                "input":BR@cr,"output":AR@BR@cr,"output_coordinates":MR@cr}.items():x.save("rectangular_"+k,a)
    x.check("rectangular two basis route",CR@MR@cr,AR@BR@cr)

    # 將兩個映射依次施於同一向量，全部沿同一組 B 座標。
    E=F([[1,1],[0,1]]);ME=Bi@E@B
    for k,a in {"second_standard":E,"second_B":ME,"standard_product":E@A,"B_product":ME@J,
                "input":v,"first_output":A@v,"second_output":E@A@v,
                "B_first_output":J@Bi@v,"B_second_output":ME@J@Bi@v}.items():x.save("composition_"+k,a)
    x.check("composition order",B@ME@J@Bi,E@A)

    fresh=[]
    def invertible(n):
        while True:
            m=F(rng.integers(-3,4,size=(n,n)))
            if det(m):return m
    for index,nsize in enumerate([2,3,4]*4):
        prefix=f"fresh_{index:02d}";a=F(rng.integers(-3,4,size=(nsize,nsize)))
        b=invertible(nsize);d=invertible(nsize)
        bi=x.inverse(prefix+"_B_elimination",b);di=x.inverse(prefix+"_D_elimination",d)
        mb=bi@a@b;md=di@a@d;p=di@b;pinv=bi@d
        cv=col(rng.integers(-3,4,size=nsize));vec=b@cv;out=a@vec
        vals={"A":a,"B":b,"D":d,"B_inverse":bi,"D_inverse":di,"M_B":mb,"M_D":md,
              "P_B_to_D":p,"P_D_to_B":pinv,"input_B":cv,"input":vec,"input_D":p@cv,
              "output":out,"output_B":mb@cv,"output_D":md@p@cv}
        for key,val in vals.items():x.save(prefix+"_"+key,val)
        x.check(prefix+" reconstruct",b@mb@bi,a);x.check(prefix+" change twice",md,p@mb@pinv)
        x.check(prefix+" output paths",d@md@p@cv,out)
        inv=[trace(a),trace(mb),trace(md),det(a),det(mb),det(md)]
        x.save(prefix+"_invariants",inv)
        fresh.append({"id":prefix,"dimension":nsize,"det_B":str(det(b)),"det_D":str(det(d)),
                      "det_A":str(det(a)),"trace_A":str(trace(a)),"B_nonzeros":int(sum(z!=0 for z in mb.flat)),
                      "standard_nonzeros":int(sum(z!=0 for z in a.flat))})
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(outdir/"arrays.npz",**x.arrays)
    summary={"seed":seed,"created_at":datetime.now(timezone.utc).isoformat(),"training_updates":0,
             "array_count":len(x.arrays),"stored_values":sum(a.size for a in x.arrays.values()),
             "exact_array_count":len(x.exact),"float_array_keys":x.float_keys,
             "elimination_count":len(x.eliminations),"row_operation_count":sum(len(v["operations"]) for v in x.eliminations.values()),
             "fresh_case_count":len(fresh),"grid_vector_count":len(grid),
             "underidentified_map_count":len(families),"source_examples":["reflection","example2","example3"]}
    schema={k:{"shape":list(v.shape),"values":int(v.size),"kind":"float curve" if k in x.float_keys else "exact Fraction; NPZ float64 display"}
            for k,v in x.arrays.items()}
    result={"summary":summary,"exact_arrays":x.exact,"array_schema":schema,
            "eliminations":x.eliminations,"checks":x.checks,"fresh_cases":fresh,
            "source_relationship":{"official_pdf":"sources/pdf/la2016-function-and-coordinate-v2.pdf",
               "reflection_pages":[5,6,7,8,9,10,11,12],"example2_page":13,"example3_pages":[14,15],
               "example3_label":"PDF14 and original frames repeat b2 in two labels; use b3. Current PDF15 corrects them."},
            "protocol":{"orientation":"column vectors; basis vectors are columns",
                "exact":"All matrices and row operations are Fraction rational arithmetic.",
                "curves":"361 samples including repeated endpoint, float64 sin/cos, explicitly listed float_array_keys.",
                "fresh":"12 cases with dimensions 2,3,4 repeated four times; RNG seed controls only these cases.",
                "row_operations":"Zero-based row indices, states include initial, left_transforms E satisfy state=E@initial.",
                "partial_maps":"A+w*n.T over w in {-1,0,1}^3, a finite sample of the full three-parameter family.",
                "no_training":True}}
    (outdir/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False))
    return result
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--seed",type=int,default=44)
    ap.add_argument("--out",default="experiments/output/linear-function-coordinate-2016/main")
    args=ap.parse_args();run(args.seed,args.out)
