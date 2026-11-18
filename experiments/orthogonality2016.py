"""Exact vector calculations for the 2016 Orthogonality lesson."""
from pathlib import Path
import argparse,json,random
import numpy as np
import sympy as sp

def scalar(x):
    return x if isinstance(x,sp.Basic) else sp.Rational(str(x))
def vector(xs):
    return sp.Matrix([scalar(x) for x in xs])
def matrix(xs):
    return sp.Matrix([[scalar(x) for x in row] for row in xs])
def asmatrix(x):
    if isinstance(x,sp.MatrixBase): return x
    if isinstance(x,(list,tuple,np.ndarray)): return sp.Matrix(x)
    return sp.Matrix([[x]])
def pair(u,v,alpha=2,beta=3):
    u=vector(u);v=vector(v);a=scalar(alpha);b=scalar(beta)
    if u.shape!=v.shape: raise ValueError("u 與 v 必須有相同維度。")
    uu=(u.T*u)[0];vv=(v.T*v)[0];uv=(u.T*v)[0]
    s=u+v;d=v-u;w=a*u+b*v
    out={"u":u,"v":v,"u_square_terms":u.multiply_elementwise(u),"v_square_terms":v.multiply_elementwise(v),
         "dot_terms":u.multiply_elementwise(v),"uu":uu,"vv":vv,"dot":uv,"difference":d,"sum":s,
         "distance_squared":(d.T*d)[0],"sum_squared":(s.T*s)[0],"u_norm":sp.sqrt(uu),"v_norm":sp.sqrt(vv),
         "distance":sp.sqrt((d.T*d)[0]),"sum_norm":sp.sqrt((s.T*s)[0]),
         "weighted":w,"weights":sp.Matrix([a,b]),"weighted_squared":(w.T*w)[0],
         "weighted_terms":sp.Matrix([a*a*uu,2*a*b*uv,b*b*vv]),
         "gram":sp.Matrix([[uu,uv],[uv,vv]]),"gram_determinant":sp.expand(uu*vv-uv**2),
         "pythagorean_difference":sp.expand((s.T*s)[0]-uu-vv),"diagonal_dot":sp.expand((s.T*(u-v))[0]),
         "parallelogram_total":sp.expand((s.T*s)[0]+(d.T*d)[0]),
         "triangle_gap":sp.sqrt(uu)+sp.sqrt(vv)-sp.sqrt((s.T*s)[0]),
         "reverse_gap":sp.sqrt((d.T*d)[0])-abs(sp.sqrt(uu)-sp.sqrt(vv)),
         "cs_squared_gap":uu*vv-uv**2}
    if uu!=0 and vv!=0:
        z=u/sp.sqrt(uu);q=v/sp.sqrt(vv);c=sp.simplify((z.T*q)[0])
        out.update({"normalized_u":z,"normalized_v":q,"normalized_dot":c,
                    "normalized_minus_squared":sp.simplify(((z-q).T*(z-q))[0]),
                    "normalized_plus_squared":sp.simplify(((z+q).T*(z+q))[0])})
    return {k:sp.simplify(asmatrix(x)) for k,x in out.items()}

def transpose_case(A,x,y):
    A=matrix(A);x=vector(x);y=vector(y)
    if A.cols!=x.rows or A.rows!=y.rows:raise ValueError("A 為 m×n，x 要有 n 個分量，y 要有 m 個分量。")
    ax=A*x;aty=A.T*y
    return {"A":A,"AT":A.T,"x":x,"y":y,"Ax":ax,"ATy":aty,
            "left_terms":ax.multiply_elementwise(y),"right_terms":x.multiply_elementwise(aty),
            "left_dot":asmatrix((ax.T*y)[0]),"right_dot":asmatrix((x.T*aty)[0])}

def polygon(u,v):
    u=vector(u);v=vector(v)
    if len(u)!=2 or len(v)!=2:raise ValueError("平行四邊形圖使用兩個二維向量。")
    out=pair(u,v)
    out.update({"vertices":sp.Matrix.vstack(sp.zeros(1,2),u.T,(u+v).T,v.T,sp.zeros(1,2)),
                "diagonal_plus":u+v,"diagonal_minus":u-v,
                "signed_area":asmatrix(sp.det(sp.Matrix.hstack(u,v)))})
    return out

def angle_sweep(length_u=2,length_v=3,samples=361):
    a=float(length_u);b=float(length_v);count=int(samples)
    if a<0 or b<0 or count<3:raise ValueError("長度請填非負數，取樣點至少 3 個。")
    theta=np.linspace(0,np.pi,count);c=np.cos(theta);dot=a*b*c
    total=np.sqrt(np.maximum(0,a*a+b*b+2*dot));dist=np.sqrt(np.maximum(0,a*a+b*b-2*dot))
    return {"theta_degrees":np.degrees(theta),"cosine":c,"dot":dot,"cross_term":2*dot,
            "sum_norm":total,"distance":dist,"cs_squared_gap":a*a*b*b-dot*dot,
            "triangle_gap":a+b-total,"reverse_gap":dist-abs(a-b),
            "unit_minus_squared":2-2*c,"unit_plus_squared":2+2*c,
            "lengths":np.array([a,b])}

def scaling(u,scales):
    u=vector(u);ts=[scalar(x) for x in scales];uu=(u.T*u)[0]
    return {"u":u,"scales":sp.Matrix(ts),"vectors":sp.Matrix.vstack(*[(t*u).T for t in ts]),
            "norms":sp.Matrix([abs(t)*sp.sqrt(uu) for t in ts]),
            "norms_squared":sp.Matrix([t*t*uu for t in ts])}

def rotation(u,v,c=sp.Rational(3,5),s=sp.Rational(4,5)):
    u=vector(u);v=vector(v);c=scalar(c);s=scalar(s)
    if len(u)!=2 or len(v)!=2 or sp.simplify(c*c+s*s-1)!=0:raise ValueError("使用二維向量，且 c²+s²=1。")
    Q=sp.Matrix([[c,-s],[s,c]]);qu=Q*u;qv=Q*v
    out={"Q":Q,"QTQ":Q.T*Q,"u":u,"v":v,"Qu":qu,"Qv":qv,
         "before_gram":sp.Matrix.hstack(u,v).T*sp.Matrix.hstack(u,v),
         "after_gram":sp.Matrix.hstack(qu,qv).T*sp.Matrix.hstack(qu,qv)}
    return out

class Store:
    def __init__(self): self.arrays={};self.exact={};self.float_keys=[]
    def put(self,prefix,items,exact=True):
        for name,value in items.items():
            key=prefix+"_"+name
            if exact:
                a=asmatrix(value).applyfunc(sp.simplify)
                self.exact[key]=[[str(x) for x in a.row(i)] for i in range(a.rows)]
                self.arrays[key]=np.array(a.evalf(),dtype=float)
            else:self.arrays[key]=np.asarray(value,dtype=float);self.float_keys.append(key)
    def save(self,out,metadata):
        out=Path(out);out.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(out/"arrays.npz",**self.arrays)
        result={**metadata,"exact_arrays":self.exact,"float_keys":self.float_keys,
                "array_count":len(self.arrays),"saved_values":sum(a.size for a in self.arrays.values()),"training_updates":0}
        (out/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
        return result

def build(out,seed=50,fresh_count=12):
    store=Store();pairs=[];polygons=[];r=random.Random(seed)
    fixed=[
      ("source",[2,-3,0],[1,2,3],2,3),
      ("orthogonal",[3,0],[0,4],2,3),
      ("four_dimensional",[1,2,-1,0],[2,0,2,3],-2,1),
      ("same_direction",[1,2],[3,6],2,3),
      ("opposite_direction",[1,2],[-3,-6],2,3),
      ("zero",[0,0,0],[1,2,3],2,3),
      ("independent_nonorthogonal",[1,0],[1,1],2,3),
      ("orthogonal_nonzero",[1,2,2],[2,1,-2],1,-1)]
    for name,u,v,a,b in fixed:
        store.put(name,pair(u,v,a,b));pairs.append({"prefix":name,"u":u,"v":v,"alpha":a,"beta":b,"kind":"fixed"})
    for i in range(fresh_count):
        n=r.choice([2,3,4,5]);u=[r.randint(-5,5) for _ in range(n)];v=[r.randint(-5,5) for _ in range(n)]
        a=r.choice([-3,-2,-1,1,2,3]);b=r.choice([-3,-2,-1,1,2,3]);name=f"fresh_{i:02d}"
        store.put(name,pair(u,v,a,b));pairs.append({"prefix":name,"u":u,"v":v,"alpha":a,"beta":b,"kind":"fresh"})
    for name,u,v in [("rhombus",[2,1],[1,2]),("rectangle",[2,0],[0,1]),("parallelogram",[3,0],[1,2])]:
        store.put(name,polygon(u,v));polygons.append({"prefix":name,"u":u,"v":v})
    trans={"A":[[1,2,-1],[0,3,2]],"x":[2,-1,4],"y":[3,-2]}
    store.put("transpose",transpose_case(**trans))
    scales=[-3,-2,-1,0,1,2,3];store.put("scaling",scaling([2,-3,0],scales))
    store.put("rotation",rotation([2,1],[-1,3]))
    store.put("angle",angle_sweep(2,3,361),exact=False)
    unitA=sp.Matrix([[1,0],[0,1],[0,0]]);coeff=sp.Matrix([2,-3])
    store.put("orthogonal_family",{"columns":unitA,"gram":unitA.T*unitA,"coefficients":coeff,
              "combination":unitA*coeff,"norm_squared":asmatrix(((unitA*coeff).T*(unitA*coeff))[0])})
    # The same finite float64 numbers, summed through three explicit routes.
    terms=np.array([1e16,1.,-1e16],dtype=np.float64)
    store.put("cancellation",{"terms":terms,"left_to_right":np.array([(terms[0]+terms[1])+terms[2]]),
             "cancel_first":np.array([(terms[0]+terms[2])+terms[1]]),"numpy_dot":np.array([np.dot(terms,np.ones(3))])},exact=False)
    store.put("cancellation_exact",{"sum":sp.Integer(1)})
    metadata={"lesson_id":"orthogonality-2016","seed":seed,"pairs":pairs,"polygons":polygons,"transpose_input":trans,
              "angle_controls":{"length_u":2,"length_v":3,"samples":361},"fresh_cases":fresh_count,
              "source":{"video_id":"legacy-la2016-spring-t01-r022-1","slides":"la2016-orthogonality","original_u":[2,-3,0],"original_v":[1,2,3]},
              "definitions":{"exact":"SymPy rational/surd expressions; arrays.npz stores their float64 display values.",
                             "triangle_gap":"||u||+||v||-||u+v||","reverse_gap":"||u-v||-abs(||u||-||v||)",
                             "cs_squared_gap":"(u dot u)(v dot v)-(u dot v)^2"}}
    report=store.save(out,metadata)
    return report,store.arrays

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",default="experiments/output/orthogonality-2016/main");p.add_argument("--seed",type=int,default=50);p.add_argument("--fresh-count",type=int,default=12);a=p.parse_args()
    result,_=build(a.out,a.seed,a.fresh_count)
    print(json.dumps({k:result[k] for k in ["lesson_id","seed","array_count","saved_values","fresh_cases","training_updates"]},ensure_ascii=False),flush=True)
