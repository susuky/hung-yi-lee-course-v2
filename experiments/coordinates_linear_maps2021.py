"""Exact worked examples for coordinates and linear maps (2021 exercises 4.4/4.5)."""
from pathlib import Path
import json
import numpy as np
import sympy as sp

LESSON = "coordinates-and-linear-maps-exercises-2021"

def mat(data):
    if isinstance(data, sp.MatrixBase):
        return sp.Matrix(data)
    a = sp.Matrix(data)
    return a.applyfunc(lambda z: sp.Rational(str(z)))

def basis(data, size=None):
    b = mat(data)
    if b.rows != b.cols or b.det() == 0:
        raise ValueError("基底矩陣須為可逆方陣，並以各欄依序放入基底向量。")
    if size is not None and b.rows != size:
        raise ValueError("基底矩陣的維度與空間不符。")
    return b

def col(data, size):
    x = mat(data)
    if x.shape != (size, 1):
        raise ValueError("向量須有對應維度，並以一欄表示。")
    return x

def pack(kind, settings, matrices, **facts):
    return dict(kind=kind, settings=settings, matrices=matrices, facts=facts)

def coordinates(B, x):
    b = basis(B); v = col(x, b.rows); a = b.inv()*v
    terms = b*sp.diag(*a)
    return pack("coordinates",dict(B=B,x=x),dict(B=b,x=v,coordinates=a,inverse=b.inv(),terms=terms,
        reconstructed=b*a,gram=b.T*b),
        determinant=b.det(),coordinate_norm_squared=(a.T*a)[0],
        physical_norm_squared=(v.T*v)[0])

def change(B, C, a):
    b = basis(B); c = basis(C,b.rows); aa = col(a,b.rows)
    p = c.inv()*b; x = b*aa; cc = p*aa
    aug = c.row_join(b)
    return pack("change",dict(B=B,C=C,a=a),dict(B=b,C=c,a=aa,x=x,change=p,inverse_change=b.inv()*c,
        b=cc,reconstructed=c*cc,augmented=aug,rref=aug.rref()[0]),
        determinant_B=b.det(),determinant_C=c.det())

def scaled(B, a, scales):
    b=basis(B); s=col(scales,b.rows)
    if any(z==0 for z in s): raise ValueError("縮放基底的倍率都須非零。")
    d=sp.diag(*s); p=change(b,b*d,a)
    p.update(kind="scaled",settings=dict(B=B,a=a,scales=scales))
    p["matrices"].update(D=d,scales=s,divide_coordinates=d.inv()*col(a,b.rows))
    return p

def sum_first(B, a):
    b=basis(B); e=sp.eye(b.rows)
    e[:,0]=sp.ones(b.rows,1)
    p=change(b,b*e,a);p.update(kind="sum_first",settings=dict(B=B,a=a))
    p["matrices"].update(E=e,inverse_E=e.inv())
    return p

def reordered(B, a, order):
    b=basis(B); n=b.rows
    if sorted(order)!=list(range(n)): raise ValueError("ORDER 使用從 0 起算的排列，每個位置恰好一次。")
    e=sp.eye(n)[:,order];p=change(b,b*e,a)
    p.update(kind="reordered",settings=dict(B=B,a=a,order=order))
    p["matrices"].update(permutation=e)
    return p

def outputs(B,Y,a):
    b=basis(B); y=mat(Y); aa=col(a,b.rows)
    if y.cols!=b.rows: raise ValueError("每支輸入基底都須有一欄指定輸出。")
    A=y*b.inv()
    return pack("outputs",dict(B=B,Y=Y,a=a),dict(B=b,Y=y,A=A,a=aa,x=b*aa,output=y*aa,
        recovered_outputs=A*b),rank=y.rank(),kernel_dimension=b.rows-y.rank())

def representation(A,B,C,a):
    A=mat(A);b=basis(B,A.cols);c=basis(C,A.rows);aa=col(a,A.cols)
    ab=A*b;m=c.inv()*ab;x=b*aa;y=A*x;cy=c.inv()*y
    return pack("representation",dict(A=A,B=B,C=C,a=a),dict(A=A,B=b,C=c,a=aa,x=x,Y=ab,M=m,
        output=y,output_coordinates=cy,via_coordinates=m*aa,reconstructed=c*m*aa,
        inverse_B=b.inv(),inverse_C=c.inv()),
        rank=A.rank(),input_dimension=A.cols,output_dimension=A.rows,
        determinant_B=b.det(),determinant_C=c.det())

def operator(A,B,a):
    p=representation(A,B,B,a);p.update(kind="operator",settings=dict(A=A,B=B,a=a))
    p["facts"].update(trace=p["matrices"]["A"].trace(),determinant=p["matrices"]["A"].det())
    return p

def similarity(M,S,a):
    m=mat(M);s=basis(S,m.rows)
    if m.rows!=m.cols: raise ValueError("相似表示的矩陣須為方陣。")
    A=s*m*s.inv();aa=col(a,m.cols)
    return pack("similarity",dict(M=M,S=S,a=a),dict(M=m,S=s,inverse_S=s.inv(),A=A,
        recovered=s.inv()*A*s,a=aa,x=s*aa,output=A*s*aa,via_coordinates=s*m*aa),
        determinant=m.det(),trace=m.trace(),characteristic_coefficients=m.charpoly().all_coeffs())

def line(direction,x):
    u=col(direction,2);v=col(x,2);d=(u.T*u)[0]
    if d==0: raise ValueError("反射軸方向須非零。")
    n=sp.Matrix([-u[1],u[0]]);g=u.row_join(n)
    p=u*u.T/d;h=2*p-sp.eye(2)
    return pack("line",dict(direction=direction,x=x),dict(direction=u,normal=n,B=g,
        projection=p,reflection=h,x=v,parallel=p*v,perpendicular=(sp.eye(2)-p)*v,
        reflected=h*v,coordinates=g.inv()*v,diagonal=g.inv()*h*g),
        determinant=h.det(),length_squared=(v.T*v)[0],reflected_length_squared=(v.T*h.T*h*v)[0])

def plane(normal,x):
    n=col(normal,3);v=col(x,3);d=(n.T*n)[0]
    if d==0: raise ValueError("平面法向量須非零。")
    w=sp.Matrix.hstack(*n.T.nullspace());g=w.row_join(n)
    p=sp.eye(3)-n*n.T/d;h=2*p-sp.eye(3)
    return pack("plane",dict(normal=normal,x=x),dict(normal=n,W=w,G=g,inverse_G=g.inv(),
        projection=p,reflection=h,x=v,projected=p*v,normal_component=(sp.eye(3)-p)*v,
        reflected=h*v,coordinates=g.inv()*v,projection_coordinates=sp.diag(1,1,0)*g.inv()*v,
        reflection_coordinates=sp.diag(1,1,-1)*g.inv()*v,projection_diagonal=g.inv()*p*g,
        reflection_diagonal=g.inv()*h*g,gram=g.T*g,projection_columns=p*g,reflection_columns=h*g),
        normal_norm_squared=d,determinant_G=g.det(),projection_rank=p.rank(),reflection_determinant=h.det(),
        original_norm_squared=(v.T*v)[0],reflected_norm_squared=(v.T*h.T*h*v)[0])

def affine(normal,offset,x):
    n=mat(normal)
    if n.cols!=1: raise ValueError("法向量須為一欄。")
    v=col(x,n.rows);d=(n.T*n)[0];h=sp.Rational(str(offset))
    if d==0: raise ValueError("法向量須非零。")
    p=sp.eye(n.rows)-n*n.T/d;r=2*p-sp.eye(n.rows)
    shift=2*h*n/d
    return pack("affine",dict(normal=normal,offset=offset,x=x),
        dict(normal=n,x=v,linear_part=r,translation=shift,reflected=r*v+shift,
             projected=p*v+h*n/d,zero_image=shift),linear=bool(h==0),plane_offset=h)

def metric(B,a,b):
    B=basis(B);a1=col(a,B.rows);b1=col(b,B.rows);g=B.T*B
    return pack("metric",dict(B=B,a=a,b=b),dict(B=B,a=a1,b=b1,x=B*a1,y=B*b1,gram=g),
        coordinate_dot=(a1.T*b1)[0],physical_dot=(a1.T*g*b1)[0],
        coordinate_norm_squared=(a1.T*a1)[0],physical_norm_squared=(a1.T*g*a1)[0])

def adapted(B,gains,a):
    b=basis(B);d=sp.diag(*col(gains,b.rows));aa=col(a,b.rows);A=b*d*b.inv()
    return pack("adapted",dict(B=B,gains=gains,a=a),dict(B=b,D=d,A=A,a=aa,x=b*aa,
        output=A*b*aa,output_coordinates=d*aa,gram=b.T*b,A_squared=A*A,transpose=A.T),
        idempotent=bool(A*A==A),symmetric=bool(A==A.T),orthogonal=bool(A.T*A==sp.eye(A.rows)),
        determinant=A.det())

def composition(A,F,B,C,D,a):
    A=mat(A);f=mat(F);b=basis(B,A.cols);c=basis(C,A.rows);d=basis(D,f.rows)
    if f.cols!=A.rows: raise ValueError("兩個映射的中間維度須相同。")
    aa=col(a,A.cols);m=c.inv()*A*b;n=d.inv()*f*c
    return pack("composition",dict(A=A,F=F,B=B,C=C,D=D,a=a),
        dict(A=A,F=f,B=b,C=c,D=d,a=aa,M=m,N=n,product=n*m,
        direct=d.inv()*f*A*b,x=b*aa,middle=A*b*aa,middle_coordinates=m*aa,
        output=f*A*b*aa,output_coordinates=n*m*aa),rank=(f*A).rank())

def mismatch(A,F,B,C,E,D,a):
    p=composition(A,F,B,C,D,a);m=p["matrices"];e=basis(E,m["C"].rows)
    n2=m["D"].inv()*m["F"]*e;bridge=e.inv()*m["C"]
    p.update(kind="mismatch",settings=dict(A=A,F=F,B=B,C=C,E=E,D=D,a=a))
    m.update(E=e,N_other=n2,bridge=bridge,wrong_product=n2*m["M"],
             corrected_product=n2*bridge*m["M"],
             wrong_output=n2*m["M"]*m["a"],corrected_output=n2*bridge*m["M"]*m["a"])
    return p

def linearity(A,U,B,C,scalar,a):
    p=representation(A,B,C,a);m=p["matrices"];u=mat(U);s=sp.Rational(str(scalar))
    if u.shape!=m["A"].shape: raise ValueError("兩個映射須有相同定義域與值域。")
    n=m["C"].inv()*u*m["B"]
    p.update(kind="linearity",settings=dict(A=A,U=U,B=B,C=C,scalar=scalar,a=a))
    m.update(U=u,N=n,sum_rep=m["C"].inv()*(m["A"]+u)*m["B"],
        sum_of_reps=m["M"]+n,scaled_rep=m["C"].inv()*(s*m["A"])*m["B"],
        scaled_matrix=s*m["M"])
    p["facts"]["scalar"]=s
    return p

def inverse_map(A,B,C,b):
    A=basis(A);B=basis(B,A.rows);C=basis(C,A.rows);v=col(b,A.rows);m=C.inv()*A*B
    inv=B.inv()*A.inv()*C
    return pack("inverse",dict(A=A,B=B,C=C,b=b),dict(A=A,B=B,C=C,M=m,
        inverse_A=A.inv(),inverse_M=m.inv(),inverse_rep=inv,b=v,
        input_coordinates=inv*v,physical_output=C*v,physical_input=A.inv()*C*v,
        returned=m*inv*v),determinant=m.det())

def kernels(A,B,C):
    A=mat(A);b=basis(B,A.cols);c=basis(C,A.rows);m=c.inv()*A*b
    km=sp.Matrix.hstack(*m.nullspace()) if m.nullspace() else sp.zeros(A.cols,0)
    ka=sp.Matrix.hstack(*A.nullspace()) if A.nullspace() else sp.zeros(A.cols,0)
    im=sp.Matrix.hstack(*m.columnspace()) if m.columnspace() else sp.zeros(A.rows,0)
    return pack("kernels",dict(A=A,B=B,C=C),dict(A=A,B=b,C=c,M=m,kernel_coordinates=km,
        kernel_standard=ka,kernel_mapped=b*km,kernel_residual=A*b*km,
        image_coordinates=im,image_mapped=c*im),rank=A.rank(),nullity=A.cols-A.rank(),
        zero_matrix=bool(A==sp.zeros(*A.shape)))

def powers(A,B,exponent,a):
    A=mat(A);b=basis(B,A.rows);v=col(a,A.rows)
    if A.rows!=A.cols or not isinstance(exponent,int) or exponent<0:
        raise ValueError("冪次使用非負整數，A 須為方陣。")
    m=b.inv()*A*b
    return pack("powers",dict(A=A,B=B,exponent=exponent,a=a),dict(A=A,B=b,M=m,
        power_standard=A**exponent,power_coordinates=m**exponent,
        transformed_power=b.inv()*A**exponent*b,a=v,
        output=A**exponent*b*v,via_coordinates=b*m**exponent*v),exponent=exponent)

def nonbasis(B,a,t):
    b=mat(B);v=col(a,b.cols);null=b.nullspace();s=sp.Rational(str(t))
    k=null[0] if null else sp.zeros(b.cols,1)
    return pack("nonbasis",dict(B=B,a=a,t=t),dict(B=b,a=v,kernel_direction=k,
        other_coordinates=v+s*k,x=b*v,other_x=b*(v+s*k),rref=b.rref()[0]),
        rank=b.rank(),column_count=b.cols,unique=not bool(null),t=s)

def recover(M,B,C,a):
    m=mat(M);b=basis(B,m.cols);c=basis(C,m.rows)
    A=c*m*b.inv();p=representation(A,b,c,a)
    p.update(kind="recover",settings=dict(M=M,B=B,C=C,a=a))
    return p

FUNCTIONS={f.__name__:f for f in [coordinates,change,scaled,sum_first,reordered,outputs,representation,
    operator,similarity,line,plane,affine,metric,adapted,composition,mismatch,linearity,inverse_map,kernels,powers,nonbasis,recover]}

def run(kind, **settings):
    return FUNCTIONS[kind](**settings)

def serial(value):
    if isinstance(value,sp.MatrixBase): return [[str(value[i,j]) for j in range(value.cols)] for i in range(value.rows)]
    if isinstance(value,sp.Basic): return str(value)
    if isinstance(value,dict): return {k:serial(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return [serial(v) for v in value]
    if isinstance(value,np.generic): return value.item()
    return value

def save(cases,directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    records={};arrays={}
    for name,p in cases.items():
        matrices={}
        for key,m in p["matrices"].items():
            m=mat(m)
            matrices[key]={"shape":list(m.shape),"data":serial(m)}
            arrays[name+"__"+key]=np.array(m.tolist(),dtype=float).reshape(m.shape)
        records[name]={"kind":p["kind"],"settings":serial(p["settings"]),
                       "facts":serial(p["facts"]),"matrices":matrices}
    np.savez(directory/"arrays.npz",**arrays)
    report={"lesson":LESSON,"cases":records,"counts":{"cases":len(records),"arrays":len(arrays),
            "values":sum(a.size for a in arrays.values())}}
    (directory/"results.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    return report["counts"]

def load(directory):
    d=json.loads((Path(directory)/"results.json").read_text(encoding="utf-8"))
    out={}
    for name,p in d["cases"].items():
        matrices={}
        for k,v in p["matrices"].items():
            r,c=v["shape"]
            matrices[k]=sp.Matrix(r,c,[sp.Rational(x) for row in v["data"] for x in row])
        out[name]=dict(kind=p["kind"],settings=p["settings"],facts=p["facts"],matrices=matrices)
    return out

def build():
    B=[[1,1],[1,-1]]; C=[[2,1],[1,1]]; a=[2,3]
    B3=[[1,1,1],[1,-1,1],[1,1,-1]]
    C2=[[1,2],[2,3]]
    A23=[[1,2,-1],[1,-1,2]]
    cases={}
    def add(name,kind,**p):cases[name]=run(kind,**p)
    add("coordinates_2d","coordinates",B=B,x=[5,-1])
    add("coordinates_zero","coordinates",B=B,x=[0,0])
    add("coordinate_change","change",B=B,C=C,a=a)
    add("basis_scaling","scaled",B=B,a=a,scales=[2,-3])
    add("basis_sum","sum_first",B=B3,a=[2,-1,4])
    add("basis_order","reordered",B=B3,a=[2,-1,4],order=[2,0,1])
    add("three_way_change","change",B=B3,C=[[1,0,1],[0,1,1],[0,0,1]],a=[2,-1,4])
    add("nonbasis","nonbasis",B=[[1,2],[1,2]],a=[3,0],t=2)
    add("basis_outputs","outputs",B=B,Y=[[2,2],[1,1]],a=a)
    add("rectangular_outputs","outputs",B=B,Y=[[2,-1],[0,3],[1,2]],a=[1,-2])
    add("operator","operator",A=[[2,1],[0,3]],B=B,a=a)
    add("identity_same","operator",A=[[1,0],[0,1]],B=B,a=a)
    add("identity_mixed","representation",A=[[1,0],[0,1]],B=B,C=C,a=a)
    add("zero_map","representation",A=[[0,0],[0,0]],B=B,C=C,a=a)
    add("similarity","similarity",M=[[2,1],[0,3]],S=C,a=[1,2])
    add("line_reflection","line",direction=[2,1],x=[1,3])
    add("line_axis","line",direction=[0,1],x=[3,-1])
    add("line_fixed","line",direction=[2,1],x=[4,2])
    add("affine_reflection","affine",normal=[1,0],offset=2,x=[1,3])
    add("plane_official","plane",normal=[1,2,-3],x=[2,1,0])
    add("plane_parallel","plane",normal=[1,2,-3],x=[-2,1,0])
    add("plane_normal","plane",normal=[1,2,-3],x=[1,2,-3])
    add("plane_other","plane",normal=[0,0,2],x=[2,-1,3])
    add("metric","metric",B=C,a=[1,0],b=[0,1])
    add("oblique","adapted",B=[[1,1],[0,1]],gains=[1,0],a=[2,3])
    add("diagonal_action","adapted",B=B,gains=[2,-1],a=[2,3])
    add("official_101","representation",A=A23,B=B3,C=C2,a=[1,-2,1])
    add("official_102d","representation",A=[[-1,"15/2","1/2"],[-1,12,0]],B=B3,C=C2,a=[1,-2,1])
    add("composition","composition",A=A23,F=[[2,1],[-1,1]],B=B3,C=C2,D=[[1,1],[0,1]],a=[1,-2,1])
    add("mismatch","mismatch",A=A23,F=[[2,1],[-1,1]],B=B3,C=C2,E=[[1,0],[0,1]],D=[[1,1],[0,1]],a=[1,-2,1])
    add("linearity","linearity",A=A23,U=[[0,1,2],[2,0,-1]],B=B3,C=C2,scalar=-2,a=[1,-2,1])
    add("inverse_same","inverse_map",A=[[2,1],[1,1]],B=B,C=B,b=[3,-1])
    add("inverse_mixed","inverse_map",A=[[2,1],[1,1]],B=B,C=C,b=[3,-1])
    add("kernel_coordinates","kernels",A=A23,B=B3,C=C2)
    add("kernel_zero","kernels",A=[[0,0,0],[0,0,0]],B=B3,C=C2)
    add("kernel_invertible","kernels",A=[[2,1],[1,1]],B=B,C=C)
    add("operator_power","powers",A=[[2,1],[0,3]],B=B,exponent=3,a=[1,2])
    add("power_zero","powers",A=[[2,1],[0,3]],B=B,exponent=0,a=[1,2])
    return cases

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--out",default="output/"+LESSON+"/main")
    args=p.parse_args()
    cases=build()
    print(json.dumps(save(cases,args.out),ensure_ascii=False))
