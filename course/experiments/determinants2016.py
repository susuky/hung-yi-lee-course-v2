"""Exact and floating-point calculations for 李宏毅 2016 Determinants.
Run: python experiments/determinants2016.py --seed 36 --out experiments/output/determinants-2016/main
Every random matrix, exact row operation and plotted array is retained.
"""
import os
for _key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[_key]="1"
import argparse,itertools,json,math,platform,time,warnings
from fractions import Fraction as F
from pathlib import Path
import numpy as np

def frac(x):
    return x if isinstance(x,F) else F(str(x))
def matrix(a):
    return [[frac(x) for x in row] for row in a]
def eye(n):
    return [[F(int(i==j)) for j in range(n)] for i in range(n)]
def transpose(a):
    return [list(x) for x in zip(*a)] if a else []
def mul(a,b):
    bt=transpose(b)
    return [[sum((x*y for x,y in zip(row,col)),F(0)) for col in bt] for row in a]
def add(a,b):
    return [[x+y for x,y in zip(ra,rb)] for ra,rb in zip(a,b)]
def scale(a,t):
    t=frac(t);return [[t*x for x in row] for row in a]
def minor(a,i,j):
    return [[x for k,x in enumerate(row) if k!=j] for r,row in enumerate(a) if r!=i]
def exact(a):
    if isinstance(a,F):return str(a)
    if isinstance(a,(np.integer,int)):return int(a)
    if isinstance(a,np.ndarray):return exact(a.tolist())
    if isinstance(a,(list,tuple)):return [exact(x) for x in a]
    if isinstance(a,dict):return {k:exact(v) for k,v in a.items()}
    if isinstance(a,(np.floating,float)):
        return float(a) if math.isfinite(a) else str(float(a))
    return a
def numeric(a):
    return np.asarray(a,dtype=np.float64)
def parity(p):
    inversions=sum(p[i]>p[j] for i in range(len(p)) for j in range(i+1,len(p)))
    return (-1 if inversions%2 else 1),inversions
def det_cofactor(a,row=0,skip_zero=True,counter=None):
    if counter is not None:counter["calls"]=counter.get("calls",0)+1
    n=len(a)
    if n==0:return F(1)
    if n==1:return a[0][0]
    total=F(0)
    for j in range(n):
        if skip_zero and a[row][j]==0:continue
        value=det_cofactor(minor(a,row,j),0,skip_zero,counter)
        if counter is not None:counter["terms"]=counter.get("terms",0)+1
        total+=((-1)**(row+j))*a[row][j]*value
    return total
def det_terms(a):
    terms=[]
    for p in itertools.permutations(range(len(a))):
        sign,inv=parity(p)
        product=math.prod((a[i][j] for i,j in enumerate(p)),start=F(1))
        terms.append({"permutation":[j+1 for j in p],"inversions":inv,"sign":sign,"product":product,"term":sign*product})
    return terms
def eliminate(a):
    a=matrix(a);n=len(a);m=len(a[0]) if n else 0
    states=[[r[:] for r in a]];ops=[];pivots=[];swaps=0;updates=0;divisions=0;r=0
    for c in range(m):
        pivot=next((i for i in range(r,n) if a[i][c]),None)
        if pivot is None:continue
        if pivot!=r:
            a[r],a[pivot]=a[pivot],a[r];swaps+=1
            ops.append({"kind":"swap","rows":[r,pivot]});states.append([x[:] for x in a])
        pivots.append((r,c))
        for i in range(r+1,n):
            if not a[i][c]:continue
            t=a[i][c]/a[r][c];divisions+=1
            for j in range(c+1,m):
                a[i][j]-=t*a[r][j];updates+=1
            a[i][c]=F(0)
            ops.append({"kind":"add","target":i,"source":r,"factor":-t})
            states.append([x[:] for x in a])
        r+=1
        if r==n:break
    determinant=None
    if n==m:
        determinant=((-1)**swaps)*math.prod((a[i][i] for i in range(n)),start=F(1))
    return {"upper":a,"states":states,"operations":ops,"pivots":pivots,"rank":r,"swaps":swaps,"determinant":determinant,"scalar_updates":updates,"divisions":divisions}
def cofactor_matrix(a):
    n=len(a)
    return [[(-1)**(i+j)*det_cofactor(minor(a,i,j)) for j in range(n)] for i in range(n)]
def polygon(u,v):
    u=numeric(u);v=numeric(v)
    return np.asarray([[0,0],u,u+v,v,[0,0]],dtype=np.float64)
def shoelace(points):
    p=matrix(points)
    return sum((p[i][0]*p[(i+1)%len(p)][1]-p[(i+1)%len(p)][0]*p[i][1] for i in range(len(p))),F(0))/2
def tridiagonal(n,a=1,b=1,c=1):
    return [[F(a if i==j else b if j==i+1 else c if i==j+1 else 0) for j in range(n)] for i in range(n)]
def cramer(a,b):
    d=det_cofactor(a);replaced=[];dets=[]
    for j in range(len(a)):
        bj=[row[:] for row in a]
        for i in range(len(a)):bj[i][j]=b[i]
        replaced.append(bj);dets.append(det_cofactor(bj))
    return {"det_A":d,"replaced":replaced,"det_B":dets,"solution":[x/d for x in dets] if d else None}

def run(seed=36,out="experiments/output/determinants-2016/main"):
    start=time.perf_counter();out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(seed);arrays={};results={"seed":seed,"python":platform.python_version(),"numpy":np.__version__}
    def put(k,a):
        arrays[k]=numeric(a)
        return k
    def record(k,a,origin):
        a=matrix(a);c=cofactor_matrix(a);adj=transpose(c);d=det_cofactor(a);terms=det_terms(a);el=eliminate(a)
        put(k+"_A",a);put(k+"_cofactors",c);put(k+"_adjugate",adj)
        put(k+"_Aadj",mul(a,adj));put(k+"_adjA",mul(adj,a));put(k+"_elimination_states",el["states"])
        row_sums=[sum((a[i][j]*c[i][j] for j in range(len(a))),F(0)) for i in range(len(a))]
        col_sums=[sum((a[i][j]*c[i][j] for i in range(len(a))),F(0)) for j in range(len(a))]
        put(k+"_row_expansions",row_sums);put(k+"_column_expansions",col_sums)
        data={"id":k,"origin":origin,"matrix":a,"determinant":d,"cofactors":c,"adjugate":adj,"rank":el["rank"],"adjugate_rank":eliminate(adj)["rank"],"permutation_terms":terms,"row_expansions":row_sums,"column_expansions":col_sums,"elimination":el}
        if d:
            inv=scale(adj,1/d);put(k+"_inverse",inv);data["inverse"]=inv
        return data
    source={
        "area_positive":[[2,1],[1,3]],
        "area_swap":[[1,3],[2,1]],
        "zero_triangle":[[0,1],[0,0]],
        "upper_invertible":[[2,3,1],[0,-1,4],[0,0,5]],
        "upper_zero":[[2,3,1,2],[0,0,4,1],[0,0,3,2],[0,0,0,5]],
        "parameter_singular":[[1,-1,2],[-1,0,-3],[2,1,7]],
        "cofactor_1_to_9":[[1,2,3],[4,5,6],[7,8,9]],
        "identity3":np.eye(3,dtype=int).tolist(),
        "sparse4":[[0,0,1,1],[0,1,1,0],[1,1,0,0],[1,0,0,1]],
        "sarrus4_counter":[[0,1,0,0],[1,0,0,0],[0,0,1,0],[0,0,0,1]],
        "cycle3":[[0,1,0],[0,0,1],[1,0,0]],
        "cramer3":[[2,1,0],[1,3,1],[0,1,2]],
        "rank_one3":[[1,2,3],[2,4,6],[-1,-2,-3]],
        "adjugate_nonsymmetric":[[2,1,3],[0,4,1],[5,2,1]],
        "singleton_negative":[[-3]],
        "singleton_zero":[[0]]
    }
    source_records=[]
    for k,a in source.items():source_records.append(record(k,a,"source" if k in ["parameter_singular","cofactor_1_to_9","identity3","sparse4"] else "author_example"))
    results["matrices"]=source_records
    fresh=[]
    for n in [2,3,4,5]:
        for mode in ["dense","duplicate_row","triangular"]:
            a=rng.integers(-3,5,size=(n,n)).tolist()
            if mode=="duplicate_row":a[-1]=a[0][:]
            if mode=="triangular":
                a=[[a[i][j] if j>=i else 0 for j in range(n)] for i in range(n)]
                for i in range(n):a[i][i]=int(rng.choice([-3,-2,-1,1,2,3]))
            fresh.append(record(f"fresh_n{n}_{mode}",a,"seeded_fresh"))
    results["fresh_matrices"]=fresh
    # Signed area; the columns of A are the two edges.
    area_cases=[]
    u=[F(2),F(1)];v=[F(1),F(3)]
    for label,uu,vv in [("original",u,v),("swap",v,u),("first_times_minus2",[-2*x for x in u],v),("shear",[u[i]+3*v[i] for i in range(2)],v),("collapse",u,[2*x for x in u])]:
        p=[[F(0),F(0)],uu,[uu[i]+vv[i] for i in range(2)],vv]
        d=det_cofactor(transpose([uu,vv]));area_cases.append({"id":label,"u":uu,"v":vv,"signed_area":d,"ordinary_area":abs(d),"shoelace":shoelace(p)})
        put("polygon_"+label,p+[p[0]])
    triangle=matrix([[1,1],[4,2],[2,5]]);tri_signed=shoelace(triangle)
    put("triangle_vertices",triangle);put("triangle_translated",[[x+7,y-3] for x,y in triangle])
    results["geometry"]={"parallelograms":area_cases,"triangle":triangle,"triangle_signed_area":tri_signed,"translated_signed_area":shoelace([[x+7,y-3] for x,y in triangle]),"cancellation_example":{"u":[1,0],"uprime":[-1,0],"v":[0,1],"ordinary_left":0,"ordinary_right":2}}
    # Hold the other row fixed when using multilinearity.
    a=matrix([[2,1],[3,4]]);ap=matrix([[-1,2],[3,4]]);combined=matrix([[1,3],[3,4]])
    put("row_linear_A",a);put("row_linear_Aprime",ap);put("row_linear_combined",combined)
    put("sum_I",eye(2));put("sum_twiceI",scale(eye(2),2))
    ts=[F(i,2) for i in range(-6,7)]
    scaled=[[t,det_cofactor(scale(a,t)),t*t*det_cofactor(a)] for t in ts];put("whole_matrix_scaling",scaled)
    results["linearity"]={"det_A":det_cofactor(a),"det_Aprime":det_cofactor(ap),"det_combined":det_cofactor(combined),"det_I_plus_I":det_cofactor(scale(eye(2),2)),"det_I_plus_det_I":F(2),"all_rows_scaled":scaled}
    # An explicit sequence mixing swap, scale and row addition.
    work=matrix([[0,2,1],[1,1,0],[2,3,4]]);states=[matrix(work)];ops=[];factors=[F(1)];dets=[det_cofactor(work)]
    for op in [{"kind":"swap","rows":[0,1]},{"kind":"scale","row":1,"factor":F(-3)},{"kind":"add","target":2,"source":0,"factor":F(-2)},{"kind":"add","target":2,"source":1,"factor":F(1,6)}]:
        factor=factors[-1]
        if op["kind"]=="swap":
            i,j=op["rows"];work[i],work[j]=work[j],work[i];factor*=-1
        elif op["kind"]=="scale":
            i=op["row"];work[i]=[op["factor"]*x for x in work[i]];factor*=op["factor"]
        else:
            i,j,t=op["target"],op["source"],op["factor"];work[i]=[x+t*y for x,y in zip(work[i],work[j])]
        ops.append(op);states.append(matrix(work));factors.append(factor);dets.append(det_cofactor(work))
    put("mixed_row_states",states);put("mixed_row_determinants",dets);put("mixed_row_factors",factors)
    results["mixed_row_operations"]={"states":states,"operations":ops,"determinants":dets,"factors_from_start":factors}
    # Last-zero-diagonal proof made concrete.
    uz=matrix(source["upper_zero"]);j=1;zstates=[matrix(uz)];zops=[]
    for r in range(j+1,len(uz)):
        t=-uz[j][r]/uz[r][r]
        uz[j]=[x+t*y for x,y in zip(uz[j],uz[r])]
        zops.append({"kind":"add","target":j,"source":r,"factor":t});zstates.append(matrix(uz))
    put("last_zero_states",zstates);results["last_zero_diagonal"]={"states":zstates,"operations":zops,"zero_row":j}
    # Determinant as a function of the classroom parameter c.
    cv=[F(i,4) for i in range(-24,13)]
    cp=[]
    for c in cv:
        ac=matrix([[1,-1,2],[-1,0,c],[2,1,7]])
        cp.append([c,det_cofactor(ac),-3*c-9,eliminate(ac)["rank"]])
    put("parameter_curve",cp);put("parameter_null_vector",[-3,-1,1])
    results["parameter_case"]={"samples":cp,"singular_c":-3,"null_vector":[-3,-1,1]}
    # Determinant of product, transpose, inverse and sum.
    pa=matrix([[2,1],[1,3]]);pb=matrix([[1,2],[3,1]])
    pab=mul(pa,pb);put("product_A",pa);put("product_B",pb);put("product_AB",pab)
    results["products"]={"det_A":det_cofactor(pa),"det_B":det_cofactor(pb),"det_AB":det_cofactor(pab),"det_Atransposed":det_cofactor(transpose(pa)),"det_Ainverse":1/det_cofactor(pa),"det_AplusB":det_cofactor(add(pa,pb)),"sum_determinants":det_cofactor(pa)+det_cofactor(pb)}
    # Expand every row into one selected coordinate, retaining all 3^3 branches.
    expansions={}
    for label,aa in [("one_to_nine",source["cofactor_1_to_9"]),("identity",source["identity3"])]:
        aa=matrix(aa);rows=[];ms=[]
        for selection in itertools.product(range(3),repeat=3):
            m=[[aa[i][j] if j==selection[i] else F(0) for j in range(3)] for i in range(3)]
            d=det_cofactor(m);isperm=len(set(selection))==3
            rows.append({"columns_1based":[x+1 for x in selection],"is_permutation":isperm,"determinant":d})
            ms.append(m)
        put("row_expansion_"+label,ms);put("row_expansion_"+label+"_det",[x["determinant"] for x in rows])
        expansions[label]={"terms":rows,"sum":sum((x["determinant"] for x in rows),F(0)),"candidate_count":sum(x["is_permutation"] for x in rows),"actual_nonzero":sum(bool(x["determinant"]) for x in rows)}
    results["row_coordinate_expansion"]=expansions
    # The invalid four-by-four wraparound recipe.
    sc=matrix(source["sarrus4_counter"]);n=4
    forward=[math.prod((sc[i][(i+s)%n] for i in range(n)),start=F(1)) for s in range(n)]
    backward=[math.prod((sc[i][(s-i)%n] for i in range(n)),start=F(1)) for s in range(n)]
    results["wrong_sarrus4"]={"forward_products":forward,"backward_products":backward,"wrong_sum":sum(forward)-sum(backward),"correct":det_cofactor(sc)}
    # Recurrence and its exact two-state transition.
    ds=[F(1),F(1)]
    for n in range(2,1001):ds.append(ds[-1]-ds[-2])
    put("tridiagonal_D",ds);direct=[]
    for n in range(1,13):
        tn=tridiagonal(n);de=eliminate(tn)["determinant"];direct.append({"n":n,"determinant":de,"recurrence":ds[n]});put(f"tridiagonal_T{n}",tn)
    trans=matrix([[1,-1],[1,0]]);powers=[eye(2)]
    for _ in range(6):powers.append(mul(powers[-1],trans))
    put("recurrence_transition_powers",powers)
    variants=[]
    for a,b,c in [(2,1,1),(3,2,1),(0,1,1)]:
        seq=[F(1),F(a)]
        for n in range(2,26):seq.append(a*seq[-1]-b*c*seq[-2])
        checks=[eliminate(tridiagonal(n,a,b,c))["determinant"] for n in range(1,9)]
        variants.append({"diagonal":a,"upper":b,"lower":c,"sequence":seq,"direct_1_to_8":checks});put(f"tridiagonal_variant_{a}_{b}_{c}",seq)
    results["tridiagonal"]={"D0":1,"D999":ds[999],"direct_checks":direct,"state_transition":trans,"powers_0_to_6":powers,"variants":variants}
    # Cofactor and adjugate identities, including the printed-index counterexamples.
    ident=matrix(source["identity3"]);wrong_c33=cofactor_matrix(ident);wrong_c33[2][2]=det_cofactor([[ident[0][1],ident[0][2]],[ident[1][1],ident[1][2]]])
    cy=matrix(source["cycle3"]);wrong_c12=-cy[1][0]*cy[2][2]-cy[1][2]*cy[2][0]
    put("printed_wrong_C33",wrong_c33);put("printed_wrong_Aadj",mul(ident,transpose(wrong_c33)))
    results["source_index_corrections"]={"identity_wrong_cofactor":wrong_c33,"identity_correct_cofactor":cofactor_matrix(ident),"cycle_wrong_C12":wrong_c12,"cycle_correct_C12":cofactor_matrix(cy)[0][1]}
    aa=matrix(source["adjugate_nonsymmetric"]);ca=cofactor_matrix(aa);sens=[]
    for i in range(3):
        for j in range(3):
            for t in [F(-2),F(-1,2),F(0),F(3,2),F(3)]:
                changed=matrix(aa);changed[i][j]+=t
                sens.append([i,j,t,det_cofactor(changed),det_cofactor(aa)+t*ca[i][j]])
    put("entry_cofactor_sensitivity",sens);results["entry_sensitivity"]={"base_determinant":det_cofactor(aa),"cofactor_matrix":ca,"trials":len(sens)}
    # Full Cramer example and singular compatible/incompatible cases.
    ac=matrix(source["cramer3"]);x=[F(1),F(-2),F(3)];b=[r[0] for r in mul(ac,[[v] for v in x])]
    cc=cramer(ac,b);put("cramer_b",b);put("cramer_replaced",cc["replaced"]);put("cramer_solution",cc["solution"]);put("cramer_check",mul(ac,[[v] for v in cc["solution"]]))
    results["cramer"]={"A":ac,"b":b,"expected_x":x,**cc}
    aa=matrix(source["cofactor_1_to_9"]);sing=[]
    for label,b in [("compatible",[6,15,24]),("incompatible",[1,0,0])]:
        q=cramer(aa,list(map(F,b)));aug=[row+[F(b[i])] for i,row in enumerate(aa)]
        sing.append({"label":label,"b":b,"rank_A":eliminate(aa)["rank"],"rank_augmented":eliminate(aug)["rank"],**q})
        put("singular_cramer_"+label+"_B",q["replaced"])
    results["singular_cramer"]=sing
    # Counts measure the particular recursive algorithm, not wall-clock timing.
    counts=[]
    for n in range(1,8):
        for label,a in [("identity",eye(n)),("dense",add(eye(n),matrix(np.ones((n,n),dtype=int).tolist()))),("tridiagonal",tridiagonal(n))]:
            count={};d=det_cofactor(a,skip_zero=True,counter=count)
            counts.append({"n":n,"kind":label,"calls":count["calls"],"recursive_terms":count.get("terms",0),"determinant":d})
    put("algorithm_counts",[[x["n"],["identity","dense","tridiagonal"].index(x["kind"]),x["calls"],x["recursive_terms"]] for x in counts])
    dense_cost=[[n,math.factorial(n),sum(k*k for k in range(1,n)),n*(n-1)//2] for n in range(1,13)]
    put("dense_costs",dense_cost);results["algorithm_counts"]={"actual_recursive_counts":counts,"dense_theoretical_costs":dense_cost,"dense_columns":["n","Leibniz_terms","elimination_multiply_subtract_pairs","elimination_divisions"]}
    # Binary scaling: all singular values are equal, condition number is exactly1.
    scale_records=[]
    with np.errstate(over="ignore",under="ignore",invalid="ignore",divide="ignore"):
        for exponent in [-10,10]:
            for n in [1,8,32,128,512]:
                aa=np.eye(n,dtype=np.float64)*np.ldexp(1.,exponent)
                d=float(np.linalg.det(aa));sg,lg=np.linalg.slogdet(aa)
                scale_records.append({"n":n,"binary_scale_exponent":exponent,"exact_det_power2":n*exponent,"det":d,"sign":float(sg),"logabsdet":float(lg),"expected_logabsdet":n*exponent*math.log(2),"condition_number_exact":1})
        # Each input's exact stored determinant is retained separately from its intended value.
        rounded=[]
        for dtype,qvals in [(np.float32,[20,23,24,25]),(np.float64,[50,52,53,54])]:
            for q in qvals:
                aa=np.array([[1,1],[1,1+2.**(-q)]],dtype=dtype)
                stored=F.from_float(float(aa[0,0]))*F.from_float(float(aa[1,1]))-F.from_float(float(aa[0,1]))*F.from_float(float(aa[1,0]))
                d=float(np.linalg.det(aa));sg,lg=np.linalg.slogdet(aa)
                rounded.append({"dtype":np.dtype(dtype).name,"q":q,"intended_det":F(1,2**q),"stored_input_det":stored,"det":d,"sign":float(sg),"logabsdet":float(lg)})
                arrays[f"rounded_{np.dtype(dtype).name}_q{q}"]=aa
    put("scale_results",[[r["n"],r["binary_scale_exponent"],r["det"],r["sign"],r["logabsdet"],r["expected_logabsdet"]] for r in scale_records])
    results["floating_point"]={"scaled_identity":scale_records,"rounded_input":rounded}
    results["array_manifest"]=[{"name":k,"shape":list(v.shape),"dtype":str(v.dtype),"size":v.size} for k,v in arrays.items()]
    results["counts"]={"source_and_author_matrices":len(source_records),"fresh_matrices":len(fresh),"arrays":len(arrays),"array_values":sum(v.size for v in arrays.values()),"exact_row_operations":sum(len(x["elimination"]["operations"]) for x in source_records+fresh)+len(ops)+len(zops)}
    results["elapsed_seconds"]=time.perf_counter()-start
    np.savez_compressed(out/"arrays.npz",**arrays)
    (out/"results.json").write_text(json.dumps(exact(results),ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"out":out.as_posix(),"seed":seed,"counts":results["counts"],"D999":str(ds[999]),"cramer_x":exact(cc["solution"]),"elapsed_seconds":results["elapsed_seconds"]},ensure_ascii=False))
    return results,arrays

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,default=36)
    parser.add_argument("--out",default="experiments/output/determinants-2016/main")
    args=parser.parse_args();run(args.seed,args.out)
