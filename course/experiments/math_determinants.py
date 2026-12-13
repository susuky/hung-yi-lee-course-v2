"""行列式講義的可重跑手算：精確分數、列運算、餘因子與遞迴。"""
from fractions import Fraction as F
from pathlib import Path
import json
from math import prod
import numpy as np

def exact_det(matrix, trace=False):
    a = [[F(x) for x in row] for row in matrix]
    n = len(a)
    if any(len(row) != n for row in a):
        raise ValueError("需要方陣")
    sign = 1
    steps = []
    for col in range(n):
        pivot = next((r for r in range(col, n) if a[r][col]), None)
        if pivot is None:
            return (F(0), steps) if trace else F(0)
        if pivot != col:
            a[col], a[pivot] = a[pivot], a[col]
            sign *= -1
            steps.append({"operation": f"R{col+1} <-> R{pivot+1}", "matrix": a_copy(a), "sign": sign})
        for r in range(col + 1, n):
            if not a[r][col]:
                continue
            factor = a[r][col] / a[col][col]
            a[r] = [x - factor * y for x, y in zip(a[r], a[col])]
            steps.append({"operation": f"R{r+1} <- R{r+1} - ({factor}) R{col+1}", "matrix": a_copy(a), "sign": sign})
    value = F(sign)
    for i in range(n):
        value *= a[i][i]
    return (value, steps) if trace else value

def a_copy(a):
    return [[str(x) for x in row] for row in a]

def cofactor(a, r, c):
    minor = [[x for j,x in enumerate(row) if j != c] for i,row in enumerate(a) if i != r]
    return (-1)**(r+c) * exact_det(minor)

def transpose(a):
    return list(map(list,zip(*a)))

def matmul(a,b):
    return [[sum(F(x)*F(y) for x,y in zip(row,col)) for col in zip(*b)] for row in a]

def cramer(a,b):
    d=exact_det(a)
    if not d:
        raise ValueError("det(A)=0 時，這個比值沒有定義")
    numerators=[]
    for col in range(len(a)):
        replaced=[row[:] for row in a]
        for r in range(len(a)):
            replaced[r][col]=b[r]
        numerators.append(exact_det(replaced))
    return numerators,[x/d for x in numerators]

def tri_det(n):
    if n == 0:
        return 1
    previous,current=1,1
    for _ in range(2,n+1):
        previous,current=current,current-previous
    return current

area=[[2,1],[1,3]]
space=[[0,2,1],[1,1,0],[2,3,4]]
classroom=[[1,2,3],[4,5,6],[7,8,9]]
d,steps=exact_det(space,True)
inverse_example=[[2,1],[3,4]]
C=[[cofactor(inverse_example,i,j) for j in range(2)] for i in range(2)]
inverse=[[x/exact_det(inverse_example) for x in row] for row in transpose(C)]
assert matmul(inverse_example,inverse)==[[1,0],[0,1]]
assert d==-7 and exact_det(classroom)==0
assert [cofactor(classroom,1,j) for j in range(3)]==[6,-12,6]
assert tri_det(999)==-1
for n in range(1,15):
    tridiagonal=[[int(abs(r-c)<=1) for c in range(n)] for r in range(n)]
    assert exact_det(tridiagonal)==tri_det(n)
param_values={}
for c in [-4,-3,-2,0,2]:
    parameter=[[1,-1,2],[-1,0,c],[2,1,7]]
    param_values[str(c)]=str(exact_det(parameter))
    assert exact_det(parameter)==-3*c-9
singular=[[1,-1,2],[-1,0,-3],[2,1,7]]
assert matmul(singular,[[-3],[-1],[1]])==[[0],[0],[0]]
B=[[1,2],[0,1]]
AB=matmul(area,B)
assert exact_det(AB)==exact_det(area)*exact_det(B)==5
scaled=[[3*x for x in row] for row in space]
assert exact_det(scaled)==3**3*d==-189
b2=[5,10]
numerators2,x2=cramer(inverse_example,b2)
assert x2==[2,1]
b3=[3,3,4]
numerators3,x3=cramer(space,b3)
assert x3==[1,2,-1]
adj3=transpose([[cofactor(space,i,j) for j in range(3)] for i in range(3)])
assert matmul(space,adj3)==[[d if i==j else F(0) for j in range(3)] for i in range(3)]
permutation4=[[0,1,0,0],[1,0,0,0],[0,0,1,0],[0,0,0,1]]
cyclic_products=[prod(permutation4[r][(r+shift)%4] for r in range(4)) for shift in range(4)]
reverse_products=[prod(permutation4[r][(shift-r)%4] for r in range(4)) for shift in range(4)]
assert exact_det(permutation4)==-1
assert cyclic_products+reverse_products==[0]*8
assert exact_det([[6,3],[1,3]])==15
assert exact_det([[2,1],[5,5]])==5
assert tri_det(2026)==-1
unit2=np.eye(2)
eigen=np.array([[2.,1.],[1.,2.]])
out={
 "permutation4":{"matrix":permutation4,"determinant":str(exact_det(permutation4)),"cyclic_products":cyclic_products,"reverse_products":reverse_products},
 "area":{"matrix":area,"columns":[[2,1],[1,3]],"unit_square_image":[[0,0],[2,1],[3,4],[1,3]],"signed_area":str(exact_det(area)),"triangle_area":"5/2","swapped_columns_det":str(exact_det([[1,2],[3,1]]))},
 "elimination":{"matrix":space,"steps":steps,"determinant":str(d),"volume":str(abs(d)),"cofactors_first_row":[str(cofactor(space,0,j)) for j in range(3)],"adjugate":a_copy(adj3)},
 "classroom":{"matrix":classroom,"cofactors_row2":[str(cofactor(classroom,1,j)) for j in range(3)],"terms":[str(F(classroom[1][j])*cofactor(classroom,1,j)) for j in range(3)],"determinant":str(exact_det(classroom))},
 "parameter":{"determinant_formula":"-3c-9","values":param_values,"singular_c":-3,"null_vector":[-3,-1,1]},
 "products":{"A":area,"B":B,"AB":a_copy(AB),"detA":str(exact_det(area)),"detB":str(exact_det(B)),"detAB":str(exact_det(AB)),"det_3space":str(exact_det(scaled)),"det_IplusI":float(np.linalg.det(unit2+unit2)),"detI_plus_detI":float(np.linalg.det(unit2)+np.linalg.det(unit2))},
 "inverse":{"matrix":inverse_example,"cofactors":a_copy(C),"adjugate":a_copy(transpose(C)),"inverse":a_copy(inverse)},
 "cramer_2x2":{"matrix":inverse_example,"b":b2,"numerators":list(map(str,numerators2)),"solution":list(map(str,x2))},
 "cramer_3x3":{"b":b3,"numerators":list(map(str,numerators3)),"solution":list(map(str,x3))},
 "tridiagonal":{"d0_through_d14":[tri_det(n) for n in range(15)],"d999":tri_det(999),"d2026":tri_det(2026),"exact_verified_sizes":list(range(1,15))},
 "eigen_connection":{"matrix":eigen.tolist(),"eigenvalues":np.linalg.eigvalsh(eigen).tolist(),"determinant":float(np.linalg.det(eigen))},
 "numpy":{"det_elimination_example":float(np.linalg.det(np.array(space,dtype=float))),"solve_3x3":np.linalg.solve(np.array(space,dtype=float),np.array(b3,dtype=float)).tolist()}
}
target=Path("experiments/output/math-determinants/results.json")
target.parent.mkdir(parents=True,exist_ok=True)
target.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(out,ensure_ascii=False,indent=2))
