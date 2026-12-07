from fractions import Fraction as F
import json
def mat(a): return [[F(str(x)) for x in row] for row in a]
def eye(n): return [[F(i==j) for j in range(n)] for i in range(n)]
def tr(a): return [list(x) for x in zip(*a)]
def mm(a,b): return [[sum((a[i][k]*b[k][j] for k in range(len(b))),F(0)) for j in range(len(b[0]))] for i in range(len(a))]
def sub(a,b): return [[x-y for x,y in zip(ar,br)] for ar,br in zip(a,b)]
def rref(a):
 a=[r[:] for r in a]; i=0
 for j in range(len(a[0])):
  p=next((k for k in range(i,len(a)) if a[k][j]),None)
  if p is None: continue
  a[i],a[p]=a[p],a[i]; q=a[i][j];a[i]=[v/q for v in a[i]]
  for k in range(len(a)):
   if k!=i:
    q=a[k][j];a[k]=[v-q*w for v,w in zip(a[k],a[i])]
  i+=1
  if i==len(a):break
 return a
def inv(a):
 n=len(a); aug=[r+e for r,e in zip(a,eye(n))]; z=rref(aug)
 assert [r[:n] for r in z]==eye(n)
 return [r[n:] for r in z]
checks=[]
def enc(x):
 if isinstance(x,list):return [enc(v) for v in x]
 return str(x)
def check(name,got,want,pages):
 got=mat(got);want=mat(want);assert got==want,(name,got,want)
 checks.append({"name":name,"pages":pages,"values":sum(map(len,got)),"exact_result":enc(got)})
A=mat([[1,2],[3,5]]);B=mat([[-5,2],[3,-1]])
check("two_by_two_right_inverse",mm(A,B),eye(2),[6])
check("two_by_two_left_inverse",mm(B,A),eye(2),[6])
check("source_system",mm(B,mat([[4],[7]])),[[-6],[5]],[9])
R=mat([[1,1,0],[1,2,1]]);S=mat([[2,1],[-1,-1],[0,2]])
check("rectangular_AC",mm(R,S),eye(2),[7,38])
check("rectangular_CA",mm(S,R),[[3,4,1],[-2,-3,-1],[2,4,2]],[7,38])
C=mat([[".1",".2",".1"],[".2",".4",".2"],[".3",".1",".1"]])
x=mat([[100],[150],[80]]);D=sub(eye(3),C)
J=inv(D);jwant=mat([["1.3",".475",".25"],[".6","1.95",".5"],[".5",".375","1.25"]])
check("consumed_resources_Cx",mm(C,x),[[48],[96],[53]],[10,11])
check("net_resources",mm(D,x),[[52],[54],[27]],[11,12])
check("Leontief_inverse",J,jwant,[13])
check("Leontief_both_products",mm(D,J)+mm(J,D),eye(3)+eye(3),[13])
d=mat([[90],[80],[60]])
check("target_net_demand",mm(J,d),[[170],[240],[150]],[12])
check("target_demand_recovered",mm(D,mat([[170],[240],[150]])),d,[12])
check("food_increment",mm(J,mat([[1],[0],[0]])),[["1.3"],[".6"],[".5"]],[13])
Ct=tr(C);Dt=sub(eye(3),Ct)
check("old_table_if_interpreted_by_its_labels_consumption",mm(Ct,x),[[64],[88],[48]],[10])
check("old_table_if_interpreted_by_its_labels_net",mm(Dt,x),[[36],[62],[32]],[10])
check("old_table_if_interpreted_by_its_labels_demand",mm(inv(Dt),d),[[195],["221.25"],["137.5"]],[10])
E1=mat([[1,0,0],[0,0,1],[0,1,0]])
E2=mat([[1,0,0],[0,-4,0],[0,0,1]])
E3=mat([[1,0,0],[0,1,0],[2,0,1]])
X=mat([[1,4],[2,5],[3,6]])
for i,E,w in [(1,E1,[[1,4],[3,6],[2,5]]),(2,E2,[[1,4],[-8,-20],[3,6]]),(3,E3,[[1,4],[2,5],[5,14]])]:
 check("E"+str(i)+"_row_action",mm(E,X),w,[19,20])
for i,E,w in [(1,E1,E1),(2,E2,mat([[1,0,0],[0,"-.25",0],[0,0,1]])),(3,E3,mat([[1,0,0],[0,1,0],[-2,0,1]]))]:
 check("E"+str(i)+"_inverse",inv(E),w,[21])
P=mm(E3,mm(E2,E1))
check("reverse_inverse_order",inv(P),mm(inv(E1),mm(inv(E2),inv(E3))),[14,22,34])
check("transpose_inverse",inv(tr(P)),tr(inv(P)),[15])
T=mat([[1,2,3],[2,5,6],[3,4,8]])
Ti=mat([[-16,4,3],[-2,1,0],[7,-2,-1]])
check("three_by_three_inverse",inv(T),Ti,[43])
check("three_by_three_both_products",mm(T,Ti)+mm(Ti,T),eye(3)+eye(3),[32,43])
U=mat([[1,1,2],[2,1,1],[1,0,-1]])
check("singular_source_RREF",rref(U),[[1,0,-1],[0,1,3],[0,0,0]],[32])
aug=[r+e for r,e in zip(T,eye(3))]
aug[1]=[v-2*w for v,w in zip(aug[1],aug[0])]
aug[2]=[v-3*w for v,w in zip(aug[2],aug[0])]
check("augmented_stage1",aug,[[1,2,3,1,0,0],[0,1,0,-2,1,0],[0,-2,-1,-3,0,1]],[43])
aug[2]=[v+2*w for v,w in zip(aug[2],aug[1])]
check("augmented_stage2",aug,[[1,2,3,1,0,0],[0,1,0,-2,1,0],[0,0,-1,-7,2,1]],[43])
aug[2]=[-v for v in aug[2]]
check("augmented_stage3",aug,[[1,2,3,1,0,0],[0,1,0,-2,1,0],[0,0,1,7,-2,-1]],[43])
aug[0]=[v-3*w for v,w in zip(aug[0],aug[2])]
check("augmented_stage4",aug,[[1,2,0,-20,6,3],[0,1,0,-2,1,0],[0,0,1,7,-2,-1]],[43])
aug[0]=[v-2*w for v,w in zip(aug[0],aug[1])]
check("augmented_stage5",aug,[r+e for r,e in zip(eye(3),Ti)],[43])
V=mat([[1,0],[2,1],[-1,3]])
check("simultaneous_rhs",rref([r+e for r,e in zip(T,V)]),[r+e for r,e in zip(eye(3),mm(Ti,V))],[44])
# The ratio test on appendix p47 needs nonzero denominators; determinant handles the zero-column case.
check("zero_second_column_singular_RREF",rref(mat([[1,0],[0,0]])),[[1,0],[0,0]],[47])
for name,a in [("identity_zero_offdiagonal",[[1,0],[0,1]]),("swap_zero_diagonal",[[0,1],[1,0]])]:
 a=mat(a);q=a[0][0]*a[1][1]-a[0][1]*a[1][0]
 f=[[a[1][1]/q,-a[0][1]/q],[-a[1][0]/q,a[0][0]/q]]
 check(name,inv(a),f,[40,47])
print(json.dumps({"status":"passed","arithmetic":"fractions.Fraction, independent row reduction","groups":len(checks),"values":sum(c["values"] for c in checks),"checks":checks,"source_only":True,"training_updates":0},ensure_ascii=False))
