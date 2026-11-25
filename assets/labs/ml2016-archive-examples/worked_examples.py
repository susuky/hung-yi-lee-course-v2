"""Worked examples for the 2016 archive: graph energy and forward velocity."""
import math,json
f=[1,3,6,2]
edges=[(0,1,2),(0,2,3),(1,2,1),(2,3,1)]
L=[[5,-2,-3,0],[-2,3,-1,0],[-3,-1,5,-1],[0,0,-1,1]]
Lf=[sum(a*b for a,b in zip(row,f)) for row in L]
edge_terms=[w*(f[i]-f[j])**2 for i,j,w in edges]
shifted=[x+10 for x in f]
result=dict(graph=dict(f=f,edges=edges,edge_terms=edge_terms,edge_energy=sum(edge_terms),
 L=L,Lf=Lf,quadratic_energy=sum(a*b for a,b in zip(f,Lf)),
 gradient=[2*x for x in Lf],shifted_f=shifted,
 shifted_energy=sum(w*(shifted[i]-shifted[j])**2 for i,j,w in edges)),
 racing=dict(speed=30,unit_coefficient=1,examples=[
 dict(angle_degrees=a,forward_velocity=round(30*math.cos(math.radians(a)),10))
 for a in [0,60,90,180]]))
print(json.dumps(result,indent=2))
