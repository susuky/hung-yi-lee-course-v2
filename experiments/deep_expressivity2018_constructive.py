"""Constructive ReLU networks and exact grids for Theory1-2, MLDS2018."""
from pathlib import Path
import os
os.environ["OMP_NUM_THREADS"]="1";os.environ["MKL_NUM_THREADS"]="1";os.environ["OPENBLAS_NUM_THREADS"]="1"
import json,math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
OUT=Path("experiments/output/deep-expressivity-2018/constructive");OUT.mkdir(parents=True,exist_ok=True)
ASSET=Path("assets/experiments/deep-expressivity-2018");ASSET.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,"axes.spines.right":False,"figure.facecolor":"white","axes.titleweight":"bold"})
COLORS=["#245d72","#cb683b","#7a5ba5","#36866c"]
figures=[]
def savefig(fig,name):
 fig.tight_layout();p=OUT/(name+".png");fig.savefig(p,dpi=145,bbox_inches="tight");plt.close(fig)
 Image.open(p).convert("RGB").save(ASSET/(name+".webp"),quality=90)
 figures.append({"path":(ASSET/(name+".webp")).as_posix(),"png":p.as_posix(),"size":Image.open(p).size})
def dump(path,obj):Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
def relu(x):return np.maximum(x,0.)
def tent(x):return 2*relu(x)-4*relu(x-.5) # domain[0,1]
def fold(x,h):
 a=np.asarray(x,dtype=np.float64).copy()
 for _ in range(h):a=np.abs(2*a-1)
 return a
def square(x,m):
 x=np.asarray(x,dtype=np.float64);g=x.copy();f=x.copy()
 for j in range(1,m+1):g=tent(g);f=f-4.**(-j)*g
 return f
def square_network(m):
 layers=[]
 for j in range(1,m+1):
  a=np.array([[1.],[1.],[1.]]) if j==1 else np.array([[1.,0.],[1.,0.],[0.,1.]])
  b=np.array([0.,-.5,0.]);c=4.**(-j)
  layers.extend([(a,b),(np.array([[2.,-4.,0.],[-2*c,4*c,1.]]),np.zeros(2))])
 layers.append((np.array([[0.,1.]]),np.zeros(1)))
 return layers
def forward(layers,x):
 z=np.asarray(x).reshape(-1,1)
 for i,(w,b) in enumerate(layers):
  z=z@w.T+b
  if i<len(layers)-1:z=relu(z)
 return z[:,0]
def product(x,y,m):return 2*(square((x+y)/2,m)-square(x/2,m)-square(y/2,m))
def powers(x,m,degree):
 result=[np.ones_like(x),x]
 for k in range(2,degree+1):result.append(np.clip(product(result[-1],x,m),0,1))
 return result
grid=np.linspace(0,1,65537);arrays={"x":grid};square_rows=[]
for m in range(11):
 f=square(grid,m);err=f-grid**2;bound=4.**(-m-1)
 row={"m":m,"segments":2**m,"max_uniform_error_grid":float(np.max(np.abs(err))),"derived_uniform_error":bound,"midpoint":.5/(2**m),"midpoint_error":float(square(np.array([.5/(2**m)]),m)[0]-(.5/(2**m))**2)}
 if m:
  net=square_network(m);params=sum(w.size+b.size for w,b in net);pred=forward(net,grid)
  row.update(hidden_units=5*m,hidden_layers=2*m,maximum_hidden_width=3,dense_parameters=params,network_vs_series_max_abs=float(np.max(np.abs(pred-f))),shallow_dense_parameters=3*(2**m)+1)
  assert params==17*m and np.max(np.abs(pred-f))<1e-12
  np.savez_compressed(OUT/f"square-network-m{m}.npz",**{f"W{i}":w for i,(w,b) in enumerate(net)},**{f"b{i}":b for i,(w,b) in enumerate(net)})
 assert abs(row["max_uniform_error_grid"]-bound)<1e-12
 arrays[f"square_m{m}"]=f;square_rows.append(row)
def fold_network(h):
 layers=[(np.array([[2.],[-2.]]),np.array([-1.,1.]))]
 layers += [(np.array([[2.,2.],[-2.,-2.]]),np.array([-1.,1.])) for _ in range(h-1)]
 layers.append((np.array([[1.,1.]]),np.zeros(1)))
 return layers
fold_rows=[]
for h in range(1,11):
 knots=np.linspace(0,1,2**h+1);values=fold(knots,h);slopes=np.diff(values)/np.diff(knots)
 assert np.allclose(np.abs(slopes),2**h) and np.all(slopes[1:]!=slopes[:-1])
 fold_rows.append({"h":h,"relu_units":2*h,"dense_parameters":6*h+1,"segments_on_unit_interval":len(slopes),"shallow_lower_bound_units":len(slopes)-1,"shallow_constructed_units":len(slopes)})
 net=fold_network(h);prediction=forward(net,grid)
 assert sum(w.size+b.size for w,b in net)==6*h+1
 assert np.max(np.abs(prediction-fold(grid,h)))<1e-12
 np.savez_compressed(OUT/f"fold-network-h{h}.npz",**{f"W{i}":w for i,(w,b) in enumerate(net)},**{f"b{i}":b for i,(w,b) in enumerate(net)})
 arrays[f"fold_h{h}"]=prediction
# Fixed-mask example, two neurons with thresholds -1 and1.
xr=np.linspace(-2,2,1001);hr=np.column_stack((relu(xr+1),relu(xr-1)));masks=(hr>0).astype(int)
mask_rows=[{"x":float(t),"h":[float(max(t+1,0)),float(max(t-1,0))],"mask":[int(t+1>0),int(t-1>0)],"y":float(max(t+1,0)+max(t-1,0))} for t in [-2,-.5,.5,2]]
arrays.update(relu_x=xr,relu_hidden=hr,relu_sum=hr.sum(1))
# Multiplication uses a common normalized square module for all three terms.
u=np.linspace(0,1,257);xx,yy=np.meshgrid(u,u,indexing="xy");product_rows=[]
for m in [0,1,2,3,4,6,8]:
 pred=product(xx,yy,m);err=pred-xx*yy;delta=4.**(-m-1)
 product_rows.append({"m":m,"max_abs_grid":float(abs(err).max()),"minimum_error":float(err.min()),"maximum_error":float(err.max()),"triangle_inequality_bound":6*delta,"one_sided_chord_bound":4*delta,"zero_boundary_max":float(max(abs(product(u,np.zeros_like(u),m)).max(),abs(product(np.zeros_like(u),u,m)).max()))})
 arrays[f"product_m{m}"]=pred;arrays[f"product_error_m{m}"]=err
 assert abs(err).max()<=4*delta+1e-12
# A fixed polynomial, coefficient errors added explicitly.
coeff=np.array([1.,-2.,3.,-1.,.5]);poly_true=sum(c*grid**k for k,c in enumerate(coeff));poly_rows=[]
for m in [1,2,3,4,6,8]:
 qs=powers(grid,m,4);pred=sum(c*q for c,q in zip(coeff,qs));delta=4.**(-m-1);bound=4*delta*sum(abs(coeff[k])*(k-1) for k in range(2,5))
 row={"m":m,"max_abs_grid":float(abs(pred-poly_true).max()),"propagated_bound":float(bound),"power_errors":[float(abs(q-grid**k).max()) for k,q in enumerate(qs)]};poly_rows.append(row)
 arrays[f"polynomial_m{m}"]=pred
 assert row["max_abs_grid"]<=bound+1e-12
arrays.update(product_grid=u,polynomial_true=poly_true,polynomial_coefficients=coeff)
np.savez_compressed(OUT/"arrays.npz",**arrays)
# Plot1: reachable masks.
fig,ax=plt.subplots(1,2,figsize=(10.8,3.9))
ax[0].plot(xr,hr[:,0],label="ReLU(x+1)",c=COLORS[0]);ax[0].plot(xr,hr[:,1],label="ReLU(x-1)",c=COLORS[1]);ax[0].plot(xr,hr.sum(1),label="sum",c=COLORS[2],lw=2)
ax[0].set(xlabel="x",ylabel="activation",title="Two thresholds, three affine pieces");ax[0].legend()
for lo,hi,label,c in [(-2,-1,"(0,0)",COLORS[0]),(-1,1,"(1,0)",COLORS[1]),(1,2,"(1,1)",COLORS[2])]:
 ax[1].axvspan(lo,hi,color=c,alpha=.18);ax[1].text((lo+hi)/2,.5,label,ha="center",va="center",fontsize=15)
ax[1].set(xlim=(-2,2),ylim=(0,1),xlabel="x",yticks=[],title="Reachable activation patterns");ax[1].text(0,.15,"(0,1) is unreachable",ha="center")
savefig(fig,"01-reachable-patterns")
# Plot2 exact folded functions.
fig,axs=plt.subplots(2,2,figsize=(10.8,6.5))
for ax,h,c in zip(axs.flat,[1,2,3,7],COLORS):
 ax.plot(grid,arrays[f"fold_h{h}"],c=c,lw=1.4);ax.set(xlim=(0,1),ylim=(-.03,1.03),xlabel="x",ylabel=f"a{h}(x)",title=f"{h} folds / {2*h} ReLUs / {2**h} pieces")
savefig(fig,"02-folds")
# Plot3 corresponding inputs after3folds.
h=3;target=.25;knots=np.linspace(0,1,2**h+1);vals=fold(knots,h);pre=[]
for i in range(2**h):
 slope=(vals[i+1]-vals[i])/(knots[i+1]-knots[i]);pre.append(knots[i]+(target-vals[i])/slope)
fig,ax=plt.subplots(figsize=(10.8,3.8));ax.plot(grid,fold(grid,3),c=COLORS[0]);ax.axhline(target,c=COLORS[1],ls="--");ax.scatter(pre,[target]*8,c=COLORS[1],zorder=3)
ax.set(xlabel="x",ylabel="a3(x)",title="Eight input intervals reuse the same next-layer computation")
savefig(fig,"03-eight-preimages");arrays["preimages_target_quarter_h3"]=np.array(pre);np.savez_compressed(OUT/"arrays.npz",**arrays)
# Plot4 additive vs multiplicative pieces.
fig,ax=plt.subplots(figsize=(9.6,4.4));hs=np.arange(1,11)
ax.semilogy(2*hs,2**hs,"o-",c=COLORS[0],label="constructed depth H, width2: 2^H")
ax.semilogy(2*hs,2*hs+1,"s-",c=COLORS[1],label="one hidden layer: at most N+1")
ax.set(xlabel="total hidden ReLUs N=2H",ylabel="pieces on [0,1]",title="The same number of ReLUs can partition x very differently");ax.legend();ax.grid(alpha=.2)
savefig(fig,"04-piece-growth")
# Plot5 actual 2D folding, a separate scalar input along each coordinate.
fig,axs=plt.subplots(1,3,figsize=(12,3.5))
for ax,h in zip(axs,[1,2,3]):
 v=fold(xx,h)+.17*fold(yy,h);im=ax.imshow(v,extent=[0,1,0,1],origin="lower",cmap="viridis",vmin=0,vmax=1.17)
 ax.set(xlabel="x",ylabel="y",title=f"{h} folds per axis: {4**h} rectangles")
savefig(fig,"05-two-dimensional-folding")
# Plot6 square interpolants and their nonnegative chord error.
fig,axs=plt.subplots(1,2,figsize=(11.2,4.0));axs[0].plot(grid,grid**2,"k--",lw=2,label="x^2")
for m,c in zip([0,1,2,4],COLORS):
 axs[0].plot(grid,square(grid,m),c=c,label=f"m={m}");axs[1].plot(grid,square(grid,m)-grid**2,c=c,label=f"m={m}")
axs[0].set(xlabel="x",ylabel="value",title="Every refinement keeps the old knots");axs[1].set(xlabel="x",ylabel="f_m(x)-x^2",title="The largest error is at each midpoint")
for a in axs:a.legend()
savefig(fig,"06-square-interpolation")
# Plot7 triangle corrections.
fig,axs=plt.subplots(1,3,figsize=(12,3.6));g=grid.copy()
for j,ax,c in zip(range(1,4),axs,COLORS):
 g=tent(g);ax.plot(grid,4.**(-j)*g,c=c);ax.set(xlabel="x",ylabel="correction",title=f"j={j}: {2**(j-1)} peaks, height {4.**(-j):.5f}")
savefig(fig,"07-triangle-corrections")
# Plot8 two carried states at x=.3.
fig,axs=plt.subplots(1,2,figsize=(10.8,4));z=.3;f=.3;zs=[z];fs=[f]
for j in range(1,9):z=float(tent(z));f-=4.**(-j)*z;zs.append(z);fs.append(f)
axs[0].plot(range(9),zs,"o-",label="next tent state g_j",c=COLORS[0]);axs[0].plot(range(9),fs,"s-",label="accumulated square f_j",c=COLORS[1]);axs[0].axhline(.09,c="black",ls=":",label="x^2 = .09");axs[0].set(xlabel="refinement j",title="The network carries two different numbers");axs[0].legend()
axs[1].semilogy(range(11),[r["max_uniform_error_grid"] for r in square_rows],"o-",label="65,537 grid points",c=COLORS[0]);axs[1].semilogy(range(11),[r["derived_uniform_error"] for r in square_rows],"--",label="4^(-m-1)",c=COLORS[1]);axs[1].set(xlabel="m",ylabel="maximum absolute error",title="Measured grid maxima meet the exact bound");axs[1].legend()
savefig(fig,"08-square-state-and-error")
# Plot9 explicit construction parameter counts.
fig,ax=plt.subplots(figsize=(9.7,4.4));ms=np.arange(1,11)
ax.semilogy(ms,17*ms,"o-",c=COLORS[0],label="our constant-width construction: 17m")
ax.semilogy(ms,3*(2**ms)+1,"s-",c=COLORS[1],label="our one-hidden-layer hinge sum: 3*2^m+1")
ax.set(xlabel="m (both constructions have error 4^(-m-1))",ylabel="dense parameters, including biases",title="Small m has an overhead; repeated refinements change the cost");ax.legend();ax.grid(alpha=.2)
savefig(fig,"09-square-parameter-cost")
# Plot10 multiplication errors, common color scale per panel labelled.
fig,axs=plt.subplots(1,3,figsize=(12,3.6))
for ax,m in zip(axs,[1,3,6]):
 e=arrays[f"product_error_m{m}"];v=max(abs(e).max(),1e-12);im=ax.imshow(e,extent=[0,1,0,1],origin="lower",cmap="coolwarm",vmin=-v,vmax=v)
 ax.set(xlabel="x",ylabel="y",title=f"m={m}; max |error|={v:.6f}");fig.colorbar(im,ax=ax,shrink=.75)
savefig(fig,"10-multiplication-error")
# Plot11 power propagation at m3 and polynomial error.
fig,axs=plt.subplots(1,2,figsize=(11.2,4));qs=powers(grid,3,4)
for k,c in zip([2,3,4],COLORS):
 axs[0].plot(grid,qs[k]-grid**k,c=c,label=f"x^{k}")
axs[0].set(xlabel="x",ylabel="approximation error",title="m=3: errors carried through products");axs[0].legend()
for m,c in zip([1,2,3,4],COLORS):axs[1].plot(grid,arrays[f"polynomial_m{m}"]-poly_true,c=c,label=f"m={m}")
axs[1].set(xlabel="x",ylabel="polynomial error",title="1 - 2x + 3x^2 - x^3 + .5x^4");axs[1].legend()
savefig(fig,"11-polynomial-errors")
result={"complete":True,"scope":{"x_domain":[0,1],"square_error_norm":"uniform maximum","grid_points":len(grid),"fold_count":"affine intervals on [0,1]","network_count":"dense scalar weights plus biases, including zeros","product":"2*(f_m((x+y)/2)-f_m(x/2)-f_m(y/2)); both inputs in[0,1]","power_recursion":"clip(product(previous,x),0,1); exact targets in[0,1]","polynomial_coefficients":coeff.tolist()},"relu_examples":mask_rows,"folding":fold_rows,"square":square_rows,"product":product_rows,"polynomial":poly_rows,"figures":figures}
dump(OUT/"results.json",result);print(json.dumps({"complete":True,"figures":len(figures),"square":square_rows,"product":product_rows,"polynomial":poly_rows}),flush=True)
