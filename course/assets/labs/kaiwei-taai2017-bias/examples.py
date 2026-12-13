from pathlib import Path
import json,numpy as np,itertools
from fractions import Fraction
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path('assets/labs/kaiwei-taai2017-bias');OUT.mkdir(parents=True,exist_ok=True)
def soft_example():
 W=np.eye(2);N=W[:,[0]];B=np.array([[1.],[1.]])/np.sqrt(2)
 X=np.array([[.5,-.25],[-.25,1.]])
 ev,Q=np.linalg.eigh(X);T=(Q*np.sqrt(ev))@Q.T
 old=float((N.T@B)[0,0]);raw=float((N.T@X@B)[0,0])
 cos=raw/(np.linalg.norm(T@N)*np.linalg.norm(T@B))
 first=float(np.linalg.norm(W.T@X@W-W.T@W,'fro')**2)
 second=float(4*np.linalg.norm(N.T@X@B,'fro')**2)
 return {'W':W.tolist(),'N':N.tolist(),'B':B.tolist(),'lambda':4,'X':X.tolist(),'T':T.tolist(),
 'X_eigenvalues':ev.tolist(),'raw_inner_before':old,'raw_inner_after':raw,
 'cosine_after_normalizing':float(cos),'gram_cost':first,'weighted_bias_cost':second,
 'objective_before':2.0,'objective_after':first+second,
 'gradient_at_optimum':[float(2*(X[0,0]-1)+4*(X[0,0]+X[0,1])),float(4*X[0,1]+4*(X[0,0]+X[0,1])),float(2*(X[1,1]-1))],
 'derivative_equations':['2(a-1)+4(a+c)=0','4c+4(a+c)=0','2(d-1)=0'],
 'exact':{'a':'1/2','c':'-1/4','d':'1','det_X':'7/16','gram_cost':'3/8','weighted_bias_cost':'1/8','objective':'1/2','raw_inner_after':'1/(4sqrt(2))','cosine_after':'1/(2sqrt(2))'}}
def rba_example():
 gap=[3,2,1,-1];rows=[]
 for y in itertools.product([0,1],repeat=4):
  rows.append({'y':list(y),'male_count':sum(y),'score':sum(a*b for a,b in zip(y,gap)),'feasible':sum(y)==2})
 feasible=[x for x in rows if x['feasible']]
 best=max(feasible,key=lambda x:x['score'])
 lm=Fraction(0);trace=[]
 for t in range(3):
  ys=[int(Fraction(x)>lm) for x in gap]
  residual=sum(ys)-2
  score=sum(x*y for x,y in zip(gap,ys))
  dual=sum(max(Fraction(x)-lm,0) for x in gap)+2*lm
  nxt=max(Fraction(0),lm+Fraction(3,4)*residual)
  trace.append({'iteration':t,'lambda':str(lm),'prediction':ys,'count':sum(ys),'residual':residual,
   'original_score':score,'dual_bound':str(dual),'next_lambda':str(nxt)})
  lm=nxt
 return {'male_minus_female_score':gap,'desired_male_count':2,'n':4,'all_16_assignments':rows,
 'best_feasible':best,'trace':trace,'lambda_star':1.5,'adjusted_gaps':[1.5,.5,-.5,-2.5],
 'primal_value':5,'dual_value':5,'baseline_count':3,'baseline_score':6,'baseline_ratio':.75,'calibrated_ratio':.5}
def original_tables():
 return {'dev_imSitu':{'categories':212,'viol_before':154,'viol_after':107,'percent_before':154/212*100,'percent_after':107/212*100,'relative_violation_reduction':47/154,'bias_before':.05,'bias_after':.024,'relative_bias_reduction':float((Fraction(50,1000)-Fraction(24,1000))/Fraction(50,1000)),'perf_before':24.07,'perf_after':23.97},
 'dev_COCO':{'categories':66,'viol_before':40,'viol_after':24,'percent_before':40/66*100,'percent_after':24/66*100,'relative_violation_reduction':16/40,'bias_before':.032,'bias_after':.022,'relative_bias_reduction':float((Fraction(32,1000)-Fraction(22,1000))/Fraction(32,1000)),'perf_before':45.27,'perf_after':45.19},
 'test_imSitu':{'bias_before':.042,'bias_after':.025,'relative_bias_reduction':17/42,'perf_before':24.14,'perf_after':24.01},
 'test_COCO':{'bias_before':.04,'bias_after':.021,'relative_bias_reduction':19/40,'perf_before':45.40,'perf_after':45.38}}
def figures(s,r):
 W=np.array(s['W']);B=np.array(s['B'])[:,0];T=np.array(s['T'])
 fig,axes=plt.subplots(1,2,figsize=(10,4.8),layout='constrained')
 colors=['#167c80','#c56720','#7752a6'];labels=['neutral n','other word','bias axis b']
 for ax,transform,title in zip(axes,[np.eye(2),T],['Original unit vectors','After T and unit normalization']):
  for v,c,label in zip([W[:,0],W[:,1],B],colors,labels):
   z=transform@v;z=z/np.linalg.norm(z)
   ax.quiver(0,0,z[0],z[1],angles='xy',scale_units='xy',scale=1,color=c,width=.012,label=label)
  circle=plt.Circle((0,0),1,fill=False,color='#cbd5e1',linestyle=':')
  ax.add_patch(circle);ax.set(xlim=(-.45,1.2),ylim=(-.45,1.2),aspect='equal',title=title,xlabel='dimension 1',ylabel='dimension 2')
  ax.axhline(0,color='#cbd5e1');ax.axvline(0,color='#cbd5e1');ax.legend(loc='lower left',fontsize=9)
 axes[0].text(.04,1.07,'cos(n,b) = 0.707107',fontsize=10)
 axes[1].text(.04,1.07,'cos(Tn,Tb) = 0.353553',fontsize=10)
 fig.suptitle('Soft-debias teaching example: lambda = 4')
 fig.savefig(OUT/'01-soft-geometry.png',dpi=160);plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(10,4.5),layout='constrained')
 g=np.array(r['male_minus_female_score']);adj=np.array(r['adjusted_gaps']);x=np.arange(4)
 axes[0].bar(x-.18,g,.36,label='Original gap',color='#94a3b8')
 axes[0].bar(x+.18,adj,.36,label='Gap after lambda=1.5',color='#167c80')
 axes[0].axhline(0,color='#475569',linewidth=.8);axes[0].set(xticks=x,xticklabels=['1','2','3','4'],xlabel='Example',ylabel='Male score minus female score',title='Example 3 switches first')
 axes[0].legend(fontsize=9)
 lam=np.linspace(0,4,401);dual=np.maximum(g[:,None]-lam[None,:],0).sum(axis=0)+2*lam
 axes[1].plot(lam,dual,color='#7752a6',label='Dual upper bound')
 axes[1].axhline(5,color='#c56720',ls='--',label='Best feasible score = 5')
 axes[1].scatter([1.5],[5],color='#167c80',zorder=3)
 axes[1].set(xlabel='lambda',ylabel='Score',title='Bound meets the feasible score')
 axes[1].legend(fontsize=9)
 fig.suptitle('RBA teaching example: four predictions, exactly two male labels')
 fig.savefig(OUT/'02-rba-dual.png',dpi=160);plt.close(fig)
def main():
 s=soft_example();r=rba_example();o=original_tables();figures(s,r)
 result={'soft':s,'rba':r,'original_tables':o}
 (OUT/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps(result,ensure_ascii=False))
 return result
if __name__=='__main__':main()
