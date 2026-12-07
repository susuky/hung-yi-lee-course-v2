from pathlib import Path
import json
import numpy as np
from scipy.optimize import minimize, LinearConstraint, Bounds

ROOT = Path(__file__).resolve().parent

def plain(x):
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.generic): return x.item()
    if isinstance(x, dict): return {k: plain(v) for k,v in x.items()}
    if isinstance(x, (tuple,list)): return [plain(v) for v in x]
    return x

def joint(phi, h, heads=2):
    v = np.zeros(len(phi)*heads)
    v[h*len(phi):(h+1)*len(phi)] = phi
    return v

def candidates(phi):
    return np.array([[joint(p,h) for h in range(2)] for p in phi])

def iou(a,b):
    overlap = max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    aa=(a[2]-a[0])*(a[3]-a[1]); bb=(b[2]-b[0])*(b[3]-b[1])
    return overlap/(aa+bb-overlap)

def first_argmax(values, axis=-1):
    values=np.asarray(values)
    highest=np.max(values,axis=axis,keepdims=True)
    return np.argmax(values>=highest-1e-10,axis=axis)

def state(w, psi, delta, C):
    scores = np.einsum('ryhd,d->ryh',psi,w)
    gold = scores[:,0].max(axis=1)
    aug = scores+delta[:,:,None]
    worst = first_argmax(aug.reshape(len(psi),-1),axis=1)
    maximum=aug.reshape(len(psi),-1).max(axis=1)
    losses=maximum-gold
    pred = first_argmax(scores.reshape(len(psi),-1),axis=1)
    return dict(w=w,scores=scores,gold_completion=first_argmax(scores[:,0],axis=1),gold_score=gold,
                prediction_y=pred//2,prediction_h=pred%2,loss_augmented_y=worst//2,
                loss_augmented_h=worst%2,hinge=losses,regularizer=.5*w@w,
                objective=.5*w@w+C*losses.sum())

def bounds(w, psi, delta, h):
    s=np.einsum('rd,d->r',psi[np.arange(len(psi)),0,h],w)
    scores=np.einsum('ryhd,d->ryh',psi,w)
    g=scores[:,0].max(axis=1)
    wrong=(scores[:,1:]+delta[:,1:,None]).reshape(len(psi),-1).max(axis=1)
    return dict(gold_max=g,selected_gold=s,wrong_augmented=wrong,
                latent=np.maximum(0,wrong-g),
                excluded=np.maximum(0,wrong-s),
                full=np.maximum(g,wrong)-s)

def solve_qp(psi, delta, h, C, include_gold=False, initial=None):
    n,ny,nh,dim=psi.shape
    D=[]; loss=[]; owners=[]; labels=[]
    for r in range(n):
        for y in range(0 if include_gold else 1,ny):
            for k in range(nh):
                D.append(psi[r,0,h[r]]-psi[r,y,k]); loss.append(delta[r,y])
                owners.append(r); labels.append([r,y,k])
    D=np.array(D); loss=np.array(loss); owners=np.array(owners)
    A=np.zeros((len(D),dim+n)); A[:,:dim]=D
    A[np.arange(len(D)),dim+owners]=1
    x0=np.zeros(dim+n)
    if initial is not None:x0[:dim]=initial
    residual=loss-D@x0[:dim]
    x0[dim:]=[max(0,residual[owners==r].max()) for r in range(n)]
    def fun(x):return .5*x[:dim]@x[:dim]+C*x[dim:].sum()
    def jac(x):return np.r_[x[:dim],np.full(n,C)]
    sol=minimize(fun,x0,jac=jac,method='SLSQP',
        constraints=[LinearConstraint(A,loss,np.inf)],
        bounds=Bounds(np.r_[np.full(dim,-np.inf),np.zeros(n)],np.inf),
        options={'ftol':1e-12,'maxiter':2000})
    if not sol.success:raise RuntimeError(sol.message)
    w=sol.x[:dim]
    slack=np.array([max(0,(loss-D@w)[owners==r].max()) for r in range(n)])
    # The dual is recorded separately so its gap has an observable numerical meaning.
    B=np.zeros((n,len(D))); B[owners,np.arange(len(D))]=1
    dual=minimize(lambda a:.5*np.linalg.norm(D.T@a)**2-loss@a,
        np.zeros(len(D)),jac=lambda a:D@(D.T@a)-loss,method='SLSQP',
        constraints=[LinearConstraint(B,-np.inf,np.full(n,C))],
        bounds=Bounds(0,np.inf),options={'ftol':1e-13,'maxiter':4000})
    if not dual.success:raise RuntimeError(dual.message)
    alpha=dual.x
    # Refine the observed active dual face, removing SLSQP's small weight error.
    active=np.flatnonzero(alpha>1e-7)
    saturated=np.flatnonzero(B@alpha>C-1e-7)
    if len(active):
        Da=D[active]; Ba=B[np.ix_(saturated,active)]
        K=np.block([[Da@Da.T,Ba.T],[Ba,np.zeros((len(saturated),len(saturated)))]])
        rhs=np.r_[loss[active],np.full(len(saturated),C)]
        answer=np.linalg.lstsq(K,rhs,rcond=None)[0]
        alpha=np.zeros(len(D));alpha[active]=answer[:len(active)]
    w=D.T@alpha
    slack=np.array([max(0,(loss-D@w)[owners==r].max()) for r in range(n)])
    primal=.5*w@w+C*slack.sum()
    dual_value=loss@alpha-.5*np.linalg.norm(D.T@alpha)**2
    margin_residual=D@w+slack[owners]-loss
    return dict(w=w,slack=slack,objective=primal,solver_iterations=sol.nit,
        include_gold=include_gold,constraints=labels,difference_features=D,
        margins=loss,residuals=margin_residual,alpha=alpha,dual_value=dual_value,
        duality_gap=primal-dual_value,weight_dual_residual=np.max(np.abs(w-D.T@alpha)),
        complementary_residual=np.max(np.abs(alpha*margin_residual)),
        slack_complementary_residual=np.max(np.abs((C-B@alpha)*slack)))

def train(psi,delta,C,w0,include_gold=False,max_steps=20):
    w=np.array(w0,dtype=float); trace=[]
    for t in range(max_steps):
        before=state(w,psi,delta,C); h=before['gold_completion']
        qb=solve_qp(psi,delta,h,C,include_gold,w)
        new=qb['w']; after=state(new,psi,delta,C)
        b=bounds(new,psi,delta,h)
        trace.append(dict(iteration=t,completion=h,before=before,qp=qb,after=after,
                          bounds_after=b,
                          surrogate_before=before['objective'],
                          surrogate_after=qb['objective']))
        if np.array_equal(h,after['gold_completion']):
            return dict(initial=w0,C=C,include_gold=include_gold,trace=trace,
                        final=after,stopped='gold completions stable; convex subproblem solved')
        w=new
    raise RuntimeError('max_steps reached')

if __name__=='__main__':
    import runpy
    runpy.run_path(str(ROOT/'build_results.py'),run_name='__main__')
