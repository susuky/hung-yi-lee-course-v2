"""EBGAN 2017: small calculations used by the illustrated lesson.

Every routine returns the values calculated from its arguments. The training
experiment is in train.py and writes separate training-* files.
"""
from pathlib import Path
import json
import numpy as np

def plain(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, dict): return {str(k):plain(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)): return [plain(v) for v in value]
    return value

def structured_perceptron(weights=(.2,.3), learning_rate=.5):
    features=np.array([[1.,0.],[0.,2.],[-1.,1.]])
    w=np.array(weights,dtype=float)
    before=features@w
    predicted=int(np.argmax(before))
    gold=0
    change=learning_rate*(features[gold]-features[predicted])
    after=w+change
    return plain(dict(features=features,weights=w,scores=before,predicted=predicted,gold=gold,
                      learning_rate=learning_rate,change=change,updated_weights=after,updated_scores=features@after))

def energy_conventions(residual=(3.,4.)):
    r=np.array(residual,dtype=float)
    n=np.linalg.norm(r)
    return plain(dict(residual=r,dimensions=r.size,l2_norm=n,l1_norm=np.abs(r).sum(),
        squared_sum=(r*r).sum(),squared_mean=(r*r).mean(),absolute_mean=np.abs(r).mean(),
        gradients_wrt_residual={'l2_norm':r/n,'l1_norm':np.sign(r),
        'squared_sum':2*r,'squared_mean':2*r/r.size,'absolute_mean':np.sign(r)/r.size}))

def ebgan_scalar_step(a=.5, real=1., fake=3., margin=2., d_learning_rate=.1, g_learning_rate=.1):
    """R_a(v)=a*v; G's only parameter is its scalar output. L2 is abs in 1D."""
    def energy(aa,v): return abs((1-aa)*v)
    def da(aa,v): return -v*np.sign((1-aa)*v)
    er,ef=energy(a,real),energy(a,fake)
    active=bool(ef<margin)  # choose zero hinge subgradient at equality
    dgrad=da(a,real)-(da(a,fake) if active else 0.)
    anew=a-d_learning_rate*dgrad
    ef_after_d=energy(anew,fake)
    ggrad=(1-anew)*np.sign((1-anew)*fake)
    gnew=fake-g_learning_rate*ggrad
    return plain(dict(a=a,real=real,fake=fake,margin=margin,real_energy=er,fake_energy=ef,
        d_loss=er+max(0.,margin-ef),hinge_active=active,d_gradient=dgrad,
        d_learning_rate=d_learning_rate,a_after_d=anew,real_energy_after_d=energy(anew,real),
        fake_energy_after_d=ef_after_d,d_loss_after_d=energy(anew,real)+max(0.,margin-ef_after_d),
        g_gradient=ggrad,g_learning_rate=g_learning_rate,fake_after_g=gnew,
        g_loss_after_g=energy(anew,gnew)))

def pointwise_optimum(p=(.1,.2,.3,.4),q=(.4,.1,.1,.4),margin=2.):
    p,q=np.array(p,dtype=float),np.array(q,dtype=float)
    energies=np.where(p<q,margin,0.)
    classic=np.divide(p,p+q,out=np.full_like(p,np.nan),where=(p+q)>0)
    tv=.5*np.abs(p-q).sum()
    er=float(p@energies);eg=float(q@energies)
    return plain(dict(p=p,q=q,margin=margin,classic_optimal_d=classic,
        ebgan_optimal_d=energies,real_energy=er,fake_energy=eg,gap=eg-er,
        total_variation=tv,margin_times_tv=margin*tv,
        discriminator_loss=float((p*energies+q*np.maximum(0.,margin-energies)).sum())))

def moving_discriminator(epsilon=.1,margin=2.):
    p=np.array([.5,.5])
    q0=p+np.array([epsilon,-epsilon])
    q1=p+np.array([-epsilon,epsilon])
    d0=np.where(p<q0,margin,0.)
    d1=np.where(p<q1,margin,0.)
    return plain(dict(p=p,q_before=q0,q_after=q1,d_before=d0,d_after=d1,
        old_generator_old_d=q0@d0,new_generator_old_d=q1@d0,new_generator_new_d=q1@d1))

def pull_away(embeddings):
    e=np.asarray(embeddings,dtype=float)
    n=np.linalg.norm(e,axis=1)
    if len(e)<2 or np.any(n==0): raise ValueError("PT needs at least two nonzero vectors.")
    u=e/n[:,None]
    cosine=u@u.T
    mask=~np.eye(len(e),dtype=bool)
    pt=(cosine[mask]**2).mean()
    grad=np.zeros_like(e)
    factor=4./(len(e)*(len(e)-1))
    for i in range(len(e)):
        for j in range(len(e)):
            if i==j:continue
            c=cosine[i,j]
            grad[i]+=factor*c*(e[j]/(n[i]*n[j])-c*e[i]/n[i]**2)
    return plain(dict(embeddings=e,cosine=cosine,ordered_cosine_sum=cosine[mask].sum(),
        mean_cosine=cosine[mask].mean(),paper_pt=pt,gradient=grad))

def finite_difference(f,x,step=1e-6):
    x=np.asarray(x,dtype=float)
    result=np.zeros_like(x)
    for index in np.ndindex(x.shape):
        high=x.copy();low=x.copy()
        high[index]+=step;low[index]-=step
        result[index]=(f(high)-f(low))/(2*step)
    return result

def magan_updates(real=(4.,3.8,3.6,3.7,3.2,3.,2.9,2.7),
                  fake=(6.,5.5,5.7,5.8,2.8,3.1,3.,3.),margin=5.,include_equal=True):
    """v3 uses previous_fake <= current_fake; v1 uses strict <."""
    m=float(margin);previous=float('inf');rows=[]
    for t,(r,f) in enumerate(zip(real,fake),1):
        cond=[r<m,r<f,previous<=f if include_equal else previous<f]
        new_m=float(r) if all(cond) else m
        rows.append(dict(epoch=t,real=float(r),fake=float(f),margin_before=m,
            previous_fake=None if np.isinf(previous) else previous,conditions=cond,
            updated=all(cond),margin_after=new_m))
        m=new_m;previous=float(f)
    return plain(dict(initial_margin=margin,include_equal=include_equal,epochs=rows))

def loss_sensitive(real_energy=.2,fake_energy=.4,distance=.1,weight=2.):
    violation=distance+real_energy-fake_energy
    active=violation>0.
    return dict(real_energy=real_energy,fake_energy=fake_energy,distance=distance,weight=weight,
        violation=violation,hinge=max(0.,violation),d_loss=real_energy+weight*max(0.,violation),
        d_real_derivative=1.+(weight if active else 0.),d_fake_derivative=-weight if active else 0.,
        g_loss=fake_energy)

def boxes_iou(a=(0.,0.,2.,2.),b=(.5,.5,2.5,2.5),true_score=.8,wrong_score=.5):
    a,b=np.array(a),np.array(b)
    side=np.maximum(0.,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]))
    intersection=float(np.prod(side))
    union=float(np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-intersection)
    iou=intersection/union;delta=1.-iou
    return plain(dict(a=a,b=b,intersection=intersection,union=union,iou=iou,delta=delta,
        true_score=true_score,wrong_score=wrong_score,score_gap=true_score-wrong_score,
        structured_hinge=max(0.,delta+wrong_score-true_score)))

def began_updates(real=(.8,.8,.6,.4,.4,.2),fake=(.2,.5,.3,.4,.1,.1),
                  gamma=.5,gain=.1,k0=.2):
    k=float(k0);rows=[]
    for t,(r,f) in enumerate(zip(real,fake),1):
        err=gamma*r-f
        raw=k+gain*err
        new=float(np.clip(raw,0.,1.))
        rows.append(dict(step=t,real=float(r),fake=float(f),k_before=k,
            d_loss=float(r-k*f),g_loss=float(f),balance_error=float(err),
            k_unclipped=raw,k_after=new,global_measure=float(r+abs(err))))
        k=new
    return plain(dict(gamma=gamma,gain=gain,k0=k0,steps=rows))

def energy_distribution_examples():
    a=np.array([0.,2.]);b=np.array([1.,1.])
    x=np.array([-1.,1.]);g=np.array([1.,1.])
    return plain(dict(real_energy_samples=a,fake_energy_samples=b,
        mean_gap=abs(a.mean()-b.mean()),
        exact_one_dimensional_w1=np.abs(np.sort(a)-np.sort(b)).mean(),
        real_data=x,generated_data=g,real_squared_energy=x*x,fake_squared_energy=g*g,
        real_data_mean=x.mean(),generated_data_mean=g.mean()))

def latent_interpolation(za=-1.,zb=1.,steps=5):
    alpha=np.linspace(0.,1.,steps)
    z=(1-alpha)*za+alpha*zb
    curve=np.column_stack((z,z*z))
    direct=(1-alpha[:,None])*np.array([za,za*za])+alpha[:,None]*np.array([zb,zb*zb])
    return plain(dict(alpha=alpha,z=z,generated_points=curve,direct_output_interpolation=direct))

def all_examples():
    e=np.array([[1.,.2],[-.4,.8],[.3,-.7]])
    pt=pull_away(e)
    fd=finite_difference(lambda x:pull_away(x)['paper_pt'],e)
    pt['finite_difference']=fd.tolist()
    pt['gradient_max_error']=float(np.max(np.abs(np.array(pt['gradient'])-fd)))
    cases={name:pull_away(v) for name,v in {
        'parallel':[[1,0],[1,0]],'opposite':[[1,0],[-1,0]],'orthogonal':[[1,0],[0,1]],
        'three_in_two_dimensions':[[1,0],[-.5,np.sqrt(3)/2],[-.5,-np.sqrt(3)/2]]}.items()}
    naive=[]
    for a in [.5,0.,-1.,-10.]:
        er=abs(1-a);ef=3*er
        naive.append(dict(a=a,real=er,fake=ef,unbounded_objective=er-ef,hinge_objective=er+max(0.,2.-ef)))
    return dict(structured_perceptron=structured_perceptron(),energy=energy_conventions(),
        duplicated_coordinates=energy_conventions([3.,4.,3.,4.]),
        one_step=ebgan_scalar_step(),already_above_margin=ebgan_scalar_step(margin=1.),
        naive_objective=naive,pointwise=pointwise_optimum(),moving_d=moving_discriminator(),
        pull_away_cases=cases,pull_away_gradient=pt,magan_v3=magan_updates(),
        magan_v1=magan_updates(include_equal=False),
        loss_sensitive_near=loss_sensitive(),loss_sensitive_far=loss_sensitive(distance=1.),
        boxes=boxes_iou(),began=began_updates(),
        began_clip_high=began_updates([1.],[0.],k0=.99),
        began_clip_low=began_updates([0.],[1.],k0=.01),
        distributions=energy_distribution_examples(),interpolation=latent_interpolation())

if __name__=='__main__':
    output=Path(__file__).resolve().parent/'outputs'
    output.mkdir(exist_ok=True)
    values=all_examples()
    (output/'numerics.json').write_text(json.dumps(plain(values),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(plain(values),ensure_ascii=False))
