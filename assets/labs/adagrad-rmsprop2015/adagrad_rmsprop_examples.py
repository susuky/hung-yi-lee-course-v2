"""Recompute the numerical examples for the 2015 AdaGrad/RMSprop recording."""
from pathlib import Path
import json, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent

def quadratic(a=2.0, b=-8.0, c=11.0, xs=(-1.0,1.0,4.0)):
    optimum = -b/(2*a)
    rows=[]
    for x in xs:
        gradient=2*a*x+b
        rows.append(dict(x=x,loss=a*x*x+b*x+c,gradient=gradient,
                         distance=abs(x-optimum),distance_from_gradient=abs(gradient)/(2*a),
                         newton_x=x-gradient/(2*a),
                         printed_minus_expression=abs(x-b/(2*a))))
    return dict(inputs=dict(a=a,b=b,c=c,xs=list(xs)),optimum=optimum,
                minimum=a*optimum**2+b*optimum+c,curvature=2*a,rows=rows)

def coordinate_comparison(kappa=(2.0,40.0), start=(3.0,.5)):
    k=np.array(kappa); w=np.array(start); g=k*w
    loss=lambda x:float(.5*np.dot(k,np.asarray(x)**2))
    rows=[]
    for label,axis,x in [('a',0,3.),('b',0,1.),('c',1,.5),('d',1,.1)]:
        rows.append(dict(label=label,axis=axis+1,coordinate=x,curvature=float(k[axis]),
                         gradient=float(k[axis]*x),distance=abs(x)))
    steps=[]
    for eta in [.1,.02]:
        nxt=w-eta*g
        steps.append(dict(eta=eta,delta=(-eta*g).tolist(),after=nxt.tolist(),loss=loss(nxt)))
    return dict(inputs=dict(kappa=list(kappa),start=list(start)),initial_loss=loss(w),
                gradient=g.tolist(),points=rows,sgd_steps=steps,
                stable_eta_upper=2/float(max(k)),newton_delta=(-w).tolist(),
                newton_after=[0.,0.],newton_loss=0.)

def gradient_statistics(kappa=(2.,40.), errors=(-2.,-1.,1.,2.)):
    rows=[]
    for curvature in kappa:
        gs=np.array(errors)*curvature
        rows.append(dict(curvature=curvature,errors=list(errors),gradients=gs.tolist(),
                         signed_mean=float(gs.mean()),mean_absolute=float(np.mean(abs(gs))),
                         sum_squares=float(np.dot(gs,gs)),rms=float(np.sqrt(np.mean(gs**2))),
                         root_sum_squares=float(np.linalg.norm(gs))))
    unequal=[]
    for curvature,es in [(kappa[0],[-100.,100.]),(kappa[1],[-.001,.001])]:
        gs=curvature*np.array(es)
        unequal.append(dict(curvature=curvature,errors=es,gradients=gs.tolist(),
                            rms=float(np.sqrt(np.mean(gs**2)))))
    return dict(inputs=dict(kappa=list(kappa),errors=list(errors)),same_probe_rows=rows,
                unequal_probe_rows=unequal)

def replay_gradients(gradients=(4.,2.,-1.,1.),eta=.1,alpha=.9,epsilon=0.,scale=1.):
    s=v=0.; wa=wr=0.; rows=[]
    for t, raw in enumerate(gradients,1):
        g=scale*raw; s+=g*g; v=alpha*v+(1-alpha)*g*g
        da=math.sqrt(s)+epsilon; dr=math.sqrt(v)+epsilon
        ua=-eta*g/da if da else 0.; ur=-eta*g/dr if dr else 0.
        wa+=ua;wr+=ur
        rows.append(dict(step=t,gradient=g,square=g*g,adagrad_sum=s,rmsprop_average=v,
                         adagrad_denominator=da,rmsprop_denominator=dr,
                         adagrad_coefficient=eta/da if da else 0.,
                         rmsprop_coefficient=eta/dr if dr else 0.,
                         adagrad_delta=ua,rmsprop_delta=ur,adagrad_w=wa,rmsprop_w=wr))
    return dict(inputs=dict(gradients=list(gradients),eta=eta,alpha=alpha,epsilon=epsilon,scale=scale),rows=rows)

def update_arithmetic():
    out=replay_gradients()
    out['first_step_comparison']=[replay_gradients([g])['rows'][0] for g in [2.,20.]]
    return out

def memory_and_scaling():
    gs=[20.]*8+[1.]*8
    out=replay_gradients(gs)
    out['scaled_replay']=replay_gradients(gs,scale=7.)
    out['positive_scale_max_delta_difference']=float(max(
        abs(a[key]-b[key]) for a,b in zip(out['rows'],out['scaled_replay']['rows'])
        for key in ['adagrad_delta','rmsprop_delta']))
    return out

def optimization(kappa=(2.,40.),start=(3.,.5),steps=200,epsilon=1e-8,
                 sgd_eta=.02,adagrad_eta=.2,rmsprop_eta=.1,alpha=.9):
    k=np.array(kappa,dtype=float); initial=np.array(start,dtype=float)
    methods={}
    configs=[('SGD',sgd_eta,None),('AdaGrad',adagrad_eta,None),
             ('RMSprop',rmsprop_eta,alpha),('RMSprop decay',rmsprop_eta,alpha)]
    for name,eta,a in configs:
        w=initial.copy();state=np.zeros_like(w)
        history=[dict(step=0,w=w.tolist(),loss=float(.5*np.dot(k,w*w)))]
        for t in range(1,steps+1):
            g=k*w
            current_eta=eta/math.sqrt(t) if name=='RMSprop decay' else eta
            if name=='SGD': denominator=np.ones_like(w)
            elif name=='AdaGrad':
                state+=g*g;denominator=np.sqrt(state)+epsilon
            else:
                state=a*state+(1-a)*g*g;denominator=np.sqrt(state)+epsilon
            delta=-current_eta*g/denominator
            w=w+delta
            history.append(dict(step=t,gradient=g.tolist(),state=state.tolist(),
                                denominator=denominator.tolist(),eta=current_eta,
                                delta=delta.tolist(),w=w.tolist(),loss=float(.5*np.dot(k,w*w))))
        methods[name]=dict(eta=eta,alpha=a,history=history,final=history[-1])
    return dict(inputs=dict(kappa=list(kappa),start=list(start),steps=steps,epsilon=epsilon,
                            sgd_eta=sgd_eta,adagrad_eta=adagrad_eta,rmsprop_eta=rmsprop_eta,alpha=alpha),
                objective='0.5 * sum(kappa_i * w_i**2)',methods=methods)

def evaluate():
    return dict(schema='adagrad-rmsprop2015-numerics-v1',groups={
        'quadratic':quadratic(),'coordinates':coordinate_comparison(),
        'statistics':gradient_statistics(),'updates':update_arithmetic(),
        'memory':memory_and_scaling(),'optimization':optimization()})

def make_figures(result, outdir=BASE):
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                         'figure.dpi':140,'savefig.facecolor':'white'})
    g=result['groups']
    paths=[]
    def save(fig,name):
        fig.tight_layout();fig.savefig(outdir/name,bbox_inches='tight');plt.close(fig);paths.append(str(outdir/name))
    q=g['quadratic'];a,b,c=(q['inputs'][k] for k in ['a','b','c'])
    values=q['inputs']['xs']+[q['optimum']];span=max(values)-min(values);xx=np.linspace(min(values)-.2*span,max(values)+.2*span,400)
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    ax[0].plot(xx,a*xx*xx+b*xx+c,color='#2766b0');ax[0].axvline(q['optimum'],color='#999',ls='--')
    ax[0].scatter(q['inputs']['xs'],[r['loss'] for r in q['rows']],color='#ce5535')
    for r in q['rows']:ax[0].annotate(f"x={r['x']:g}",(r['x'],r['loss']),xytext=(4,8),textcoords='offset points')
    ax[0].set(xlabel='x',ylabel='q(x)',title=f"Minimum at x = {q['optimum']:g}")
    ax[1].plot(xx,abs(2*a*xx+b),color='#2766b0')
    for r in q['rows']:
        ax[1].scatter(r['x'],abs(r['gradient']),color='#ce5535')
        ax[1].annotate(f"|g|={abs(r['gradient']):g}; distance={r['distance']:g}",(r['x'],abs(r['gradient'])),xytext=(3,7),textcoords='offset points',fontsize=9)
    ax[1].set(xlabel='x',ylabel='|gradient|',title=f"Distance = |gradient| / {q['curvature']:g}")
    save(fig,'01-quadratic.png')
    z=g['coordinates']; k=np.array(z['inputs']['kappa']);w=np.array(z['inputs']['start'])
    pts=np.array([w]+[r['after'] for r in z['sgd_steps']]+[[0,0]])
    ranges=[]
    for i in [0,1]:
        lo,hi=pts[:,i].min(),pts[:,i].max();p=max(.3,.2*(hi-lo));ranges.append((lo-p,hi+p))
    xx,yy=np.meshgrid(np.linspace(*ranges[0],220),np.linspace(*ranges[1],220))
    fig,ax=plt.subplots(figsize=(7.7,5.2));zz=.5*(k[0]*xx**2+k[1]*yy**2)
    ax.contour(xx,yy,zz,levels=12,colors='#c5cbd2',linewidths=.8)
    ax.scatter(*w,c='black',zorder=5,label=f"start ({w[0]:g}, {w[1]:g})")
    colors=['#d65c3c','#2766b0']
    for row,color in zip(z['sgd_steps'],colors):
        p=np.array(row['after']);ax.annotate('',xy=p,xytext=w,arrowprops=dict(arrowstyle='->',color=color,lw=2))
        ax.scatter(*p,color=color,label=f"SGD eta={row['eta']:g}; loss={row['loss']:.4g}")
    ax.annotate('',xy=(0,0),xytext=w,arrowprops=dict(arrowstyle='->',color='#20865f',lw=2))
    ax.scatter(0,0,color='#20865f',label='Newton: minimum in one step')
    ax.set(xlabel='w1',ylabel='w2',title=f"Curvatures {k[0]:g} and {k[1]:g}; initial loss {z['initial_loss']:g}")
    ax.legend(fontsize=9,loc='lower left',framealpha=1)
    save(fig,'02-coordinate-steps.png')
    z=g['statistics'];fig,ax=plt.subplots(1,2,figsize=(10,4))
    for row in z['same_probe_rows']:
        ex=np.linspace(min(row['errors']),max(row['errors']),301)
        line,=ax[0].plot(ex,row['curvature']*abs(ex),label=f"k={row['curvature']:g}, RMS={row['rms']:.3g}")
        ax[0].scatter(row['errors'],np.abs(row['gradients']),s=24,color=line.get_color())
    ax[0].set(xlabel='distance from minimum (signed)',ylabel='|gradient|',title='Same probe positions');ax[0].legend(fontsize=9)
    rows=z['unequal_probe_rows'];ax[1].bar([f"k={r['curvature']:g}" for r in rows],[r['rms'] for r in rows],color=['#2766b0','#20865f'])
    ax[1].set(yscale='log',ylabel='RMS gradient',title='Different visited distances')
    for i,r in enumerate(rows):ax[1].text(i,r['rms']*1.3,f"RMS={r['rms']:g}\n|error|={abs(r['errors'][0]):g}",ha='center',fontsize=9)
    ax[1].set_ylim(min(r['rms'] for r in rows)/3,max(r['rms'] for r in rows)*8)
    save(fig,'03-gradient-statistics.png')
    rows=g['updates']['rows'];ts=[r['step'] for r in rows]
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    for prefix,label,col in [('adagrad','AdaGrad','#2766b0'),('rmsprop','RMSprop','#ce5535')]:
        ax[0].plot(ts,[r[prefix+'_denominator'] for r in rows],'o-',label=label,color=col)
        ax[1].plot(ts,[r[prefix+'_delta'] for r in rows],'o-',label=label,color=col)
    for x in ax:x.set_xticks(ts);x.set_xlabel('update');x.legend()
    ax[0].set(ylabel='denominator',title='Update the state before dividing')
    ax[1].axhline(0,color='#aaa',lw=.8);ax[1].set(ylabel='actual delta w',title=f"eta={g['updates']['inputs']['eta']:g}")
    save(fig,'04-four-updates.png')
    rows=g['memory']['rows'];ts=[r['step'] for r in rows]
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    ax[0].step(ts,[r['gradient'] for r in rows],where='mid',color='#555');ax[0].set(xlabel='update',ylabel='gradient',title=f"Gradient: {rows[0]['gradient']:g} to {rows[-1]['gradient']:g}")
    for prefix,label,col in [('adagrad','AdaGrad','#2766b0'),('rmsprop','RMSprop','#ce5535')]:
        ax[1].plot(ts,[r[prefix+'_coefficient'] for r in rows],'o-',label=label,color=col,ms=3)
    switch=next((i+.5 for i in range(1,len(rows)) if rows[i]['gradient']!=rows[i-1]['gradient']),None)
    if switch is not None:ax[1].axvline(switch,color='#aaa',ls='--')
    ax[1].set(xlabel='update',ylabel='eta / denominator',title='How the old gradients remain');ax[1].legend()
    save(fig,'05-memory.png')
    z=g['optimization'];fig,ax=plt.subplots(1,3,figsize=(13,4))
    for name,run in z['methods'].items():
        hs=run['history'];ts=[r['step'] for r in hs];ws=np.array([r['w'] for r in hs])
        ax[0].semilogy(ts,[max(r['loss'],1e-30) for r in hs],label=name)
        ax[1].plot(ts,ws[:,0],label=name);ax[2].plot(ts,ws[:,1],label=name)
    for x in ax:x.set_xlabel('update')
    ax[0].set(ylabel='loss (log scale)',title=f"{z['inputs']['steps']} actual updates");ax[0].legend(fontsize=8,framealpha=1)
    ax[1].set(ylabel='w1',title=f"w1: curvature {z['inputs']['kappa'][0]:g}");ax[2].set(ylabel='w2',title=f"w2: curvature {z['inputs']['kappa'][1]:g}")
    save(fig,'06-optimization.png')
    return paths

if __name__=='__main__':
    result=evaluate()
    (BASE/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    paths=make_figures(result)
    print(json.dumps(dict(groups=list(result['groups']),figures=paths,
                         final={k:v['final'] for k,v in result['groups']['optimization']['methods'].items()}),ensure_ascii=False))
