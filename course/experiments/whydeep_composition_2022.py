from pathlib import Path
import itertools, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/output/whydeep-composition-2022'
FIG = ROOT / 'assets/figures/why-deep-composition-2022'

def relu(x):
    return np.maximum(x, 0.)

def fold(x):
    """The corrected lecture V-fold, on [0,1]."""
    return 2*relu(x-.5)+2*relu(.5-x)

def composed(x, depth, corrected=True):
    y = np.asarray(x, dtype=float)
    for _ in range(depth):
        y = fold(y) if corrected else np.abs(y-.5)
    return y

def dense_fold(x, depth):
    """Width-two affine/ReLU hidden layers and one linear output."""
    h = np.asarray(x, dtype=float).reshape(-1, 1)
    trace = []
    for k in range(depth):
        W = np.array([[1.],[-1.]]) if k == 0 else np.array([[2.,2.],[-2.,-2.]])
        z = h @ W.T + np.array([-.5,.5])
        h = relu(z)
        trace.append({'preactivation':z.tolist(),'hidden':h.tolist()})
    return 2*h.sum(axis=1), trace

def tent(x):
    return 2*relu(x)-4*relu(x-.5)+2*relu(x-1.)

def square_deep(x, depth):
    x = np.asarray(x,dtype=float)
    g = x.copy()
    y = x.copy()
    for s in range(1,depth+1):
        g = tent(g)
        y = y - 4.**(-s)*g
    return y

def square_shallow(x, intervals):
    """Uniform chord interpolant, represented as a hinge sum."""
    x = np.asarray(x,dtype=float)
    knots = np.arange(1,intervals)/intervals
    return x/intervals + (2/intervals)*relu(x[...,None]-knots).sum(axis=-1)

def xnor_chain(bits):
    state = int(bits[0])
    trace = []
    for b in bits[1:]:
        state = int(state == b)
        trace.append(state)
    return state, trace

def even_parity(bits):
    return int(sum(bits)%2 == 0)

def run():
    x = np.linspace(0,1,1025)
    fold_rows = []
    for depth in (1,2,3,6,10):
        dense, _ = dense_fold(x,depth)
        fold_rows.append({'depth':depth,'hidden_units':2*depth,
            'dense_parameter_slots':6*depth+1,'linear_pieces':2**depth,
            'one_hidden_min_units':2**depth-1,
            'one_hidden_min_parameter_slots':3*(2**depth-1)+1,
            'dense_vs_composition_max_difference':float(np.max(np.abs(dense-composed(x,depth))))})
    _, trace = dense_fold([.1875],3)
    point = {'x':.1875,'corrected':[float(composed(.1875,k)) for k in (1,2,3)],
             'old_unscaled':[float(composed(.1875,k,False)) for k in (1,2,3)],'hidden_trace':trace}
    parity = []
    for bits in itertools.product((0,1),repeat=4):
        out, states=xnor_chain(bits)
        parity.append({'bits':list(bits),'states':states,'output':out,'even':even_parity(bits)})
    odd_case = {'bits':[1,0,1], 'chain':xnor_chain([1,0,1])[0], 'even_parity':even_parity([1,0,1])}
    square_rows=[]
    for m in range(0,7):
        n=2**m
        midpoint=(np.arange(n)+.5)/n
        error=square_deep(midpoint,m)-midpoint**2
        square_rows.append({'stages':m,'intervals':n,'interior_hinges':n-1,
          'max_error_analytic':4.**(-(m+1)), 'max_error_midpoints':float(error.max()),
          'shallow_vs_deep_max_difference':float(np.max(np.abs(square_deep(x,m)-square_shallow(x,n))))})
    sqpoint=[]
    for s in range(1,5):
        sqpoint.append({'stage':s,'g_s':float(1-composed(.1875,s)),
            'correction':float(4.**(-s)*(1-composed(.1875,s))),
            'f_s':float(square_deep(.1875,s))})
    results={'domain':[0,1],'dtype':'float64','fold_resources':fold_rows,'fold_point':point,
             'parity_four_bits':parity,'odd_xnor_counterexample':odd_case,
             'even_parity_minterms':[''.join(map(str,r['bits'])) for r in parity if r['even']],
             'square_errors':square_rows,'square_point':{'x':.1875,'x_squared':.1875**2,'stages':sqpoint},
             'source':'Corrected whydeep v4 p18-21; Yarotsky 1610.01145v3 Proposition 2 p7-8.'}
    OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
    (OUT/'results.json').write_text(json.dumps(results,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
    colors=['#196b83','#b54b33','#7c4fa0']
    fig,axs=plt.subplots(3,2,figsize=(10,8.2),sharex=True,sharey=True)
    for k in range(1,4):
        for j,correct in enumerate((False,True)):
            ax=axs[k-1,j];ax.plot(x,composed(x,k,correct),color=colors[k-1],lw=2.2)
            ax.set_title(('Old coefficient 1' if not correct else 'Corrected coefficient 2')+f' | stage {k}')
            ax.set(xlim=(0,1),ylim=(-.03,1.05),ylabel='output')
            ax.grid(alpha=.22);ax.set_xticks([0,.25,.5,.75,1])
    axs[-1,0].set_xlabel('input x');axs[-1,1].set_xlabel('input x')
    fig.tight_layout();fig.savefig(FIG/'fold-coefficient-comparison.webp');plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.6))
    d=np.arange(1,11)
    ax.plot(d,6*d+1,'o-',label='Width-two deep: 6K+1 parameter slots',color=colors[0])
    ax.plot(d,3*(2**d-1)+1,'s--',label='One hidden layer: at least 3(2^K-1)+1',color=colors[1])
    ax.set(yscale='log',xlabel='Hidden depth K in the constructed deep network',ylabel='Parameter slots (log scale)')
    ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(FIG/'fold-resources.webp');plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4.7))
    axs[0].plot(x,x*x,color='#333',lw=2,label='x²')
    for m,col in zip((0,1,2),colors):
        axs[0].plot(x,square_deep(x,m),color=col,label=f'f_{m}: {2**m} intervals')
    axs[0].set(xlabel='x',ylabel='value');axs[0].legend();axs[0].grid(alpha=.2)
    for m,col in zip((0,1,2),colors):
        axs[1].plot(x,square_deep(x,m)-x*x,color=col,label=f'f_{m} - x²')
    axs[1].set(xlabel='x',ylabel='Interpolation error');axs[1].legend();axs[1].grid(alpha=.2)
    fig.tight_layout();fig.savefig(FIG/'square-refinement.webp');plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4.6))
    for s,col in zip((1,2,3),colors):
        axs[0].plot(x,tent(x) if s==1 else 1-composed(x,s),color=col,label=f'g_{s}')
        axs[1].plot(x,4.**(-s)*(1-composed(x,s)),color=col,label=f'4^(-{s}) g_{s}')
    axs[0].set(xlabel='x',ylabel='Sawtooth output')
    axs[1].set(xlabel='x',ylabel='Amount subtracted from previous interpolant')
    for ax in axs: ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(FIG/'square-corrections.webp');plt.close(fig)
    return results

if __name__=='__main__':
    r=run()
    print(json.dumps(r,ensure_ascii=False,indent=2))
