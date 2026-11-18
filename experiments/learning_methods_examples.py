"""重算半監督與持續學習講義中的小例子；只使用 Python 標準函式庫。"""
from pathlib import Path
import json
import math

def gaussian(x, mean, variance):
    return math.exp(-(x-mean)**2/(2*variance))/math.sqrt(2*math.pi*variance)

def em_example():
    labelled=[(0.0,0),(4.0,1)]
    unlabelled=[1.0,3.0]
    means=[0.0,4.0]
    priors=[0.5,0.5]
    variance=4.0
    def likelihood():
        total=sum(math.log(priors[k]*gaussian(x,means[k],variance)) for x,k in labelled)
        total+=sum(math.log(sum(priors[k]*gaussian(x,means[k],variance) for k in range(2))) for x in unlabelled)
        return total
    history=[{'iteration':0,'means':means[:],'variance':variance,'log_likelihood':likelihood()}]
    first_responsibilities=None
    first_variance_contributions=None
    for iteration in range(1,11):
        responsibilities=[]
        for x in unlabelled:
            weights=[priors[k]*gaussian(x,means[k],variance) for k in range(2)]
            responsibilities.append([w/sum(weights) for w in weights])
        if first_responsibilities is None:
            first_responsibilities=responsibilities
        weighted=[(x,[float(k==0),float(k==1)]) for x,k in labelled]+list(zip(unlabelled,responsibilities))
        counts=[sum(r[k] for x,r in weighted) for k in range(2)]
        means=[sum(r[k]*x for x,r in weighted)/counts[k] for k in range(2)]
        priors=[n/len(weighted) for n in counts]
        variance=sum(sum(r[k]*(x-means[k])**2 for k in range(2)) for x,r in weighted)/len(weighted)
        if iteration==1:
            first_variance_contributions=[sum(r[k]*(x-means[k])**2 for k in range(2)) for x,r in weighted]
        history.append({'iteration':iteration,'means':means[:],'variance':variance,'log_likelihood':likelihood()})
    assert all(b['log_likelihood']>=a['log_likelihood']-1e-10 for a,b in zip(history,history[1:]))
    return {'labelled':labelled,'unlabelled':unlabelled,'first_responsibilities':first_responsibilities,'first_variance_contributions':first_variance_contributions,'variance_denominator':len(labelled)+len(unlabelled),'history':history}

def entropy(probabilities):
    return -sum(p*math.log(p) for p in probabilities if p>0)

def pseudo_example():
    p=[0.7,0.3]
    q=p[:]
    z=[math.log(x) for x in p]
    def softmax(logits):
        e=[math.exp(x-max(logits)) for x in logits]
        return [x/sum(e) for x in e]
    def fixed_cross_entropy(logits):
        return -sum(target*math.log(prob) for target,prob in zip(q,softmax(logits)))
    def model_entropy(logits):
        return entropy(softmax(logits))
    def finite_difference(fn):
        result=[]
        for j in range(len(z)):
            plus=z[:]; minus=z[:]
            plus[j]+=1e-5; minus[j]-=1e-5
            result.append((fn(plus)-fn(minus))/(2e-5))
        return result
    H=entropy(p)
    entropy_gradient=[-prob*(math.log(prob)+H) for prob in p]
    ce_fd=finite_difference(fixed_cross_entropy)
    entropy_fd=finite_difference(model_entropy)
    assert abs(fixed_cross_entropy(z)-H)<1e-12
    assert all(abs(g)<1e-9 for g in ce_fd)
    assert all(abs(a-b)<1e-9 for a,b in zip(entropy_gradient,entropy_fd))
    return {'prediction':p,'hard_gradient':[p[0]-1,p[1]],'same_soft_gradient':[0,0],
            'same_soft_loss':fixed_cross_entropy(z),'same_soft_gradient_finite_difference':ce_fd,
            'entropy_loss':H,'entropy_logit_gradient':entropy_gradient,
            'entropy_gradient_finite_difference':entropy_fd,
            'entropy':{str(v):entropy([v,1-v]) for v in [0.5,0.7,0.99]}}

def graph_energy(y):
    edges=[(0,1,2),(0,2,3),(1,2,1),(2,3,1)]
    return sum(w*(y[i]-y[j])**2 for i,j,w in edges)

def graph_example():
    W=[[0,2,3,0],[2,0,1,0],[3,1,0,1],[0,0,1,0]]
    L=[[sum(W[i])*(i==j)-W[i][j] for j in range(4)] for i in range(4)]
    examples=[[1,1,1,0],[0,1,1,0],[1,13/14,11/14,0]]
    result=[]
    for y in examples:
        matrix=sum(y[i]*L[i][j]*y[j] for i in range(4) for j in range(4))
        pair_half=0.5*sum(W[i][j]*(y[i]-y[j])**2 for i in range(4) for j in range(4))
        edge_once=graph_energy(y)
        assert abs(matrix-edge_once)<1e-12 and abs(pair_half-edge_once)<1e-12
        result.append({'y':y,'edge_once':edge_once,'half_all_ordered_pairs':pair_half,'matrix_energy':matrix})
    y=examples[-1]
    assert abs(3*y[1]-y[2]-2)<1e-12 and abs(5*y[2]-y[1]-3)<1e-12
    return {'W':W,'L':L,'examples':result}

def continual_example():
    rows=[]
    for name,b in [('unconstrained',[0,0]),('uniform_strong',[10,10]),('selective',[0.1,10])]:
        theta=[2/(1+v) for v in b]
        rows.append({'method':name,'importance':b,'theta':theta,'old_loss':0.1*theta[0]**2+10*theta[1]**2,'new_loss':sum((x-2)**2 for x in theta)})
    old_direction=[1.0,0.0]
    candidate=[-2.0,1.0]
    dot=sum(x*y for x,y in zip(old_direction,candidate))
    projected=[candidate[i]-dot*old_direction[i]/sum(v*v for v in old_direction) for i in range(2)]
    assert sum(x*y for x,y in zip(old_direction,projected))>=-1e-12
    R=[[0.1,0.1,0.1],[0.9,0.2,0.15],[0.8,0.88,0.3],[0.75,0.84,0.86]]
    return {'quadratic':rows,'gem':{'old_direction':old_direction,'candidate':candidate,'projected':projected,'old_loss_before':0.5,'old_loss_after_candidate':0.5*(-0.2-1)**2,'old_loss_after_projected':0.5},'evaluation':{'R':R,'accuracy':sum(R[-1])/3,'backward_transfer':sum(R[-1][j]-R[j+1][j] for j in range(2))/2,'forward_transfer':sum(R[j][j]-R[0][j] for j in range(1,3))/2}}

def main():
    result={'em':em_example(),'pseudo_label':pseudo_example(),'graph':graph_example(),'continual':continual_example()}
    path=Path(__file__).resolve().parents[1]/'experiments/output/learning-methods/verified-examples.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
