"""秋季 2015 導論：24 組明列輸入與完整中間值。"""
from pathlib import Path
import argparse, itertools, json, math
import numpy as np
LAB=Path(__file__).resolve().parent

def sigmoid(x):
    x=np.asarray(x,dtype=float)
    return np.exp(-np.logaddexp(0,-x))
def plain(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {str(k):plain(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [plain(v) for v in x]
    return x
def dump(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(plain(x),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def argmax_first(x):return int(np.argmax(x))
def softmax(x):
    x=np.asarray(x,float);e=np.exp(x-x.max());return e/e.sum()
def bce(z,t):return np.logaddexp(0,z)-np.asarray(t)*z
def net_forward(params,x,target):
    W=np.asarray(params['W'],float);b=np.asarray(params['b'],float)
    v=np.asarray(params['v'],float);c=float(params['c']);x=np.asarray(x,float)
    z=W@x+b;h=sigmoid(z);o=float(v@h+c);p=float(sigmoid(o));delta=p-target
    gv=delta*h;gc=delta;dh=delta*v;dz=dh*h*(1-h);gW=np.outer(dz,x);gb=dz
    return dict(x=x,target=target,z=z,h=h,logit=o,p=p,loss=float(bce(o,target)),output_delta=delta,grad_v=gv,grad_c=gc,grad_h=dh,hidden_delta=dz,grad_W=gW,grad_b=gb,grad_x=W.T@dz,gradient=np.r_[gW.ravel(),gb,gv,gc])
def diamond(x):
    x=np.asarray(x,float);centers=np.array([-.75,-.25,.25,.75])
    nearest=np.abs(x[...,None]-centers).min(axis=-1)
    margin=.25-nearest.sum(axis=-1)
    return nearest,margin,(margin>=0).astype(int)
def run(data=None):
    d=data or json.loads((LAB/'data.json').read_text(encoding='utf-8'));R={}
    train=np.asarray(d['model_selection']['train']);valid=np.asarray(d['model_selection']['validation'])
    rows=[]
    for name,fn in [('constant_0.5',lambda x:np.full_like(x,.5)),('identity',lambda x:x),('square',lambda x:x*x)]:
        tp=fn(train[:,0]);vp=fn(valid[:,0])
        rows.append(dict(name=name,train_predictions=tp,train_squared_errors=(tp-train[:,1])**2,train_mse=float(np.mean((tp-train[:,1])**2)),validation_predictions=vp,validation_squared_errors=(vp-valid[:,1])**2,validation_mse=float(np.mean((vp-valid[:,1])**2))))
    R['model_selection']=dict(input=d['model_selection'],models=rows,selected=min(rows,key=lambda r:r['validation_mse'])['name'])
    q=d['neuron'];x=np.array(q['x']);w=np.array(q['w']);z=float(x@w+q['b']);p=float(sigmoid(z));delta=p-q['target']
    R['neuron']=dict(input=q,contributions=x*w,logit=z,p=p,bce=float(bce(z,q['target'])),delta=delta,grad_w=delta*x,grad_b=delta,grad_x=delta*w)
    q=d['network'];before=net_forward(q['params'],q['x'],q['target']);eta=q['learning_rate'];a=q['params']
    updated=dict(W=np.array(a['W'])-eta*before['grad_W'],b=np.array(a['b'])-eta*before['grad_b'],v=np.array(a['v'])-eta*before['grad_v'],c=a['c']-eta*before['grad_c'])
    R['network']=dict(input=q,parameter_order=['W00','W01','W10','W11','b0','b1','v0','v1','c'],before=before,updated_params=updated,after=net_forward(updated,q['x'],q['target']))
    W=np.array(a['W']);b=np.array(a['b']);v=np.array(a['v']);c=a['c'];X=np.array(d['composition_points'])
    effective_w=v@W;effective_b=float(v@b+c)
    R['affine_composition']=dict(input=dict(params=a,points=X),effective_w=effective_w,effective_b=effective_b,hidden_linear=X@W.T+b,two_layer_outputs=(X@W.T+b)@v+c,collapsed_outputs=X@effective_w+effective_b,nonlinear_hidden=sigmoid(X@W.T+b),nonlinear_outputs=sigmoid(X@W.T+b)@v+c)
    q=d['visual'];X=np.array(q['descriptors']);centers=np.array(q['centers']);dist=((X[:,None,:]-centers[None,:,:])**2).sum(2);assign=dist.argmin(1);onehot=np.eye(len(centers))[assign]
    R['visual_quantization']=dict(input=q,squared_distances=dist,assignments=assign,one_hot=onehot,histogram=onehot.sum(0),mean_histogram=onehot.mean(0),tie_rule='first codeword')
    gamma=d['soft_gamma'];kernel=np.exp(-.5*gamma*dist);codes=kernel/kernel.sum(1,keepdims=True)
    R['soft_codebook']=dict(input=dict(descriptors=X,centers=centers,gamma=gamma),kernel=kernel,row_denominators=kernel.sum(1),codes=codes,sum_pool=codes.sum(0),mean_pool=codes.mean(0),max_pool=codes.max(0))
    q=d['llc'];x=np.array(q['x']);B=np.array(q['basis_columns']).T;Delta=x[:,None]-B;C=Delta.T@Delta+q['beta']*np.eye(B.shape[1]);vsol=np.linalg.solve(C,np.ones(B.shape[1]));alpha=vsol/vsol.sum();res=x-B@alpha
    R['llc']=dict(input=q,B=B,Delta=Delta,C=C,inverse_times_ones=vsol,normalizer=float(vsol.sum()),alpha=alpha,reconstruction=B@alpha,residual=res,data_term=float(res@res),regularizer=float(q['beta']*(alpha@alpha)),objective=float(res@res+q['beta']*(alpha@alpha)),gradient=2*C@alpha,constraint_sum=float(alpha.sum()),lagrange_multiplier=float(-2/(vsol.sum())))
    positions=np.array(d['visual']['horizontal_positions']);regions=[np.ones(len(X),bool),positions<.5,positions>=.5];raw=[];norm=[]
    for mask in regions:
        h=onehot[mask].sum(0);raw.append(h);norm.append(h/h.sum() if h.sum() else h)
    concat=np.concatenate(norm);mapped=np.sqrt(concat);feature=mapped/np.linalg.norm(mapped)
    comparison=np.array(d['comparison_histogram']);h=onehot.sum(0);hn=h/h.sum();cn=comparison/comparison.sum()
    R['spatial_pooling']=dict(input=dict(horizontal_positions=positions,one_hot=onehot,comparison_histogram=comparison),region_names=['whole','left','right'],region_masks=np.array(regions),region_counts=np.array(raw),region_l1=np.array(norm),stacked=concat,hellinger_map=mapped,final_l2=feature,hellinger_kernel=float(np.sqrt(hn*cn).sum()),explicit_dot=float(np.sqrt(hn)@np.sqrt(cn)))
    q=d['encoding_tables']
    R['encoding_source_tables']=dict(input=q,fisher_per_region=2*80*256,fisher_voc_full=8*2*80*256,sv_per_region=1024*129,sv_voc_full=8*1024*129,vq_voc_full=8*25000,caltech_regions=1+4+16,voc_regions=1+3+4,fisher_vq_mAP_points=q['voc']['Fisher']-q['voc']['VQ'])
    rows=[]
    for dims in d['architectures']:
        layers=[dict(input=dims[i],output=dims[i+1],weights=dims[i]*dims[i+1],bias=dims[i+1],total=(dims[i]+1)*dims[i+1]) for i in range(len(dims)-1)]
        rows.append(dict(dimensions=dims,layers=layers,weights=sum(x['weights'] for x in layers),biases=sum(x['bias'] for x in layers),total=sum(x['total'] for x in layers)))
    R['parameter_counts']=dict(input=d['architectures'],architectures=rows,shallow125_minus_deep14=rows[0]['total']-rows[3]['total'])
    q=d['seide'];base=q['depth_rows'][0][2];rows=[dict(layers=l,width=w,wer=wer,absolute_reduction=base-wer,relative_reduction=(base-wer)/base) for l,w,wer in q['depth_rows']]
    R['seide_depth']=dict(input=q,rows=rows,paper_shallow4634_vs_deep7=dict(shallow=22.4,deep=17.1,absolute=22.4-17.1,relative=(22.4-17.1)/22.4),slide_shallow4634_vs_deep7=dict(shallow=22.6,deep=17.1,absolute=22.6-17.1,relative=(22.6-17.1)/22.6))
    rows=[];even=[]
    for bits in itertools.product([0,1],repeat=4):
        xors=[];xnors=[];u=bits[0];v=bits[0]
        for b in bits[1:]:u=u^b;v=1-(v^b);xors.append(u);xnors.append(v)
        target=int(sum(bits)%2==0)
        rows.append(dict(bits=bits,ones=sum(bits),even=target,xor_steps=xors,xor_then_not=1-u,xnor_steps=xnors))
        if target:even.append(bits)
    general=[]
    for n in range(2,7):
        count=0
        for bits in itertools.product([0,1],repeat=n):
            out=bits[0]
            for b in bits[1:]:out=1-(out^b)
            count+=out==int(sum(bits)%2==0)
        general.append(dict(inputs=n,gates=n-1,worlds=2**n,xnor_even_correct=count,dnf_terms=2**(n-1),dnf_literals=n*2**(n-1)))
    R['parity']=dict(input=dict(bits=4,example=[1,0,1,0]),truth_table=rows,even_dnf_terms=even,general=general)
    q=d['bump'];x=np.array(q['points']);slopes=q['slopes'];rows=[]
    for a in slopes:
        left=sigmoid(a*(x-q['left']));right=sigmoid(a*(x-q['right']));rows.append(dict(slope=a,left=left,right=right,bump=left-right))
    R['sigmoid_bump']=dict(input=q,target_half_open=((x>=q['left'])&(x<q['right'])).astype(int),rows=rows)
    compact=[]
    for q in d['compact_cases']:
        compact.append(dict(**q,mass=1-q['delta'],maximum_error=float(sigmoid(-q['a']*q['delta'])),mass_exceeds_target=(1-q['delta'])>1-q['epsilon'],error_below_target=float(sigmoid(-q['a']*q['delta']))<q['epsilon']))
    R['compact_approximation']=dict(input=d['compact_cases'],distribution='Uniform[-1,1]',target='1{x>=0}',compact='[-1,-delta] union [delta,1]',cases=compact)
    q=d['interpolation'];x=np.array(q['x']);y=np.array(q['y']);affine=np.column_stack([np.ones(len(x)),2*x+1,x-1]);hidden=(affine>=0).astype(int);coeff=np.array([y[0],y[1]-y[0],y[2]-y[1]])
    smooth=np.column_stack([np.ones(len(x)),sigmoid(q['smooth_slope']*(x+.5)),sigmoid(q['smooth_slope']*(x-1))]);smooth_w=np.linalg.solve(smooth,y)
    R['finite_interpolation']=dict(input=q,affine=affine,threshold_hidden=hidden,coefficients=coeff,exact_outputs=hidden@coeff,smooth_hidden=smooth,smooth_coefficients=smooth_w,smooth_outputs=smooth@smooth_w)
    xs=np.array(d['tent_points']);current=xs;states=[]
    for layer in range(1,4):
        relus=np.maximum(current[:,None]-np.array([0,.5,1]),0);nxt=relus@np.array([2,-4,2]);states.append(dict(layer=layer,input=current,relu_features=relus,output=nxt));current=nxt
    R['tent_composition']=dict(input=dict(x=xs,knots=[0,.5,1],coefficients=[2,-4,2]),layers=states)
    q=d['diamond'];points=np.array(q['points']);near,margin,labels=diamond(points);grid=np.array(list(itertools.product(q['grid_coordinates'],repeat=2)));gn,gm,gl=diamond(grid)
    R['diamond_target']=dict(input=q,centers=[-.75,-.25,.25,.75],nearest_coordinate_distances=near,margin=margin,labels=labels,grid_points=grid,grid_distances=gn,grid_margin=gm,grid_labels=gl,source_role='自訂重建：16個中心的L1半徑0.25菱形，完整資料由此公式產生')
    rows=[]
    for weight in d['gradient_depth']['weights']:
        for L in d['gradient_depth']['depths']:
            a=.5;steps=[];deriv=1.
            for layer in range(L):
                z=weight*a-weight/2;a=float(sigmoid(z));local=weight*a*(1-a);deriv*=local;steps.append(dict(layer=layer+1,z=z,a=a,local_derivative=local,cumulative_derivative=deriv))
            rows.append(dict(weight=weight,bias=-weight/2,depth=L,steps=steps,derivative=deriv))
    R['gradient_depth']=dict(input=d['gradient_depth'],rows=rows)
    q=d['ranking'];quality=np.array(q['quality']);position=np.array(q['position_weights']);redundancy=np.array(q['redundancy']);rows=[]
    for order in itertools.permutations(range(3)):
        base=float(quality[list(order)]@position);pen=float(q['penalty']*redundancy[order[0],order[1]]);rows.append(dict(order=order,position_terms=quality[list(order)]*position,base_score=base,first_pair_penalty=pen,score=base-pen))
    best=argmax_first([r['score'] for r in rows]);R['ranking']=dict(input=q,candidates=rows,best=rows[best],independent_without_permutation=[int(quality.argmax())]*3)
    q=d['sequence'];U=np.array(q['unary']);T=np.array(q['transition']);rows=[]
    for labels in itertools.product(range(U.shape[1]),repeat=len(U)):
        us=[U[t,k] for t,k in enumerate(labels)];ts=[T[labels[t-1],labels[t]] for t in range(1,len(labels))];rows.append(dict(labels=labels,unary_terms=us,transition_terms=ts,score=float(sum(us)+sum(ts))))
    scores=np.array([r['score'] for r in rows]);prob=softmax(scores)
    for row,p in zip(rows,prob):row['probability']=float(p)
    dp=[U[0].tolist()];bp=[[-1]*U.shape[1]];candidates=[]
    for t in range(1,len(U)):
        cand=np.array(dp[-1])[:,None]+T+U[t][None,:];dp.append(cand.max(0).tolist());bp.append(cand.argmax(0).tolist());candidates.append(cand)
    last=argmax_first(dp[-1]);path=[last]
    for t in range(len(U)-1,0,-1):path.append(bp[t][path[-1]])
    path=path[::-1]
    R['sequence']=dict(input=q,candidates=rows,dp_candidates=candidates,dp_values=dp,backpointers=bp,dp_path=path,independent=U.argmax(1),logZ=float(np.log(np.exp(scores-scores.max()).sum())+scores.max()),marginals=[[sum(row['probability'] for row in rows if row['labels'][t]==k) for k in range(U.shape[1])] for t in range(len(U))],tie_rule='first predecessor then first final label')
    q=d['summary'];length=np.array(q['length']);value=np.array(q['value']);red=np.array(q['redundancy']);rows=[]
    for bits in itertools.product([0,1],repeat=3):
        idx=np.flatnonzero(bits);cost=int(length@bits);terms=[float(red[i,j]) for i,j in itertools.combinations(idx,2)];score=float(value@bits-sum(terms))
        rows.append(dict(bits=bits,length=cost,value=float(value@bits),redundancy_terms=terms,score=score,feasible=cost<=q['budget']))
    valid=[r for r in rows if r['feasible']];R['summary']=dict(input=q,candidates=rows,best=valid[argmax_first([r['score'] for r in valid])])
    q=d['detection'];boxes=np.array(q['boxes']);gold=np.array(q['gold'])
    def iou(a,b):
        side=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]));inter=float(side.prod());aa=float(np.prod(a[2:]-a[:2]));ab=float(np.prod(b[2:]-b[:2]));return dict(intersection=inter,area_a=aa,area_b=ab,union=aa+ab-inter,iou=inter/(aa+ab-inter))
    pair=[[iou(a,b)['iou'] for b in boxes] for a in boxes];kept=[];steps=[]
    for i in sorted(range(len(boxes)),key=lambda k:(-q['scores'][k],k)):
        comparisons=[dict(previous=k,iou=pair[i][k]) for k in kept];suppress=any(x['iou']>q['nms_threshold'] for x in comparisons);steps.append(dict(candidate=i,comparisons=comparisons,suppressed=suppress))
        if not suppress:kept.append(i)
    R['detection']=dict(input=q,gold_comparisons=[iou(x,gold) for x in boxes],pairwise_iou=pair,nms_steps=steps,kept=kept)
    q=d['pose'];U=np.array(q['unary']);A=np.array(q['root_left']);B=np.array(q['root_right']);rows=[]
    for labels in itertools.product(range(2),repeat=3):
        unary=[U[t,k] for t,k in enumerate(labels)];edge=[A[labels[0],labels[1]],B[labels[0],labels[2]]];rows.append(dict(labels=labels,unary=unary,edges=edge,score=float(sum(unary)+sum(edge))))
    left=U[1][None,:]+A;right=U[2][None,:]+B;root_scores=U[0]+left.max(1)+right.max(1);root=argmax_first(root_scores);best=[root,int(left[root].argmax()),int(right[root].argmax())]
    R['pose']=dict(input=q,candidates=rows,left_candidates=left,right_candidates=right,left_message=left.max(1),right_message=right.max(1),root_scores=root_scores,best=best,independent=U.argmax(1),joint_candidates=8)
    q=d['grade'];weights=np.array(q['weights']);scores=np.array(q['scores'])
    R['course_grade']=dict(input=q,contributions=weights*scores,final=float(weights@scores),days_per_homework=[21,21,21])
    return plain(R)

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default=str(LAB/'data.json'));p.add_argument('--output',default=str(LAB/'results.json'))
    a=p.parse_args();result=run(json.loads(Path(a.data).read_text(encoding='utf-8')));dump(a.output,result)
    print(json.dumps({'groups':list(result),'output':a.output},ensure_ascii=False))
if __name__=='__main__':main()
