"""Small, editable calculations for the 2016 PM2.5 assignment."""
from pathlib import Path
import json,math,csv,io
import numpy as np
OUT=Path(__file__).resolve().parent

def pack(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    if isinstance(x,dict): return {k:pack(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [pack(v) for v in x]
    return x

def monthly_windows():
    blocks=[np.arange(1,7),np.arange(101,107),np.arange(201,207)]
    width=3
    safe=[{"month":m+1,"start":s,"x":a[s:s+width].tolist(),"y":int(a[s+width])} for m,a in enumerate(blocks) for s in range(len(a)-width)]
    joined=np.concatenate(blocks)
    bad=[{"start":s,"x":joined[s:s+width].tolist(),"y":int(joined[s+width])} for s in range(len(joined)-width) if s//6!=(s+width)//6]
    return {"blocks":blocks,"width":width,"safe":safe,"cross_month_examples":bad,"safe_count":len(safe),"naive_count":len(joined)-width,"real_hours_per_month":480,"real_windows_per_month":480-9,"real_windows":12*(480-9),"real_bad_windows":11*9}

def source_window():
    pm=np.array([26,39,36,35,31,28,25,20,19,30,41],float)
    x0=pm[:9];x1=pm[1:10]
    return {"pm25":pm,"first":{"x":x0,"y":pm[9],"last_value":x0[-1],"squared_error":(x0[-1]-pm[9])**2},"second":{"x":x1,"y":pm[10]},"official_test0_pm25":[27,13,24,29,41,30,29,27,28]}

def flattening():
    x=np.array([[1,2,3],[10,20,30]],float)
    w=np.array([1,2,3,.1,.2,.3])
    return {"sensor_by_time":x,"sensor_major":x.reshape(-1),"time_major":x.T.reshape(-1),"weights":w,"sensor_major_dot":x.reshape(-1)@w,"wrong_order_dot":x.T.reshape(-1)@w,"parameters":{"pm9":10,"all9":163,"wind9":181,"pm9_square":19}}

def rainfall():
    raw=["NR","0","0.5","-1"]
    converted=[0.0 if s=="NR" else float(s) for s in raw]
    return {"raw":raw,"converted":converted,"sum":sum(converted),"nr_is_zero_policy":"Only the literal NR token is mapped to zero. All numeric values, including -1, are retained."}

def normalization():
    x=np.array([[10,100],[20,120],[30,140]],float)
    test=np.array([[40,160]],float)
    mu=x.mean(0);scale=x.std(0)
    joined=np.concatenate([x,test])
    return {"train":x,"test":test,"mu":mu,"population_std":scale,"train_z":(x-mu)/scale,"test_z":(test-mu)/scale,"wrong_joined_mu":joined.mean(0),"wrong_joined_std":joined.std(0),"wrong_test_z":(test-joined.mean(0))/joined.std(0)}

def gradient_step():
    x=np.array([[1,2],[2,0],[0,1]],float);y=np.array([3,2,1],float)
    d=np.column_stack([np.ones(3),x]);theta=np.array([.5,.2,-.3]);lam=.1;eta=.05
    def objective(v): return np.mean((d@v-y)**2)+lam*np.sum(v[1:]**2)
    pred=d@theta;r=pred-y
    data_g=2*d.T@r/len(y);reg_g=np.r_[0,2*lam*theta[1:]];g=data_g+reg_g
    new=theta-eta*g;eps=1e-6
    fd=np.array([(objective(theta+eps*np.eye(3)[j])-objective(theta-eps*np.eye(3)[j]))/(2*eps) for j in range(3)])
    return {"x":x,"y":y,"design":d,"theta":theta,"lambda":lam,"eta":eta,"predictions":pred,"residual":r,"per_example_data_gradient":2*r[:,None]*d,"data_gradient":data_g,"regularization_gradient":reg_g,"gradient":g,"finite_difference":fd,"new_theta":new,"loss_before":objective(theta),"loss_after":objective(new),"predictions_after":d@new}

def scalar_rates():
    target=3.0;curvature=8.0
    paths=[]
    for eta in [.01,.1,.25,.3]:
        th=0.;history=[]
        for step in range(13):
            history.append({"step":step,"theta":th,"loss":4*(th-target)**2,"gradient":curvature*(th-target)})
            if step<12: th-=eta*curvature*(th-target)
        paths.append({"eta":eta,"error_multiplier":1-eta*curvature,"history":history})
    return {"target":target,"curvature":curvature,"strict_stability_interval":[0,2/curvature],"paths":paths}

def hessian_rate():
    x=np.array([[-1,2],[0,-1],[2,1]],float);d=np.column_stack([np.ones(3),x]);h=2*d.T@d/3
    eig=np.linalg.eigvalsh(h);eta=1/eig[-1];y=np.array([0,1,3],float);th=np.zeros(3)
    traj=[]
    for i in range(5):
        traj.append({"step":i,"theta":th.copy(),"mse":np.mean((d@th-y)**2)})
        if i<4: th-=eta*2*d.T@(d@th-y)/3
    return {"x":x,"y":y,"hessian":h,"eigenvalues":eig,"L":eig[-1],"eta":eta,"strict_upper_bound":2/eig[-1],"trajectory":traj}

def ridge_bias():
    x=np.array([-1,0,1],float);y=2+x;rows=[]
    for lam in [0,.1,1,10]:
        w=(2/3)/(2/3+lam);b=2.
        mse=np.mean((b+w*x-y)**2)
        bp=2/(1+lam)
        rows.append({"lambda":lam,"bias":b,"w":w,"predictions":b+w*x,"mse":mse,"objective":mse+lam*w*w,"bias_if_penalized":bp})
    return {"x":x,"y":y,"rows":rows}

def reduction():
    r=np.array([1,-2,3],float);w=np.array([.5,-1.]);lam=.2;n=len(r)
    mse=np.mean(r*r);sse=np.sum(r*r);penalty=np.sum(w*w)
    return {"residuals":r,"w":w,"n":n,"lambda_mean":lam,"lambda_sum_equivalent":n*lam,"mse":mse,"sse":sse,"penalty":penalty,"mean_objective":mse+lam*penalty,"sum_objective_equivalent":sse+n*lam*penalty,"sum_same_lambda":sse+lam*penalty}

def raw_weights():
    mu=np.array([10,100.]);scale=np.array([2,20.]);w=np.array([3,-4.]);b=7.
    x=np.array([[12,80],[8,120],[15,130]],float)
    wr=w/scale;br=b-mu@wr
    return {"mu":mu,"scale":scale,"standardized_w":w,"standardized_b":b,"raw_w":wr,"raw_b":br,"x":x,"standardized_predictions":b+((x-mu)/scale)@w,"raw_predictions":br+x@wr}

def overlap():
    width=3
    train=[set(range(s,s+width+1)) for s in [0,1,2]]
    validation=[set(range(s,s+width+1)) for s in [3,4]]
    tr=set().union(*train);va=set().union(*validation)
    return {"width":width,"train_windows_including_target":[sorted(s) for s in train],"validation_windows_including_target":[sorted(s) for s in validation],"shared_raw_times":sorted(tr&va),"train_months":list(range(1,9)),"validation_months":[9,10],"heldout_months":[11,12],"real_split_sizes":[8*471,2*471,2*471]}

def metrics():
    target=np.array([10,20,30,40],float);pred=np.array([12,18,36,38],float);r=pred-target
    return {"target":target,"prediction":pred,"residual":r,"mse":np.mean(r*r),"rmse":np.sqrt(np.mean(r*r)),"mae":np.mean(np.abs(r)),"bias":np.mean(r),"monthly_rmse":[np.sqrt(np.mean(r[:2]**2)),np.sqrt(np.mean(r[2:]**2))],"incorrect_average_rmse":(np.sqrt(np.mean(r[:2]**2))+np.sqrt(np.mean(r[2:]**2)))/2}

def selection():
    val=np.array([9,8,7.5,7.7,8.1]);train=np.array([10,8,7,6.8,6.6]);best=int(np.argmin(val))
    candidates=[{"name":"PM9","validation":7.5,"heldout":8.2},{"name":"ALL9","validation":7.1,"heldout":8.5},{"name":"SQUARE","validation":7.3,"heldout":7.9}]
    chosen=min(candidates,key=lambda a:a["validation"])["name"]
    return {"steps":[0,1,2,3,4],"train_rmse":train,"validation_rmse":val,"best_step":best,"last_step":4,"candidates":candidates,"chosen_by_validation":chosen}

def wind():
    degrees=np.array([359.,1.]);r=np.deg2rad(degrees);xy=np.column_stack([np.sin(r),np.cos(r)])
    return {"degrees":degrees,"raw_mean_degrees":degrees.mean(),"sin_cos":xy,"vector_mean":xy.mean(0),"circular_mean_degrees":float(np.rad2deg(np.arctan2(xy[:,0].mean(),xy[:,1].mean()))),"raw_distance":abs(degrees[0]-degrees[1]),"embedding_distance":np.linalg.norm(xy[0]-xy[1])}

def csv_output():
    ids=["id_9","id_2","id_105"];pred=[12.5,-.25,42.]
    s=io.StringIO(newline="");writer=csv.writer(s,lineterminator="\n");writer.writerow(["id","value"])
    for id_,v in zip(ids,pred): writer.writerow([id_,format(v,".10g")])
    return {"ids":ids,"predictions":pred,"csv":s.getvalue(),"preserves_encountered_id_order":True,"clipping_applied":False}
GROUPS=[monthly_windows,source_window,flattening,rainfall,normalization,gradient_step,scalar_rates,hessian_rate,ridge_bias,reduction,raw_weights,overlap,metrics,selection,wind,csv_output]
def main():
    r={"convention":"float64; mean squared error; ridge excludes bias; small examples are authored for this lesson","examples":{f.__name__:pack(f()) for f in GROUPS}}
    (OUT/"results.json").write_text(json.dumps(r,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return r
if __name__=="__main__": main();print("16 examples saved")
