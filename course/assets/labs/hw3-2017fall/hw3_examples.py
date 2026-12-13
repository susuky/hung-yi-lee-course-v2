from pathlib import Path
import numpy as np
import math,json,itertools,csv,io
ROOT=Path(__file__).resolve().parent

def softmax(z):
    z=np.asarray(z,float);v=np.exp(z-z.max(axis=-1,keepdims=True));return v/v.sum(axis=-1,keepdims=True)
def nll(z,y):
    z=np.asarray(z,float);m=z.max();return float(m+np.log(np.exp(z-m).sum())-z[y])
def corr(x,k,b=0.):
    x=np.asarray(x,float);k=np.asarray(k,float);h=x.shape[0]-k.shape[0]+1;w=x.shape[1]-k.shape[1]+1
    return np.array([[np.sum(x[i:i+k.shape[0],j:j+k.shape[1]]*k)+b for j in range(w)] for i in range(h)])
def corr_back(x,k,dy):
    dx=np.zeros_like(x,dtype=float);dk=np.zeros_like(k,dtype=float);parts=[]
    for i in range(dy.shape[0]):
        for j in range(dy.shape[1]):
            local=dy[i,j]*x[i:i+k.shape[0],j:j+k.shape[1]];dk+=local
            dx[i:i+k.shape[0],j:j+k.shape[1]]+=dy[i,j]*k
            parts.append({'position':[i,j],'kernel_gradient':local})
    return dx,dk,float(dy.sum()),parts
def fd(fun,v,h=1e-5):
    v=np.array(v,float);ans=np.zeros_like(v)
    for idx in np.ndindex(v.shape):
        p=v.copy();m=v.copy();p[idx]+=h;m[idx]-=h;ans[idx]=(fun(p)-fun(m))/(2*h)
    return ans

def pixels():
    vals=np.array([170,118,101,88,88,75,78,82,66],dtype=np.uint8)
    return {'source':'first nine displayed intensities on the official slide, arranged as a separate 3x3 teaching example',
            'flat':vals,'toy_image':vals.reshape(3,3),'unit_image':vals.reshape(3,3).astype(float)/255,
            'full_image_shape':[48,48,1],'values_per_image':48*48,'row_major_examples':[{'index':i,'row':i//48,'column':i%48} for i in [0,47,48,49,2303]]}

def convolution():
    x=np.array([[.2,.5,.8],[.7,.4,.1],[.3,.6,.9]])
    k=np.array([[.4,-.2],[.3,.1]]);b=.05;w=np.array([.7,-.2,.4]);c=np.array([-.1,.2,.05]);target=1
    def forward(v,xx=x):
        kk=v[:4].reshape(2,2);bb=v[4];ww=v[5:8];cc=v[8:11]
        a=corr(xx,kk,bb);r=np.maximum(a,0);h=r.mean();z=ww*h+cc
        return a,r,h,z
    theta=np.r_[k.ravel(),b,w,c];a,r,h,z=forward(theta);p=softmax(z);dz=p.copy();dz[target]-=1
    dh=float(dz@w);da=dh/4*(a>0);dx,dk,db,parts=corr_back(x,k,da)
    g=np.r_[dk.ravel(),db,dz*h,dz]
    eta=.2;post=theta-eta*g
    return {'x':x,'kernel':k,'conv_bias':b,'head_weight':w,'head_bias':c,'target':target,
            'preactivation':a,'relu':r,'pooled_mean':h,'logits':z,'probability':p,'loss':nll(z,target),
            'logit_gradient':dz,'pooled_gradient':dh,'preactivation_gradient':da,
            'shared_kernel_local_contributions':parts,'kernel_gradient':dk,'conv_bias_gradient':db,'input_gradient':dx,
            'parameter_order':['k00','k01','k10','k11','conv_bias','w0','w1','w2','c0','c1','c2'],
            'theta':theta,'parameter_gradient':g,
            'parameter_gradient_fd':fd(lambda t:nll(forward(t)[3],target),theta),
            'input_gradient_fd':fd(lambda xx:nll(forward(theta,xx)[3],target),x),
            'eta':eta,'updated_theta':post,'updated_loss':nll(forward(post)[3],target),
            'updated_probability':softmax(forward(post)[3])}

def padding_order():
    x=np.array([1.,2.,3.]);k=np.array([1.,2.,-1.])
    valid=np.correlate(x,k,'valid')
    return {'x':x,'kernel':k,'valid_then_output_zero_padding':np.pad(valid,(1,1)),
            'input_zero_padding_then_valid':np.correlate(np.pad(x,(1,1)),k,'valid'),
            'interpretation':'same final length; border activations differ because padded output values never passed through the convolution'}

def pooling():
    x=np.array([[1.,5.,2.],[4.,3.,6.],[0.,2.,7.]])
    up=np.array([[1.,2.],[3.,4.]])
    mx=np.zeros((2,2));av=mx.copy();gm=np.zeros_like(x);ga=np.zeros_like(x);switch=[]
    for i in range(2):
        for j in range(2):
            a=x[i:i+2,j:j+2];u,v=np.unravel_index(np.argmax(a),a.shape)
            mx[i,j]=a[u,v];av[i,j]=a.mean();gm[i+u,j+v]+=up[i,j];ga[i:i+2,j:j+2]+=up[i,j]/4
            switch.append({'output':[i,j],'input':[i+u,j+v]})
    return {'x':x,'upstream':up,'max':mx,'average':av,'max_switches':switch,'max_input_gradient':gm,'average_input_gradient':ga,
            'negative_edge_values':[-3.,-5.],'max_with_literal_zero_padding':0.,'max_with_negative_infinity_padding':-3.,
            'average_with_literal_zero_padding':(-3-5)/3,'average_excluding_padding':(-3-5)/2,
            'tie_convention':'first maximum in row-major order for this fixed implementation'}

def architecture():
    h=48;c=1;rows=[];total=0
    ops=[('conv1','conv',64,5,1),('pad1','pad',2,0,0),('maxpool1','pool',0,5,2),('pad2','pad',1,0,0),
         ('conv2','conv',64,3,1),('pad3','pad',1,0,0),('conv3','conv',64,3,1),('avgpool1','pool',0,3,2),('pad4','pad',1,0,0),
         ('conv4','conv',128,3,1),('pad5','pad',1,0,0),('conv5','conv',128,3,1),('pad6','pad',1,0,0),('avgpool2','pool',0,3,2)]
    for name,kind,out,k,s in ops:
        inp=[h,h,c];n=0
        if kind=='conv':n=(k*k*c+1)*out;h=(h-k)//s+1;c=out
        elif kind=='pool':h=(h-k)//s+1
        else:h+=2*out
        total+=n;rows.append({'name':name,'input':inp,'output':[h,h,c],'parameters':n})
    width=h*h*c;rows.append({'name':'flatten','input':[h,h,c],'output':[width],'parameters':0})
    for name,out in [('dense1',1024),('dense2',1024),('dense3',7)]:
        n=(width+1)*out;total+=n;rows.append({'name':name,'input':[width],'output':[out],'parameters':n});width=out
    return {'source':'Fall gh-pages p1 five-convolution source code','rows':rows,'total':total,'non_parameter_layers':['ReLU','zero padding','max/average pooling','flatten','dropout','softmax']}

def matched_parameters():
    cnn=[{'name':'conv1','parameters':(3*3*1+1)*8,'output':[8,46,46]},
         {'name':'pool1','parameters':0,'output':[8,23,23]},
         {'name':'conv2','parameters':(3*3*8+1)*16,'output':[16,21,21]},
         {'name':'pool2','parameters':0,'output':[16,10,10]},
         {'name':'dense1','parameters':(1600+1)*64,'output':[64]},
         {'name':'head','parameters':(64+1)*7,'output':[7]}]
    dnn=[{'name':'dense1','parameters':(2304+1)*45,'output':[45]},{'name':'head','parameters':(45+1)*7,'output':[7]}]
    a=sum(r['parameters'] for r in cnn);b=sum(r['parameters'] for r in dnn)
    spring=[(1*1*1+1)*8,(24*24*8+1)*16,(16+1)*7]
    return {'cnn':cnn,'dnn':dnn,'cnn_total':a,'dnn_total':b,'difference':a-b,'difference_over_cnn':(a-b)/a,
            'spring_esther_one_by_one_parameters':spring,'spring_esther_total':sum(spring),
            'source_p2_screenshot_total':349175,'source_p2_visible_dense_parameters':[331904,903]}

def cross_entropy():
    z=np.array([[2.,0.,-1.],[-1.,.5,1.]]);y=np.array([0,2]);p=softmax(z);g=p.copy();g[np.arange(2),y]-=1;g/=2
    return {'logits':z,'targets':y,'probability':p,'individual_nll':[nll(zz,yy) for zz,yy in zip(z,y)],
            'mean_nll':sum(nll(zz,yy) for zz,yy in zip(z,y))/2,'logit_gradient':g,
            'shifted_logits':z+1000,'shifted_probability':softmax(z+1000),
            'shifted_mean_nll':sum(nll(zz+1000,yy) for zz,yy in zip(z,y))/2}

def saliency_targets():
    x=np.array([.2,.4,.6,.8]);w=np.array([[.7,-.2,.3,.1],[-.1,.8,.2,-.4],[.3,.1,-.5,.6]]);b=np.array([.1,-.2,.05])
    z=w@x+b;p=softmax(z);c=int(p.argmax());gl=w[c]-p@w;gp=p[c]*gl;gs=w[c]
    return {'x':x,'weight':w,'bias':b,'logits':z,'probability':p,'target':c,
            'score_gradient':gs,'probability_gradient':gp,'log_probability_gradient':gl,
            'probability_gradient_fd':fd(lambda xx:softmax(w@xx+b)[c],x),
            'absolute_score_saliency':np.abs(gs),'absolute_probability_saliency':np.abs(gp),
            'input_scale':255.,'raw_pixel_score_gradient':gs/255,
            'centered_input_score_gradient':gs-gs.mean(),
            'probability_gradient_sum_over_classes':sum(p[k]*(w[k]-p@w) for k in range(3))}

def ascent():
    x=np.array([[.2,.5,.8],[.7,.4,.1],[.3,.6,.9]]);k=np.array([[.4,-.2],[.3,.1]]);b=.05;lr=.04;eps=1e-5;trace=[]
    for step in range(6):
        a=corr(x,k,b);objective=np.maximum(a,0).mean();dx,_,_,_=corr_back(x,k,(a>0)/a.size)
        rms=float(np.sqrt((dx*dx).mean()));direction=dx/(rms+eps)
        trace.append({'step':step,'input':x.copy(),'feature_map':a,'objective':float(objective),'gradient':dx,'rms':rms,'direction':direction})
        if step<5:x=np.clip(x+lr*direction,0,1)
    return {'kernel':k,'bias':b,'lr':lr,'epsilon':eps,'steps':5,'projection_interval':[0.,1.],'trace':trace}


def normalization():
    train=np.array([[0.,64.,128.,255.],[32.,96.,160.,224.],[48.,80.,144.,208.]])
    unit=train/255;mu=float(unit.mean());sd=float(unit.std());test=np.array([20.,80.,140.,240.])
    g=np.array([.2,-.1,.4,-.3])
    return {'train_raw':train,'unit':unit,'training_mean':mu,'training_std_population':sd,'normalized_train':(unit-mu)/sd,
            'test_raw':test,'normalized_test':(test/255-mu)/sd,'unit_input_gradient':g,'raw_input_gradient':g/255,
            'standardized_input_gradient':g,'standardized_to_raw_gradient':g/(255*sd),
            'per_image_centering_jacobian':np.eye(4)-np.ones((4,4))/4,'per_image_centering_gradient':g-g.mean()}

def confusion():
    truth=np.array([0,0,1,1,2,2,3,3,3,4,5,5])
    pred=np.array([0,2,1,3,2,0,3,3,0,4,5,3]);cm=np.zeros((7,7),int)
    for t,p in zip(truth,pred):cm[t,p]+=1
    sums=cm.sum(1);row=np.divide(cm,sums[:,None],out=np.zeros_like(cm,dtype=float),where=sums[:,None]!=0)
    recall=np.divide(np.diag(cm),sums,out=np.zeros(7),where=sums!=0)
    return {'truth':truth,'prediction':pred,'counts':cm,'support':sums,'row_normalized':row,
            'accuracy':float((truth==pred).mean()),'nonempty_classes':np.flatnonzero(sums),
            'macro_recall_over_nonempty_classes':float(recall[sums>0].mean()),'majority_class':int(sums.argmax()),
            'majority_accuracy':float(sums.max()/len(truth)),'empty_row_convention':'display zeros; exclude unsupported classes from the reported macro recall'}

def augmentation():
    x=np.arange(12,dtype=float).reshape(3,4)/11
    flipped=x[:,::-1].copy();dy,dx=1,-1;out=np.full_like(x,.5)
    mapping=[]
    for y in range(3):
        for xx in range(4):
            yy,xxx=y+dy,xx+dx
            if 0<=yy<3 and 0<=xxx<4:out[yy,xxx]=flipped[y,xx];mapping.append([y,xx,yy,xxx])
    return {'input':x,'horizontal_flip':flipped,'translation':[dy,dx],'fill':.5,'flip_then_shift':out,
            'source_to_destination':mapping,'original_label':3,'transformed_label':3,'no_vertical_flip':True}

def batching_callbacks():
    batches=[]
    for n,b in [(320,32),(325,32)]:
        old=[0]+[b*(i+1) for i in range(int(n/b))]+[n]
        modern=[(i,min(i+b,n)) for i in range(0,n,b)]
        batches.append({'N':n,'B':b,'old_cutoffs':old,'old_lengths':np.diff(old),'modern_ranges':modern,'modern_lengths':[r-l for l,r in modern]})
    vals=[.4,.45,.45,.44,.43,.43,.42,.41];best=0;wait=0;tr=[]
    for epoch,v in enumerate(vals,1):
        if v>=best:best=v;wait=0
        else:wait+=1
        tr.append({'epoch':epoch,'validation_accuracy':v,'best_score':best,'wait':wait,'stop':wait>=5,'periodic_save':True})
        if wait>=5:break
    return {'batch_examples':batches,'patience':5,'comparison':'>=','trace':tr,
            'first_strictly_best_epoch':int(np.argmax(vals))+1,'last_tied_best_epoch':3,
            'checkpoint_semantics':'original saves each save_every epoch, separately from best score bookkeeping'}

def adadelta():
    grads=[2.,-1.,.5];rho=.95;eps=1e-8;lr=.1;a=d=0.;theta=.3;tr=[]
    for t,g in enumerate(grads,1):
        old=(theta,a,d);an=rho*a+(1-rho)*g*g;u=g*math.sqrt(d+eps)/math.sqrt(an+eps);theta-=lr*u;dn=rho*d+(1-rho)*u*u
        tr.append({'step':t,'gradient':g,'old_theta':old[0],'old_gradient_square_accumulator':old[1],'old_update_square_accumulator':old[2],
                   'new_gradient_square_accumulator':an,'unscaled_update':u,'actual_parameter_delta':-lr*u,'new_theta':theta,'new_update_square_accumulator':dn})
        a,d=an,dn
    return {'lr':lr,'rho':rho,'epsilon':eps,'initial_theta':.3,'trace':tr,
            'source_convention':'Keras 2.0.8 accumulates squared unscaled update, before multiplying by lr'}

def fgsm():
    x=np.array([.2,.4,.6,.8]);w=np.array([[.7,-.2,.3,.1],[-.1,.8,.2,-.4],[.3,.1,-.5,.6]]);b=np.array([.1,-.2,.05])
    y=0;eps=.05;z=w@x+b;p=softmax(z);g=p@w-w[y];delta=eps*np.sign(g);adv=np.clip(x+delta,0,1)
    vertices=[np.array(v)*eps for v in itertools.product([-1.,1.],repeat=len(x))]
    best=max(vertices,key=lambda v:float(g@v))
    return {'x':x,'weight':w,'bias':b,'true_class':y,'epsilon':eps,'clean_logits':z,'clean_probability':p,
            'loss_gradient':g,'perturbation':delta,'adversarial_x':adv,
            'clean_loss':nll(z,y),'adversarial_loss':nll(w@adv+b,y),'adversarial_probability':softmax(w@adv+b),
            'linearized_max_gain':float(g@delta),'epsilon_times_l1_gradient':float(eps*np.abs(g).sum()),
            'enumerated_maximizer':best,'vertices':[{'delta':v,'linearized_gain':float(g@v)} for v in vertices],
            'purpose':'fixed teaching example; this perturbation changes the prediction from class0 to class2 while increasing true-class cross entropy'}

def submission_selection():
    ids=np.array([42,7,105]);prob=np.array([[.1,.2,.1,.3,.1,.1,.1],[.5,.1,.1,.1,.1,.05,.05],[.05,.05,.1,.1,.2,.4,.1]])
    pred=prob.argmax(1);order=np.array([2,0,1]);buf=io.StringIO();writer=csv.writer(buf,lineterminator='\n');writer.writerow(['id','label'])
    for i,y in zip(ids[order],pred[order]):writer.writerow([int(i),int(y)])
    epochs=[{'epoch':0,'valid_accuracy':.25,'valid_nll':1.94},{'epoch':1,'valid_accuracy':.4,'valid_nll':1.6},
            {'epoch':2,'valid_accuracy':.45,'valid_nll':1.5},{'epoch':3,'valid_accuracy':.44,'valid_nll':1.49},
            {'epoch':4,'valid_accuracy':.45,'valid_nll':1.48}]
    best=max(epochs,key=lambda d:(d['valid_accuracy'],-d['epoch']))
    return {'original_ids':ids,'probability':prob,'prediction':pred,'row_permutation':order,'csv':buf.getvalue(),
            'epochs':epochs,'selection':'highest validation accuracy; earlier epoch wins ties; initial model is eligible',
            'best_epoch':best['epoch'],'best_accuracy':best['valid_accuracy'],'last_epoch':epochs[-1]['epoch']}

FUNCTIONS=[pixels,convolution,padding_order,pooling,architecture,matched_parameters,cross_entropy,saliency_targets,ascent,normalization,confusion,augmentation,batching_callbacks,adadelta,fgsm,submission_selection]
def serial(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x).__name__)
def main():
    result={'scope':'Sixteen teaching examples; separate from original TA examples and face-data training results',
            'groups':{f.__name__:f() for f in FUNCTIONS}}
    ROOT.mkdir(parents=True,exist_ok=True)
    (ROOT/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,default=serial)+'\n',encoding='utf-8')
    print(json.dumps({'groups':len(result['groups']),'ta_parameters':result['groups']['architecture']['total'],
                      'matched':{k:result['groups']['matched_parameters'][k] for k in ['cnn_total','dnn_total','difference']},
                      'tiny_cnn_loss':result['groups']['convolution']['loss'],'tiny_cnn_updated_loss':result['groups']['convolution']['updated_loss'],
                      'max_parameter_fd_error':float(np.max(np.abs(result['groups']['convolution']['parameter_gradient']-result['groups']['convolution']['parameter_gradient_fd'])))}))
    return result
if __name__=='__main__':main()
